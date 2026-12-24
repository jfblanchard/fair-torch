"""Numpy lockstep reimplementation of FAIR.run() main loop using the same extracted
state as the torch port. Verifiable against f.run() bitwise, then instrumentable
step by step against the torch port."""
import numpy as np
import sys
from validate import build_fair
from fair_torch import extract_state, FairTorch
import torch


def run_lockstep(state, nsteps=None, override_temperature=None):
    idx = state['indices']
    sc = state['species_configs']
    dt = state['timestep']
    emissions = state['emissions']  # compressed (nt, nscen, nspec) or full
    if emissions.ndim == 3:
        emissions = emissions[:, :, None, :]
    cum = state['cumulative_emissions']
    if cum.ndim == 3:
        cum = cum[:, :, None, :]
    nt = emissions.shape[0]
    nspec = emissions.shape[-1]
    nscen, nconf = state['concentration0'].shape[:2]
    if nsteps is None:
        nsteps = nt

    ghg = idx['_ghg_indices']; fwd = idx['_ghg_forward_indices']
    ch4i = idx['_ch4_indices']
    em_chem = idx['_aerosol_chemistry_from_emissions_indices']
    conc_chem = idx['_aerosol_chemistry_from_concentration_indices']
    ari = idx['_ari_indices']; aci = idx['_aci_indices']; ozonei = idx['_ozone_indices']
    lapsii = idx['_lapsi_indices']; landusei = idx['_landuse_indices']
    h2ostrat = idx['_h2ostrat_indices']; eesci = idx['_eesc_indices']
    halogen = idx['_halogen_indices']; cfc11 = idx['_cfc11_indices']
    co2i = idx['_co2_indices']; n2oi = idx['_n2o_indices']
    minor = idx['_minor_ghg_indices']

    def sc2(key):
        arr = sc[key]
        if arr.ndim == 1:
            arr = np.broadcast_to(arr[None, :], (nconf, nspec)).copy()
        return arr

    bc = sc2('baseline_concentration')[None]
    be = sc2('baseline_emissions')[None]
    fscale = (sc2('forcing_scale') * (1 + sc2('tropospheric_adjustment')))[None]
    feff = sc2('forcing_efficacy')[None]
    ffeedback = sc2('forcing_temperature_feedback')[None]
    g0 = sc2('g0')[None]; g1 = sc2('g1')[None]
    iirf_0 = sc2('iirf_0')[None]; iirf_airborne = sc2('iirf_airborne')[None]
    iirf_temperature = sc2('iirf_temperature')[None]; iirf_uptake = sc2('iirf_uptake')[None]
    ch4chem = sc2('ch4_lifetime_chemical_sensitivity')[None]
    ch4temp = sc['lifetime_temperature_sensitivity'][None, :, None]
    erfari_re = sc2('erfari_radiative_efficiency')[None]
    aci_shape = sc2('aci_shape')[None]
    aci_scale = sc['aci_scale'][None, :, None]
    ozone_re = sc2('ozone_radiative_efficiency')[None]
    fr = sc2('fractional_release')[None]
    cl = sc['cl_atoms'].reshape(1, 1, -1); br = sc['br_atoms'].reshape(1, 1, -1)
    lapsi_re = sc2('lapsi_radiative_efficiency')[None]
    h2o_re = sc2('h2o_stratospheric_factor')[None]
    landuse_re = sc2('land_use_cumulative_emissions_to_forcing')[None]
    cpe = sc['concentration_per_emission'].reshape(1, 1, -1)
    lifetime = sc['unperturbed_lifetime'][None]  # (1,nconf,nspec,4)
    partfrac = sc['partition_fraction'][None]
    refconc = sc2('forcing_reference_concentration')[None]
    ghgre = sc2('greenhouse_gas_radiative_efficiency')[None]

    iirf_max = state['iirf_max']

    def meinshausen(conc):
        a1, b1, c1, d1 = -2.4785e-07, 0.00075906, -0.0021492, 5.2488
        a2, b2, c2, d2 = -0.00034197, 0.00025455, -0.00024357, 0.12173
        a3, b3, d3 = -8.9603e-05, -0.00012462, 0.045194
        out = np.full_like(conc, np.nan)
        co2 = conc[..., co2i]; ch4 = conc[..., ch4i]; n2o = conc[..., n2oi]
        co2b = refconc[..., co2i] * np.ones_like(co2); ch4b = refconc[..., ch4i] * np.ones_like(ch4)
        n2ob = refconc[..., n2oi] * np.ones_like(n2o)
        ca_max = co2b - b1/(2*a1)
        alpha_p = np.full_like(co2, np.nan)
        wc = (co2b < co2) & (co2 <= ca_max); wl = co2 <= co2b; wh = co2 > ca_max
        alpha_p[wc] = d1 + a1*(co2[wc]-co2b[wc])**2 + b1*(co2[wc]-co2b[wc])
        alpha_p[wl] = d1
        alpha_p[wh] = d1 - b1**2/(4*a1)
        alpha_n2o = c1*np.sqrt(n2o)
        out[..., co2i] = (alpha_p + alpha_n2o)*np.log(co2/co2b)*fscale[..., co2i]
        out[..., ch4i] = (a3*np.sqrt(ch4)+b3*np.sqrt(n2o)+d3)*(np.sqrt(ch4)-np.sqrt(ch4b))*fscale[..., ch4i]
        out[..., n2oi] = (a2*np.sqrt(co2)+b2*np.sqrt(n2o)+c2*np.sqrt(ch4)+d2)*(np.sqrt(n2o)-np.sqrt(n2ob))*fscale[..., n2oi]
        out[..., minor] = (conc[..., minor]-refconc[..., minor])*ghgre[..., minor]*0.001*fscale[..., minor]
        return out

    # ghg offset: baseline conc vs reference conc — use baseline_concentration array
    offset = meinshausen_offset = None
    # compute offset with concentration=baseline (broadcast shape (1,nconf,nspec))
    conc_base = bc  # (1,nconf,nspec)
    # temporarily feed shapes: meinshausen expects (...,nspec); broadcasting inside handles it
    offset = meinshausen(np.broadcast_to(conc_base, (1, nconf, nspec)).copy())

    gas_partitions = np.zeros((nscen, nconf, nspec, 4))
    airborne = np.zeros((nscen, nconf, nspec))
    conc_prev = state['concentration0'].copy()
    state_eb = np.zeros((nscen, nconf, 4))

    ntb = nt + 1
    temperature_out = np.zeros((ntb, nscen, nconf, 3))
    forcing_sum_out = np.zeros((ntb, nscen, nconf))
    conc_out = np.full((ntb, nscen, nconf, nspec), np.nan)
    conc_out[0] = conc_prev
    airborne_out = np.zeros((ntb, nscen, nconf, nspec))
    forcing_species_out = np.full((ntb, nscen, nconf, nspec), np.nan)
    alpha_out = np.full((ntb, nscen, nconf, nspec), np.nan)

    eb = state['eb_matrix_d'][None]  # (1,nconf,4,4)
    fv = state['forcing_vector_d'][None]
    stoch = state['stochastic_d']  # (ntb,nconf,4)
    presc_positions = np.nonzero(state['prescribed_species_mask'])[0]
    presc = state['forcing_prescribed'][..., state['prescribed_species_mask']]

    log_floor = np.log(state['ch4_min'])

    for t in range(nsteps):
        emis = emissions[t].copy()  # (nscen,1,nspec) broadcastable
        temp_surf = state_eb[..., 1:2]
        if override_temperature is not None:
            temp_surf = override_temperature[t][..., 0:1]

        # 1. alpha
        iirf = iirf_0 + iirf_uptake*(cum[t] - airborne) + iirf_temperature*temp_surf + iirf_airborne*airborne
        iirf = (iirf > iirf_max)*iirf_max + iirf*(iirf < iirf_max)
        with np.errstate(all='ignore'):
            alpha = g0*np.exp(iirf/g1)
        alpha[np.isnan(alpha)] = 1

        # 2. ch4 chemistry
        log_ls = (
            np.sum(np.fmax(np.log(1 + (emis[..., em_chem]-be[..., em_chem])*ch4chem[..., em_chem]), log_floor), axis=-1, keepdims=True)
            + np.sum(np.fmax(np.log(1 + (conc_prev[..., conc_chem]-bc[..., conc_chem])*ch4chem[..., conc_chem]), log_floor), axis=-1, keepdims=True)
            + np.log(np.fmax(1 + temp_surf*ch4temp, log_floor))
        )
        alpha_ch4 = np.exp(log_ls)
        alpha[..., ch4i] = alpha_ch4

        # 3. forward gas cycle
        alpha_fwd = alpha[..., fwd][..., None]
        decay_rate = dt/(alpha_fwd*lifetime[..., fwd, :])
        decay_factor = np.exp(-decay_rate)
        gp_old = gas_partitions[..., fwd, :]
        emis_fwd = emis[..., fwd][..., None]
        be_fwd = be[..., fwd][..., None]
        gp_new = partfrac[..., fwd, :]*(emis_fwd-be_fwd)/decay_rate*(1-decay_factor)*dt + gp_old*decay_factor
        gas_partitions[..., fwd, :] = gp_new
        airborne_new_fwd = gp_new.sum(axis=-1)
        airborne[..., fwd] = airborne_new_fwd
        conc_new = np.full_like(conc_prev, np.nan)
        conc_new[..., fwd] = bc[..., fwd] + cpe[..., fwd]*airborne_new_fwd

        forcing_new = np.full((nscen, nconf, nspec), np.nan)
        ghg_full = meinshausen(np.broadcast_to(conc_new, conc_new.shape).copy())
        forcing_new[..., ghg] = ghg_full[..., ghg] - offset[..., ghg]
        forcing_new[..., presc_positions] = presc[t+1]

        # 6. ari
        forcing_new[..., ari] = (
            np.nansum((emis[..., em_chem]-be[..., em_chem])*erfari_re[..., em_chem], axis=-1, keepdims=True)
            + np.nansum((conc_new[..., conc_chem]-bc[..., conc_chem])*erfari_re[..., conc_chem], axis=-1, keepdims=True)
        )*fscale[..., ari]

        # 7. aci
        emf = em_chem.astype(float).reshape(1, 1, -1); ccf = conc_chem.astype(float).reshape(1, 1, -1)
        rad_eff = aci_scale*np.log(1 + np.nansum(emf*aci_shape*emis, axis=-1, keepdims=True) + np.nansum(ccf*aci_shape*conc_new, axis=-1, keepdims=True))
        base_rad_eff = aci_scale*np.log(1 + np.nansum(emf*aci_shape*be, axis=-1, keepdims=True) + np.nansum(ccf*aci_shape*bc, axis=-1, keepdims=True))
        forcing_new[..., aci] = (rad_eff - base_rad_eff)*fscale[..., aci]

        # 8. eesc
        cfc11_fr = fr[..., cfc11]
        eesc_val = np.nansum(
            (cl[..., halogen]*conc_new[..., halogen]*fr[..., halogen]/cfc11_fr
             + state['br_cl_ods_potential']*br[..., halogen]*conc_new[..., halogen]*fr[..., halogen]/cfc11_fr)*cfc11_fr,
            axis=-1, keepdims=True)
        conc_new[..., eesci] = eesc_val

        # 9. ozone
        forcing_new[..., ozonei] = (
            np.sum((conc_new[..., conc_chem]-bc[..., conc_chem])*ozone_re[..., conc_chem]*fscale[..., ozonei], axis=-1, keepdims=True)
            + np.sum((emis[..., em_chem]-be[..., em_chem])*ozone_re[..., em_chem]*fscale[..., ozonei], axis=-1, keepdims=True)
        )

        # 11. lapsi
        forcing_new[..., lapsii] = np.nansum(lapsi_re*(emis-be), axis=-1, keepdims=True)*fscale[..., lapsii]
        # 12. h2o strat
        forcing_new[..., h2ostrat] = np.nansum(h2o_re*(conc_new-bc), axis=-1, keepdims=True)*fscale[..., h2ostrat]
        # 13. land use
        forcing_new[..., landusei] = np.nansum(landuse_re*cum[t+1], axis=-1, keepdims=True)*fscale[..., landusei]

        # 14. feedback
        forcing_new = forcing_new + temp_surf*ffeedback
        forcing_species_out[t+1] = forcing_new
        # 15. sums
        forcing_sum = np.nansum(forcing_new, axis=-1)
        forcing_eff_sum = np.nansum(forcing_new*feff, axis=-1)
        # 16. temperature
        state_eb = (eb @ state_eb[..., None])[..., 0] + fv*forcing_eff_sum[..., None] + stoch[t+1][None]

        temperature_out[t+1] = state_eb[..., 1:]
        forcing_sum_out[t+1] = forcing_sum
        conc_out[t+1] = conc_new
        airborne_out[t+1] = airborne
        alpha_out[t+1] = alpha
        conc_prev = conc_new

    return dict(temperature=temperature_out, forcing_sum=forcing_sum_out,
                concentration=conc_out, airborne=airborne_out, alpha=alpha_out,
                forcing_species=forcing_species_out)


def trim_state(state, ns, nc):
    import copy
    st = copy.copy(state)
    st['emissions'] = state['emissions'][:, :ns] if state['emissions'].ndim == 3 else state['emissions'][:, :ns, :nc]
    st['cumulative_emissions'] = state['cumulative_emissions'][:, :ns] if state['cumulative_emissions'].ndim == 3 else state['cumulative_emissions'][:, :ns, :nc]
    st['forcing_prescribed'] = state['forcing_prescribed'][:, :ns, :nc]
    st['concentration0'] = state['concentration0'][:ns, :nc]
    for k in state['species_configs']:
        if state['species_configs'][k].shape[0] == 841:
            st.setdefault('species_configs', dict(state['species_configs']))
            st['species_configs'][k] = state['species_configs'][k][:nc]
    st['species_configs'] = {k: (v[:nc] if v.shape[0] == 841 else v) for k, v in state['species_configs'].items()}
    st['climate_configs'] = {k: (v[:nc] if v.shape[0] == 841 else v) for k, v in state['climate_configs'].items()}
    st['eb_matrix_d'] = state['eb_matrix_d'][:nc]
    st['forcing_vector_d'] = state['forcing_vector_d'][:nc]
    st['stochastic_d'] = state['stochastic_d'][:, :nc]
    return st


if __name__ == '__main__':
    ns, nc = 1, 20
    f = build_fair()
    state = extract_state(f)
    print('running numpy reference...')
    f.run(progress=False)
    st = trim_state(state, ns, nc)
    print('running lockstep on 1 scenario x 20 configs...')
    ls = run_lockstep(st)
    tt = ls['temperature']; ref = f.temperature.data[:, :ns, :nc]
    d = np.abs(tt - ref)[..., 0]
    print('lockstep vs reference maxdiff:', {y: float(d[y-1750].max()) for y in [1800, 1950, 2000, 2100, 2300]})
    cd = np.abs(ls['concentration'] - f.concentration.data[:, :ns, :nc])
    print('lockstep conc maxdiff all species:', np.nanmax(cd))
    # torch comparison on same subset
    ft = FairTorch(st, device='cuda', dtype=torch.float64)
    out = ft.run(store_concentration=True)
    ttt = out['temperature'].cpu().numpy()
    dt2 = np.abs(ttt - tt)[..., 0]
    print('torch vs lockstep maxdiff:', {y: float(dt2[y-1750].max()) for y in [1800, 1950, 2000, 2100, 2300]})
    cdt = np.abs(out['concentration'].cpu().numpy() - ls['concentration'])
    sp = state['species']
    worst = np.unravel_index(np.nanargmax(cdt[350]), cdt[350].shape)
    print('torch vs lockstep conc maxdiff at 2100:', np.nanmax(cdt[350]), 'species', sp[worst[-1]])
    ad = np.abs(out['concentration'].cpu().numpy()[..., sp.index('CH4')] - ls['concentration'][..., sp.index('CH4')])
    print('ch4 conc diff 2000/2100:', ad[250].max(), ad[350].max())
