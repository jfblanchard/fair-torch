"""PyTorch port of the FaIR 2.x forward model (emissions-driven, meinshausen2020,
thornhill2021 methane lifetime, 3-layer energy balance model).

Faithful reimplementation of FAIR.run() from fair v2.2.5, vectorized over
(scenario, config) with broadcasting so an entire ensemble runs as one GPU batch.
Extraction is done from a fully configured fair.FAIR instance so all inputs are
bitwise identical to the reference numpy run.
"""

import numpy as np
import torch


def _c(arr):
    """xarray or numpy to contiguous float64 numpy."""
    return np.ascontiguousarray(np.asarray(arr, dtype=np.float64))


def extract_state(f):
    """Extract all inputs needed to replicate FAIR.run() from a configured instance.

    Call after allocate/fill/initialise but before f.run(). Also builds the EBM
    matrices exactly as the reference does (scipy matrix exponentials and
    seeded stochastic draws, per config).
    """
    f._check_properties()
    f._make_indices()
    f._make_ebms()

    nt = f.emissions.shape[0]
    nscen, nconf, nspec = f.emissions.shape[1], f.emissions.shape[2], f.emissions.shape[3]

    emissions = _c(f.emissions.data)  # (nt, nscen, nconf, nspec)
    emissions = emissions.copy()
    emissions[..., f._co2_indices] = (
        f.emissions.data[..., f._co2_ffi_indices]
        + f.emissions.data[..., f._co2_afolu_indices]
    )

    cumulative = np.zeros((nt + 1, nscen, nconf, nspec))
    cumulative[1:, ...] = np.cumsum(emissions, axis=0) * f.timestep

    # memory compression: emissions are identical across configs in practice;
    # verify bitwise then collapse the config dimension
    if nconf > 1 and np.array_equal(emissions, np.broadcast_to(emissions[:, :, :1], emissions.shape), equal_nan=True):
        emissions = emissions[:, :, 0].copy()  # (nt, nscen, nspec)
        cumulative = cumulative[:, :, 0].copy()

    sc = {}
    for key in f.species_configs.data_vars:
        sc[key] = _c(f.species_configs[key].data)
    cc = {}
    for key in f.climate_configs.data_vars:
        cc[key] = _c(f.climate_configs[key].data)

    state = dict(
        species=list(f.species),
        scenarios=list(f.scenarios),
        configs=[str(c) for c in f.configs],
        timestep=float(f.timestep),
        iirf_max=float(f.iirf_max),
        br_cl_ods_potential=float(f.br_cl_ods_potential),
        ch4_min=float(f._ch4_min),
        emissions=emissions,
        cumulative_emissions=cumulative,
        concentration0=_c(f.concentration.data[0]),  # (nscen, nconf, nspec)
        forcing_prescribed=_c(f.forcing.data),  # (ntb, nscen, nconf, nspec), solar/volcanic filled, t0 zeroed
        prescribed_species_mask=np.any(~np.isnan(_c(f.forcing.data)[1:]), axis=(0, 1, 2)),
        species_configs=sc,
        climate_configs=cc,
        eb_matrix_d=_c(f.ebms['eb_matrix_d'].data),      # (nconf, 4, 4)
        forcing_vector_d=_c(f.ebms['forcing_vector_d'].data),  # (nconf, 4)
        stochastic_d=_c(f.ebms['stochastic_d'].data),    # (ntb, nconf, 4)
        indices={k: np.asarray(getattr(f, k), dtype=bool) for k in [
            '_ghg_indices', '_co2_indices', '_ch4_indices', '_n2o_indices',
            '_minor_ghg_indices', '_cfc11_indices', '_halogen_indices',
            '_ghg_forward_indices', '_ghg_inverse_indices',
            '_aerosol_chemistry_from_emissions_indices',
            '_aerosol_chemistry_from_concentration_indices',
            '_ari_indices', '_aci_indices', '_ozone_indices', '_contrails_indices',
            '_lapsi_indices', '_landuse_indices', '_h2ostrat_indices', '_eesc_indices',
        ]},
        routine_flags=dict(f._routine_flags),
    )
    return state


class FairTorch:
    """Batched GPU/CPU FaIR. Layout: (nscen, nconf, nspec) with broadcasting."""

    def __init__(self, state, device='cuda', dtype=torch.float64):
        self.device = device
        self.dtype = dtype
        idx = state['indices']
        sc = state['species_configs']
        self.species = state['species']
        self.timestep = state['timestep']
        self.iirf_max = state['iirf_max']
        self.br_cl_ods_potential = state['br_cl_ods_potential']
        self.ch4_min = state['ch4_min']
        self.flags = state['routine_flags']

        def T(x):
            return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)

        def Ti(x):
            return torch.as_tensor(np.asarray(x), dtype=torch.bool, device=device)

        nspec = len(self.species)
        self.nspec = nspec
        # emissions: (nt, nscen, nspec) compressed across configs, or (nt, nscen, nconf, nspec)
        emis = state['emissions']
        if emis.ndim == 3:
            emis = emis[:, :, None, :]
        self.emissions = T(emis)
        cum = state['cumulative_emissions']
        if cum.ndim == 3:
            cum = cum[:, :, None, :]
        self.cumulative_emissions_in = T(cum)
        # prescribed forcing: compress to only species that ever have data
        presc_mask = state['prescribed_species_mask']
        self.prescribed_positions = torch.as_tensor(
            np.nonzero(presc_mask)[0], dtype=torch.long, device=device)
        fp = state['forcing_prescribed'][..., presc_mask]
        if np.isnan(fp).any():
            raise ValueError('NaN inside prescribed forcing after species compression')
        self.forcing_prescribed = T(fp)  # (ntb, nscen, nconf, npresc)
        self.concentration0 = T(state['concentration0'])
        self.nt, self.nscen, self.nconf = state['emissions'].shape[0], state['emissions'].shape[1], self.concentration0.shape[1]

        # indices as bool tensors
        self.idx = {k: Ti(v) for k, v in idx.items()}

        # species configs, expand dim handling: most are (nconf, nspec)
        def scget(key):
            arr = sc[key]
            if arr.ndim == 1:  # species-only constant across configs
                arr = np.broadcast_to(arr[None, :], (self.nconf, nspec)).copy()
            return T(arr)

        self.baseline_concentration = scget('baseline_concentration')
        self.baseline_emissions = scget('baseline_emissions')
        self.forcing_scale = scget('forcing_scale') * (1 + scget('tropospheric_adjustment'))
        self.forcing_efficacy = scget('forcing_efficacy')
        self.forcing_temperature_feedback = scget('forcing_temperature_feedback')
        self.ghg_radeff = scget('greenhouse_gas_radiative_efficiency')
        self.forcing_reference_concentration = scget('forcing_reference_concentration')
        self.g0 = scget('g0')
        self.g1 = scget('g1')
        self.iirf_0 = scget('iirf_0')
        self.iirf_airborne = scget('iirf_airborne')
        self.iirf_temperature = scget('iirf_temperature')
        self.iirf_uptake = scget('iirf_uptake')
        self.ch4_lifetime_chemical_sensitivity = scget('ch4_lifetime_chemical_sensitivity')
        self.lifetime_temperature_sensitivity = T(sc['lifetime_temperature_sensitivity'])  # (nconf,)
        self.erfari_radeff = scget('erfari_radiative_efficiency')
        self.aci_shape = scget('aci_shape')
        self.aci_scale = T(sc['aci_scale'])  # (nconf,)
        self.ozone_radeff = scget('ozone_radiative_efficiency')
        self.fractional_release = scget('fractional_release')
        self.cl_atoms = T(sc['cl_atoms'])  # (nspec,)
        self.br_atoms = T(sc['br_atoms'])
        self.lapsi_radeff = scget('lapsi_radiative_efficiency')
        self.h2o_stratospheric_factor = scget('h2o_stratospheric_factor')
        self.land_use_c2f = scget('land_use_cumulative_emissions_to_forcing')
        self.contrails_radeff = scget('contrails_radiative_efficiency')
        self.concentration_per_emission = T(sc['concentration_per_emission'])  # (nspec,)
        # gasbox arrays: (nconf, nspec, 4)
        self.unperturbed_lifetime = T(sc['unperturbed_lifetime'])
        self.partition_fraction = T(sc['partition_fraction'])

        # EBM: (nconf, 4, 4), (nconf, 4), (ntb, nconf, 4)
        self.eb_matrix_d = T(state['eb_matrix_d'])
        self.forcing_vector_d = T(state['forcing_vector_d'])
        self.stochastic_d = T(state['stochastic_d'])

        # ghg forcing offset: meinshausen2020 at baseline vs reference, constant in time
        self.ghg_forcing_offset = self._meinshausen2020(
            self.baseline_concentration,
            self.forcing_reference_concentration,
        )
        self._cache_constants()

    def _cache_constants(self):
        idx = self.idx
        dtype, dev = self.dtype, self.device
        self._bc = self.baseline_concentration.unsqueeze(0)
        self._be = self.baseline_emissions.unsqueeze(0)
        self._fscale = self.forcing_scale.unsqueeze(0)
        self._feff = self.forcing_efficacy.unsqueeze(0)
        self._ffeedback = self.forcing_temperature_feedback.unsqueeze(0)
        self._g0 = self.g0.unsqueeze(0)
        self._g1 = self.g1.unsqueeze(0)
        self._iirf_0 = self.iirf_0.unsqueeze(0)
        self._iirf_airborne = self.iirf_airborne.unsqueeze(0)
        self._iirf_temperature = self.iirf_temperature.unsqueeze(0)
        self._iirf_uptake = self.iirf_uptake.unsqueeze(0)
        self._ch4chem = self.ch4_lifetime_chemical_sensitivity.unsqueeze(0)
        self._ch4temp = self.lifetime_temperature_sensitivity.unsqueeze(0).unsqueeze(-1)
        self._erfari_re = self.erfari_radeff.unsqueeze(0)
        self._aci_shape = self.aci_shape.unsqueeze(0)
        self._aci_scale = self.aci_scale.unsqueeze(0).unsqueeze(-1)
        self._ozone_re = self.ozone_radeff.unsqueeze(0)
        self._fr = self.fractional_release.unsqueeze(0)
        self._cl = self.cl_atoms.view(1, 1, -1)
        self._br = self.br_atoms.view(1, 1, -1)
        self._lapsi_re = self.lapsi_radeff.unsqueeze(0)
        self._h2o_re = self.h2o_stratospheric_factor.unsqueeze(0)
        self._landuse_re = self.land_use_c2f.unsqueeze(0)
        self._cpe = self.concentration_per_emission.view(1, 1, -1)
        self._lifetime = self.unperturbed_lifetime.unsqueeze(0)
        self._partfrac = self.partition_fraction.unsqueeze(0)
        self._offset = self.ghg_forcing_offset.unsqueeze(0)
        em_chem = idx['_aerosol_chemistry_from_emissions_indices']
        conc_chem = idx['_aerosol_chemistry_from_concentration_indices']
        self._em_chem_f = em_chem.to(dtype).view(1, 1, -1)
        self._conc_chem_f = conc_chem.to(dtype).view(1, 1, -1)
        self._eb = self.eb_matrix_d.unsqueeze(0)
        self._fv = self.forcing_vector_d.unsqueeze(0)
        self._log_floor = torch.log(torch.tensor(self.ch4_min, dtype=dtype, device=dev))
        fwd_list = idx['_ghg_forward_indices'].nonzero().flatten().tolist()
        self._ch4_pos_in_fwd = fwd_list.index(self.species.index('CH4'))
        # time-constant erfaci baseline term
        self._base_rad_eff = self._aci_scale * torch.log(
            1
            + torch.nansum(self._em_chem_f * self._aci_shape * self._be, dim=-1, keepdim=True)
            + torch.nansum(self._conc_chem_f * self._aci_shape * self._bc, dim=-1, keepdim=True)
        )

        # ---- fast gas-cycle constants ----
        # alpha is time-invariant for all forward species except CO2 (feedback-
        # dependent iirf) and CH4 (chemistry-overwritten lifetime). Verify and
        # precompute decay_rate/decay_factor for the constant species.
        fwd = idx['_ghg_forward_indices']
        fwd_list_all = fwd.nonzero().flatten().tolist()
        sp = self.species
        co2_fwd_pos = fwd_list_all.index(sp.index('CO2'))
        var_positions = sorted([co2_fwd_pos, self._ch4_pos_in_fwd])
        const_positions = [p for p in range(len(fwd_list_all)) if p not in var_positions]
        self.fast_gascycle_ok = True
        for p in const_positions:
            si = fwd_list_all[p]
            for arr in (self.iirf_airborne, self.iirf_temperature, self.iirf_uptake):
                col = arr[:, si]
                if torch.isfinite(col).any() and (torch.nan_to_num(col, nan=0.0) != 0).any():
                    self.fast_gascycle_ok = False
        dev = self.device
        self._var_pos = torch.as_tensor(var_positions, dtype=torch.long, device=dev)
        self._const_pos = torch.as_tensor(const_positions, dtype=torch.long, device=dev)
        self._co2_pos_in_fwd = co2_fwd_pos
        self._co2_before_ch4 = var_positions[0] == co2_fwd_pos
        self._co2_species_pos = sp.index('CO2')
        # alpha at t=0 with exact nan semantics: sensitivity * 0 is 0 for finite,
        # nan for nan sensitivities, matching every later timestep for const species
        zf = torch.zeros_like(self.iirf_0)
        iirf0 = (
            self.iirf_0
            + self.iirf_uptake * zf
            + self.iirf_temperature * zf
            + self.iirf_airborne * zf
        )
        gt0 = (iirf0 > self.iirf_max).to(self.dtype)
        lt0 = (iirf0 < self.iirf_max).to(self.dtype)
        iirf0 = gt0 * self.iirf_max + iirf0 * lt0
        alpha0 = self.g0 * torch.exp(iirf0 / self.g1)
        alpha0 = torch.where(torch.isnan(alpha0), torch.ones_like(alpha0), alpha0)  # (nconf, nspec)
        # constant-species decay coefficients, shapes (nconf, nconst, 4)
        alpha_const = alpha0[:, fwd][:, self._const_pos]  # index into fwd-ordered list
        lifetime_c = self.unperturbed_lifetime[:, fwd, :][:, self._const_pos, :]
        dt = self.timestep
        dr_const = dt / (alpha_const.unsqueeze(-1) * lifetime_c)
        df_const = torch.exp(-dr_const)
        self._dr_const = dr_const.unsqueeze(0)   # (1, nconf, nconst, 4)
        self._df_const = df_const.unsqueeze(0)
        self._omdf_const_expm1 = (-torch.expm1(-dr_const)).unsqueeze(0)
        self._omdf_const_plain = (1 - df_const).unsqueeze(0)
        self._pf_const = self.partition_fraction[:, fwd, :][:, self._const_pos, :].unsqueeze(0)
        self._be_const = self.baseline_emissions[:, fwd][:, self._const_pos].unsqueeze(0).unsqueeze(-1)
        # varying species (CO2, CH4) coefficients
        self._lt_var = self.unperturbed_lifetime[:, fwd, :][:, self._var_pos, :].unsqueeze(0)
        self._pf_var = self.partition_fraction[:, fwd, :][:, self._var_pos, :].unsqueeze(0)
        self._be_var = self.baseline_emissions[:, fwd][:, self._var_pos].unsqueeze(0).unsqueeze(-1)
        # CO2 iirf coefficients at the CO2 species position (nconf, 1)
        c2 = self._co2_species_pos
        self._co2_iirf_0 = self.iirf_0[:, c2:c2+1].unsqueeze(0)
        self._co2_iirf_uptake = self.iirf_uptake[:, c2:c2+1].unsqueeze(0)
        self._co2_iirf_temp = self.iirf_temperature[:, c2:c2+1].unsqueeze(0)
        self._co2_iirf_airborne = self.iirf_airborne[:, c2:c2+1].unsqueeze(0)
        self._co2_g0 = self.g0[:, c2:c2+1].unsqueeze(0)
        self._co2_g1 = self.g1[:, c2:c2+1].unsqueeze(0)

    # ---- kernels (operate on (nconf, nspec) or (nscen, nconf, nspec) tensors) ----

    def _meinshausen2020(self, concentration, reference_concentration):
        """GHG forcing; concentration/reference shape (..., nspec). Returns same shape, nan outside ghg."""
        a1, b1, c1, d1 = -2.4785e-07, 0.00075906, -0.0021492, 5.2488
        a2, b2, c2, d2 = -0.00034197, 0.00025455, -0.00024357, 0.12173
        a3, b3, d3 = -8.9603e-05, -0.00012462, 0.045194

        co2i, ch4i, n2o = self.idx['_co2_indices'], self.idx['_ch4_indices'], self.idx['_n2o_indices']
        minor = self.idx['_minor_ghg_indices']
        out = torch.full_like(concentration, float('nan'))

        co2 = concentration[..., co2i]
        ch4 = concentration[..., ch4i]
        n2o_c = concentration[..., n2o]
        co2b = reference_concentration[..., co2i]
        ch4b = reference_concentration[..., ch4i]
        n2ob = reference_concentration[..., n2o]

        ca_max = co2b - b1 / (2 * a1)
        central = (co2b < co2) & (co2 <= ca_max)
        high = co2 > ca_max
        alpha_p = torch.full_like(co2, float('nan'))
        alpha_p = torch.where(central, d1 + a1 * (co2 - co2b) ** 2 + b1 * (co2 - co2b), alpha_p)
        alpha_p = torch.where(co2 <= co2b, torch.full_like(alpha_p, d1), alpha_p)
        alpha_p = torch.where(high, torch.full_like(alpha_p, d1 - b1 ** 2 / (4 * a1)), alpha_p)
        alpha_n2o = c1 * torch.sqrt(n2o_c)
        out[..., co2i] = (alpha_p + alpha_n2o) * torch.log(co2 / co2b) * self.forcing_scale[..., co2i]

        out[..., ch4i] = (
            (a3 * torch.sqrt(ch4) + b3 * torch.sqrt(n2o_c) + d3)
            * (torch.sqrt(ch4) - torch.sqrt(ch4b))
        ) * self.forcing_scale[..., ch4i]

        out[..., n2o] = (
            (a2 * torch.sqrt(co2) + b2 * torch.sqrt(n2o_c) + c2 * torch.sqrt(ch4) + d2)
            * (torch.sqrt(n2o_c) - torch.sqrt(n2ob))
        ) * self.forcing_scale[..., n2o]

        out[..., minor] = (
            (concentration[..., minor] - reference_concentration[..., minor])
            * self.ghg_radeff[..., minor] * 0.001
        ) * self.forcing_scale[..., minor]
        return out

    def _expand_conf(self, x):
        """(nconf, ...) -> (nscen, nconf, ...) broadcast view."""
        return x.unsqueeze(0).expand(self.nscen, *([-1] * x.ndim))


    def _step(self, emis_t, cum_t, cum_t1, presc_t1, stoch_t1,
              gas_partitions, airborne, conc_prev, state_eb, dt, use_expm1):
        """One timestep, functional style (compile-friendly). Returns updated carry
        plus temperature (nscen,nconf,3), forcing_sum, conc_new."""
        dtype = self.dtype
        idx = self.idx
        nspec = self.nspec
        nscen, nconf = self.nscen, self.nconf

        bc = self._bc; be = self._be; fscale = self._fscale; feff = self._feff
        ffeedback = self._ffeedback
        g0 = self._g0; g1 = self._g1
        iirf_0 = self._iirf_0; iirf_airborne = self._iirf_airborne
        iirf_temperature = self._iirf_temperature; iirf_uptake = self._iirf_uptake
        ch4chem = self._ch4chem; ch4temp = self._ch4temp
        erfari_re = self._erfari_re
        aci_shape = self._aci_shape; aci_scale = self._aci_scale
        ozone_re = self._ozone_re
        fr = self._fr; cl = self._cl; br = self._br
        lapsi_re = self._lapsi_re; h2o_re = self._h2o_re; landuse_re = self._landuse_re
        cpe = self._cpe; lifetime = self._lifetime; partfrac = self._partfrac
        offset = self._offset
        em_chem_f = self._em_chem_f; conc_chem_f = self._conc_chem_f
        eb = self._eb; fv = self._fv
        log_floor = self._log_floor

        ghg = idx['_ghg_indices']
        fwd = idx['_ghg_forward_indices']
        ch4i = idx['_ch4_indices']
        em_chem = idx['_aerosol_chemistry_from_emissions_indices']
        conc_chem = idx['_aerosol_chemistry_from_concentration_indices']
        ari = idx['_ari_indices']
        aci = idx['_aci_indices']
        ozonei = idx['_ozone_indices']
        lapsii = idx['_lapsi_indices']
        landusei = idx['_landuse_indices']
        h2ostrat = idx['_h2ostrat_indices']
        eesci = idx['_eesc_indices']
        halogen = idx['_halogen_indices']
        cfc11 = idx['_cfc11_indices']

        emis = emis_t
        temp_surf = state_eb[..., 1:2]

        # 1. alpha scaling (CO2 only; all other forward species are time-invariant
        # and precomputed, CH4 uses the chemistry lifetime below)
        c2 = self._co2_species_pos
        ab_co2 = airborne[..., c2:c2+1]
        cum_co2 = cum_t[..., c2:c2+1]
        iirf_co2 = (
            self._co2_iirf_0
            + self._co2_iirf_uptake * (cum_co2 - ab_co2)
            + self._co2_iirf_temp * temp_surf
            + self._co2_iirf_airborne * ab_co2
        )
        gt = (iirf_co2 > self.iirf_max).to(dtype)
        lt = (iirf_co2 < self.iirf_max).to(dtype)
        iirf_co2 = gt * self.iirf_max + iirf_co2 * lt
        alpha_co2 = self._co2_g0 * torch.exp(iirf_co2 / self._co2_g1)
        alpha_co2 = torch.where(torch.isnan(alpha_co2), torch.ones_like(alpha_co2), alpha_co2)  # (nscen,nconf,1)

        # 2. methane lifetime chemistry
        log_ls = (
            torch.sum(
                torch.maximum(
                    torch.log(1 + (emis[..., em_chem] - be[..., em_chem]) * ch4chem[..., em_chem]),
                    log_floor,
                ), dim=-1, keepdim=True)
            + torch.sum(
                torch.maximum(
                    torch.log(1 + (conc_prev[..., conc_chem] - bc[..., conc_chem]) * ch4chem[..., conc_chem]),
                    log_floor,
                ), dim=-1, keepdim=True)
            + torch.log(torch.maximum(1 + temp_surf * ch4temp, log_floor.expand_as(temp_surf)))
        )
        alpha_ch4 = torch.exp(log_ls)

        # 3. forward gas cycle, split into constant-alpha species (precomputed
        # decay coefficients, bitwise-identical values) and varying species (CO2
        # feedback alpha, CH4 chemistry alpha)
        gp_old = gas_partitions[..., fwd, :]
        emis_fwd = emis[..., fwd].unsqueeze(-1)

        # constant species: (nscen, nconf, nconst) x (1, nconf, nconst, 4)
        e_c = emis_fwd.index_select(2, self._const_pos)
        gp_c_old = gp_old.index_select(2, self._const_pos)
        omdf_c = self._omdf_const_expm1 if use_expm1 else self._omdf_const_plain
        gp_c_new = (
            self._pf_const * (e_c - self._be_const) / self._dr_const * omdf_c * dt
            + gp_c_old * self._df_const
        )

        # varying species: alpha ordering matches self._var_pos = [co2, ch4] sorted
        alpha_var = torch.cat(
            [alpha_co2, alpha_ch4] if self._co2_before_ch4
            else [alpha_ch4, alpha_co2], dim=-1
        ).unsqueeze(-1)  # (nscen, nconf, 2, 1)
        decay_rate_v = dt / (alpha_var * self._lt_var)
        decay_factor_v = torch.exp(-decay_rate_v)
        e_v = emis_fwd.index_select(2, self._var_pos)
        gp_v_old = gp_old.index_select(2, self._var_pos)
        one_minus_df_v = -torch.expm1(-decay_rate_v) if use_expm1 else (1 - decay_factor_v)
        gp_v_new = (
            self._pf_var * (e_v - self._be_var) / decay_rate_v * one_minus_df_v * dt
            + gp_v_old * decay_factor_v
        )

        gp_new = torch.empty_like(gp_old)
        gp_new.index_copy_(2, self._const_pos, gp_c_new)
        gp_new.index_copy_(2, self._var_pos, gp_v_new)
        gas_partitions_new = gas_partitions.clone()
        gas_partitions_new[..., fwd, :] = gp_new
        airborne_new_fwd = gp_new.sum(dim=-1)
        airborne_new = airborne.clone()
        airborne_new[..., fwd] = airborne_new_fwd
        conc_new = torch.full_like(conc_prev, float('nan'))
        conc_new[..., fwd] = bc[..., fwd] + cpe[..., fwd] * airborne_new_fwd

        # 5. ghg forcing
        forcing_new = torch.full((nscen, nconf, nspec), float('nan'), dtype=dtype, device=self.device)
        ghg_full = self._meinshausen2020_batched(conc_new)
        forcing_new[..., ghg] = ghg_full[..., ghg] - offset[..., ghg]

        # prescribed forcing
        forcing_new[..., self.prescribed_positions] = presc_t1

        # 6. aerosol direct
        ari_val = (
            torch.nansum((emis[..., em_chem] - be[..., em_chem]) * erfari_re[..., em_chem], dim=-1, keepdim=True)
            + torch.nansum((conc_new[..., conc_chem] - bc[..., conc_chem]) * erfari_re[..., conc_chem], dim=-1, keepdim=True)
        ) * fscale[..., ari]
        forcing_new[..., ari] = ari_val

        # 7. aerosol indirect
        rad_eff = aci_scale * torch.log(
            1
            + torch.nansum(em_chem_f * aci_shape * emis, dim=-1, keepdim=True)
            + torch.nansum(conc_chem_f * aci_shape * conc_new, dim=-1, keepdim=True)
        )
        base_rad_eff = self._base_rad_eff
        forcing_new[..., aci] = (rad_eff - base_rad_eff) * fscale[..., aci]

        # 8. EESC
        cfc11_fr = fr[..., cfc11]
        eesc_val = torch.sum(
            (
                cl[..., halogen] * conc_new[..., halogen] * fr[..., halogen] / cfc11_fr
                + self.br_cl_ods_potential * br[..., halogen] * conc_new[..., halogen] * fr[..., halogen] / cfc11_fr
            ) * cfc11_fr,
            dim=-1, keepdim=True,
        )
        conc_new[..., eesci] = eesc_val

        # 9. ozone
        ozone_val = (
            torch.sum((conc_new[..., conc_chem] - bc[..., conc_chem]) * ozone_re[..., conc_chem] * fscale[..., ozonei], dim=-1, keepdim=True)
            + torch.sum((emis[..., em_chem] - be[..., em_chem]) * ozone_re[..., em_chem] * fscale[..., ozonei], dim=-1, keepdim=True)
        )
        forcing_new[..., ozonei] = ozone_val

        # 11. LAPSI
        forcing_new[..., lapsii] = torch.nansum(lapsi_re * (emis - be), dim=-1, keepdim=True) * fscale[..., lapsii]

        # 12. stratospheric water vapour
        forcing_new[..., h2ostrat] = torch.nansum(h2o_re * (conc_new - bc), dim=-1, keepdim=True) * fscale[..., h2ostrat]

        # 13. land use
        forcing_new[..., landusei] = torch.nansum(landuse_re * cum_t1, dim=-1, keepdim=True) * fscale[..., landusei]

        # 14. temperature feedback
        forcing_new = forcing_new + temp_surf * ffeedback

        # 15. sums
        forcing_sum = torch.nansum(forcing_new, dim=-1)
        forcing_eff_sum = torch.nansum(forcing_new * feff, dim=-1)

        # 16. temperature step
        state_eb_new = (
            torch.matmul(eb, state_eb.unsqueeze(-1)).squeeze(-1)
            + fv * forcing_eff_sum.unsqueeze(-1)
            + stoch_t1
        )

        return gas_partitions_new, airborne_new, conc_new, state_eb_new, state_eb_new[..., 1:], forcing_sum, forcing_new


    def run(self, store_forcing=False, store_concentration=False, progress=False, use_expm1=True, compile_step=False):
        nspec, dt = self.nspec, self.timestep
        nscen, nconf = self.nscen, self.nconf
        dev, dtype = self.device, self.dtype
        ntb = self.nt + 1

        gas_partitions = torch.zeros((nscen, nconf, nspec, 4), dtype=dtype, device=dev)
        airborne = torch.zeros((nscen, nconf, nspec), dtype=dtype, device=dev)
        conc_prev = self.concentration0.clone()
        state_eb = torch.zeros((nscen, nconf, 4), dtype=dtype, device=dev)

        temperature_out = torch.zeros((ntb, nscen, nconf, 3), dtype=dtype, device=dev)
        forcing_sum_out = torch.zeros((ntb, nscen, nconf), dtype=dtype, device=dev)
        if store_concentration:
            concentration_out = torch.full((ntb, nscen, nconf, nspec), float('nan'), dtype=dtype, device=dev)
            concentration_out[0] = conc_prev
        if store_forcing:
            forcing_out = torch.zeros((ntb, nscen, nconf, nspec), dtype=dtype, device=dev)

        stoch = self.stochastic_d

        step_fn = self._step
        if compile_step:
            step_fn = torch.compile(self._step)

        for t in range(self.nt):
            emis_t = self.emissions[t]
            cum_t = self.cumulative_emissions_in[t]
            cum_t1 = self.cumulative_emissions_in[t + 1]
            presc_t1 = self.forcing_prescribed[t + 1]
            stoch_t1 = stoch[t + 1].unsqueeze(0)
            (gas_partitions, airborne, conc_new, state_eb,
             temp_layers, forcing_sum, forcing_new) = step_fn(
                emis_t, cum_t, cum_t1, presc_t1, stoch_t1,
                gas_partitions, airborne, conc_prev, state_eb, dt, use_expm1)

            temperature_out[t + 1] = temp_layers
            forcing_sum_out[t + 1] = forcing_sum
            conc_prev = conc_new
            if store_concentration:
                concentration_out[t + 1] = conc_new
            if store_forcing:
                forcing_out[t + 1] = torch.where(torch.isnan(forcing_new), torch.zeros_like(forcing_new), forcing_new)
            if progress and (t % 100 == 0):
                print(f't={t}')

        out = dict(temperature=temperature_out, forcing_sum=forcing_sum_out)
        if store_concentration:
            out['concentration'] = concentration_out
        if store_forcing:
            out['forcing'] = forcing_out
        return out

    def _meinshausen2020_batched(self, concentration):
        """meinshausen2020 for (nscen, nconf, nspec) with per-config reference/scale."""
        # expand reference/scale to broadcast against scenario dim
        ref = self.forcing_reference_concentration.unsqueeze(0)
        fs = self.forcing_scale.unsqueeze(0)
        re = self.ghg_radeff.unsqueeze(0)
        a1, b1, c1, d1 = -2.4785e-07, 0.00075906, -0.0021492, 5.2488
        a2, b2, c2, d2 = -0.00034197, 0.00025455, -0.00024357, 0.12173
        a3, b3, d3 = -8.9603e-05, -0.00012462, 0.045194

        co2i, ch4i, n2oi = self.idx['_co2_indices'], self.idx['_ch4_indices'], self.idx['_n2o_indices']
        minor = self.idx['_minor_ghg_indices']
        out = torch.full_like(concentration, float('nan'))

        co2 = concentration[..., co2i]
        ch4 = concentration[..., ch4i]
        n2o = concentration[..., n2oi]
        co2b = ref[..., co2i].expand_as(co2)
        ch4b = ref[..., ch4i].expand_as(ch4)
        n2ob = ref[..., n2oi].expand_as(n2o)

        ca_max = co2b - b1 / (2 * a1)
        central = (co2b < co2) & (co2 <= ca_max)
        alpha_p = torch.where(central, d1 + a1 * (co2 - co2b) ** 2 + b1 * (co2 - co2b), torch.full_like(co2, d1))
        alpha_p = torch.where(co2 <= co2b, torch.full_like(co2, d1), alpha_p)
        alpha_p = torch.where(co2 > ca_max, torch.full_like(co2, d1 - b1 ** 2 / (4 * a1)), alpha_p)
        alpha_n2o = c1 * torch.sqrt(n2o)
        out[..., co2i] = (alpha_p + alpha_n2o) * torch.log(co2 / co2b) * fs[..., co2i]

        out[..., ch4i] = (
            (a3 * torch.sqrt(ch4) + b3 * torch.sqrt(n2o) + d3)
            * (torch.sqrt(ch4) - torch.sqrt(ch4b))
        ) * fs[..., ch4i]

        out[..., n2oi] = (
            (a2 * torch.sqrt(co2) + b2 * torch.sqrt(n2o) + c2 * torch.sqrt(ch4) + d2)
            * (torch.sqrt(n2o) - torch.sqrt(n2ob))
        ) * fs[..., n2oi]

        out[..., minor] = (
            (concentration[..., minor] - ref[..., minor]) * re[..., minor] * 0.001
        ) * fs[..., minor]
        return out
