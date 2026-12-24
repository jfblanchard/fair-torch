"""Validate the torch port against the reference numpy FaIR run, lockstep."""
import sys
import time
import numpy as np
import pandas as pd
import torch

from fair import FAIR
from fair.interface import fill, initialise
from fair.io import read_properties
from fair_torch import extract_state, FairTorch

import os
DATA = os.environ.get('FAIR_DATA', 'FAIR/examples/data/calibrated_constrained_ensemble')


def build_fair():
    f = FAIR(ch4_method="Thornhill2021")
    f.define_time(1750, 2300, 1)
    scenarios = ["high-extension","high-overshoot","medium-overshoot","medium-extension","low","verylow","verylow-overshoot"]
    f.define_scenarios(scenarios)
    df_configs = pd.read_csv(f'{DATA}/calibrated_constrained_parameters_calibration1.4.1.csv', index_col=0)
    f.define_configs(df_configs.index)
    sp_file = f'{DATA}/species_configs_properties_calibration1.4.1.csv'
    species, properties = read_properties(filename=sp_file)
    f.define_species(species, properties)
    f.allocate()
    f.fill_from_csv(emissions_file=f'{DATA}/extensions_1750-2500.csv', forcing_file=f'{DATA}/volcanic_solar.csv')
    fill(f.forcing, f.forcing.sel(specie="Volcanic") * df_configs["forcing_scale[Volcanic]"].values.squeeze(), specie="Volcanic")
    fill(f.forcing, f.forcing.sel(specie="Solar") * df_configs["forcing_scale[Solar]"].values.squeeze(), specie="Solar")
    f.fill_species_configs(sp_file)
    f.override_defaults(f'{DATA}/calibrated_constrained_parameters_calibration1.4.1.csv')
    initialise(f.concentration, f.species_configs["baseline_concentration"])
    initialise(f.forcing, 0)
    initialise(f.temperature, 0)
    initialise(f.cumulative_emissions, 0)
    initialise(f.airborne_emissions, 0)
    initialise(f.ocean_heat_content_change, 0)
    return f


def main():
    quick = '--quick' in sys.argv  # only first 2 scenarios, first 20 configs
    print('building reference FAIR instance...')
    f = build_fair()
    state = extract_state(f)

    if quick:
        # trim state to 2 scenarios x 20 configs for fast debugging
        ns, nc = 2, 20
        state['emissions'] = state['emissions'][:, :ns, :nc]
        state['cumulative_emissions'] = state['cumulative_emissions'][:, :ns, :nc]
        state['forcing_prescribed'] = state['forcing_prescribed'][:, :ns, :nc]
        state['concentration0'] = state['concentration0'][:ns, :nc]
        for k in state['species_configs']:
            arr = state['species_configs'][k]
            if arr.shape[0] == 841:
                state['species_configs'][k] = arr[:nc]
        for k in state['climate_configs']:
            arr = state['climate_configs'][k]
            if arr.shape[0] == 841:
                state['climate_configs'][k] = arr[:nc]
        state['eb_matrix_d'] = state['eb_matrix_d'][:nc]
        state['forcing_vector_d'] = state['forcing_vector_d'][:nc]
        state['stochastic_d'] = state['stochastic_d'][:, :nc]
        # trim reference run the same way below
        print('quick mode: 2 scenarios x 20 configs')
    else:
        print('running numpy reference (this takes minutes)...')
        t0 = time.time()
        f.run(progress=False)
        print(f'numpy reference done in {time.time()-t0:.1f}s')

    results = {}
    ref = None if quick else f.temperature.data
    for label, device, dtype in [
        ('torch-cpu-fp64', 'cpu', torch.float64),
        ('torch-cuda-fp64', 'cuda', torch.float64),
        ('torch-cuda-fp32', 'cuda', torch.float32),
    ]:
        if device == 'cuda' and not torch.cuda.is_available():
            continue
        ft = FairTorch(state, device=device, dtype=dtype)
        if device == 'cuda':
            torch.cuda.synchronize()
        t0 = time.time()
        out = ft.run()
        if device == 'cuda':
            torch.cuda.synchronize()
        dt_ = time.time() - t0
        tt = out['temperature'].cpu().numpy()
        results[label] = (tt, dt_)
        print(f'{label}: {dt_:.2f}s')
        if not quick:
            diff = np.abs(tt - ref)
            print(f'  vs numpy ref: max abs diff {diff.max():.3e} K, mean {diff.mean():.3e}')
        del ft, out, tt
        if device == 'cuda':
            torch.cuda.empty_cache()
        results[label] = (None, dt_)



if __name__ == '__main__':
    main()
