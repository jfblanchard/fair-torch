"""Benchmark the torch FaIR port: throughput vs batch size, fp32/fp64, cpu/gpu."""
import sys
import time
import numpy as np
import torch

from validate import build_fair
from fair_torch import extract_state, FairTorch


def tile_state(state, k):
    """Replicate the config dimension k times (config axis) for scaling tests."""
    st = dict(state)
    st['concentration0'] = np.tile(state['concentration0'], (1, k, 1))
    st['species_configs'] = {
        key: (np.tile(v, (k,) + (1,) * (v.ndim - 1)) if v.shape[0] == 841 else v)
        for key, v in state['species_configs'].items()
    }
    st['climate_configs'] = {
        key: (np.tile(v, (k,) + (1,) * (v.ndim - 1)) if v.shape[0] == 841 else v)
        for key, v in state['climate_configs'].items()
    }
    st['eb_matrix_d'] = np.tile(state['eb_matrix_d'], (k, 1, 1))
    st['forcing_vector_d'] = np.tile(state['forcing_vector_d'], (k, 1))
    st['stochastic_d'] = np.tile(state['stochastic_d'], (1, k, 1))
    st['forcing_prescribed'] = np.tile(state['forcing_prescribed'], (1, 1, k, 1))
    return st


def main():
    f = build_fair()
    state = extract_state(f)
    del f
    print('members, device, dtype, seconds, members/sec')
    for device, dtype, dlabel in [
        ('cpu', torch.float64, 'fp64'),
        ('cuda', torch.float64, 'fp64'),
        ('cuda', torch.float32, 'fp32'),
    ]:
        for k in [1, 4, 16]:
            st = tile_state(state, k) if k > 1 else state
            nmem = 7 * 841 * k
            try:
                ft = FairTorch(st, device=device, dtype=dtype)
                if device == 'cuda':
                    torch.cuda.synchronize()
                t0 = time.time()
                out = ft.run()
                if device == 'cuda':
                    torch.cuda.synchronize()
                dt = time.time() - t0
                print(f'{nmem}, {device}, {dlabel}, {dt:.2f}, {nmem/dt:.0f}')
                del ft, out
                if device == 'cuda':
                    torch.cuda.empty_cache()
            except torch.OutOfMemoryError:
                print(f'{nmem}, {device}, {dlabel}, OOM')
                torch.cuda.empty_cache()
            if k > 1:
                del st


if __name__ == '__main__':
    main()
