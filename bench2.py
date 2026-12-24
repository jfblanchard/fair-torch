"""Benchmark eager vs compiled step, fp32/fp64, scaling in members."""
import sys, time
import numpy as np, torch
from validate import build_fair
from fair_torch import extract_state, FairTorch
from benchmark import tile_state

f = build_fair()
state = extract_state(f)
del f

print('mode,dtype,k,members,warm_s,members_per_s')
for dtype, dl in [(torch.float32, 'fp32'), (torch.float64, 'fp64')]:
    for k in [1, 4, 16]:
        st = tile_state(state, k) if k > 1 else state
        nmem = 7 * 841 * k
        for mode in ['eager', 'compiled']:
            ft = FairTorch(st, device='cuda', dtype=dtype)
            kw = dict(compile_step=(mode == 'compiled'))
            ft.run(**kw)  # warmup + compile
            torch.cuda.synchronize()
            ts = []
            for _ in range(3):
                t0 = time.time()
                ft.run(**kw)
                torch.cuda.synchronize()
                ts.append(time.time() - t0)
            best = min(ts)
            print(f'{mode},{dl},{k},{nmem},{best:.2f},{nmem/best:.0f}', flush=True)
            del ft
            torch.cuda.empty_cache()
