"""Scaling test toward 1M members: memory and throughput, fp32 compiled."""
import time, sys
import numpy as np, torch
from validate import build_fair
from fair_torch import extract_state, FairTorch
from benchmark import tile_state

f = build_fair()
state = extract_state(f)
del f

print('k,members,mode,s,members_per_s,peak_vram_gb')
for k in [32, 64, 112]:
    nmem = 7 * 841 * k
    st = tile_state(state, k)
    for mode, kw in [('eager', {}), ('compiled', dict(compile_step=True))]:
        try:
            torch.cuda.reset_peak_memory_stats()
            ft = FairTorch(st, device='cuda', dtype=torch.float32)
            ft.run(**kw)
            torch.cuda.synchronize()
            t0 = time.time()
            ft.run(**kw)
            torch.cuda.synchronize()
            dt = time.time() - t0
            peak = torch.cuda.max_memory_allocated() / 1e9
            print(f'{k},{nmem},{mode},{dt:.2f},{nmem/dt:.0f},{peak:.2f}', flush=True)
            del ft, st
        except torch.cuda.OutOfMemoryError:
            print(f'{k},{nmem},{mode},OOM', flush=True)
        torch.cuda.empty_cache()
        st = tile_state(state, k) if mode == 'compiled' else st
    del st
