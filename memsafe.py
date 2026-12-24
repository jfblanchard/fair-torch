"""Memory-calibrated, chunked scaling driver.

1. Measures actual peak VRAM per member at small safe sizes.
2. Estimates chunk memory linearly; before every chunk verifies
   estimate < free_vram - headroom via torch.cuda.mem_get_info().
3. Chunks the member axis so total memory stays bounded; outputs stream to CPU.
"""
import sys
import time
import numpy as np
import torch

from validate import build_fair
from fair_torch import extract_state, FairTorch
from benchmark import tile_state

HEADROOM = 1.5e9  # bytes kept free for the desktop, beyond baseline usage


def vram_free():
    free, total = torch.cuda.mem_get_info()
    return free


def measure_peak(ft_runner):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    ft_runner()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated()


def calibrate(state, dtype=torch.float32):
    """Measure peak bytes at k=2 and k=4 (small, safe), fit linear bytes/member."""
    pts = []
    for k in [2, 4]:
        st = tile_state(state, k)
        def go():
            ft = FairTorch(st, device='cuda', dtype=dtype)
            ft.run(compile_step=True)
        peak = measure_peak(go)
        pts.append((7 * 841 * k, peak))
        del st
        torch.cuda.empty_cache()
    (n1, p1), (n2, p2) = pts
    slope = (p2 - p1) / (n2 - n1)
    intercept = p1 - slope * n1
    print(f'calibration: {p1/1e9:.2f} GB @ {n1}, {p2/1e9:.2f} GB @ {n2} '
          f'-> {slope/1024:.1f} KiB/member + {intercept/1e9:.2f} GB fixed')
    return slope, intercept


def run_chunked(state, total_members, dtype=torch.float32, chunk_members=100_000,
                compile_step=True, progress=True):
    """Run `total_members` ensemble members in VRAM-capped chunks.

    Members are tiled replicas of the 841 configs x 7 scenarios (throughput
    measurement). Returns wall time for the compute (excludes setup).
    """
    assert total_members % (7 * 841) == 0
    k_total = total_members // (7 * 841)
    slope, intercept = calibrate(state, dtype)

    results = []
    done_members = 0
    t_start = time.time()
    while done_members < total_members:
        take = min(chunk_members, total_members - done_members)
        # round to whole multiples of the base ensemble
        k = max(1, round(take / (7 * 841)))
        nmem = 7 * 841 * k
        est = intercept + slope * nmem
        free = vram_free()
        if est > free - HEADROOM:
            raise RuntimeError(
                f'chunk of {nmem} members needs ~{est/1e9:.2f} GB but only '
                f'{(free - HEADROOM)/1e9:.2f} GB safely available; reduce chunk_members')
        st = tile_state(state, k)
        ft = FairTorch(st, device='cuda', dtype=dtype)
        t0 = time.time()
        out = ft.run(compile_step=compile_step)
        torch.cuda.synchronize()
        dt_chunk = time.time() - t0
        # stream output off GPU immediately, keep only surface layer stats
        surf = out['temperature'][:, :, :, 0].cpu().numpy()
        results.append((nmem, dt_chunk, surf))
        done_members += nmem
        if progress:
            print(f'chunk: {nmem} members in {dt_chunk:.1f}s = {nmem/dt_chunk:.0f} members/s '
                  f'(free vram {vram_free()/1e9:.1f} GB)', flush=True)
        del ft, st, out
        torch.cuda.empty_cache()
    total_t = time.time() - t_start
    return total_t, results


if __name__ == '__main__':
    f = build_fair()
    state = extract_state(f)
    del f
    target = 7 * 841 * int(sys.argv[1]) if len(sys.argv) > 1 else 7 * 841 * 16
    t, res = run_chunked(state, target)
    n = sum(r[0] for r in res)
    print(f'total: {n} members in {t:.1f}s = {n/t:.0f} members/s')
