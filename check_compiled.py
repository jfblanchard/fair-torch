"""Correctness of compiled step vs numpy reference, fp32/fp64."""
import numpy as np, torch, time
from validate import build_fair
from fair_torch import extract_state, FairTorch

f = build_fair()
state = extract_state(f)
f.run(progress=False)
ref = f.temperature.data
del f

for dtype, dl in [(torch.float64, 'fp64'), (torch.float32, 'fp32')]:
    ft = FairTorch(state, device='cuda', dtype=dtype)
    out = ft.run(compile_step=True)
    d = np.abs(out['temperature'].cpu().numpy() - ref)[..., 0]
    print(f'compiled cuda {dl}: maxdiff2100 {d[350].max():.3e} K, maxdiff2300 {d[-1].max():.3e} K', flush=True)
    del ft; torch.cuda.empty_cache()
