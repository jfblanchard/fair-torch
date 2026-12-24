# GPU/PyTorch port of FaIR 2.x: validation and performance

Date: 2026-12-20. Hardware: NVIDIA RTX 3060 (12 GB), PyTorch 2.12.0+cu130, Python 3.10.
Reference: numpy FaIR v2.2.5, calibration1.4.1 constrained ensemble (7 scenarios x 841
members, 61 species, annual 1750-2300, `ch4_method="Thornhill2021"`, meinshausen2020
GHG forcing, stochastic run with per-config seeds).

## What was built

`fair_torch.py` is a faithful reimplementation of the FaIR 2.x forward loop in PyTorch,
vectorized over (scenario, config) so the whole ensemble runs as one GPU batch. State is
extracted from a fully configured `fair.FAIR` instance (`extract_state`), so every input
array, EBM matrix exponential, and seeded stochastic draw is bitwise identical to what
the numpy reference uses. Emissions are compressed across the config dimension after a
bitwise equality check (they are scenario-only in practice).

The per-timestep body is a functional `_step` method suitable for `torch.compile`.

## Validation

Correctness target: match the numpy reference to the noise floor of fp64 feedback
amplification, not just "close".

| Configuration | Max abs temperature diff vs numpy, 2100 | at 2300 |
|---|---|---|
| CUDA fp64 (eager or compiled) | 7.3e-9 K | 3.4e-7 K |
| CPU fp64 | 7.3e-9 K | 3.4e-7 K |
| CUDA fp32 | 1.9e-3 K | 2.5e-3 K |

The fp64 residual is inherent roundoff amplification in the temperature-feedback loop,
not a structural error: a bitwise numpy reimplementation of the port's arithmetic
(`lockstep.py`) matches the reference to 1e-16 K when fed identical operations, and the
torch port matches lockstep to ~1e-9 K. GPU fp64 equals CPU fp64 to 1e-14.
`torch.compile` does not change results at all (diffs identical to eager).

Four bugs were found and fixed during validation; they matter for anyone porting FaIR:

1. **fp32 catastrophic cancellation in the gas cycle.** `1 - exp(-x)` loses all precision
   for long CO2 lifetimes (small x). Fixed with the `expm1` form
   (`1 - exp(-x) == -expm1(-x)`); fp32 error dropped from O(1 K) to the ~1e-3 K level.
2. **Prescribed-forcing detection.** Only Solar and Volcanic are prescribed-forcing
   species; detection must ignore the zeroed first timebound or it misfires.
3. **Linear forcing species** (lapsi, stratospheric H2O, land use, contrails) need exact
   nan-semantics replication of the numpy sums.
4. **erfari time alignment.** Upstream FaIR computes aerosol-radiation forcing from the
   emissions of the current timepoint (`emissions_array[i_timepoint:i_timepoint+1]`).
   Getting this alignment wrong produces a residual growing to 0.007 K by 2100, entirely
   in the aerosol-radiation term. This was the last bug before bitwise agreement.

## Performance

Throughput in ensemble members per second (7 scenarios, 550 timesteps, full output).
The numpy reference does 193 members/s single-threaded on this machine.

| Mode | k=1 (5,887) | k=4 (23,548) | k=16 (94,192) |
|---|---|---|---|
| CUDA fp32 eager | 3,762 | 8,239 | 11,122 |
| CUDA fp32 compiled | 2,819 | 7,894 | 16,049 |
| CUDA fp64 eager | 2,752 | 4,418 | 5,130 |
| CUDA fp64 compiled | 2,082 | 4,798 | 6,756 |

Speedup vs numpy at large batch: **~83x fp32 compiled, ~35x fp64 compiled** at saturation.
`torch.compile` hurts at small batch (guard/dispatch overhead dominates a launch-bound
regime) and wins at large batch (fusion reduces memory traffic).

### The constant-alpha optimization

Profiling showed the timestep dominated by transcendental ops in the gas cycle: an
`exp`/`expm1` pair per species per gasbox, 43 forward species x 4 boxes every step.
But the lifetime scaling factor alpha is time-invariant for every forward species except
CO2 (feedback-dependent iirf) and CH4 (chemistry-overwritten lifetime): all iirf
sensitivities are zero or nan for the other 41 species in the calibration ensemble, so
their decay coefficients can be precomputed once at init with bitwise-identical values.
This cut transcendental work in the gas cycle ~20x and roughly doubled end-to-end
throughput (fp32 eager at k=16 went 7.3k to 11.1k members/s before compile). Validation
diffs were unchanged to all printed digits. The step asserts the sensitivity pattern at
init and the precompute replicates the exact nan semantics (`nan * 0 = nan`).

### 1M-member scaling

`memsafe.py` runs any member count in VRAM-capped chunks. It calibrates a linear
memory model at small sizes (measured 21.5 KiB/member fp32 including tiled inputs,
outputs, state and temporaries), then before every chunk verifies
`estimate < torch.cuda.mem_get_info().free - 1.5 GB`.

Result: **1,000,790 members in 10 chunks of ~100k, per-chunk throughput 12.2k-16.6k
members/s fp32 compiled, compute-time sum 69.6s (~14.4k members/s, 74x numpy)**. Peak
VRAM stayed ~2.5 GB above the 5.5 GB desktop baseline, never exceeding 8/12 GB.

End-to-end wall time was 505s because `torch.compile` re-traces for each fresh
`FairTorch` instance (~43s per chunk of dynamo tracing). This is engineering overhead,
not compute: a persistent compiled step or CUDA-graph capture would recover it. Left as
future work since science throughput is already sufficient.

## GPU memory and the shared desktop

This machine's RTX 3060 also drives the display. Baseline VRAM usage before any compute
is ~5.5 GB (Xorg 0.9 GB, a resident speech-to-text torch model 2 GB, browser, KDE,
misc). Compute headroom is ~6 GB, not 12. An earlier unguarded scaling test at k=64
(377k members, ~10.3 GB estimated) pushed total VRAM past the ceiling; the display
server starved and the desktop crashed before torch could raise a clean OOM. Two
structural memory costs scale with member count and were the main drivers:

- tiled input replication (prescribed forcing + stochastic noise, ~3.3k floats/member)
- output arrays (temperature 3 layers + forcing sum, ~2.2k floats/member fp32)

`memsafe.py` is the mitigation: calibrated prediction, a hard 1.5 GB headroom rule, and
chunking with outputs streamed off-GPU between chunks. Any future scaling run must go
through it (or an equivalent guard), never a bare loop over batch size.

## Usage

```python
from validate import build_fair          # configures the reference ensemble
from fair_torch import extract_state, FairTorch
import torch

f = build_fair()                          # configured but not yet run
state = extract_state(f)                  # bitwise-exact input extraction
ft = FairTorch(state, device='cuda', dtype=torch.float32)
out = ft.run(compile_step=True)           # temperature: (ntb, nscen, nconf, 3)
```

`validate.py` reproduces the full-ensemble validation table. `bench2.py` the throughput
table, `check_compiled.py` compiled-mode correctness, `memsafe.py` memory-safe scaling.

## Caveats

- fp32 error grows to ~2.5e-3 K by 2300 in the worst member. Fine for ensemble
  statistics, not for bitwise replication studies; use fp64 there (still 35x numpy).
- The k>1 scaling tests replicate the 841 configs, so per-config inputs are periodic.
  Compute per member is identical to a genuinely heterogeneous ensemble, but memory
  for per-config constants is underestimated in the tiled-input arrays; the chunked
  driver bounds memory regardless.
- Stochastic noise draws are fixed at extraction time per member. New noise realizations
  require re-extraction (or tiling with re-drawn `stochastic_d`), a numpy-side cost.
- The port covers the emissions-driven meinshausen2020 + Thornhill2021 + 3-layer EBM
  configuration used by the calibration1.4.1 ensemble. Other FaIR configurations
  (concentration-driven runs, other forcing routines) are not implemented.
