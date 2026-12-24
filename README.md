# fair-torch

A GPU port of the [FaIR](https://github.com/OMS-NetZero/FAIR) simple climate model in PyTorch. It runs the full calibrated FaIR ensemble as one batch on a GPU and reproduces the reference numpy model to within roundoff.

![Speedup over numpy FaIR](docs/throughput.png)

## Results

Reference: numpy FaIR v2.2.5 with the calibration1.4.1 constrained ensemble (841 members, 7 scenarios, 61 species, annual 1750-2300). Hardware: one NVIDIA RTX 3060 (12 GB).

| | fp64 | fp32 |
|---|---|---|
| Max temperature difference vs numpy, 2100 | 7.3e-9 K | 1.9e-3 K |
| Max temperature difference vs numpy, 2300 | 3.4e-7 K | 2.5e-3 K |
| Speedup over numpy at large batch (compiled) | ~35x | ~83x |

- **1,000,790 members** ran in about 70 s of GPU compute (fp32, 74x numpy), in memory-safe chunks.
- **The fp64 residual is roundoff, not error.** A numpy reimplementation of the port's exact arithmetic (`lockstep.py`) matches the reference to 1e-16 K; what remains is feedback amplification of floating-point roundoff over 550 years.
- **fp32 is fine for ensemble statistics** (worst member 2.5e-3 K by 2300). Use fp64 for replication work; it is still ~35x faster.
- **Differentiable by construction.** Every step is PyTorch, so gradients flow through the whole run. Gradient-based calibration has not been tried yet.

## How it works

`extract_state()` reads every input out of a fully configured numpy `fair.FAIR` instance: emissions, prescribed forcing, species parameters, the energy balance model's matrix exponentials, and the seeded stochastic draws. Those values are bit-identical to what numpy FaIR uses. `FairTorch` then runs the FaIR 2.x timestep loop on the GPU, vectorized over scenario and ensemble member, with an optional `torch.compile` step.

One optimization matters: the gas-cycle decay factor is time-invariant for 41 of the 43 forward species (all but CO2 and CH4), so it is precomputed once. That cuts the transcendental work in the gas cycle about 20x and roughly doubles throughput, with no change in results.

## Porting notes

Four bugs found while validating, which matter to anyone porting FaIR:

1. **fp32 catastrophic cancellation** in the gas cycle: `1 - exp(-x)` loses all precision for long CO2 lifetimes. `-expm1(-x)` fixes it (error went from about 1 K to 1e-3 K).
2. **Prescribed-forcing detection** must ignore the zeroed first timebound.
3. **Linear forcing species** (land use, contrails, stratospheric water vapour, light-absorbing particles on snow) need numpy's exact NaN semantics.
4. **Aerosol-radiation forcing** uses the current timepoint's emissions; an off-by-one gives a residual of 0.007 K by 2100.

Details, timings and memory measurements: [docs/VALIDATION_REPORT.md](docs/VALIDATION_REPORT.md).

## Usage

```bash
pip install fair==2.2.5 torch pandas
git clone https://github.com/OMS-NetZero/FAIR   # for the calibrated ensemble data
export FAIR_DATA=FAIR/examples/data/calibrated_constrained_ensemble
python validate.py                              # reproduces the validation table
```

```python
import torch
from validate import build_fair
from fair_torch import extract_state, FairTorch

f = build_fair()                      # configured numpy FaIR, not yet run
state = extract_state(f)              # bit-identical inputs
ft = FairTorch(state, device="cuda", dtype=torch.float32)
out = ft.run(compile_step=True)       # out["temperature"]: (time, scenario, member, layer)
```

| Script | Purpose |
|---|---|
| `validate.py` | Runs numpy FaIR and the port, compares temperatures |
| `lockstep.py` | Numpy reimplementation of the port's arithmetic, used to prove the fp64 residual is roundoff |
| `check_compiled.py` | Confirms `torch.compile` gives the same results as eager mode |
| `benchmark.py`, `bench2.py` | Throughput at several batch sizes |
| `memsafe.py`, `scale1m.py` | Chunked runs of any size within a VRAM budget |

## Scope

The port covers the configuration used by the calibration1.4.1 ensemble: emissions-driven runs, meinshausen2020 greenhouse-gas forcing, Thornhill2021 methane chemistry, and the 3-layer energy balance model. Concentration-driven runs and other FaIR forcing options are not implemented. New stochastic noise realizations need a fresh extraction on the numpy side.

## Related work

No other published GPU or PyTorch port of FaIR was found as of 2026-12-23. The closest is a simplified differentiable JAX model based on FaIR v2.0.0 (five forcing agents, calibrated to the ensemble median) in [arXiv 2606.19302](https://arxiv.org/abs/2606.19302). Search notes: [docs/PRIOR_ART.md](docs/PRIOR_ART.md).

## License and credit

Apache 2.0, the same as FaIR. This is a port of FaIR, which is developed by Chris Smith, Nicholas Leach and contributors ([OMS-NetZero/FAIR](https://github.com/OMS-NetZero/FAIR)). Please cite FaIR (Leach et al. 2021, GMD 14, 3007; Smith et al. 2024, GMD 17, 8569) when using this code.
