# Prior art search: GPU / PyTorch / JAX ports of FaIR (2026-12-23)

Searched: web (general and arXiv), GitHub repo search (10 queries), the OMS-NetZero/FAIR issue tracker, PyPI package names (fair-jax, jaxfair, fair-torch, torchfair, fair-gpu, fairjax, pyfair-gpu: all 404).

Result: no published PyTorch or GPU port of FaIR 2.x found.

Closest work:
- cbwomack/Emulator_Training_Data (GitHub, 12 stars, no license file) and arXiv 2606.19302, "Optimal scenario design for climate emulation". A differentiable JAX SCM *based on* FaIR v2.0.0: three-box impulse response, five forcing agents (CO2, CH4, N2O, sulfur, BC), calibrated with Adam to the median of the constrained FaIR ensemble. No minor gases, no solar or volcanic forcing, no GPU or speed claims, not a faithful port, does not reproduce the calibrated ensemble member by member.
- OMS-NetZero/FAIR issue #98 (about 2020): NumPy array vectorisation over scenarios x parameter sets, which became FaIR 2.1's "mass parallelisation". CPU only.
- fair-calibrate v1.4.1 (GMD 17, 8569, 2024): 1.6M-member prior ensemble run on CPU.

What ours adds: a faithful PyTorch port of the full FaIR 2.2.5 forward model (meinshausen2020 forcing, Thornhill2021 methane chemistry, 3-layer EBM), validated against the numpy reference at 3.4e-7 K (fp64) across 7 scenarios x 841 calibration1.4.1 members, ~83x faster, 1M members in ~70 s. Differentiable by construction (not yet exercised for gradient calibration).

Caveat: GitHub code search returned nothing, and private or unindexed work can't be ruled out. Say "no published port found as of 2026-12-23", not "first".
