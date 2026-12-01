# DE442s persistent-frequency benchmark

Use the checked-in de442s.bsp, not a downloaded replacement. Compare one global fixed FFT-bin basis against an off-grid frequency basis, both with shared XYZ coefficients, offset and drift. Fit the full source span and score separate seeded random epochs plus endpoints. Record measured JSON/gzip sizes, estimated binary coefficient sizes, maximum/RMS position error and maximum velocity error. The 1 km goal is a sampled acceptance criterion, not a continuous bound.

Run from the repository root:

```sh
OPENBLAS_NUM_THREADS=1 uv run --locked --extra generation python benchmarks/scripts/de442s_persistent.py
```

Initial targets are Earth, Moon, Earth-Moon barycenter, Mars barycenter and Jupiter barycenter. No Jupiter moon trajectories are present in DE442s. This greedy off-grid experiment is a baseline, not a globally optimized genetic search. It does not yet include rotating frames, secular frequency modulation or residual corrections; no production format or files are changed. The default 32-term ceiling is an exploratory budget, not a guarantee of 1 km.
