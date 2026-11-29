# EVM · Epicycle Ephemeris Engine

EVM aims to compile JPL DE442s trajectories into compact epicycle models for
offline evaluation. See the [project plan](PROJECT_PLAN.md) for the target
accuracy, compression goals, and work packages.

This foundation defines the [body catalogue](config/bodies.json),
[release schemas](schemas/), and [architecture decisions](docs/decisions/).
The [kernel verification report](docs/architecture/de442s-source.md) records
source coverage and the CSPICE comparison. Coefficient generation is pending.

## Development

Install Python 3.11 or higher and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked --extra generation
uv run --locked --extra generation ruff check .
uv run --locked --extra generation ruff format --check .
uv run --locked --extra generation mypy
uv run --locked --extra generation python -m unittest discover -s tests
```

## Offline runtime

Install EVM without extras to evaluate version 1.0 body files using the
standard library. The runtime needs the target and reference models, including
their ancestors. The solar system barycenter is implicit as NAIF ID 0.

```python
from evm.runtime import Ephemeris

ephemeris = Ephemeris.from_files(["sun.json", "earth.json", "moon.json"])
moon_from_earth = ephemeris.state(301, et_s=0.0, reference_id=399)
print(moon_from_earth.position_km)
```

Supply ET as TDB seconds since JD 2451545.0 TDB. The sample query requires
files that cover that epoch. Each query returns position in km, velocity in
km/s, and acceleration in km/s², all in J2000 axes. Coverage includes both
endpoints and is checked across both reference chains. The decoder validates
the fields required for evaluation. Release metadata and manifest hash
verification belong to the publication workflow.

## Baseline fitting

With the generation extra installed, use `evm.discovery.fit_baseline` with
uniformly spaced ET seconds and an `(n, 3)` array of geometric positions in
kilometers. The fitter starts with an offset and drift, ranks candidate
frequencies by joint XYZ power on the residual, and refines the fitted
frequencies continuously below Nyquist. For irregular epochs with known
frequencies, use `evm.optimization.FitProblem.fit`.

```python
import numpy as np

from evm.discovery import fit_baseline
from evm.ephemeris import SPKSource

epochs = np.linspace(0, 4 * 365.25 * 86400, 257)
with SPKSource("de442s.bsp") as source:
    earth_km = source.states(399, 10, epochs)[:, :3]
fit = fit_baseline(epochs, earth_km, max_terms=2)
print(fit.sampled_max_km)
```

The returned coefficients are provisional and the metrics describe training
samples. In a four-year Earth–Sun smoke test, two terms gave a training RMS
of 17,069 km and a maximum error of 30,321 km on 256 separate jittered epochs.
This baseline is a starting point for optimization. Release accuracy has
yet to be demonstrated.

## Genetic fitting

`evm.genetics.optimize` takes a uniform training grid, a separate selection
grid, and a `SearchConfig` with angular frequency bounds, a term budget, and
a sampled maximum error budget. It returns the best candidate, the
size–error frontier, and the best score after each generation. The size
metric counts the actual compact coefficient JSON bytes.

Set `checkpoint=Path(...)` to save after each generation. Resume with
`resume=True`, the same data, configuration and provenance, and a larger
total `generations` budget. Set `workers` for bounded parallel candidate
evaluation. The [Earth–Sun ablation](benchmarks/results/evm-005-earth-ablation.md)
includes a reproducible comparison and its measured errors.

The [Earth–Sun size sweep](benchmarks/results/earth-error-size.md) compares
larger greedy and genetic fits and tests a fixed Fourier basis against a
separate final grid.

The [30-year Earth–Sun benchmark](benchmarks/results/earth-30-year.md)
uses a smooth periodic continuation and evaluates one model across
2000–2030 TDB with the existing runtime.

The [maximum-error comparison](benchmarks/results/earth-accuracy.md)
benchmarks Fourier and Chebyshev fits under common byte caps. The packed
Fourier codec stores the shared period once and preserves float64
coefficients.

The [full-span Earth–Sun comparison](benchmarks/results/earth-full-span.md)
covers the entire DE442s interval and checks packed Fourier and Chebyshev
SPK fits at three common byte caps.

The [eight-planet benchmark](benchmarks/results/planet-full-span.md)
compares all catalogue planets against matched-size Chebyshev refits
and exact DE442s subsets over the full kernel interval.

The [full DE442s inventory benchmark](benchmarks/results/de442s-all-targets.md)
adds the Sun, Moon, Pluto system barycenter, and three inner-planet
barycenters. Use `--all-targets` to benchmark all 14 target IDs.

The [full state benchmark](benchmarks/results/full-state-benchmark.md)
reports composed positions, velocities, join discontinuities, and scalar
query timings for all 14 DE442s targets.

## How the Fourier fit works

The [illustrated Fourier guide](docs/mathematics/fourier-guide.md)
walks through sampling, the FFT, epicycle coefficients, packing, and
validation with an eight-sample worked example.
