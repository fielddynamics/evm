# EVM · Epicycle Ephemeris Engine

EVM fits compact Fourier models to JPL ephemerides. A model describes
an object’s position as a sum of repeating motions called *epicycles*. Once
you have the coefficients, the Python runtime can calculate position,
velocity, and acceleration offline.

## Download `.evm` files

Start in [`data/`](data/). Browse by collection or download a file directly.

| Collection | Browse all files | Direct download |
| --- | --- | --- |
| Planets | [Full DE442 and individual targets](data/planets/de442/) | [`de442.evm` (33.25 MB)](https://raw.githubusercontent.com/fielddynamics/evm/ephemeris-collections-v1/de442/de442.evm) |
| Satellites | [Mars, Jupiter, Saturn, Uranus, Neptune, and Pluto](data/satellites/) | [`saturn-606-titan.evm`](https://raw.githubusercontent.com/fielddynamics/evm/saturn-evm-v1/saturn-606-titan.evm) |
| Asteroids | [Ceres, Vesta, and Bennu](data/asteroids/) | [`minor-body-2101955-bennu.evm`](https://raw.githubusercontent.com/fielddynamics/evm/ephemeris-collections-v1/small-bodies/minor-body-2101955-bennu.evm) |
| Comets | [Halley](data/comets/) | [`minor-body-1000036-halley.evm`](https://raw.githubusercontent.com/fielddynamics/evm/ephemeris-collections-v1/small-bodies/minor-body-1000036-halley.evm) |

Each collection lists file sizes and TDB coverage. Its release index and
audit provide reference models, source kernels, measured errors, and
SHA-256 checksums.

## Quick start

Install Python 3.11 or later and [uv](https://docs.astral.sh/uv/). This
example downloads the full planetary ephemeris and queries Earth's
position relative to the Sun at J2000.

```sh
git clone --single-branch --branch main https://github.com/fielddynamics/evm.git
cd evm
uv sync --locked --no-dev
curl -fL -o de442.evm https://raw.githubusercontent.com/fielddynamics/evm/ephemeris-collections-v1/de442/de442.evm
uv run --locked --no-dev python - <<'PYTHON'
from evm.runtime.segmented import SegmentedEphemeris

ephemeris = SegmentedEphemeris.from_file("de442.evm")
earth = ephemeris.state(399, et_s=0.0, reference_id=10)
print(earth.position_km)
PYTHON
```

The loader verifies the archive's internal checksums and queries it
offline. For source kernel inspection, use
`uv run --locked --extra generation python -m evm.cli inspect de442s.bsp`.
The repository's `de442s.bsp` is the smaller JPL source kernel used in
the developer examples and benchmark below.

## How it works

```mermaid
flowchart LR
    A["JPL DE442s kernel"] --> B["Sample relative XYZ positions"]
    B --> C["Smooth the periodic extension"]
    C --> D["Run an FFT on X, Y, and Z"]
    D --> E["Keep and pack selected frequency bins"]
    E --> F["Evaluate at a requested epoch"]
    F --> G["Check against independent DE442s samples"]
    A --> G
```

Each selected frequency contributes a cosine vector and a sine vector.
Together they trace an ellipse, as shown in the synthetic example below.
The runtime adds these vectors at the requested time and differentiates
the same series to get velocity and acceleration. The full-span
benchmark fits pieces of the trajectory and measures discontinuities at
their joins. [Step-by-step Fourier guide](docs/mathematics/fourier-guide.md)

![Eight samples of two coordinate waves, alongside the matching points on an ellipse.](docs/mathematics/figures/one-harmonic.png)

## Time and reference frames

A query takes **ET**, in TDB seconds since **2000-01-01 12:00:00 TDB**
(JD 2451545.0 TDB). Use `et_s=0.0` for that instant. Calendar or UTC
timestamps need conversion to TDB before calling the runtime.

States use geometric J2000 axes. Position is in km, velocity in km/s,
and acceleration in km/s². Query times can fall between training
samples. The runtime checks each model’s validity interval and
combines the local vectors along the reference graph.

```mermaid
flowchart LR
    A["Solar system barycenter · 0"] -->|"Sun relative to barycenter"| B["Sun · 10"]
    B -->|"Earth relative to Sun"| C["Earth center · 399"]
    C -->|"Moon relative to Earth"| D["Moon center · 301"]
    B -->|"Jupiter relative to Sun"| E["Jupiter system barycenter · 5"]
```

Adding the three vectors along the Moon’s chain gives the Moon’s state
relative to the solar system barycenter. Mercury, Venus, and Earth have
body-center targets. Mars through Neptune and Pluto are represented by
their system barycenters in DE442s. [Target inventory](benchmarks/results/de442s-all-targets.md)

## Benchmark results

All 14 targets were evaluated at **29,469 shared epochs**, including
the kernel endpoints and probes around the segment joins. Chebyshev
refits competed under the corresponding Fourier byte caps.

| Metric | Packed Fourier | Chebyshev SPK refit |
| --- | ---: | ---: |
| Worst local sampled position error | **0.828 m** | 3.77 km |
| Worst sampled position error relative to the solar system barycenter | **1.113 m** | 3.92 km |
| Worst sampled position error across all reference pairs | **1.247 m** | 6.88 km |
| Worst sampled velocity error across all reference pairs | **0.0718 mm/s** | 741.9 mm/s |
| Total raw size | 10.29 MB | 10.16 MB |
| Median scalar query time | 1.84 ms | **11.5 µs** |

The **32.67 MB** exact shared SPK subset reproduced the original kernel
bit-for-bit on the sampled local and barycentric queries. The largest
Fourier position jump at a join was **0.681 m**. The largest velocity jump
was **0.0495 mm/s**. The error figures describe agreement with DE442s at
the tested dates. The timing compares the current Python runtime, which
also computes acceleration, with CSPICE position-and-velocity queries.
[Full benchmark and machine-readable results](benchmarks/results/full-state-benchmark.md)

## Reproduce the full comparison

Generation is more computationally intensive than evaluation. These
commands generate the 14 packed bundles and matching Chebyshev SPKs in
a temporary directory, then run the state benchmark against them.

```sh
fit_dir="$(mktemp -d)"
OPENBLAS_NUM_THREADS=1 uv run --locked --extra generation \
  python benchmarks/scripts/planet_full_span.py --all-targets --artifacts "$fit_dir"
OPENBLAS_NUM_THREADS=1 uv run --locked --extra generation \
  python benchmarks/scripts/full_state_benchmark.py --artifacts "$fit_dir"
```

## Project links

- [Project plan](PROJECT_PLAN.md)
- [Body catalogue](config/bodies.json) and [release schemas](schemas/)
- [Source kernel verification](docs/architecture/de442s-source.md) and [architecture decisions](docs/decisions/)
- [Fourier guide](docs/mathematics/fourier-guide.md) and [benchmark reports](benchmarks/results/)

## Development

```sh
uv run --locked --extra generation ruff check .
uv run --locked --extra generation ruff format --check .
uv run --locked --extra generation mypy
uv run --locked --extra generation python -m unittest discover -s tests
```

## Build data from full DE442

The [DE442 build and audit guide](docs/architecture/de442-data-build.md)
shows how to generate, verify, and distribute a model-only archive.
The full source kernel is downloaded into temporary storage, and the
archive can be queried with the standard-library runtime.

The build also writes one self-contained `.evm` package per target and an index
of package contents. An Earth download includes the Sun reference.
A Moon download includes Earth and the Sun. The combined archive
supports queries between any covered targets.

The full DE442 dataset is named `de442.evm`. Individual downloads add
the NAIF ID and object name, such as `de442-301-moon.evm`.
The combined archive covers **1549-12-31 through 2650-01-25 TDB** and
occupies **33.25 MB**. The worst sampled position error across all 105
reference pairs was **1.815 m** on 106,518 shared epochs.
[Downloads and benchmark](data/planets/de442/)

The [Saturn satellite build](benchmarks/results/saturn-satellites.md)
uses supplemental JPL kernels to create the same `.evm` packages
for Titan and the other Saturnian moon targets.

The full-span Saturn builder packages each moon over its own source
coverage. It generates a catalogue with TDB dates, included reference
models, measured position errors, and SHA-256 checksums.

Browse the [Saturn download catalogue](data/satellites/saturn/)
for individual full-source packages. The release index includes
reference models, accuracy measurements, and checksums.

The [planet, moon, and small-body build guide](docs/architecture/collection-sources.md)
lists the source kernels and shows how to reproduce the collections.
