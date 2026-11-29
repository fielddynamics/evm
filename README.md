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
