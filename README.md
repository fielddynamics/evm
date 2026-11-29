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
