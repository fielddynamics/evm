# EVM · Epicycle Ephemeris Engine

EVM aims to compile JPL DE442s trajectories into compact epicycle models for
offline evaluation. See the [project plan](PROJECT_PLAN.md) for the target
accuracy, compression goals, and work packages.

This foundation defines the [body catalogue](config/bodies.json),
[release schemas](schemas/), and [architecture decisions](docs/decisions/).
Kernel inspection and coefficient generation are pending.

## Development

Install Python 3.11 or higher and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
uv run --locked python -m unittest discover -s tests
```
