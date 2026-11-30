# Planet, moon, and small-body collections

EVM’s data catalogue links the individual `.evm` downloads by object
and NAIF ID. Each package manifest declares its coverage, required
references, source kernels, and payload hashes. The accompanying audit
reports sampled errors relative to the original SPKs.

| Collection | Source |
| --- | --- |
| Planetary ephemeris | JPL DE442 |
| Jupiter | JUP365, JUP348, JUP349 |
| Mars | MAR099 |
| Uranus | URA111 |
| Neptune | NEP097 |
| Pluto | PLU060 |
| Small bodies | JPL Horizons solutions for Ceres, Vesta, and Halley, and NAIF’s OSIRIS-REx solution for Bennu |

These are selected kernel sets. For example, NEP097 contains Triton
and Neptune’s center. The catalogue enumerates the targets actually
built from each selection. Satellite packages include the necessary
reference chains. A planet center is included if its model covers the
target’s entire interval. Each package distinguishes a body center
from a system barycenter. [NAIF satellite kernels](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/satellites/)

## Build

The generation extra installs the fitting and validation dependencies.
The satellite profiles pin source checksums in
[the source catalogue](../../config/satellite-sources.json).

```sh
uv sync --locked --extra generation
OPENBLAS_NUM_THREADS=1 uv run --locked --extra generation \
  python scripts/build_satellite_system.py --system jupiter --out jupiter-data
OPENBLAS_NUM_THREADS=1 uv run --locked --extra generation \
  python scripts/build_small_bodies.py --out small-body-data
```

The small-body default requests 1900–2100 from Horizons. That date
range is a build choice. The audit records the returned orbit solution,
query, source hash, and actual coverage. Use `--start` and `--stop`
to request a different interval. Horizons solutions can change as
additional observations become available. [Horizons API](https://ssd-api.jpl.nasa.gov/doc/horizons.html)

Bennu uses the full 2015-01-01 through 2023-05-31 TDB coverage of the
checksum-pinned [OSIRIS-REx source kernel](https://naif.jpl.nasa.gov/pub/naif/ORX/kernels/spk/sb-101955-118.bsp).

The [data workflow](../../.github/workflows/de442-data.yml) can generate
the collections. Source files are downloaded into temporary storage by
default. To reuse verified local kernels for a satellite build, supply
`--kernel-dir`. The build retains completed packages when an individual
target fails and reports the missing targets in `audit.json`.

Metis and Adrastea are published as date-range parts so each download
fits within GitHub's file size limit. Each part is a standalone
`.evm` archive with the reference chain and includes both interval
endpoints. The part boundaries follow the existing Fourier pieces.
To reproduce them and check each part against the source ephemeris:

```sh
uv run --locked --extra generation python scripts/partition_evm.py \
  jupiter-data/jupiter-516-metis.evm --out metis-parts \
  --kernel jup365.bsp --kernel de442.bsp
```

## Query offline

```python
from evm.runtime.segmented import SegmentedEphemeris

io = SegmentedEphemeris.from_file("jupiter-501-io.evm")
print(io.state(501, et_s=0.0, reference_id=599).position_km)
```

ET is TDB seconds since 2000-01-01 12:00:00 TDB. The query reference
must be present in the model’s reference graph. A package’s manifest
and catalogue entry list the available reference models.
