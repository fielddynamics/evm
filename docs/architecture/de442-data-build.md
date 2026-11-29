# Building offline DE442 data

The generation job downloads the original JPL SPK into a temporary
directory. It verifies the source checksum, discovers the target IDs,
fits epicycles, compares them with Chebyshev refits and the original
kernel, and writes an audit. Users can download the resulting
coefficient archive and query it with Python’s standard library.

```mermaid
flowchart LR
    A["JPL DE442"] --> B["Temporary source kernel"]
    B --> C["Verify SHA-256 and discover targets"]
    C --> D["Fit Fourier and Chebyshev models"]
    D --> E["Benchmark positions, velocities, joins and timing"]
    E --> F["Audit and sampled-position checks"]
    F -->|"Pass"| G["Checksummed .evm package"]
    F -->|"Fail"| H["Audit for review"]
    B --> I["Temporary storage cleaned up"]
```

The full kernel is 119,771,136 bytes. Its inventory has the same 14
target IDs as DE442s, and the common coverage is **1549-12-31 through
2650-01-25 TDB**. DE442s remains the smaller in-repository example.
New objects require additional source SPKs. The downloader currently
uses the official single DE442 file. [JPL DE442 source](https://ssd.jpl.nasa.gov/ftp/eph/planets/bsp/de442.bsp)

## Build

Run these commands from the repository root with Python 3.11 or later
and uv installed.

```sh
uv sync --locked --extra generation
uv run --locked --extra generation python scripts/build_ephemeris.py \
  --out release-data --workers 2
```

The script defaults to the full common coverage and bounds concurrent
fits with `--workers`. It processes one source kernel per run. To
verify inventory without generating models, use `--inventory-only`.
Use `--kernel de442s.bsp` for the in-repository kernel or
`--window-et START STOP` for a shorter test. `--sha256` pins an
existing local file or updates the expected hash of the official download.

The output directory must be new or empty. A successful run writes:

| File | Contents |
| --- | --- |
| `de442.evm` | Per-target packed epicycle data and a manifest with SHA-256 hashes, coverage, and references |
| `packages/<NAIF ID>-<object>/` | Self-contained .evm package for each target |
| `packages/index.json` and `packages/README.md` | Searchable and human-readable package lists |
| `benchmark.json` | Sampled position and velocity errors, join measurements, matched-size Chebyshev results, and scalar query timings |
| `audit.json` | Source hash and inventory, code revision, dependencies, build profile, sampled-position checks, and output checksums |

The archive is emitted after the sampled local-position and resolved
position checks pass. The benchmark also records velocity and
join errors for review. The `.evm` package stores the fitted data and its
manifest. Chebyshev fits and the downloaded DE442 stay in temporary
storage while the job runs. When using `--kernel`, the input remains at
the path supplied by the caller.

## Distribute and query

The [manual GitHub Actions workflow](../../.github/workflows/de442-data.yml)
offers an inventory run and a full build. It uploads its output as a
candidate artifact. Review the audit, then attach the passing .evm package and
audit to a versioned GitHub Release or copy them to a versioned object
store. Keep the archive hash with the release. This avoids GitHub’s
regular Git file-size limit and lets users fetch only the data needed
for evaluation.

```python
from evm.runtime.segmented import SegmentedEphemeris

ephemeris = SegmentedEphemeris.from_file("de442.evm")
earth = ephemeris.state(399, et_s=0.0, reference_id=10)
print(earth.position_km)
```

The `.evm` extension identifies a processed EVM model. Internally, it
uses a standard ZIP container with a versioned EVM manifest. Existing
EVM archives named `.zip` also open through the same loader.

The runtime checks the per-target hashes and archive coverage. ET is
TDB seconds since 2000-01-01 12:00:00 TDB. The source kernel is needed
for fitting and independent verification.

## Individual target packages

Each `.evm` package uses the same `evm-segmented-v1` manifest and packed
coefficient format as the combined archive. Its manifest identifies
the primary target and lists all included objects. A package includes
its target's reference chain so it can be queried offline. For example:

```text
packages/
  index.json
  README.md
  10-sun/de442-10-sun.evm
  399-earth/de442-399-earth.evm
  301-moon/de442-301-moon.evm
```

| Download | Included models |
| --- | --- |
| Sun | Sun |
| Earth | Earth center and Sun |
| Moon | Moon center, Earth center, and Sun |

The solar system barycenter is implicit as NAIF ID 0. Use the combined
archive for queries that need targets from unrelated packages, such as
Moon relative to Jupiter. Individual archives duplicate their shared
reference models so each download works independently. The combined
archive stores each model once.

You can split an existing combined archive without a kernel download
or a fit. Use a new destination directory.

```sh
uv run --locked python scripts/package_ephemeris.py de442.evm --out packages
```

The index records each download's coverage, contents, byte count, and
SHA-256. Package names include the dataset and target ID so they can be
attached individually to the same release.
