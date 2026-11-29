# Saturn satellite packages

The Saturn builder uses six supplemental SPKs from JPL NAIF and the
in-repository DE442s planetary kernel. It generates the same
`.evm` packages as the planetary build. The reference chain runs from
each moon to Saturn's center (699), to the Saturn system barycenter
(6), to the Sun (10), and finally to the solar system barycenter (0).
The Sun, Saturn system barycenter, and Saturn center are included in
each moon download.

## Verified 30-day build

The run covered **2025-01-01 00:00 through 2025-01-31 00:00 TDB**.
It discovered and validated **282 distinct moon target IDs** in
`sat441`, `sat455`, `sat456`, `sat457`, `sat459`, and `sat480`.
The combined `saturn.evm` was **1,021,801 bytes** and contained 285
models including the three reference objects. The source SPKs totaled
1,403,056,128 bytes and cover much longer, different intervals.
The source total describes the build inputs.

| Target | NAIF ID | Maximum sampled local position error |
| --- | ---: | ---: |
| Titan | 606 | 0.207 m |
| Enceladus | 602 | 9.068 m |
| Rhea | 605 | 6.727 m |
| Saturn center | 699 | 0.051 m |
| Worst local result | 634 | 9.498 m |

The largest sampled position error relative to the solar system
barycenter was **10.028 m**. The largest sampled local velocity error
was **9.114 mm/s**. Each target was checked against CSPICE on 512
independently jittered interior epochs and the two exact endpoints.
These results describe the 30-day fit. The audit records source
coverage by target and per-target local and resolved errors.
[NAIF satellite SPK directory](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/satellites/)

## Build and query

```sh
uv sync --locked --extra generation
OPENBLAS_NUM_THREADS=1 uv run --locked --extra generation \
  python scripts/build_saturn.py --out saturn-data
```

The default build verifies the SHA-256 of the six downloads and uses
temporary storage for the source files. Use repeated
`--satellite-kernel` flags for local copies, in low-to-high precedence
order. The planetary kernel is loaded last for the planetary states.
Use `--inventory-only` to inspect coverage before choosing a longer
`--window-et START STOP`. Each requested target and its references
need source coverage for the window and the fitting padding.
`--target` can select one or more moons with a suitable shared span.
The GitHub Actions data workflow also offers a **saturn** build mode.

```python
from evm.runtime.segmented import SegmentedEphemeris

model = SegmentedEphemeris.from_file(
    "saturn-data/packages/606-titan/saturn-606-titan.evm"
)
print(model.state(606, et_s=788961600.0, reference_id=699).position_km)
```

The build emits a package index and an audit with the kernel hashes and
load order. Names come from the kernels' NAIF mappings or CSPICE.
The builder uses numeric IDs for any targets without a name mapping.

## Full-span release packages

Use the full-span builder for separately dated packages from the same
six satellite kernels and the full DE442 planetary kernel.

```sh
OPENBLAS_NUM_THREADS=1 uv run --locked --extra generation   python scripts/build_saturn_full.py --out saturn-full
```

The builder fits each moon over its source coverage and records the
actual dates in its archive and generated catalogue. The Sun, Saturn
system barycenter, and Saturn center can have their own segment grids
inside that archive. Use `--kernel-dir` to reuse verified local BSPs,
or `--target 606` to build just Titan. The output includes a README,
JSON index, audit, and named packages such as `saturn-606-titan.evm`.
Failed targets are listed in the audit and cause a nonzero exit.

The full-source builder follows each moon's native reference, which is
usually the Saturn system barycenter. It includes Saturn's center when
the Saturn model covers the moon's entire span. For moons whose source
records begin before Saturn-center coverage, the package keeps the
moon’s full span with the system barycenter and Sun as references.
See the [download catalogue](https://github.com/fielddynamics/evm/tree/data/saturn-evm-v1)
for the exact contents and dates of each file.
