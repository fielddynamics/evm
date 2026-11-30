# EVM data archive

Choose a collection, then click the `.evm` filename to download it.
Each package includes its reference models and opens offline with
[`SegmentedEphemeris`](../README.md#quick-start).

| Directory | Available data |
| --- | --- |
| [`planets/`](planets/) | Full JPL DE442 and 14 individual targets |
| [`satellites/`](satellites/) | Mars, Jupiter, Saturn, Uranus, Neptune, and Pluto systems |
| [`asteroids/`](asteroids/) | Ceres, Vesta, and Bennu |
| [`comets/`](comets/) | Halley |

The directory categories follow the [JPL NAIF SPK archive](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/).
Each collection includes a machine-readable release index for coverage,
byte counts, SHA-256 checksums, and reference models. Download links
point to versioned files on the
[ephemeris release](https://github.com/fielddynamics/evm/releases/tag/ephemeris-collections-v1)
and the [Saturn release](https://github.com/fielddynamics/evm/releases/tag/saturn-evm-v1).
To inspect binary files in GitHub's file view, follow **Browse release
files** in the collection.

The [collection build guide](../docs/architecture/collection-sources.md)
describes sources and reproduction.
