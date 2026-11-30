# EVM ephemeris collections

Download an individual `.evm` file and open it with the EVM runtime.
Each collection lists which targets and reference models are included,
their TDB coverage, checksums, and sampled errors against its source SPK.

| Collection | Coverage |
| --- | --- |
| [Full DE442](de442/) | All 14 target IDs across 1549–2650 TDB, plus a combined archive |
| [Jupiter system](jupiter/) | 26 moons and three reference targets from JUP365, JUP348, and JUP349 |
| [Mars system](mars/) | Phobos, Deimos, and three reference targets from MAR099 and DE442 |
| [Uranus system](uranus/) | Five moons and three reference targets from URA111 and DE442 |
| [Neptune system](neptune/) | Triton and three reference targets from NEP097 and DE442 |
| [Pluto system](pluto/) | Five moons and three reference targets from PLU060 and DE442 |
| [Small bodies](small-bodies/) | Ceres, Vesta, Bennu, and Halley |

The [Saturn catalogue](https://github.com/fielddynamics/evm/tree/data/saturn-evm-v1)
has a separate download for each of its 282 moon targets.
The [EVM README](https://github.com/fielddynamics/evm/tree/main) has
offline Python examples and build instructions.
