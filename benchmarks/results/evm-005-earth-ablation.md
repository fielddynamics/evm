# EVM-005 Earth–Sun optimizer ablation

The source is the repository DE442s kernel. The fit uses Earth center
relative to Sun center in J2000, from ET 0 to 126,230,400 seconds.
There are 513 uniform training samples and 512 distinct jittered selection
samples. The seed is 442, the population size is 16, and the search allows
up to eight terms. Each evolving variant runs for 12 generations. Times
are wall-clock measurements from one run with one BLAS thread.

| Variant | Terms | Coefficient JSON bytes | Selection max (km) | Selection RMS (km) | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bounded greedy baseline | 8 | 1,638 | 2,429.82 | 576.99 | 0.26 |
| Seed population only | 8 | 1,638 | 2,429.82 | 576.99 | 0.26 |
| Without crossover | 8 | 1,637 | 1,749.46 | 677.19 | 1.81 |
| Without offspring refinement | 8 | 1,639 | 1,942.70 | 940.10 | 0.43 |
| All operators | 8 | 1,642 | 1,785.08 | 679.53 | 1.61 |

All variants exceeded the 0.4 km local budget. The full search reduced
selection maximum error by about 27%. Removing crossover yielded the
lowest maximum error in this run. The evolving variants increased RMS
because ranking prioritized maximum error among infeasible candidates.
These measurements use the selection grid and do not establish release
accuracy. The bytes measure compact coefficient JSON, including its epoch.

Reproduce the ablation and emit the best score for each generation.

```sh
OPENBLAS_NUM_THREADS=1 uv run --locked --extra generation \
  python benchmarks/scripts/genetic_ablation.py
```
