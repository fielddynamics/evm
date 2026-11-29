# Earth–Sun error versus coefficient size

This experiment fits Earth center relative to Sun center in J2000 from
2000-01-01 12:00 to 2004-01-01 12:00 TDB (ET 0–126,230,400 seconds).
The source kernel covers 1849-12-26 through 2150-01-22 TDB. That
coverage is the available source interval. The error measurements here
apply to the four-year fitted arc. The local budget is 0.4 km. Each size is the actual compact JSON byte count for
the epoch and epicycle coefficients. Every selection score uses the same
512 jittered epochs. The winning fit from each sweep is checked on another
4,096 jittered epochs drawn independently after selection.

![Maximum sampled error versus coefficient JSON size](earth-error-size.png)

## Greedy and genetic sweep

Both fits use 513 uniform training epochs and frequencies with periods
from 12 days to 20 Julian years. Applying these bounds during discovery
and refinement keeps out-of-band terms from displacing in-band ones.
The genetic search uses 12 generations, population 16, and seed 442.

| Cap | Fitter | Terms | Coefficient bytes | Selection max (km) | Selection RMS (km) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | Greedy | 8 | 1,641 | 2,429.805 | 576.992 |
| 8 | Genetic | 8 | 1,647 | 1,821.761 | 710.881 |
| 16 | Greedy | 16 | 3,060 | 274.674 | 113.875 |
| 16 | Genetic | 16 | 3,052 | 265.757 | 115.338 |
| 32 | Greedy | 32 | 5,935 | 22.772 | 11.519 |
| 32 | Genetic | 32 | 5,947 | 20.587 | 11.526 |
| 64 | Greedy | 55 | 10,147 | 17.291 | 10.719 |
| 64 | Genetic | 57 | 10,498 | 16.592 | 10.744 |
| 128 | Greedy | 55 | 10,147 | 17.291 | 10.719 |
| 128 | Genetic | 60 | 11,063 | 16.670 | 10.745 |

The 64-term sweep winner measured **16.602 km**
maximum error on the final grid. The separate 128-term-cap run used the
same training, selection, and final epochs. Its winning fit was
genetic with 60 active terms
and measured **16.725 km** on that final grid.

The 64-term-cap genetic fit still had the lowest sparse selection and
final-grid errors. The greedy fit retained the same 55 terms at either
cap. These outcomes describe this frequency band, candidate search,
and conditioning threshold. They do not establish a minimum term
count for the orbit.

## Fixed Fourier basis with denser training

This comparison uses 2,049 uniform training epochs and a periodic basis
whose period is 1.02 times the interval. The 2% extension gives the fitted
interval endpoints distinct Fourier phases. It uses the same epicycle
representation and the same scaled least-squares condition check. Its
frequency band is wider than the sparse search band, so these rows
measure the combined effect of a different basis, more terms, and denser
training.

| Terms | Coefficient bytes | Selection max (km) | Selection RMS (km) |
| ---: | ---: | ---: | ---: |
| 64 | 11,582 | 13,075.643 | 1,482.322 |
| 128 | 22,965 | 136.238 | 16.333 |
| 192 | 34,437 | 2.483 | 0.965 |
| 208 | 37,268 | 1.440 | 0.866 |
| 216 | 38,667 | 0.550 | 0.193 |
| 224 | 40,334 | 0.193 | 0.093 |
| 240 | 43,177 | 0.175 | 0.092 |
| 256 | — | Rejected for conditioning | — |

The smallest fit tested that passed selection had
**224 terms and 40,334 bytes**.
After a JSON round trip through the runtime, its final maximum sampled
error was **0.342 km** and its RMS was
**0.093 km**. The worst sampled epoch was
ET 20,756.65 seconds. The maximum is a sampled
result for this four-year Earth–Sun arc. Longer intervals and resolved
catalogue accuracy remain to be measured.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 uv run --locked --extra generation \
  python benchmarks/scripts/earth_error_size.py
OPENBLAS_NUM_THREADS=1 uv run --locked --extra generation \
  python benchmarks/scripts/earth_error_size.py --fourier-extension
```
