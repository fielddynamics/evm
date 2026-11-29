# Earth–Sun maximum-error comparison

The comparison covers 2000-01-01 through 2030-01-01 TDB. Each fit
approximates the same geometric Earth-center position relative to the
Sun in J2000 against DE442s.

## Results under common raw-byte caps

| Raw-byte cap | Method | Actual raw bytes | Gzip bytes | Holdout maximum | Holdout RMS |
| ---: | --- | ---: | ---: | ---: | ---: |
| 144,384 | Chebyshev SPK | 144,384 | 136,165 | 230.954 m | 64.384 m |
| 144,384 | Packed Fourier, 2,688 terms | 139,820 | 132,391 | 0.037986 m | 0.005586 m |
| 167,268 | Chebyshev SPK | 160,768 | 152,264 | 69.715 m | 17.908 m |
| 167,268 | Packed Fourier, 3,072 terms | 159,788 | 151,172 | 0.010055 m | 0.001752 m |

The first byte cap is the prior Chebyshev refit's size. The second is
the prior 30-year Fourier coefficient JSON size. The packed format
stores epoch, period, and XYZ offset in a 44-byte header. Each term
stores one 32-bit Fourier bin and six float64 XYZ coefficients in 52
bytes. The period and bin reconstruct the exact runtime frequency.
Sizes count the packed coefficient payload and the complete SPK file.
The packed payload omits body and coverage metadata supplied by the
benchmark when it creates the runtime model.

## Accuracy-first search

On the selection grid, denser Fourier fits showed diminishing returns
past 4,096 terms. The 8,192-term Fourier winner had a 6.878 mm maximum
on the final holdout. The strongest Chebyshev candidate under its
1,632,742-byte JSON size had a 5.964 mm holdout maximum at 715,776 bytes.
The packed Fourier fit won at both smaller byte caps. The larger
Chebyshev candidate gave the lowest holdout maximum in this experiment.

Both searches ranked candidates by maximum Euclidean position error
on 87,664 shifted selection epochs. The Fourier sweep tried three- and
six-hour training grids, two continuation lengths, and three blend
orders. The Chebyshev sweep tried 4–64 day record lengths and degrees
from 5 to 27 in native SPK type 2 files. These are finite searches
through both sets of fitting parameters.

The final grid contains 10,958 independently jittered daily epochs
plus two exact endpoints. For Fourier, the benchmark decoded the
serialized coefficients and evaluated the final grid in batches.
It also checked 129 epochs through the standard-library runtime,
including both endpoints and the worst batch-evaluated epoch. The
largest difference between evaluators was 0.55 mm. Chebyshev final
queries used CSPICE. The errors are sampled maxima for this query.

```sh
OPENBLAS_NUM_THREADS=1 uv run --locked --extra generation \
  python benchmarks/scripts/earth_accuracy.py
```
