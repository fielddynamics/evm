# Full-span Earth–Sun comparison

Earth center relative to the Sun in J2000 was fitted over the entire
DE442s interval, **1849-12-26 00:00 through 2150-01-22 00:00 TDB**.
That is 109,600 days, including both endpoints.
The source kernel SHA-256 is `54d97562a5b094d298b1b8eafa5a2e17e3e010ce85e1a366d07f003ad159323c`.

| Raw-byte cap | Packed Fourier bytes | Fourier max | Chebyshev SPK bytes | Chebyshev max |
| ---: | ---: | ---: | ---: | ---: |
| 1,443,840 | 1,394,752 | 0.1116 m | 1,410,048 | 234.8 m |
| 1,672,680 | 1,660,992 | 0.0177 m | 1,657,856 | 41.9 m |
| 7,157,760 | 2,260,032 | 0.01367 m | 7,018,496 | 0.01058 m |

The exact Earth–Sun SPK subset is **13,156,352 raw bytes** or
**12,533,421 bytes gzipped**. Native CSPICE evaluation
matched the original kernel on all 27,911 holdout epochs.

At the 1,672,680-byte cap, packed Fourier uses 1,560,418 bytes
gzipped. The largest observed difference between adjacent Fourier
segments at a shared boundary was 0.01791 m.
The maximum sampled error was 13.67 mm in the endpoint strips and
17.70 mm on the interior grid. At the larger budget, Chebyshev achieved
a lower maximum while using about 3.1 times the bytes of the selected
Fourier fit.

## Method

The benchmark chooses models by maximum position error on a 438,400-epoch
shifted selection grid. The final grid includes one seeded random epoch
per four-day interval, both kernel endpoints, and samples at and on
both sides of each Fourier join. Chebyshev models use native SPK type 2
records. Both models are scored against the original kernel queried
through CSPICE on the same final epochs.

The Fourier benchmark bundles ten approximately 30-year fits with
92 shorter fits over the first and last 730 days. Interior fits use a
smooth periodic continuation from actual kernel positions. Short
zero-drift Fourier extensions near the edges fit entirely in coverage.
The benchmark decodes all packed pieces, evaluates positions in batches,
and cross-checks the worst epoch, both endpoints, and a representative
sample in the standard-library runtime. The bytes include the segment
index and the packed coefficient payloads. The segmented bundle is a
benchmark format. It uses independent pieces with hard joins.

The first two raw-byte caps scale the two 30-year caps by ten. The
largest cap scales the larger 715,776-byte Chebyshev refit by ten. These
measurements concern Earth relative to the Sun and sampled position
error. Other bodies and continuous bounds remain outside this experiment.

```sh
OPENBLAS_NUM_THREADS=1 uv run --locked --extra generation \
  python benchmarks/scripts/earth_full_span.py
```
