# Full-span DE442s target inventory benchmark

The eight planetary queries were previously benchmarked in the
[eight-planet report](planet-full-span.md). This run covers the other
six NAIF targets in DE442s. Together the two runs cover all 14 target
IDs in this kernel from **1849-12-26 through 2150-01-22 TDB**.
The source SHA-256 is `54d97562a5b094d298b1b8eafa5a2e17e3e010ce85e1a366d07f003ad159323c`.

All methods use geometric J2000 positions and the same **27,911**
holdout epochs per query. Chebyshev candidates compete at the raw byte
cap set by the corresponding packed Fourier bundle. Exact native SPK
subsets matched the original kernel at every sampled epoch.

| Target (NAIF ID) | Reference | Fourier bytes | Fourier max (m) | Chebyshev bytes | Chebyshev max (m) | Exact SPK bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sun (10) | Solar system barycenter | 452,928 | 0.08003 | 449,536 | 9.656 | 1,922,048 |
| Moon (301) | Earth center | 1,660,576 | 0.8413 | 1,657,856 | 3448 | 17,978,368 |
| Pluto barycenter (9) | Sun | 481,632 | 0.6618 | 475,136 | 5.907 | 2,469,888 |
| Mercury barycenter (1) | Sun | 1,147,232 | 0.2075 | 1,140,736 | 3766 | 6,745,088 |
| Venus barycenter (2) | Sun | 614,752 | 0.1295 | 592,896 | 2.438 | 3,676,160 |
| Earth–Moon barycenter (3) | Sun | 614,752 | 0.1274 | 592,896 | 14.52 | 4,168,704 |

## RMS error and gzip size

| Target | Fourier RMS (m) | Chebyshev RMS (m) | Fourier gzip bytes | Chebyshev gzip bytes | Exact SPK gzip bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sun | 0.01015 | 3.843 | 427,220 | 427,675 | 1,817,339 |
| Moon | 0.1279 | 845.1 | 1,571,918 | 1,590,390 | 17,141,710 |
| Pluto barycenter | 0.0717 | 2.247 | 453,590 | 452,324 | 2,318,511 |
| Mercury barycenter | 0.0335 | 1077 | 1,084,068 | 1,099,805 | 6,430,256 |
| Venus barycenter | 0.02116 | 0.4563 | 580,287 | 569,993 | 3,472,470 |
| Earth–Moon barycenter | 0.02462 | 5.919 | 580,660 | 569,298 | 3,961,583 |

## All 14 queries combined

| Representation | Raw bytes | Gzip bytes |
| --- | ---: | ---: |
| Fourteen packed Fourier bundles | 10,289,248 | 9,718,514 |
| Fourteen refitted Chebyshev SPKs | 10,159,104 | 9,741,535 |
| Exact shared SPK subset | 32,667,648 | 31,035,285 |
| Original DE442s kernel | 32,701,440 | 31,048,390 |

The fitted totals sum separately encoded files. DE442s stores zero
coefficients in the segments from Mercury's and Venus's barycenters to
their centers, so those center and barycenter queries are identical
throughout the kernel. The table counts each NAIF ID separately.
Reusing the two identical Fourier payloads would bring the raw total
to 8,527,264 bytes before alias metadata. A shared native subset
stores each source segment once.

The Fourier selection rule targets 1 m maximum sampled error within
1,672,680 bytes per target. If no candidate achieves 1 m on the
selection grid, the lowest-error candidate within that cap is retained.
Final testing includes the exact endpoints and samples on both sides
of each Fourier join. Results measure position error on sampled epochs.

```sh
OPENBLAS_NUM_THREADS=1 uv run --locked --extra generation \
  python benchmarks/scripts/planet_full_span.py --remaining
```

Use `--all-targets` to run all 14 queries.
