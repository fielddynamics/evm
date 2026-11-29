# Full-span eight-planet benchmark

These models cover the entire DE442s interval from **1849-12-26 through
2150-01-22 TDB**. The source kernel SHA-256 is `54d97562a5b094d298b1b8eafa5a2e17e3e010ce85e1a366d07f003ad159323c`.

All comparisons use geometric positions relative to the Sun in J2000.
Mercury, Venus, and Earth are their body centers. Mars through Neptune
are planetary system barycenters. For every planet the methods share
**27,911 final epochs**, including both kernel endpoints and
samples around the Fourier joins.

## Size and maximum sampled position error

Each Chebyshev refit was selected under its planet's actual Fourier byte
count. The exact standalone SPK subset reproduces DE442s on all sampled
epochs and gives the native-data size for the same query.

| Planet | Packed Fourier bytes | Fourier max (m) | Chebyshev bytes | Chebyshev max (m) | Exact SPK bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mercury | 1,147,232 | 0.2075 | 1,140,736 | 3766 | 6,745,088 |
| Venus | 614,752 | 0.1295 | 592,896 | 2.438 | 3,676,160 |
| Earth | 1,147,232 | 0.6212 | 1,140,736 | 1434 | 13,156,352 |
| Mars | 481,632 | 0.1767 | 475,136 | 5.951 | 2,881,536 |
| Jupiter | 481,632 | 0.3444 | 475,136 | 5.906 | 2,634,752 |
| Saturn | 481,632 | 0.2202 | 475,136 | 5.907 | 2,551,808 |
| Uranus | 481,632 | 0.7567 | 475,136 | 5.906 | 2,469,888 |
| Neptune | 481,632 | 0.6824 | 475,136 | 5.905 | 2,469,888 |

## RMS error and compressed size

| Planet | Fourier RMS (m) | Chebyshev RMS (m) | Fourier gzip bytes | Chebyshev gzip bytes | Exact SPK gzip bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mercury | 0.0335 | 1077 | 1,084,068 | 1,099,820 | 6,430,298 |
| Venus | 0.02116 | 0.4563 | 580,287 | 570,008 | 3,472,534 |
| Earth | 0.1035 | 489.1 | 1,085,658 | 1,098,865 | 12,533,417 |
| Mars | 0.02112 | 2.246 | 455,186 | 453,747 | 2,727,456 |
| Jupiter | 0.02859 | 2.247 | 454,011 | 452,471 | 2,483,155 |
| Saturn | 0.0218 | 2.247 | 454,061 | 452,360 | 2,401,488 |
| Uranus | 0.07514 | 2.247 | 453,613 | 452,476 | 2,318,392 |
| Neptune | 0.07415 | 2.247 | 453,887 | 452,303 | 2,318,635 |

## Total storage

| Representation | Raw bytes | Gzip bytes |
| --- | ---: | ---: |
| Eight packed Fourier bundles | 5,317,376 | 5,020,771 |
| Eight refitted Chebyshev SPKs | 5,250,048 | 5,032,050 |
| Exact shared eight-planet SPK subset | 23,132,160 | 21,964,418 |
| Original DE442s kernel, including other targets | 32,701,440 | 31,048,390 |

The fitted totals sum the eight separately encoded files. The exact
shared subset stores the Sun segment once and matches all eight queries
on the final grid. The per-planet standalone sizes each include their
required Sun segment. The 5.32 MB Fourier total exceeds the project
plan's proposed 1 MB coefficient target for all ten models.

## Fitting and validation

Each Fourier bundle contains ten roughly 30-year interior pieces and
92 short edge pieces. Training uses six-hour samples for Mercury,
Venus, and Earth, 12-hour samples for Mars, and daily samples for the
outer planets, plus candidates at twice those rates. The fit sweep
selects the smallest tested bundle whose maximum shifted-selection
error is at most 1 m, within 1,672,680 bytes, or the lowest-error
bundle under that cap if none meet 1 m. Earth was rerun with the same
selection rule as the other planets.

The Chebyshev sweep selects the lowest maximum error on the same
shifted selection grid among candidates within the corresponding
Fourier byte count. It tests native type 2 SPKs with approximate
record lengths from 4 through 4,096 days and degrees from 3 through 27.
The final reference is the original kernel evaluated with CSPICE.
The experiment measures maximum and RMS **sampled position error**.
The packed segmented format remains a benchmark format.

```sh
OPENBLAS_NUM_THREADS=1 uv run --locked --extra generation \
  python benchmarks/scripts/planet_full_span.py
```
