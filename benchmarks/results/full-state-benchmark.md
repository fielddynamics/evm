# Full DE442s state benchmark

This benchmark covers all 14 DE442s target IDs from **1849-12-26 through
2150-01-22 TDB**. It uses geometric J2000 positions and velocities from
the repository kernel as the reference. The original kernel SHA-256 is
`54d97562a5b094d298b1b8eafa5a2e17e3e010ce85e1a366d07f003ad159323c`.

All methods share **29,469 epochs** spanning the full kernel.
The set includes seeded random epochs, the exact endpoints, probes at
and around each of the 101 Fourier joins, and probes near a
sample of Chebyshev record boundaries.

## Local and resolved maximum sampled errors

Local queries use the configured reference. The Moon is Earth-relative,
the Sun is solar-system-barycenter-relative, and the other targets are
Sun-relative. Resolved queries compose each fit to the solar system
barycenter (SSB). Position error is in **m** and velocity error in
**mm/s**. Each number is the maximum Euclidean norm on the shared grid.

| Target | Fourier local pos | Fourier local vel | Chebyshev local pos | Chebyshev local vel | Fourier SSB pos | Fourier SSB vel | Chebyshev SSB pos | Chebyshev SSB vel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mercury | 0.2102 | 0.008942 | 3,773 | 598.1 | 0.2113 | 0.04259 | 3,773 | 598.1 |
| Venus | 0.1275 | 0.006632 | 2.371 | 0.1248 | 0.1459 | 0.04079 | 10.11 | 0.4018 |
| Earth | 0.6579 | 0.009722 | 1,461 | 147.7 | 0.6558 | 0.03986 | 1,460 | 147.7 |
| Mars | 0.1584 | 0.004999 | 6.008 | 0.2248 | 0.1526 | 0.03903 | 10.77 | 0.3177 |
| Jupiter | 0.3213 | 0.003535 | 5.903 | 0.222 | 0.3165 | 0.03382 | 10.77 | 0.3176 |
| Saturn | 0.2331 | 0.00382 | 5.903 | 0.2219 | 0.2111 | 0.03831 | 10.77 | 0.3176 |
| Uranus | 0.7192 | 0.006765 | 5.902 | 0.2219 | 0.7475 | 0.03714 | 10.77 | 0.3176 |
| Neptune | 0.6385 | 0.01408 | 5.903 | 0.222 | 0.6655 | 0.03664 | 10.77 | 0.3176 |
| Sun | 0.07806 | 0.03535 | 9.634 | 0.3108 | 0.07806 | 0.03535 | 9.634 | 0.3108 |
| Moon | 0.8278 | 0.04547 | 3,483 | 616.2 | 1.113 | 0.07183 | 3,918 | 624.9 |
| Pluto barycenter | 0.568 | 0.03203 | 5.901 | 0.222 | 0.5899 | 0.06503 | 10.77 | 0.3176 |
| Mercury barycenter | 0.2102 | 0.008942 | 3,773 | 598.1 | 0.2113 | 0.04259 | 3,773 | 598.1 |
| Venus barycenter | 0.1275 | 0.006632 | 2.371 | 0.1248 | 0.1459 | 0.04079 | 10.11 | 0.4018 |
| Earth–Moon barycenter | 0.1387 | 0.005673 | 14.73 | 0.9822 | 0.1423 | 0.03987 | 21.17 | 1.286 |

## All reference pairs

The 14 targets and the SSB form 105 unordered pairs. Pairwise residuals
are calculated by subtracting the two sampled SSB states for each
representation. The local and SSB columns above use direct CSPICE
queries for the reference and SPK evaluation.

| Method | Worst pairwise position (m) | Worst pairwise velocity (mm/s) |
| --- | ---: | ---: |
| Fourier | 1.247 (5/301) | 0.07183 (301/0) |
| Chebyshev | 6,883 (301/1) | 741.9 (301/1) |

The pair labels show numeric NAIF IDs in target/reference order. The
benchmark does not establish continuous maxima.

## Segment joins and runtime

The largest Fourier position jump was **0.6809 m** (Pluto barycenter). The
largest velocity jump was **0.04947 mm/s** (Moon). The benchmark
evaluated adjoining pieces at each exact boundary, before applying the
right-hand selection rule. For Chebyshev, the largest measured residual
step across record boundaries was **2,350 m** (Mercury barycenter) in position
and **818.2 mm/s** (Moon) in velocity. Those steps use
samples 1 ms on either side and subtract motion in the original kernel.

The benchmark computes Fourier states in batches and cross-checks the
standard-library runtime on both endpoints, representative joins, and
the worst local and SSB epochs for each target. The largest differences
between evaluators were 0.005288 m and
1.18e-07 mm/s.

| Representation | Raw bytes | Gzip bytes | Scalar query (µs) |
| --- | ---: | ---: | ---: |
| Packed Fourier | 10,289,248 | 9,718,514 | 1,837 |
| Refitted Chebyshev SPK | 10,159,104 | 9,741,430 | 11.49 |
| Exact shared SPK subset | 32,667,648 | 31,035,285 | 10.88 |

Timings are medians of three warm repeats over 1,296
scalar queries per repeat, with data preloaded. Python EVM evaluates
position, velocity, and acceleration internally. Compiled CSPICE
evaluates position and velocity. Refitted and exact SPK use the same
CSPICE interface. The exact shared subset reproduced all sampled local and SSB states bit-for-bit.

See the [machine-readable results](full-state-benchmark.json) for RMS,
95th percentile, worst epoch, and per-target join and pair metrics.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 uv run --locked --extra generation \
  python benchmarks/scripts/planet_full_span.py --all-targets --artifacts /tmp/evm-fit
OPENBLAS_NUM_THREADS=1 uv run --locked --extra generation \
  python benchmarks/scripts/full_state_benchmark.py --artifacts /tmp/evm-fit
```
