# Earth–Sun benchmark over 30 years

One epicycle model covers Earth center relative to Sun center from
2000-01-01 00:00 through 2030-01-01 00:00 TDB. The coordinate frame is
J2000 and the reference is the repository DE442s kernel. The source
kernel SHA-256 is
`54d97562a5b094d298b1b8eafa5a2e17e3e010ce85e1a366d07f003ad159323c`.

| Metric | Result |
| --- | ---: |
| Active epicycles | 896 |
| Coefficient JSON | 167,268 bytes |
| Gzipped coefficient JSON | 63,852 bytes |
| Maximum error on 43,832 selection epochs | 0.365168 km |
| Maximum error on 10,958 final holdout epochs | 0.359709 km |
| Final RMS error | 0.077271 km |
| Maximum error at the two exact interval endpoints | 0.159043 km |

The FFT was fitted to six-hour samples. A smooth blend between source
continuations beyond each end fills the gap between repetitions of the
Fourier period. This avoids an artificial jump at the join. All
evaluation dates lie inside the 30-year fit interval. The selected fit
uses a 730-day continuation and a beta blend with parameters (8, 8).
Candidate padding spans, blend orders, and term counts were chosen
using the shifted selection grid. Among the candidates under the
0.4 km local budget on that grid, the benchmark chose the smallest
encoded coefficient payload.

The benchmark then decoded the coefficients with the existing runtime
and evaluated one independently jittered epoch per day. The final grid
shares no epochs with training or selection. Both endpoints were checked
separately. The result establishes sampled position accuracy for this
Earth–Sun arc. It does not establish a continuous error bound or
accuracy for the full catalogue.

```sh
OPENBLAS_NUM_THREADS=1 uv run --locked --extra generation \
  python benchmarks/scripts/earth_30_year.py
```
