# From an ephemeris to epicycles

EVM starts with a table of positions from JPL's DE442s ephemeris. It
approximates the table with a sum of repeating motions, then stores the
numbers that describe those motions. To answer a query at a new time,
the runtime evaluates the sum at that time.

This guide assumes familiarity with sine, cosine, and vectors. The
worked example uses an eight-second ellipse. The same calculation
applies to thousands of samples of a three-dimensional orbit.

```mermaid
flowchart LR
    A["DE442s positions"] --> B["Sample relative XYZ on a regular time grid"]
    B --> C["Extend the sampled interval smoothly"]
    C --> D["FFT each coordinate"]
    D --> E["Keep shared frequency bins"]
    E --> F["Pack the coefficients"]
    F --> G["Decode and evaluate at new times"]
    G --> H["Compare with independent DE442s samples"]
```

## 1. Choose an object and a reference

A position needs an origin. In the benchmark, the Earth vector points
from the Sun to Earth's center. The Moon vector points from Earth's
center to the Moon's center. The Sun itself is measured from the solar
system barycenter, the center of mass of the solar system.

Sample all three coordinates in the same J2000 axes, in kilometers,
at evenly spaced times. EVM uses TDB seconds since noon on January 1,
2000 TDB. A sample has the form $(t_n,x_n,y_n,z_n)$, where
$t_n=t_0+n\Delta t$ and $\Delta t$ is the time step. Each target can
use a different step. Rapid changes require closer samples. The highest
frequency a uniform grid can distinguish is the **Nyquist frequency**,
$1/(2\Delta t)$ cycles per second. Frequencies above it can look like
lower frequencies in the samples, an effect called **aliasing**.

## 2. Prepare the interval for a Fourier series

An FFT acts as though its input repeats. A planet's position at the end
of a selected interval usually differs from its position at the
beginning. Repeating just those samples creates an artificial jump.
Approximating that jump with smooth sine waves consumes terms and
can cause oscillations near the ends.

EVM's interior fits add a padding interval. If the desired interval has
length $L$ and the padding has length $B$, the FFT treats the complete
sequence as one period of length $P=L+B$. Throughout the desired
interval, EVM uses the original positions directly. In the padding
interval, it blends two pieces of the source trajectory:

- Positions after the desired interval continue from its end.
- Positions before the desired interval lead into the start of its next
  periodic copy. The second piece is shifted by one period when placed
  in the padding.

The blend weight rises smoothly from 0 to 1. The padding starts by
following the first piece and finishes by following the second piece.
For a padding time $t$ between $L$ and $P$, the formula is
$(1-w(t))\,\mathbf r(t)+w(t)\,\mathbf r(t-P)$, using time measured from
the piece's start. Thus the blend approaches the original starting
position as $t$ approaches $P$. This approach needs source coverage on
both sides of the interval.
Queries are evaluated within the fitted interval.

![Two position-versus-time diagrams. Direct repetition creates a jump at L. A smooth blend from L to P connects the end to the next copy of the start.](figures/periodic-padding.png)

At the outer edges of the DE442s kernel, there are no source records
beyond the boundary. The full-span benchmark uses short edge pieces
there. For each one, it chooses a Fourier period longer than the piece
and solves for the sine and cosine coefficients by **least squares**,
which minimizes the sum of squared training residuals for the chosen
frequencies. The fit uses samples entirely within the kernel. The
result has the same form as an FFT-derived piece. [Periodic FFT implementation](../../src/evm/discovery/periodic.py) · [Edge fitting implementation](../../benchmarks/scripts/earth_full_span.py)

## 3. Use the FFT to measure the frequencies

Suppose the prepared sequence has $N$ samples, so $P=N\Delta t$.
A **frequency bin** with index $k$ represents a sine and cosine that
complete $k$ cycles in that period. Its angular frequency is
$\omega_k=2\pi k/P$ radians per second.

The **discrete Fourier transform** (DFT) compares the samples with
these reference waves. For one coordinate, with samples $x_n$, the
coefficient in bin $k$ is

$$
X_k=\sum_{n=0}^{N-1}x_n\,e^{-2\pi i kn/N}.
$$

By Euler's formula, the real part measures the cosine contribution
and the negative imaginary part measures the sine contribution.
The **fast Fourier transform** (FFT) is an efficient algorithm for
computing the DFT. EVM applies it to each of the three coordinates.
The zero-frequency coefficient divided by $N$ is the coordinate's
mean. For real samples, each ordinary positive-frequency coefficient
has a mirrored partner at negative frequency. Combining the pair
gives a cosine coefficient $2\operatorname{Re}(X_k)/N$ and a sine
coefficient $-2\operatorname{Im}(X_k)/N$. EVM's periodic fitter uses
the mean and positive bins strictly below Nyquist.

### Worked example with eight samples

Let $t_0=0$, $\Delta t=1$ second and $N=8$. Take eight samples at
$t=0,1,\ldots,7$ seconds of the trajectory

$$
\mathbf r(t) =
\begin{bmatrix}3\\0\\0\end{bmatrix}
+\begin{bmatrix}2\\0\\0\end{bmatrix}\cos(\pi t/4)
+\begin{bmatrix}0\\1\\0\end{bmatrix}\sin(\pi t/4).
$$

The trajectory repeats in eight seconds, so this example needs no
padding. Its first three sampled positions are
$(5,0,0)$, $(3+\sqrt{2},\sqrt{2}/2,0)$, and $(3,1,0)$ km.

![The x and y waves sampled at integer seconds, next to the same points around an ellipse centered at x equals 3 km.](figures/one-harmonic.png)

The FFT sees a mean in $x$ and one shared frequency. Applying the
conversion above gives the original vectors.

| Quantity | $x$ | $y$ | $z$ |
| --- | ---: | ---: | ---: |
| Bin 0, raw FFT | $24$ | $0$ | $0$ |
| Bin 1, raw FFT | $8$ | $-4i$ | $0$ |
| Stored offset | $3$ | $0$ | $0$ |
| Stored cosine vector for bin 1 | $2$ | $0$ | $0$ |
| Stored sine vector for bin 1 | $0$ | $1$ | $0$ |

At $t=0$, the cosine vector points two kilometers along the $x$ axis.
At one quarter of the period, $t=2$, the sine vector points one
kilometer along the $y$ axis. As the phase continues around the cycle,
the vector traces an ellipse. This is one **epicycle** in EVM. In
three dimensions, its cosine and sine vectors span the plane of the
ellipse. Adding several epicycles means adding their position vectors
at the same instant.

You can reproduce the FFT coefficients with NumPy.

```python
import numpy as np

t = np.arange(8)
xyz = np.column_stack((3 + 2*np.cos(np.pi*t/4), np.sin(np.pi*t/4), np.zeros(8)))
spectrum = np.fft.rfft(xyz, axis=0)
print(np.round(spectrum[:2], 12))  # Rows for bins 0 and 1
```

## 4. Keep the terms that earn their space

For each bin, EVM combines the three coordinate magnitudes into a
single score. This is equivalent to ranking by the sum of the three
squared magnitudes. A selected bin carries all three coordinates'
sine and cosine coefficients. One term therefore has a shared
frequency and two XYZ vectors.

Keeping only the strongest bins reduces storage. Spectral magnitude
provides a starting ranking. EVM then tries candidate term counts and
compares their maximum
Euclidean position errors on an independent **selection grid**. Its
usual compact benchmark selects the smallest tested model that meets
the selection error goal, or the most accurate tested model within the
byte cap if none meet the goal. [Benchmark selection code](../../benchmarks/scripts/planet_full_span.py)

A roughly elliptical orbit has a strong repeating pattern, with
additional harmonics because orbital speed varies over a cycle.
Earth's monthly motion about the Earth–Moon barycenter and
perturbations from other bodies also contribute. A physical frequency
that lies between FFT bins can spread across several bins. The
coefficients can change from piece to piece because each piece starts
at a different phase and has its own frequency grid.

## 5. Pack the model and evaluate it at a new time

The packed Fourier format stores the epoch, shared period and XYZ
offset once per piece. A term stores the integer bin and six float64
values for the two vectors. The header takes 44 bytes and each term
takes 52 bytes. Reconstructing a frequency from the period and bin
preserves the runtime frequency exactly for supported packed models.
The segmented benchmark also stores an index of interval boundaries.
A query uses the piece covering its timestamp. At a shared boundary
it selects the piece on the right. The final endpoint uses the last piece.
[Packed coefficient implementation](../../src/evm/serialization/periodic.py)

To evaluate one piece, let $\tau=t-t_0$ in seconds. With offset
$\mathbf o$ and stored coefficient vectors $\mathbf a_k$ and
$\mathbf b_k$, compute

$$
\widehat{\mathbf r}(t)=\mathbf o+
\sum_{k\,\text{kept}}
\left[\mathbf a_k\cos(\omega_k\tau)+
\mathbf b_k\sin(\omega_k\tau)\right].
$$

The packed Fourier fits have zero drift. The general runtime model can
also include a linear drift term. Differentiate each sine and cosine to
get velocity. For example, the two velocity contributions for a bin
are $-\omega_k\mathbf a_k\sin(\omega_k\tau)$ and
$\omega_k\mathbf b_k\cos(\omega_k\tau)$. This works at times between
the original samples. The runtime only needs the fitted coefficients
for evaluation. [Runtime implementation](../../src/evm/runtime/__init__.py)

To evaluate a position relative to a different origin, combine the
appropriate fitted vectors. For example, adding Moon relative to Earth,
Earth relative to Sun, and Sun relative to the solar system barycenter
gives Moon relative to the solar system barycenter.

```mermaid
flowchart LR
    A["Solar system barycenter"] -->|"Sun relative to barycenter"| B["Sun"]
    B -->|"Earth relative to Sun"| C["Earth"]
    C -->|"Moon relative to Earth"| D["Moon"]
```

## 6. Check the result on data the fit has not seen

Training dates determine the coefficients. Selection dates help choose
among candidate fits. A separate **holdout grid** measures the chosen
model on new dates. EVM compares the predicted XYZ vector with the
original DE442s vector at the same date. If the coordinate errors are
$e_x,e_y,e_z$, the position error is
$\sqrt{e_x^2+e_y^2+e_z^2}$. The maximum sampled error is the largest of
those distances on the grid.

The full benchmark also probes interval endpoints and both sides
of segment boundaries. Two pieces independently approximate the
trajectory at a join, so they can disagree in position or velocity
there. The benchmark measures these jumps separately. A sampled
maximum describes the dates tested. A bound valid for every instant
would require additional analysis between samples.

In the full-span benchmark, all 14 target IDs were evaluated across
29,469 shared epochs from 1849 to 2150 TDB. The worst local Fourier
position error was 0.828 m. The worst error across all tested reference
pairs was 1.247 m. These measure agreement with DE442s. [Full state benchmark](../../benchmarks/results/full-state-benchmark.md)
