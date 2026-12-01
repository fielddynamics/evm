"""Scalable global off-grid epicycle discovery on the checked-in DE442s kernel."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from evm.ephemeris import SPKSource

START, STOP = -4734072000.0, 4735368000.0
DAY = 86400.0
TARGETS = {
    1: (10, 1), 2: (10, 3), 3: (10, 3), 4: (10, 3),
    5: (10, 3), 6: (10, 3), 7: (10, 3), 8: (10, 3),
    9: (10, 3), 10: (0, 3), 199: (10, 1), 299: (10, 3),
    301: (399, 1), 399: (10, 3),
}
CHECKPOINTS = (32, 64, 128, 256, 512)


def cosine_sum(w, n):
    """Sum cos(w*t) on a symmetric, endpoint-inclusive uniform grid."""
    w = np.asarray(w)
    # Reduce the Dirichlet argument near multiples of pi without losing the sign.
    x = w / (n - 1)
    k = np.rint(x / np.pi)
    d = x - k * np.pi
    return n * np.sinc(n*d/np.pi) / np.sinc(d/np.pi) * np.cos((n-1)*k*np.pi)


def sine_moment(w, n):
    """Sum t*sin(w*t); evaluated directly only for the small frequency vector."""
    t = np.linspace(-1, 1, n)
    return np.array([np.dot(t, np.sin(f*t)) for f in w])


def gram(w, n, moments):
    """Exact even/odd Gram matrices, avoiding a huge dense SVD."""
    d = cosine_sum(w[:, None] - w, n)
    s = cosine_sum(w[:, None] + w, n)
    c = cosine_sum(w, n)
    even = np.block([[np.array([[n]]), c[None, :]], [c[:, None], (d+s)/2]])
    odd = np.block([
        [np.array([[n*(n+1)/(3*(n-1))]]), moments[None, :]],
        [moments[:, None], (d-s)/2],
    ])
    return even, odd


def solve(g, rhs):
    scale = np.sqrt(np.diag(g))
    g = g / scale[:, None] / scale[None, :]
    return np.linalg.lstsq(g, rhs/scale[:, None], rcond=1e-10)[0]/scale[:, None]


def check_gram():
    t = np.linspace(-1, 1, 101)
    w = np.array([0.8, 4.1, 17.2, 90.2, 150.0])
    a = np.column_stack((np.ones(len(t)), np.cos(t[:, None]*w)))
    b = np.column_stack((t, np.sin(t[:, None]*w)))
    g, h = gram(w, len(t), sine_moment(w, len(t)))
    np.testing.assert_allclose(g, a.T@a, atol=1e-10)
    np.testing.assert_allclose(h, b.T@b, atol=1e-10)


def evaluate(t, w, a, b, time_scale):
    pos = a[0] + t[:, None]*b[0]
    vel = np.broadcast_to(b[0], pos.shape).copy()
    for f, c, s in zip(w, a[1:], b[1:], strict=True):
        phase = f*t[:, None]
        cp, sp = np.cos(phase), np.sin(phase)
        pos += cp*c+sp*s
        vel += f*(-sp*c+cp*s)
    return pos, vel/time_scale


def fit(y, max_terms):
    n = len(y)
    t = np.linspace(-1, 1, n)
    window = np.hanning(n)[:, None]
    width = np.pi*(n-1)/n
    nyquist = np.pi*(n-1)/2
    offset = y.mean(axis=0)
    drift = (t@y)/(t@t)
    residual = y-offset-t[:, None]*drift
    w, cos_rhs, sin_rhs, moments = [], [], [], []
    cos_columns = np.empty((max_terms, n))
    sin_columns = np.empty((max_terms, n))

    for count in range(1, max_terms+1):
        spectrum = np.fft.rfft(residual*window, axis=0)
        power = np.sum(abs(spectrum)**2, axis=1)
        peaks = np.flatnonzero((power[1:-1] >= power[:-2]) & (power[1:-1] >= power[2:]))+1
        peaks = np.r_[peaks, 1, len(power)-2]
        peaks = np.unique(peaks)
        best = None
        for k in peaks[np.argsort(power[peaks])[-8:][::-1]]:
            center = k*width

            def objective(delta):
                freq = center+delta
                if w and min(abs(freq-v) for v in w) < 0.15*width:
                    return 0.0
                c, s = np.cos(freq*t), np.sin(freq*t)
                return -float(np.sum((c@residual)**2)/(c@c)+np.sum((s@residual)**2)/(s@s))

            lo = max(-0.75*width, 0.05*width-center)
            hi = min(0.75*width, nyquist*(1-1e-10)-center)
            if lo >= hi:
                continue
            opt = minimize_scalar(objective, bounds=(lo, hi), method="bounded",
                                  options={"xatol": 1e-8, "maxiter": 24})
            f = center+opt.x
            if opt.fun < 0 and (best is None or opt.fun < best[0]):
                best = opt.fun, f
            # The strongest viable peak is sufficient for this greedy experiment.
            if best is not None:
                break
        if best is None:
            break
        f = best[1]
        c, s = np.cos(f*t), np.sin(f*t)
        cos_columns[count-1] = c
        sin_columns[count-1] = s
        w.append(f)
        moments.append(t@s)
        cos_rhs.append(c@y)
        sin_rhs.append(s@y)
        residual -= c[:, None]*(c@residual)/(c@c)
        residual -= s[:, None]*(s@residual)/(s@s)
        if count % 16 == 0 or count == max_terms:
            g, h = gram(np.asarray(w), n, np.asarray(moments))
            a = solve(g, np.vstack((y.sum(axis=0), cos_rhs)))
            b = solve(h, np.vstack((t@y, sin_rhs)))
            residual = y-a[0]-t[:, None]*b[0]
            residual -= cos_columns[:count].T@a[1:]
            residual -= sin_columns[:count].T@b[1:]
            if count in CHECKPOINTS or count == max_terms:
                yield np.asarray(w), a, b, float(np.linalg.norm(residual, axis=1).max())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=int, choices=TARGETS, required=True)
    p.add_argument("--kernel", type=Path, default=Path("de442s.bsp"))
    p.add_argument("--out", type=Path, default=Path("persistent-sweep"))
    p.add_argument("--max-terms", type=int, choices=CHECKPOINTS, default=512)
    args = p.parse_args()
    check_gram()
    ref, days = TARGETS[args.target]
    epoch, scale = (START+STOP)/2, (STOP-START)/2
    with SPKSource(args.kernel) as source:
        source.require_coverage(args.target, ref, START, STOP)
        n = int(np.ceil((STOP-START)/(DAY*days)))+1
        times = np.linspace(START, STOP, n)
        y = source.states(args.target, ref, times)[:, :3]
        rng = np.random.default_rng(442+args.target)
        test = np.sort(np.r_[START, STOP, rng.uniform(START, STOP, 12000)])
        truth = source.states(args.target, ref, test)
        digest = source.sha256()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for w, a, b, train_error in fit(y, args.max_terms):
        pos, vel = evaluate((test-epoch)/scale, w, a, b, scale)
        err = np.linalg.norm(pos-truth[:, :3], axis=1)
        dv = np.linalg.norm(vel-truth[:, 3:], axis=1)
        order = np.argsort(w)
        model = dict(epoch_et_s=epoch, valid_et_s=[START, STOP], target=args.target,
                     reference=ref, epicycle_system=dict(offset_km=a[0].tolist(),
                     drift_km_per_s=(b[0]/scale).tolist(),
                     epicycles=[dict(omega_rad_per_s=float(w[i]/scale),
                                     cos_km=a[i+1].tolist(), sin_km=b[i+1].tolist())
                                for i in order]))
        payload = json.dumps(model, separators=(",", ":"), allow_nan=False).encode()
        row = dict(target=args.target, terms=len(w), reference=ref, train_count=n,
                   holdout_count=len(test), training_max_km=train_error,
                   holdout_max_km=float(err.max()), holdout_rms_km=float(np.sqrt(np.mean(err**2))),
                   holdout_max_velocity_mm_s=float(dv.max()*1e6),
                   meets_sampled_1km=bool(err.max()<=1),
                   coefficient_json_bytes=len(payload), coefficient_gzip_bytes=len(gzip.compress(payload,mtime=0)),
                   estimated_binary_bytes=60+56*len(w))
        rows.append(row)
        (args.out/f"{args.target}-{len(w)}.json").write_bytes(payload)
        (args.out/f"{args.target}-results.json").write_text(json.dumps(dict(source_sha256=digest, results=rows),indent=2)+"\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
