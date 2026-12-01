"""Memetic epicycle search: spectral births and differential evolution of genes."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from de442s_persistent_sweep import START, STOP, TARGETS, DAY, evaluate
from evm.ephemeris import SPKSource


def basis(t, w):
    return np.column_stack((np.cos(w*t), np.sin(w*t)))


def projection(t, y, w):
    x = basis(t, w)
    rhs = x.T@y
    c = np.linalg.solve(x.T@x, rhs)
    return float(np.sum(rhs*c)), c


def evolve(t, y, initial, radius, rng, forbidden, nyquist):
    """Differential evolution on a single frequency gene, then local polishing.

    All other genes are held fixed while this gene is optimized. Coefficients
    are solved analytically rather than evolved. The incumbent is preserved.
    """
    lo = max(1e-5, initial-radius)
    hi = min(nyquist*(1-1e-10), initial+radius)
    if hi <= lo:
        return initial, projection(t, y, initial)[1]

    def score(w):
        if forbidden.size and np.min(abs(forbidden-w)) < 0.07:
            return -np.inf
        return projection(t, y, w)[0]

    population = np.array([initial, *rng.uniform(lo, hi, 5)])
    scores = np.array([score(w) for w in population])
    for _ in range(3):
        for i in range(len(population)):
            a, b, c = rng.choice([j for j in range(len(population)) if j != i], 3, replace=False)
            trial = np.clip(population[a]+0.7*(population[b]-population[c]), lo, hi)
            s = score(trial)
            if s > scores[i]:
                population[i], scores[i] = trial, s
    champion = population[np.argmax(scores)]
    result = minimize_scalar(lambda w: -score(w),
                             bounds=(max(lo, champion-radius/4), min(hi, champion+radius/4)),
                             method="bounded", options={"xatol": 1e-9, "maxiter": 20})
    if np.isfinite(result.fun) and -result.fun > scores.max():
        champion = result.x
    if score(initial) > score(champion):
        champion = initial
    return champion, projection(t, y, champion)[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed-model", type=Path, required=True)
    p.add_argument("--kernel", type=Path, default=Path("de442s.bsp"))
    p.add_argument("--out", type=Path, default=Path("memetic-results"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model = json.loads(args.seed_model.read_text())
    target = model["target"]
    ref, days = TARGETS[target]
    epoch, scale = (START+STOP)/2, (STOP-START)/2
    n = int(np.ceil((STOP-START)/(DAY*days)))+1
    times = np.linspace(START, STOP, n)
    t = (times-epoch)/scale
    width = np.pi*(n-1)/n
    nyquist = np.pi*(n-1)/2
    rng = np.random.default_rng(10442+target)
    # New selection and final holdout sets, disjoint from the earlier sweep.
    select = np.sort(rng.uniform(START, STOP, 8000))
    test = np.sort(np.r_[START, STOP, rng.uniform(START, STOP, 24000)])
    with SPKSource(args.kernel) as source:
        y = source.states(target, ref, times)[:, :3]
        selection = source.states(target, ref, select)
        truth = source.states(target, ref, test)
        digest = source.sha256()
    system = model["epicycle_system"]
    w = np.array([v["omega_rad_per_s"]*scale for v in system["epicycles"]])
    a = np.array([system["offset_km"], *[v["cos_km"] for v in system["epicycles"]]])
    b = np.array([np.array(system["drift_km_per_s"])*scale, *[v["sin_km"] for v in system["epicycles"]]])
    residual = y-evaluate(t,w,a,b,scale)[0]
    rows = []
    best = None

    def checkpoint(label):
        nonlocal best
        pred, _ = evaluate((select-epoch)/scale,w,a,b,scale)
        error = np.linalg.norm(pred-selection[:, :3],axis=1)
        row = dict(stage=label, terms=len(w), selection_max_km=float(error.max()),
                   selection_rms_km=float(np.sqrt(np.mean(error**2))),
                   training_max_km=float(np.linalg.norm(residual,axis=1).max()))
        rows.append(row)
        if best is None or row["selection_max_km"] < best[0]:
            best = row["selection_max_km"], w.copy(), a.copy(), b.copy(), label
        print(json.dumps(row),flush=True)

    checkpoint("seed")
    for goal in (512, 768, 1024, 1536, 2048):
        while len(w) < goal:
            power = np.sum(abs(np.fft.rfft(residual*np.hanning(n)[:,None],axis=0))**2,axis=1)
            peaks = np.flatnonzero((power[1:-1]>=power[:-2])&(power[1:-1]>=power[2:]))+1
            for k in peaks[np.argsort(power[peaks])[-12:][::-1]]:
                center = k*width
                if np.min(abs(w-center)) < 0.1*width:
                    continue
                f, c = evolve(t,residual,center,0.7*width,rng,w,nyquist)
                if np.min(abs(w-f)) >= 0.07:
                    break
            else:
                raise RuntimeError("No independent spectral birth")
            w = np.append(w,f)
            a = np.vstack((a,c[0]))
            b = np.vstack((b,c[1]))
            residual -= basis(t,f)@c
        # Coordinate population search on the most influential residual gradients.
        # The same frequency vector is the incumbent genome at every step.
        gradients = []
        for i,f in enumerate(w):
            derivative = t[:,None]*(-np.sin(f*t[:,None])*a[i+1]+np.cos(f*t[:,None])*b[i+1])
            gradients.append(abs(float(np.sum(derivative*residual)))/max(np.linalg.norm(derivative),1e-30))
        for i in np.argsort(gradients)[-64:][::-1]:
            old = basis(t,w[i])@np.vstack((a[i+1],b[i+1]))
            local = residual+old
            f,c = evolve(t,local,w[i],0.3*width,rng,np.delete(w,i),nyquist)
            trial = local-basis(t,f)@c
            if np.linalg.norm(trial) <= np.linalg.norm(residual):
                w[i],a[i+1],b[i+1],residual = f,c[0],c[1],trial
        # Refit all linear genes using stable block coordinate descent.
        for i,f in enumerate(w):
            x = basis(t,f)
            old = np.vstack((a[i+1],b[i+1]))
            local = residual+x@old
            c = np.linalg.lstsq(x,local,rcond=None)[0]
            residual = local-x@c
            a[i+1],b[i+1] = c
        checkpoint(f"evolved-{goal}")
        if best[0] <= 0.65:
            break

    _, w, a, b, label = best
    pos, vel = evaluate((test-epoch)/scale,w,a,b,scale)
    err = np.linalg.norm(pos-truth[:,:3],axis=1)
    dv = np.linalg.norm(vel-truth[:,3:],axis=1)
    order = np.argsort(w)
    model["epicycle_system"] = dict(offset_km=a[0].tolist(),drift_km_per_s=(b[0]/scale).tolist(),
        epicycles=[dict(omega_rad_per_s=float(w[i]/scale),cos_km=a[i+1].tolist(),sin_km=b[i+1].tolist()) for i in order])
    payload = json.dumps(model,separators=(",",":"),allow_nan=False).encode()
    report = dict(target=target,source_sha256=digest,stage=label,terms=len(w),history=rows,
        holdout_count=len(test),holdout_max_km=float(err.max()),holdout_rms_km=float(np.sqrt(np.mean(err**2))),
        holdout_max_velocity_mm_s=float(dv.max()*1e6),meets_sampled_1km=bool(err.max()<=1),
        estimated_binary_bytes=60+56*len(w),coefficient_gzip_bytes=len(gzip.compress(payload,mtime=0)))
    (args.out/"model.json").write_bytes(payload)
    (args.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    main()
