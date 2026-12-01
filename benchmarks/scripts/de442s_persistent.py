"""Experimental full-span DE442s persistent frequency benchmark."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from evm.ephemeris import SPKSource
from evm.genetics import encode_coefficients
from evm.optimization import FitProblem, IllConditionedFit

START, STOP = -4734072000.0, 4735368000.0
DAY = 86400.0
TARGETS = {399: (10, 3), 301: (399, 1), 3: (10, 3), 1: (10, 3),
           2: (10, 3), 4: (10, 3), 5: (10, 3), 6: (10, 3),
           7: (10, 3), 8: (10, 3), 9: (10, 3), 10: (0, 3)}


def power_at(t, residual, w):
    basis = np.column_stack((np.cos(w*t), np.sin(w*t)))
    fitted = basis @ np.linalg.lstsq(basis, residual, rcond=None)[0]
    return float(np.sum(fitted**2))


def discover(problem, epochs, checkpoints, continuous):
    """Greedy residual FFT seeds, optionally refined off the FFT grid."""
    t = (epochs - problem.epoch_et_s) / problem.time_scale_s
    n = len(t)
    width = np.pi * (n-1)/n
    nyquist = np.pi * (n-1)/2
    frequencies = np.empty(0)
    _, residual, _ = problem.project(frequencies)
    for count in range(1, max(checkpoints)+1):
        spectrum = np.fft.rfft(residual*np.hanning(n)[:, None], axis=0)
        power = np.sum(abs(spectrum)**2, axis=1)
        peaks = np.flatnonzero((power[1:-1] >= power[:-2]) & (power[1:-1] >= power[2:]))+1
        best = None
        for k in peaks[np.argsort(power[peaks])[-8:][::-1]]:
            center = k*width
            w = center
            if continuous:
                w = minimize_scalar(
                    lambda x: -power_at(t, residual, x),
                    bounds=(max(.05*width, center-.7*width), min(nyquist*(1-1e-12), center+.7*width)),
                    method="bounded", options={"xatol": 1e-9},
                ).x
            if np.any(abs(frequencies-w) < 1e-7*width):
                continue
            trial = np.sort(np.append(frequencies,w))
            try:
                _, err, _ = problem.project(trial)
            except IllConditionedFit:
                continue
            if np.linalg.norm(err) < np.linalg.norm(residual):
                best = trial, err
                break
        if best is None:
            break
        frequencies, residual = best
        if count in checkpoints:
            yield problem.fit(frequencies/problem.time_scale_s)


def metrics(fit, epochs, truth):
    t = (epochs-fit.epoch_et_s)[:, None]
    system = fit.system
    pos = np.asarray(system.offset_km) + t*np.asarray(system.drift_km_per_s)
    vel = np.broadcast_to(system.drift_km_per_s, pos.shape).copy()
    for term in system.epicycles:
        phase = t*term.omega_rad_per_s
        c, s = np.cos(phase), np.sin(phase)
        a, b = np.asarray(term.cos_km), np.asarray(term.sin_km)
        pos += c*a+s*b
        vel += term.omega_rad_per_s*(-s*a+c*b)
    error = np.linalg.norm(pos-truth[:, :3], axis=1)
    velocity = np.linalg.norm(vel-truth[:, 3:], axis=1)
    payload = encode_coefficients(fit)
    return dict(terms=len(system.epicycles), training_max_km=fit.sampled_max_km,
                holdout_max_km=float(error.max()), holdout_rms_km=float(np.sqrt(np.mean(error**2))),
                holdout_max_velocity_mm_s=float(velocity.max()*1e6),
                meets_sampled_1km=bool(error.max()<=1),
                coefficient_json_bytes=len(payload), coefficient_gzip_bytes=len(gzip.compress(payload,mtime=0)),
                estimated_binary_bytes=60+56*len(system.epicycles))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, default=Path("de442s.bsp"))
    parser.add_argument("--targets", nargs="+", type=int, choices=TARGETS, default=[399,301,3,4,5])
    parser.add_argument("--terms", nargs="+", type=int, default=[4,8,16,32])
    parser.add_argument("--holdout", type=int, default=12000)
    parser.add_argument("--out", type=Path, default=Path("persistent-results"))
    args = parser.parse_args()
    if min(args.terms)<1 or args.holdout<1:
        parser.error("Positive term and holdout counts required")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with SPKSource(args.kernel) as source:
        source_hash = source.sha256()
        for target in args.targets:
            ref, days = TARGETS[target]
            source.require_coverage(target,ref,START,STOP)
            train = np.linspace(START,STOP,int(np.ceil((STOP-START)/(DAY*days)))+1)
            problem = FitProblem(train,source.states(target,ref,train)[:, :3])
            rng = np.random.default_rng(442+target)
            test = np.sort(np.r_[START,STOP,rng.uniform(START,STOP,args.holdout)])
            truth = source.states(target,ref,test)
            for continuous in (False,True):
                method = "continuous" if continuous else "fixed-bin"
                for fit in discover(problem,train,sorted(set(args.terms)),continuous):
                    row = dict(target=target,reference=ref,method=method,train_count=len(train),holdout_count=len(test),**metrics(fit,test,truth))
                    rows.append(row)
                    (args.out/f"{target}-{method}-{row['terms']}.json").write_bytes(encode_coefficients(fit))
                    (args.out/"results.json").write_text(json.dumps(dict(source_sha256=source_hash,coverage_et_s=[START,STOP],results=rows),indent=2)+"\n")
                    print(json.dumps(row),flush=True)


if __name__ == "__main__":
    main()
