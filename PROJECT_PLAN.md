# EVM — Epicycle Ephemeris Engine

**Status:** proposed architecture; no astronomical coefficients generated. The GitHub repository `fielddynamics/evm` contains `de442s.bsp` (32,701,440 bytes, Git blob `35d473cd4da0c6f6412f498ffee7cacbe850a311`). Preserve the kernel. Compute SHA-256 and inspect actual SPK segment inventory and coverage before generation.

## Mission

Build a generic trajectory-to-epicycle compiler and deterministic offline runtime. Generate one versioned JSON file per body. Target maximum Euclidean position error of 1 km relative to DE442s over the stated interval. Target less than 1 MB of compact coefficients across all ten models; report JSON, gzip and binary sizes separately. Neither target has yet been established. Accuracy is fidelity to JPL, not absolute astronomical truth.

## Body catalogue

| JSON file | NAIF ID | Reference ID | Semantics |
|---|---:|---:|---|
| sun.json | 10 | 0 | Sun center |
| mercury.json | 199 | 10 | Mercury center |
| venus.json | 299 | 10 | Venus center |
| earth.json | 399 | 10 | Earth center |
| mars.json | 4 | 10 | Mars system barycenter |
| jupiter.json | 5 | 10 | Jupiter system barycenter |
| saturn.json | 6 | 10 | Saturn system barycenter |
| uranus.json | 7 | 10 | Uranus system barycenter |
| neptune.json | 8 | 10 | Neptune system barycenter |
| moon.json | 301 | 399 | Moon center |

Root ID 0 is an exact zero vector. Confirm IDs against actual kernel inventory. Never silently substitute system barycenters for planet centers; later supplement satellite SPKs as needed. J2000 inertial axes, TDB, km, seconds since JD 2451545.0 TDB; geometric positions, no light-time or aberration. UTC conversion belongs in a separate interface. Reference: https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/req/naif_ids.html and https://ssd.jpl.nasa.gov/horizons/manual.html.

## Architecture

```text
evm/
  README.md
  pyproject.toml
  de442s.bsp
  docs/{PROJECT_PLAN.md,architecture/,mathematics/,decisions/,research/}
  config/{bodies.json,generation-profiles/}
  schemas/{body.schema.json,manifest.schema.json}
  src/evm/{domain,ephemeris,sampling,discovery,optimization,genetics,validation,serialization,runtime,cli}/
  models/{manifest.json,bodies/}
  benchmarks/{scripts/,results/}
  tests/{unit,integration,numerical,regression,performance}/
  .github/workflows/
```

- Domain: immutable body and epicycle contracts; no infrastructure dependencies.
- Ephemeris: source adapter, SPK graph, coverage and batched geometric state extraction; cross-check with independent SPICE evaluator.
- Sampling: training, selection and final test grids; provenance-aware cache.
- Discovery: joint XYZ FFT power, residual spectral peaks, continuous frequency refinement, low frequency candidates.
- Optimization: scaled QR/SVD least squares, variable projection, nonlinear refinement, conditioning checks.
- Genetics: population, chromosomes, crossover, mutation, selection, checkpoints, deterministic seeds.
- Validation: local and composed coordinates, error budgets, holdouts, adaptive residual search and release gates.
- Serialization: strict schema, canonical JSON, manifest hashes, atomic publishing and round-trip validation.
- Runtime: pure decoder, reference graph, analytic derivatives; no fitting dependencies or JPL files.
- CLI: inspect, sample, fit, validate, benchmark, publish. Expensive runs manually invoked and checkpointable; CI runs fast tests.

Python, NumPy, SciPy, jplephem or SpiceyPy for generation; pure standard-library Python runtime initially; Swift/TypeScript later. Lock dependencies, lint and type-check. No backend.

## Mathematical and JSON contracts

Fit local displacement d(t)=r_body(t)-r_reference(t). With tau=t-epoch in seconds:

`d_hat(t)=offset+drift*tau+sum_k[a_k*cos(omega_k*tau)+b_k*sin(omega_k*tau)]`.

Each epicycle is a planar ellipse in three dimensions, or a sum of up to two counter-rotating circular vectors. Frequencies are positive rad/s; both vectors are in km. Canonicalize frequency ordering, use float64 and stable phase reduction. Velocity and acceleration are analytical derivatives. Resolve global position recursively and arbitrary relative position by subtraction. Reject cycles, missing references, mixed frames/time scales and out-of-range evaluation. The reference graph is a storage hierarchy, not a claim of exclusive gravitational influence.

Illustrative schema example (not astronomical data):

```json
{
  "schema_version": "1.0",
  "body_id": 301,
  "name": "Moon",
  "target_kind": "body_center",
  "reference_id": 399,
  "frame": "J2000",
  "time_scale": "TDB",
  "epoch_et_s": 0,
  "valid_et_s": [0, 86400],
  "epicycle_system": {
    "offset_km": [0, 0, 0],
    "drift_km_per_s": [0, 0, 0],
    "epicycles": [
      {"omega_rad_per_s": 0.0000026, "cos_km": [1, 0, 0], "sin_km": [0, 1, 0]}
    ]
  },
  "provenance": {"kernel": "de442s.bsp", "sha256": null},
  "validation": {"status": "illustrative", "target_max_km": 1, "measured_max_km": null}
}
```

Released models require real source hash, code revision, config hash, seed, method, interval, sample counts, local and resolved max/RMS, worst epoch and passing status. Manifest records hashes, coverage and bytes. Do not publish placeholders as actual body models.

## Genetic optimization: hybrid variable projection

1. Sample the source on training, selection and final test grids; include distinct jittered and boundary timestamps. FFT on detrended training data, optionally windowed for discovery only. Use joint XYZ power to discover frequencies; include low-frequency candidates and residual peaks. Frequencies are not restricted to FFT bins.
2. Seed population from FFT, greedy residual fitting and random perturbations. Genome is sorted active frequencies plus continuous offsets; optionally trend choice. Do not evolve all vector coefficients blindly.
3. Build design matrix `[1,tau,cos(w1*tau),sin(w1*tau),...]`. Fit XYZ by scaled QR/SVD least squares. Refine frequencies using nonlinear least squares; reject ill-conditioned or aliased candidates.
4. Fitness: feasibility first (selection maximum Euclidean error within local budget), then actual encoded bytes, then max/RMS tie-breakers. For infeasible candidates minimize normalized violation first. Track Pareto frontier.
5. Tournament selection, elitism, crossover (frequency union/subsets), add/drop/split/merge/perturb mutations, diversity and seeded run budgets. Parallelize with bounded workers, checkpoint RNG state and provenance.
6. Prune/refit, serialize/reload, validate against untouched final data. If retuning after failure, reserve fresh final samples. Keep failures separate from published models.
7. If one fixed-frequency model is infeasible, research slowly varying phase/amplitude or segmented epicycle models as separately versioned extensions. Do not silently substitute JPL polynomials in the runtime.

## Acceptance and validation

- Local error is Euclidean norm in km; independently validate resolved SSB and Sun-relative positions and Moon/Earth relative position. Report max, RMS, percentiles, worst epoch, velocity discrepancy, sample counts, evaluation speed and size.
- Allocate conservative local budgets: Sun 0.2 km, planets 0.4 km, Moon 0.4 km. Triangle inequality bounds the resolved planet errors by 0.6 km and resolved Moon by 1 km when those local bounds hold. Arbitrary cross-branch relative queries may accumulate additional error and require their own validation.
- Test dense independent grids, random dates, boundaries and adaptive high-residual refinement. A continuous maximum claim requires a conservative residual derivative bound plus sample spacing or interval arithmetic. Otherwise report maximum *sampled* error explicitly.
- Verify finite parameters, schema, conditioning, reference graph, derivatives, reproducibility, round-trip serialization and invalid inputs. Synthetic exact circles, inclined ellipses, multiple frequencies, nested references and difficult nonperiodic signals.
- Benchmark at equal body targets, interval, frame and accuracy against JPL subset, conventional FFT truncation, greedy/local optimization and Chebyshev refitting. Compare GA ablations; report runtime and encoder cost. Never compare short coverage with full coverage as equivalent compression.

## Work packages

| ID | Deliverable |
|---|---|
| EVM-001 | Foundation: package structure, schema, catalogue, ADRs, CI; preserve kernel. |
| EVM-002 | Source adapter: inspect kernel, verify coverage, hash, resolve positions and cross-check SPICE. |
| EVM-003 | Runtime: pure decoder, graph, derivatives and synthetic tests. |
| EVM-004 | Discovery: FFT/residual baseline and variable projection; real and synthetic tests. |
| EVM-005 | Genetic optimizer: actual population evolution, seed reproducibility, convergence and ablation reports. |
| EVM-006 | Pilot Sun, Earth and Moon from 2025-01-01 through 2027-01-01 TDB, subject to kernel coverage. |
| EVM-007 | All ten bodies, 2000–2030 profile, adapt sampling density to bandwidth. |
| EVM-008 | Long-range 1900–2100 target, then full verified kernel span as stretch goal; compare single and segmented representations. |
| EVM-009 | Release versioned JSON, manifest, validation reports, decoder docs and portability tests. |

## Current status

Repository contents confirmed through GitHub metadata. Kernel bytes have not been inspected and fitting has not begun. An attempted commit of this plan was denied by GitHub (HTTP 403, resource not accessible by integration). This local document can be placed at `docs/PROJECT_PLAN.md`. Initial dates, byte target and error allocations are proposed engineering decisions, not demonstrated results.
