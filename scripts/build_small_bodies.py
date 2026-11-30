"""Generate selected small-body EVM packages from JPL Horizons and NAIF SPKs."""

import argparse
import base64
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import spiceypy
from build_ephemeris import DE442_SHA256, URL, sha256_file, write_json
from build_satellite_system import (
    bounds,
    checked_kernel,
    fit_target,
    make_package,
    write_index,
)
from full_state_benchmark import cspice_states

from evm.ephemeris import SPKSource

HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api"
BENNU_KERNEL = "sb-101955-118.bsp"
BENNU_URL = f"https://naif.jpl.nasa.gov/pub/naif/ORX/kernels/spk/{BENNU_KERNEL}"
BENNU_SHA256 = "10d86d940ab7786714c4018ed8a9723474f5aa0855377232d118acedbcbfb02d"
OBJECTS = {
    "ceres": ("Ceres", "1;"),
    "vesta": ("Vesta", "4;"),
    "bennu": ("Bennu", None),
    "halley": ("Halley", "DES=1P;CAP"),
}


def horizons_spk(directory, slug, command, start, stop, cached=None):
    query = urlencode(
        {
            "format": "json",
            "COMMAND": f"'{command}'",
            "EPHEM_TYPE": "'SPK'",
            "START_TIME": f"'{start}'",
            "STOP_TIME": f"'{stop}'",
        }
    )
    url = f"{HORIZONS}?{query}"
    path = directory / f"{slug}.bsp"
    if cached is not None and (cached / path.name).exists():
        path = cached / path.name
        response = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if response["url"] != url:
            raise ValueError(f"Cached Horizons query differs for {slug}")
    else:
        for attempt in range(4):
            try:
                with urlopen(url, timeout=120) as stream:
                    response = json.load(stream)
                break
            except (HTTPError, URLError):
                if attempt == 3:
                    raise
                sleep(2**attempt)
        if "spk" not in response:
            raise ValueError(
                response.get("message")
                or response.get("error")
                or response.get("result")
            )
        path.write_bytes(base64.b64decode(response.pop("spk")))
    solution = "\n".join(response.get("result", "").splitlines()[:5])
    return (
        path,
        int(response["spk_file_id"]),
        {
            "name": path.name,
            "url": url,
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "horizons_solution": solution,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--planet-kernel", type=Path)
    parser.add_argument("--cached-horizons", type=Path)
    parser.add_argument("--target", choices=tuple(OBJECTS), action="append")
    parser.add_argument("--start", default="1900-01-01")
    parser.add_argument("--stop", default="2100-01-01")
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be new or empty")
    args.out.mkdir(parents=True, exist_ok=True)
    requested = dict.fromkeys(args.target or OBJECTS)
    audit = {"status": "started", "failures": {}, "sources": []}
    try:
        with TemporaryDirectory(prefix="evm-small-bodies-") as tmp:
            directory = Path(tmp)
            planet = args.planet_kernel or directory / "de442.bsp"
            source_info = checked_kernel(planet, URL, DE442_SHA256)
            audit["sources"].append(source_info)
            packages = []
            for slug in requested:
                try:
                    name, command = OBJECTS[slug]
                    if command is None:
                        kernel = directory / BENNU_KERNEL
                        if args.cached_horizons:
                            cached = args.cached_horizons / BENNU_KERNEL
                            if cached.is_file():
                                kernel = cached
                        target = 2101955
                        source = checked_kernel(kernel, BENNU_URL, BENNU_SHA256)
                    else:
                        kernel, target, source = horizons_spk(
                            directory,
                            slug,
                            command,
                            args.start,
                            args.stop,
                            args.cached_horizons,
                        )
                    audit["sources"].append(source)
                    with SPKSource(kernel) as info:
                        parents = {
                            item.center
                            for item in info.segments
                            if item.target == target
                        }
                    if parents != {10}:
                        raise ValueError(
                            f"Expected a heliocentric SPK for NAIF {target}"
                        )
                    start, stop = bounds(target, [kernel])
                    with ExitStack() as stack:
                        for path in (kernel, planet):
                            absolute = str(path.resolve())
                            spiceypy.furnsh(absolute)
                            stack.callback(spiceypy.unload, absolute)
                        reader = stack.enter_context(SPKSource(planet))

                        def sun(t):
                            return reader.states(10, 0, t)[:, :3]

                        def positions(t):
                            return cspice_states(target, 10, t)[:, :3]

                        sun_model, _ = fit_target(10, 0, start, stop, sun)
                        model, metrics = fit_target(target, 10, start, stop, positions)
                        row = make_package(
                            args.out,
                            target,
                            {target: name, 10: "Sun"},
                            {target: 10, 10: 0},
                            {target: model, 10: sun_model},
                            [source, source_info],
                            (start, stop),
                            "minor-body",
                            10,
                        )
                        packages.append({**row, **metrics})
                        print(f"{name}: {row['bytes']:,} bytes", flush=True)
                except (
                    ValueError,
                    OSError,
                    spiceypy.utils.exceptions.SpiceyError,
                ) as exc:
                    audit["failures"][slug] = str(exc)
                    print(f"{slug}: {exc}", file=sys.stderr, flush=True)
            write_index(args.out, packages, len(requested), "small-body")
            audit["package_count"] = len(packages)
            audit["status"] = "passed" if not audit["failures"] else "partial"
    finally:
        write_json(args.out / "audit.json", audit)
    return 0 if audit["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
