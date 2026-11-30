"""Split a validated EVM package into standalone date ranges without refitting."""

import argparse
import json
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import spiceypy
from build_ephemeris import sha256_file, write_json
from full_state_benchmark import cspice_states

from evm.runtime.segmented import ENTRY, FORMAT, HEADER, SegmentedEphemeris
from evm.serialization.packages import write_zip

CHUNK_BYTES = 80_000_000
FILE_LIMIT = 100_000_000


def read_chunks(stream, digest):
    header = stream.read(HEADER.size)
    digest.update(header)
    magic, count, start = HEADER.unpack(header)
    if magic != b"EVS1" or not count:
        raise ValueError("Invalid segmented Fourier header")
    first, left, entries, size = start, start, [], HEADER.size
    for _ in range(count):
        header = stream.read(ENTRY.size)
        right, length = ENTRY.unpack(header)
        payload = stream.read(length)
        if len(payload) != length or not left < right:
            raise ValueError("Invalid Fourier segment")
        entry = header + payload
        digest.update(entry)
        if entries and size + ENTRY.size + length > CHUNK_BYTES:
            yield (
                first,
                left,
                HEADER.pack(magic, len(entries), first) + b"".join(entries),
            )
            first, entries, size = left, [], HEADER.size
        entries.append(entry)
        size += ENTRY.size + length
        left = right
    if stream.read(1):
        raise ValueError("Unexpected bytes after the final Fourier segment")
    yield first, left, HEADER.pack(magic, len(entries), first) + b"".join(entries)


def partition(source, staging):
    results = []
    with ZipFile(source) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest["format"] != FORMAT:
            raise ValueError("Expected a segmented EVM archive")
        target = manifest["primary_body_id"]
        row = next(item for item in manifest["targets"] if item["body_id"] == target)
        primary = row["file"]
        references = {
            item["file"]: archive.read(item["file"])
            for item in manifest["targets"]
            if item["file"] != primary
        }
        digest = sha256()
        with archive.open(primary) as stream:
            for part, (start, stop, bundle) in enumerate(
                read_chunks(stream, digest), 1
            ):
                child = deepcopy(manifest)
                child["valid_et_s"] = [start, stop]
                child_row = next(
                    item for item in child["targets"] if item["body_id"] == target
                )
                child_row.update(bytes=len(bundle), sha256=sha256(bundle).hexdigest())
                payloads = {**references, primary: bundle}
                path = staging / f"{source.stem}-part-{part:02d}.evm"
                write_zip(
                    path,
                    child,
                    (
                        (item["file"], payloads[item["file"]])
                        for item in child["targets"]
                    ),
                )
                if path.stat().st_size >= FILE_LIMIT:
                    raise ValueError(f"{path.name} exceeds the download size limit")
                model = SegmentedEphemeris.from_file(path)
                epochs = np.linspace(start, stop, 128)
                actual = np.array(
                    [model.state(target, float(et)).position_km for et in epochs]
                )
                exact = cspice_states(target, 0, epochs)[:, :3]
                maximum = float(np.linalg.norm(actual - exact, axis=1).max())
                if maximum > 1:
                    raise ValueError(f"{path.name} resolved sample exceeds 1 km")
                results.append(
                    {
                        "file": path.name,
                        "part": part,
                        "valid_et_s": [start, stop],
                        "coverage_tdb": [spiceypy.etcal(et) for et in (start, stop)],
                        "resolved_sampled_max_m": 1000 * maximum,
                        "bytes": path.stat().st_size,
                        "sha256": sha256_file(path),
                    }
                )
                print(f"{path.name}: {path.stat().st_size:,} bytes", flush=True)
        if digest.hexdigest() != row["sha256"]:
            raise ValueError("Primary payload integrity check failed")
        if [results[0]["valid_et_s"][0], results[-1]["valid_et_s"][1]] != manifest[
            "valid_et_s"
        ]:
            raise ValueError("Partition coverage differs from the package manifest")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--kernel", action="append", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".evm-parts-") as scratch:
        staging = Path(scratch) / "result"
        staging.mkdir()
        with ExitStack() as stack:
            for kernel in args.kernel:
                filename = str(kernel.resolve())
                spiceypy.furnsh(filename)
                stack.callback(spiceypy.unload, filename)
            parts = partition(args.source, staging)
        write_json(staging / "parts.json", parts)
        staging.rename(args.out)


if __name__ == "__main__":
    main()
