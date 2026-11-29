"""Build individually downloadable archives from a combined ephemeris."""

import json
import re
from collections.abc import Iterable, Mapping
from hashlib import file_digest
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from evm.runtime.segmented import FILE_EXTENSION, SegmentedEphemeris


def write_zip(
    path: Path, manifest: Mapping[str, object], payloads: Iterable[tuple[str, bytes]]
) -> None:
    """Write a deterministic ephemeris archive with fixed member timestamps."""
    with ZipFile(path, mode="w") as archive:
        entries = [
            (
                "manifest.json",
                json.dumps(manifest, sort_keys=True, allow_nan=False).encode(),
            )
        ]
        for name, payload in chain(entries, payloads):
            entry = ZipInfo(name)
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, payload)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "target"


def split_archive(source: Path, destination: Path) -> dict[str, object]:
    """Emit one self-contained ZIP per target and a searchable collection index."""
    if destination.exists():
        raise FileExistsError(f"Package destination already exists: {destination}")
    combined = SegmentedEphemeris.from_file(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        ZipFile(source) as original,
        TemporaryDirectory(dir=destination.parent, prefix=".evm-packages-") as scratch,
    ):
        manifest = json.loads(original.read("manifest.json"))
        rows = {row["body_id"]: row for row in manifest["targets"]}
        payloads = {target: original.read(row["file"]) for target, row in rows.items()}
        staging = Path(scratch) / "packages"
        staging.mkdir()
        packages = []
        dataset = _slug(source.stem.removesuffix("-epicycles"))
        contents = [
            "# Ephemeris packages",
            "",
            f"Coverage in TDB seconds since J2000 is {combined.valid_et_s[0]:g} "
            f"through {combined.valid_et_s[1]:g}.",
            "",
            "| NAIF ID | Primary target | Included reference models | Archive |",
            "| ---: | --- | --- | --- |",
        ]
        for target, primary in sorted(rows.items()):
            chain = [target]
            while rows[chain[-1]]["reference_id"] != 0:
                chain.append(rows[chain[-1]]["reference_id"])

            name = str(primary["name"])
            identifier = f"{target}-{_slug(name)}"
            folder = staging / identifier
            folder.mkdir()
            path = folder / f"{dataset}-{identifier}{FILE_EXTENSION}"
            members = [{**rows[body], "file": f"targets/{body}.evs"} for body in chain]
            write_zip(
                path,
                {**manifest, "primary_body_id": target, "targets": members},
                ((row["file"], payloads[row["body_id"]]) for row in members),
            )
            package = SegmentedEphemeris.from_file(path)
            for epoch in combined.valid_et_s:
                if package.state(target, epoch) != combined.state(target, epoch):
                    raise ValueError(
                        f"Package resolved state differs for NAIF {target}"
                    )

            included = [
                {
                    key: row[key]
                    for key in ("body_id", "name", "reference_id", "target_kind")
                }
                for row in members
            ]
            relative = path.relative_to(staging).as_posix()
            packages.append(
                {
                    "primary": included[0],
                    "contains": included,
                    "file": relative,
                    "bytes": path.stat().st_size,
                    "sha256": _digest(path),
                }
            )
            references = ", ".join(str(row["name"]) for row in included[1:]) or "—"
            label = name.replace("|", "\\|").replace("\n", " ")
            references = references.replace("|", "\\|").replace("\n", " ")
            contents.append(
                f"| {target} | {label} | {references} | [EVM package]({relative}) |"
            )

        index: dict[str, object] = {
            "format": "evm-package-index-v1",
            "archive_format": manifest["format"],
            "file_extension": FILE_EXTENSION,
            "frame": manifest["frame"],
            "time_scale": manifest["time_scale"],
            "valid_et_s": manifest["valid_et_s"],
            "source": manifest.get("source"),
            "packages": packages,
        }
        (staging / "index.json").write_text(
            json.dumps(index, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (staging / "README.md").write_text("\n".join(contents) + "\n", encoding="utf-8")
        staging.rename(destination)
        return index
