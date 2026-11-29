"""Inspect a source kernel and optionally verify coverage for a catalogue."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from evm.ephemeris import SPKSource


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evm.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser(
        "inspect", help="Report the SPK hash and segment inventory"
    )
    inspect.add_argument("kernel", type=Path)
    inspect.add_argument("--catalogue", type=Path)
    inspect.add_argument(
        "--coverage", metavar=("START_ET", "END_ET"), type=float, nargs=2
    )
    args = parser.parse_args()
    if (args.catalogue is None) != (args.coverage is None):
        parser.error("--catalogue and --coverage must be supplied together")

    try:
        with SPKSource(args.kernel) as source:
            report: dict[str, object] = {
                "kernel": source.path.name,
                "sha256": source.sha256(),
                "segments": [asdict(segment) for segment in source.segments],
            }
            if args.catalogue is not None:
                catalogue = json.loads(args.catalogue.read_text(encoding="utf-8"))
                start, end = args.coverage
                for body in catalogue["bodies"]:
                    target = body["body_id"]
                    for reference in {0, body["reference_id"]}:
                        source.require_coverage(target, reference, start, end)
                report["verified_coverage"] = {
                    "catalogue": args.catalogue.name,
                    "valid_et_s": [start, end],
                    "targets": len(catalogue["bodies"]),
                }
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
