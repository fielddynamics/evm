"""Organize an existing EVM archive into individual target downloads."""

import argparse
from pathlib import Path

from evm.serialization.packages import split_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    split_archive(args.archive, args.out)
    print(args.out / "index.json")


if __name__ == "__main__":
    main()
