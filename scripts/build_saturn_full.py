"""Backward-compatible entry point for the full-coverage Saturn build."""

from build_satellite_system import main

if __name__ == "__main__":
    raise SystemExit(main())
