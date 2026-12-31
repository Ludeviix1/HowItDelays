"""Command-line checks that are safe to run against source data."""

from __future__ import annotations

import argparse
from pathlib import Path

from howitdelays.config import CONFIG
from howitdelays.ingest import run_ingestion


def inspect_dataset(dataset_dir: Path) -> tuple[bool, list[str]]:
    """Check required source directories without reading or changing their contents."""
    lines = [f"Dataset directory: {dataset_dir}"]
    if not dataset_dir.is_dir():
        lines.append("ERROR: dataset directory does not exist.")
        return False, lines

    missing: list[str] = []
    for name in CONFIG.required_dataset_directories:
        source_path = dataset_dir / name
        if source_path.is_dir():
            lines.append(f"OK: {name}/")
        else:
            lines.append(f"MISSING: {name}/")
            missing.append(name)

    if missing:
        lines.append("ERROR: one or more required source directories are missing.")
        return False, lines

    lines.append("OK: all required source directories are present. Source files were not modified.")
    return True, lines


def main() -> int:
    parser = argparse.ArgumentParser(prog="howitdelays")
    subparsers = parser.add_subparsers(dest="command", required=True)
    check_parser = subparsers.add_parser(
        "check-data", help="check expected source folders without modifying source data"
    )
    check_parser.add_argument(
        "--dataset-dir", type=Path, default=CONFIG.dataset_dir,
        help="source dataset directory (default: sibling ../Dataset)",
    )
    ingest_parser = subparsers.add_parser(
        "ingest", help="clean BTS, OurAirports, and Open-Meteo sources into Parquet"
    )
    ingest_parser.add_argument("--dataset-dir", type=Path, default=CONFIG.dataset_dir)

    args = parser.parse_args()

    if args.command == "ingest":
        report = run_ingestion(args.dataset_dir)
        print(f"Step 1 report: {CONFIG.project_root / 'outputs' / 'metrics' / 'step1_ingest_report.json'}")
        print(f"BTS rows: {report['bts']['rows']:,}")
        print(f"Airports: {report['airports']['canonical_airports']:,}")
        print(f"Weather rows: {report['weather']['rows']:,}")
        errors = sum(
            item.get("status") == "error"
            for section_name in ("bts", "weather")
            for item in report[section_name]["files"]
        )
        return 1 if errors else 0

    if args.command == "check-data":
        success, lines = inspect_dataset(args.dataset_dir.expanduser().resolve())
        print("\n".join(lines))
        return 0 if success else 1

    parser.error(f"unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())