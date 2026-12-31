"""Command-line checks that are safe to run against source data."""

from __future__ import annotations

import argparse
from pathlib import Path

from howitdelays.config import CONFIG
from howitdelays.eda import run_eda_audit
from howitdelays.explain import run_shap_explanations
from howitdelays.features import run_feature_engineering
from howitdelays.ingest import run_ingestion
from howitdelays.modeling import run_model_training
from howitdelays.network import run_airport_network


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
        "--dataset-dir",
        type=Path,
        default=CONFIG.dataset_dir,
        help="source dataset directory (default: sibling ../Dataset)",
    )
    ingest_parser = subparsers.add_parser(
        "ingest", help="clean BTS, OurAirports, and Open-Meteo sources into Parquet"
    )
    ingest_parser.add_argument("--dataset-dir", type=Path, default=CONFIG.dataset_dir)

    feature_parser = subparsers.add_parser(
        "build-features", help="fuse Step 1 outputs into a leakage-audited modeling table"
    )
    feature_parser.add_argument(
        "--processed-dir", type=Path, default=CONFIG.project_root / "data" / "processed"
    )

    eda_parser = subparsers.add_parser(
        "audit-eda", help="summarize Step 2 data and run Step 3 quality audits"
    )
    eda_parser.add_argument(
        "--processed-dir",
        type=Path,
        default=CONFIG.project_root / "data" / "processed",
    )
    eda_parser.add_argument("--output-dir", type=Path, default=CONFIG.project_root / "outputs")

    model_parser = subparsers.add_parser(
        "train-models", help="compare Step 4 models and evaluate the selected model on test"
    )
    model_parser.add_argument(
        "--processed-dir", type=Path, default=CONFIG.project_root / "data" / "processed"
    )
    model_parser.add_argument("--output-dir", type=Path, default=CONFIG.project_root / "outputs")
    model_parser.add_argument(
        "--train-sample-rows",
        type=int,
        default=1_000_000,
        help="fixed-seed maximum training rows per model; use 0 for all training rows",
    )
    explain_parser = subparsers.add_parser(
        "explain-model", help="generate Step 5 SHAP global and local explanations"
    )
    explain_parser.add_argument(
        "--processed-dir", type=Path, default=CONFIG.project_root / "data" / "processed"
    )
    explain_parser.add_argument("--output-dir", type=Path, default=CONFIG.project_root / "outputs")
    explain_parser.add_argument(
        "--sample-rows",
        type=int,
        default=20_000,
        help="fixed-seed maximum number of test rows to explain",
    )
    explain_parser.add_argument(
        "--top-features", type=int, default=20, help="maximum features shown in each plot/case"
    )
    network_parser = subparsers.add_parser(
        "analyze-network", help="generate Step 6 airport-network metrics and resilience curves"
    )
    network_parser.add_argument(
        "--processed-dir", type=Path, default=CONFIG.project_root / "data" / "processed"
    )
    network_parser.add_argument("--output-dir", type=Path, default=CONFIG.project_root / "outputs")
    network_parser.add_argument("--random-repeats", type=int, default=100)
    network_parser.add_argument("--seed", type=int, default=CONFIG.random_seed)
    args = parser.parse_args()

    if args.command == "audit-eda":
        report = run_eda_audit(args.processed_dir, args.output_dir)
        print(f"Step 3 report: {args.output_dir / 'metrics' / 'step3_eda_audit.json'}")
        print(f"Eligible flights audited: {report['rows']:,}")
        print(f"Overall arrival delay rate: {report['overall_delay_rate_pct']:.4f}%")
        print(f"All Step 3 checks passed: {report['passed']}")
        return 0 if report["passed"] else 1

    if args.command == "train-models":
        report = run_model_training(args.processed_dir, args.output_dir, args.train_sample_rows)
        print(f"Step 4 report: {args.output_dir / 'metrics' / 'step4_model_report.json'}")
        print(f"Selected configuration: {report['selected_configuration']}")
        print(f"Test F1: {report['test_evaluation']['f1']:.4f}")
        print(f"Test PR-AUC: {report['test_evaluation']['pr_auc_average_precision']:.4f}")
        return 0
    if args.command == "analyze-network":
        report = run_airport_network(
            args.processed_dir, args.output_dir, args.random_repeats, args.seed
        )
        print(f"Step 6 report: {args.output_dir / 'metrics' / 'step6_network_report.json'}")
        print(f"Airports: {report['node_count']:,}; directed routes: {report['directed_edge_count']:,}")
        print(f"Random-removal repeats: {report['random_removal']['repeats']}")
        return 0
    if args.command == "explain-model":
        report = run_shap_explanations(
            args.processed_dir, args.output_dir, args.sample_rows, args.top_features
        )
        print(f"Selected configuration: {report['selected_configuration']}")
        print(f"Explained test rows: {report['sample_rows']:,}")
        print(f"Features: {report['feature_count']}; local cases: {report['case_count']}")
        print(f"Global importance: {report['global_csv']}")
        print(f"Case explanations: {report['cases_json']}")
        return 0
    if args.command == "build-features":
        report = run_feature_engineering(args.processed_dir)
        print(
            f"Step 2 report: {CONFIG.project_root / 'outputs' / 'metrics' / 'step2_fusion_report.json'}"
        )
        print(f"Eligible flights: {report['eligible_rows_written']:,}")
        print(f"Weather match rate: {report['weather_match_rate']:.6%}")
        print(f"Weather unmatched rows: {report['weather_unmatched_rows']:,}")
        print(f"Leakage blacklist intersection: {report['leakage_blacklist_intersection']}")
        return 0 if not report["leakage_blacklist_intersection"] else 1

    if args.command == "ingest":
        report = run_ingestion(args.dataset_dir)
        print(
            f"Step 1 report: {CONFIG.project_root / 'outputs' / 'metrics' / 'step1_ingest_report.json'}"
        )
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
