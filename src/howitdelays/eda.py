"""Exploratory summaries and quality audits for the Step 2 modeling table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq
from matplotlib import font_manager

from howitdelays.config import CONFIG


def _quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _configure_chinese_font() -> str | None:
    installed = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"):
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    plt.rcParams["axes.unicode_minus"] = False
    return None


def run_eda_audit(
    processed_dir: Path | None = None, output_dir: Path | None = None
) -> dict[str, Any]:
    """Write EDA CSV/JSON summaries and a Chinese overview figure using DuckDB."""
    processed_dir = (processed_dir or CONFIG.project_root / "data" / "processed").resolve()
    output_dir = (output_dir or CONFIG.project_root / "outputs").resolve()
    model_path = processed_dir / "flights_model.parquet"
    if not model_path.is_file():
        raise FileNotFoundError(f"Step 2 modeling table not found: {model_path}")
    columns = pq.ParquetFile(model_path).schema_arrow.names
    required = {
        "flight_date",
        "airline",
        "origin_iata",
        "dest_iata",
        "planned_month",
        "planned_departure_weekday_local",
        "planned_departure_hour_local",
        "label_arr_del15",
        "split",
        "scheduled_elapsed_minutes",
        "distance_miles",
        "prediction_time_utc",
        "scheduled_departure_utc",
        "wx_precipitation_sum_3h",
    }
    absent = sorted(required - set(columns))
    if absent:
        raise ValueError(f"Model table is missing required columns: {absent}")

    conn = duckdb.connect(":memory:")
    conn.execute("SET threads TO 4")
    conn.execute("SET memory_limit='2GB'")
    conn.execute("SET preserve_insertion_order=false")
    parquet_literal = str(model_path).replace("'", "''").replace("\\", "/")
    conn.execute(f"CREATE VIEW flights AS SELECT * FROM read_parquet('{parquet_literal}')")
    groups = []
    dimensions = {
        "month": "CAST(planned_month AS VARCHAR)",
        "weekday": "CAST(planned_departure_weekday_local AS VARCHAR)",
        "departure_hour_local": "CAST(planned_departure_hour_local AS VARCHAR)",
        "airline": "airline",
        "origin_airport": "origin_iata",
        "destination_airport": "dest_iata",
        "split": "split",
    }
    for group_name, expression in dimensions.items():
        groups.append(
            conn.execute(
                f"SELECT ? AS group_type, {expression} AS category, COUNT(*) AS sample_count, "
                "SUM(label_arr_del15) AS delayed_count, 100.0 * AVG(label_arr_del15) AS delay_rate_pct "
                f"FROM flights GROUP BY {expression} ORDER BY sample_count DESC, category",
                [group_name],
            ).fetchdf()
        )
    weather = conn.execute("""
        SELECT CASE WHEN wx_precipitation_sum_3h IS NULL THEN '缺失'
          WHEN wx_precipitation_sum_3h <= 0 THEN '无降水'
          WHEN wx_precipitation_sum_3h <= 2.5 THEN '轻微降水（0-2.5 mm）'
          WHEN wx_precipitation_sum_3h <= 10 THEN '中等降水（2.5-10 mm）'
          ELSE '较强降水（>10 mm）' END AS category,
          COUNT(*) AS sample_count, SUM(label_arr_del15) AS delayed_count,
          100.0 * AVG(label_arr_del15) AS delay_rate_pct
        FROM flights GROUP BY 1 ORDER BY CASE category WHEN '缺失' THEN 0 WHEN '无降水' THEN 1 WHEN '轻微降水（0-2.5 mm）' THEN 2 WHEN '中等降水（2.5-10 mm）' THEN 3 ELSE 4 END
    """).fetchdf()
    weather.insert(0, "group_type", "weather_precipitation_3h")
    groups.append(weather)
    summary = pd.concat(groups, ignore_index=True)
    summary["sample_count"] = summary["sample_count"].astype("int64")
    summary["delayed_count"] = summary["delayed_count"].astype("int64")
    summary["delay_rate_pct"] = summary["delay_rate_pct"].round(4)

    null_terms = ", ".join(
        f"COUNT(*) FILTER (WHERE {_quote_identifier(c)} IS NULL) AS {_quote_identifier(c)}"
        for c in columns
    )
    null_row = conn.execute(f"SELECT COUNT(*) AS n, {null_terms} FROM flights").fetchone()
    total_rows = int(null_row[0])
    missingness = pd.DataFrame(
        [
            {
                "column": col,
                "missing_count": int(count),
                "missing_rate_pct": round(100 * int(count) / total_rows, 6),
            }
            for col, count in zip(columns, null_row[1:])
        ]
    ).sort_values(["missing_count", "column"], ascending=[False, True])
    metrics = (
        conn.execute("""
      SELECT COUNT(*) AS rows, COUNT(DISTINCT flight_date) AS distinct_dates,
        MIN(flight_date) AS min_date, MAX(flight_date) AS max_date,
        SUM(CASE WHEN label_arr_del15 NOT IN (0,1) OR label_arr_del15 IS NULL THEN 1 ELSE 0 END) AS invalid_labels,
        SUM(CASE WHEN split IS NULL OR split NOT IN ('train','validation','test') THEN 1 ELSE 0 END) AS invalid_split,
        SUM(CASE WHEN scheduled_elapsed_minutes IS NULL THEN 1 ELSE 0 END) AS missing_duration,
        SUM(CASE WHEN distance_miles IS NULL THEN 1 ELSE 0 END) AS missing_distance,
        SUM(CASE WHEN prediction_time_utc >= scheduled_departure_utc THEN 1 ELSE 0 END) AS invalid_prediction_time,
        SUM(CASE WHEN airline IS NULL OR origin_iata IS NULL OR dest_iata IS NULL THEN 1 ELSE 0 END) AS missing_core_categories
      FROM flights
    """)
        .fetchdf()
        .iloc[0]
        .to_dict()
    )
    metrics = {k: (str(v) if k in ("min_date", "max_date") else int(v)) for k, v in metrics.items()}
    labels = conn.execute(
        "SELECT split, label_arr_del15, COUNT(*) AS rows FROM flights GROUP BY split, label_arr_del15 ORDER BY split, label_arr_del15"
    ).fetchdf()
    split_counts = conn.execute(
        "SELECT split, COUNT(*) AS rows, MIN(flight_date) AS min_date, MAX(flight_date) AS max_date FROM flights GROUP BY split ORDER BY split"
    ).fetchdf()
    split_audit = []
    for name, bounds in CONFIG.splits:
        found = split_counts[split_counts["split"] == name]
        expected = {"start": bounds.start.isoformat(), "end": bounds.end.isoformat()}
        actual = (
            {"rows": 0, "start": None, "end": None}
            if found.empty
            else {
                "rows": int(found.iloc[0]["rows"]),
                "start": str(found.iloc[0]["min_date"]),
                "end": str(found.iloc[0]["max_date"]),
            }
        )
        split_audit.append(
            {
                "split": name,
                "expected": expected,
                "observed": actual,
                "passed": actual["rows"] > 0
                and actual["start"] >= expected["start"]
                and actual["end"] <= expected["end"],
            }
        )
    split_audit.append(
        {
            "check": "split date ranges do not overlap",
            "passed": all(
                CONFIG.splits[i][1].end < CONFIG.splits[i + 1][1].start
                for i in range(len(CONFIG.splits) - 1)
            ),
        }
    )

    metrics_dir, figures_dir = output_dir / "metrics", output_dir / "figures"
    step2_path, step1_path = (
        metrics_dir / "step2_fusion_report.json",
        metrics_dir / "step1_ingest_report.json",
    )
    step2 = json.loads(step2_path.read_text(encoding="utf-8")) if step2_path.exists() else {}
    step1 = json.loads(step1_path.read_text(encoding="utf-8")) if step1_path.exists() else {}
    exclusions = step2.get("excluded", {})
    source_rows = int(step2.get("source_rows_read", 0))
    excluded_total = sum(map(int, exclusions.values()))
    split_actual = {str(r["split"]): int(r["rows"]) for _, r in split_counts.iterrows()}
    split_expected = {str(k): int(v) for k, v in step2.get("split_rows", {}).items()}
    label_match = all(
        int(r["rows"])
        == int(
            step2.get("label_counts_by_split", {})
            .get(str(r["split"]), {})
            .get(str(int(r["label_arr_del15"])), -1)
        )
        for _, r in labels.iterrows()
    )
    count_audit = {
        "step1_bts_rows": int(step1.get("bts", {}).get("rows", 0)),
        "step2_source_rows": source_rows,
        "step2_eligible_rows": total_rows,
        "step2_excluded_by_reason": exclusions,
        "step2_excluded_total": excluded_total,
        "source_equals_eligible_plus_excluded": source_rows == total_rows + excluded_total,
        "model_table_rows_match_step2": total_rows == int(step2.get("eligible_rows_written", -1)),
        "model_split_counts_match_step2": split_actual == split_expected,
        "label_counts_match_step2": label_match,
    }
    leakage = step2.get("leakage_blacklist_intersection", [])
    checks = {
        "row_count_reconciliation": all(
            count_audit[k]
            for k in (
                "source_equals_eligible_plus_excluded",
                "model_table_rows_match_step2",
                "model_split_counts_match_step2",
                "label_counts_match_step2",
            )
        ),
        "labels_are_binary": metrics["invalid_labels"] == 0,
        "splits_are_valid": metrics["invalid_split"] == 0,
        "split_dates_match_config": all(a["passed"] for a in split_audit),
        "prediction_time_precedes_departure": metrics["invalid_prediction_time"] == 0,
        "feature_leakage_blacklist_clear": not leakage,
    }
    report = {
        "step": "Step 3 EDA and quality audit",
        "input": str(model_path),
        "rows": total_rows,
        "date_range": {"start": metrics["min_date"], "end": metrics["max_date"]},
        "overall_delay_rate_pct": round(
            float(conn.execute("SELECT 100.0 * AVG(label_arr_del15) FROM flights").fetchone()[0]), 4
        ),
        "dimensions": dict(
            zip(
                (
                    "airlines",
                    "origin_airports",
                    "destination_airports",
                    "months",
                    "weekdays",
                    "departure_hours",
                ),
                map(
                    int,
                    conn.execute(
                        "SELECT COUNT(DISTINCT airline), COUNT(DISTINCT origin_iata), COUNT(DISTINCT dest_iata), COUNT(DISTINCT planned_month), COUNT(DISTINCT planned_departure_weekday_local), COUNT(DISTINCT planned_departure_hour_local) FROM flights"
                    ).fetchone(),
                ),
            )
        ),
        "metrics": metrics,
        "label_counts_by_split": labels.to_dict(orient="records"),
        "split_audit": split_audit,
        "sample_count_audit": count_audit,
        "exclusion_counts_from_step2": exclusions,
        "airport_coverage": {
            "origin_match_rate": step2.get("airport_origin_match_rate"),
            "destination_match_rate": step2.get("airport_destination_match_rate"),
        },
        "weather": {
            "match_rate": step2.get("weather_match_rate"),
            "unmatched_rows": step2.get("weather_unmatched_rows"),
            "comparison": "3-hour origin precipitation groups; descriptive association only.",
        },
        "leakage_audit": {"blacklist_intersection": leakage, "passed": not leakage},
        "value_distributions": conn.execute(
            "SELECT 'scheduled_elapsed_minutes' AS column, MIN(scheduled_elapsed_minutes) AS min, quantile_cont(scheduled_elapsed_minutes, 0.01) AS p01, quantile_cont(scheduled_elapsed_minutes, 0.5) AS median, quantile_cont(scheduled_elapsed_minutes, 0.99) AS p99, MAX(scheduled_elapsed_minutes) AS max FROM flights UNION ALL SELECT 'distance_miles', MIN(distance_miles), quantile_cont(distance_miles, 0.01), quantile_cont(distance_miles, 0.5), quantile_cont(distance_miles, 0.99), MAX(distance_miles) FROM flights"
        )
        .fetchdf()
        .to_dict(orient="records"),
        "checks": checks,
        "passed": all(checks.values()),
        "caveats": [
            "取消与备降航班在 Step 2 已排除，数量从 Step 2 报告回溯。",
            "天气分组只作描述性比较，不能解释为因果关系。",
            "历史天气观测不等同于预测时点可获得的天气预报。",
        ],
    }

    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(metrics_dir / "step3_eda_summary.csv", index=False, encoding="utf-8-sig")
    missingness.to_csv(metrics_dir / "step3_missingness.csv", index=False, encoding="utf-8-sig")
    font_name = _configure_chinese_font()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    month = summary[summary.group_type == "month"].copy()
    month["category"] = pd.to_numeric(month.category)
    month = month.sort_values("category")
    axes[0, 0].bar(month.category, month.delay_rate_pct, color="#3977a8")
    axes[0, 0].set(title="月度到达延误率", xlabel="月份", ylabel="延误率（%）", xticks=range(1, 13))
    hour = summary[summary.group_type == "departure_hour_local"].copy()
    hour["category"] = pd.to_numeric(hour.category)
    hour = hour.sort_values("category")
    axes[0, 1].plot(hour.category, hour.delay_rate_pct, marker="o", color="#d06b35")
    axes[0, 1].set(
        title="计划出发本地时段延误率",
        xlabel="计划出发小时（当地时间）",
        ylabel="延误率（%）",
        xticks=range(0, 24, 2),
    )
    axes[1, 0].barh(weather.category, weather.delay_rate_pct, color="#508b68")
    axes[1, 0].set(
        title="出发机场近 3 小时降水分组", xlabel="到达延误率（%）", ylabel="降水量（mm）"
    )
    split_rates = [
        float(
            labels[(labels.split == n) & (labels.label_arr_del15 == 1)]["rows"].sum()
            / labels[labels.split == n]["rows"].sum()
            * 100
        )
        for n in ("train", "validation", "test")
    ]
    axes[1, 1].bar(
        ["Train", "Validation", "Test"], split_rates, color=["#6d8eb3", "#d7a44b", "#a76565"]
    )
    axes[1, 1].set(title="固定日期切分的标签分布", xlabel="数据集", ylabel="到达延误率（%）")
    fig.suptitle("HowItDelays 探索性分析与质量审计", fontsize=16)
    fig.savefig(figures_dir / "step3_eda_overview.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    report["figure_font"] = font_name or "matplotlib default; Chinese font may be unavailable"
    (metrics_dir / "step3_eda_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    conn.close()
    if not report["passed"]:
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"Step 3 audit failed: {failed}")
    return report
