"""Generate reproducible global and local SHAP explanations for Step 4's selected model."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from howitdelays.config import CONFIG
from howitdelays.modeling import CATEGORICAL, TARGET, _load_split


def _positive_class_shap_values(values: np.ndarray) -> np.ndarray:
    """Return a 2-D explanation matrix for the positive class."""
    result = np.asarray(values)
    if result.ndim == 3:
        if result.shape[-1] != 2:
            raise ValueError(f"Expected a binary-class SHAP array, got shape {result.shape}")
        result = result[:, :, 1]
    if result.ndim != 2:
        raise ValueError(f"Expected a 2-D SHAP matrix, got shape {result.shape}")
    return result


def _select_case_indices(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, int]:
    """Select distinct high-risk, low-risk, and threshold-near examples."""
    labels = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(probabilities, dtype=float)
    if labels.ndim != 1 or scores.shape != labels.shape or len(labels) == 0:
        raise ValueError("Labels and probabilities must be non-empty one-dimensional arrays")
    delayed = np.flatnonzero(labels == 1)
    on_time = np.flatnonzero(labels == 0)
    if len(delayed) == 0 or len(on_time) == 0:
        raise ValueError("The explanation sample must contain both target classes")

    cases: dict[str, int] = {
        "high_risk_delay": int(delayed[np.argmax(scores[delayed])]),
        "low_risk_on_time": int(on_time[np.argmin(scores[on_time])]),
    }
    candidates = np.argsort(np.abs(scores - threshold))
    for index in candidates:
        if int(index) not in cases.values():
            cases["near_threshold"] = int(index)
            break
    return cases


def _json_value(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return str(value) if not isinstance(value, (str, int, bool)) else value


def _restore_categorical_dtypes(model: Any, features: pd.DataFrame, columns: list[str]) -> None:
    categories = model.booster_.pandas_categorical
    categorical_columns = [column for column in CATEGORICAL if column in columns]
    for index, column in enumerate(categorical_columns):
        features[column] = pd.Categorical(features[column], categories=categories[index])


def _select_font() -> None:
    from matplotlib import font_manager

    for font_name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei"):
        try:
            font_manager.findfont(font_name, fallback_to_default=False)
        except ValueError:
            continue
        plt.rcParams["font.family"] = [font_name]
        return


def run_shap_explanations(
    processed_dir: Path | None = None,
    output_dir: Path | None = None,
    sample_rows: int = 20_000,
    top_features: int = 20,
) -> dict[str, Any]:
    """Explain a fixed-seed test sample without retraining or changing Step 4 selection."""
    if sample_rows < 3:
        raise ValueError("sample_rows must be at least 3 to select representative cases")
    if top_features < 1:
        raise ValueError("top_features must be positive")
    processed_dir = (processed_dir or CONFIG.project_root / "data" / "processed").resolve()
    output_dir = (output_dir or CONFIG.project_root / "outputs").resolve()
    metrics_dir = output_dir / "metrics"
    figures_dir = output_dir / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    report_path = metrics_dir / "step4_model_report.json"
    manifest_path = metrics_dir / "feature_cols.json"
    model_path = processed_dir / "flights_model.parquet"
    if not report_path.is_file() or not manifest_path.is_file() or not model_path.is_file():
        raise FileNotFoundError("Step 2 data and Step 4 report/feature manifest are required")
    step4 = json.loads(report_path.read_text(encoding="utf-8-sig"))
    selected_name = step4["selected_configuration"]
    feature_manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if selected_name not in feature_manifest:
        raise ValueError(f"Selected model {selected_name!r} is missing from feature_cols.json")
    features = feature_manifest[selected_name]
    if step4.get("selected_feature_columns") and step4["selected_feature_columns"] != features:
        raise ValueError("Step 4 report and feature manifest have different feature order")
    saved_model_path = CONFIG.project_root / "artifacts" / "models" / f"{selected_name}.joblib"
    if not saved_model_path.is_file():
        raise FileNotFoundError(f"Selected Step 4 model not found: {saved_model_path}")
    model = joblib.load(saved_model_path)
    if not hasattr(model, "booster_"):
        raise TypeError("Step 5 currently requires the selected Step 4 LightGBM model")
    model_features = list(model.feature_name_)
    if model_features != features:
        raise ValueError("Saved model feature order does not match feature_cols.json")

    sample = _load_split(model_path, features, "test", sample_rows=sample_rows)
    if sample.empty:
        raise ValueError("No test rows were loaded for SHAP")
    x_sample = sample[features].copy()
    _restore_categorical_dtypes(model, x_sample, features)
    y_true = sample[TARGET].to_numpy(dtype=np.int8)
    probabilities = model.predict_proba(x_sample)[:, 1]
    selected_validation = next(
        (
            row
            for row in step4["validation_comparison"]
            if row["configuration"] == selected_name
        ),
        None,
    )
    if selected_validation is None:
        raise ValueError("Selected model is missing from Step 4 validation comparison")
    threshold = float(selected_validation["validation_metrics"]["threshold"])
    test_threshold = float(step4["test_evaluation"]["threshold"])
    if not math.isclose(threshold, test_threshold, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Step 4 test evaluation threshold differs from validation-selected threshold")

    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    explanation = explainer(x_sample, check_additivity=True)
    values = _positive_class_shap_values(explanation.values)
    if values.shape != (len(sample), len(features)):
        raise ValueError(
            f"SHAP shape {values.shape} does not match sample/features "
            f"({len(sample)}, {len(features)})"
        )
    mean_abs = np.abs(values).mean(axis=0)
    mean_signed = values.mean(axis=0)
    global_table = pd.DataFrame(
        {
            "feature": features,
            "mean_abs_shap": mean_abs,
            "mean_shap": mean_signed,
            "sample_rows": len(sample),
            "shap_output": "raw_log_odds",
        }
    ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    global_table.to_csv(metrics_dir / "shap_global.csv", index=False, encoding="utf-8-sig")

    _select_font()
    shap.plots.beeswarm(explanation, max_display=min(top_features, len(features)), show=False)
    plt.gcf().set_size_inches(11, 8)
    plt.title(f"SHAP summary - {selected_name} - test sample n={len(sample):,}")
    plt.savefig(figures_dir / "shap_summary_beeswarm.png", dpi=180, bbox_inches="tight")
    plt.close(plt.gcf())
    shap.plots.bar(explanation, max_display=min(top_features, len(features)), show=False)
    plt.gcf().set_size_inches(10, 8)
    plt.title(f"Mean absolute SHAP value - {selected_name}")
    plt.savefig(figures_dir / "shap_global_bar.png", dpi=180, bbox_inches="tight")
    plt.close(plt.gcf())

    cases: list[dict[str, Any]] = []
    selected_cases = _select_case_indices(y_true, probabilities, threshold)
    expected = np.asarray(explainer.expected_value)
    base_value = float(expected[-1] if expected.ndim else expected)
    for case_name, row_index in selected_cases.items():
        row = sample.iloc[row_index]
        case_explanation = shap.Explanation(
            values=values[row_index],
            base_values=base_value,
            data=x_sample.iloc[row_index].to_numpy(dtype=object),
            feature_names=features,
        )
        shap.plots.waterfall(case_explanation, max_display=min(top_features, len(features)), show=False)
        plt.gcf().set_size_inches(11, 8)
        plt.title(f"{case_name.replace('_', ' ').title()} - {selected_name}")
        figure_name = f"shap_local_{case_name}.png"
        plt.savefig(figures_dir / figure_name, dpi=180, bbox_inches="tight")
        plt.close(plt.gcf())
        case = {
            "case_type": case_name,
            "sample_index": row_index,
            "actual_label": int(y_true[row_index]),
            "predicted_delay_probability": float(probabilities[row_index]),
            "validation_selected_threshold": threshold,
            "predicted_label": int(probabilities[row_index] >= threshold),
            "base_value_raw_log_odds": base_value,
            "shap_sum_raw_log_odds": float(base_value + values[row_index].sum()),
            "flight_date": _json_value(row.get("flight_date")),
            "features": {name: _json_value(row[name]) for name in features},
            "top_contributions": [
                {
                    "feature": features[index],
                    "feature_value": _json_value(row[features[index]]),
                    "shap_value_raw_log_odds": float(values[row_index, index]),
                }
                for index in np.argsort(np.abs(values[row_index]))[::-1][:top_features]
            ],
            "figure": figure_name,
        }
        cases.append(case)

    model_sha256 = hashlib.sha256(saved_model_path.read_bytes()).hexdigest()
    result = {
        "schema_version": 1,
        "selected_configuration": selected_name,
        "model_file": saved_model_path.name,
        "model_sha256": model_sha256,
        "shap_version": shap.__version__,
        "feature_count": len(features),
        "feature_order": features,
        "explained_split": "test",
        "sample_rows": len(sample),
        "sample_method": "DuckDB ORDER BY hash of stable flight keys, fixed seed from CONFIG.random_seed",
        "random_seed": CONFIG.random_seed,
        "threshold_from_step4_validation": threshold,
        "shap_output_scale": "raw log-odds for the positive class",
        "cases": cases,
    }
    (metrics_dir / "shap_cases.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return {
        "selected_configuration": selected_name,
        "sample_rows": len(sample),
        "feature_count": len(features),
        "case_count": len(cases),
        "global_csv": str(metrics_dir / "shap_global.csv"),
        "cases_json": str(metrics_dir / "shap_cases.json"),
    }
