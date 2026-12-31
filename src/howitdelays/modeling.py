"""Train reproducible Step 4 models and evaluate the selected model once on test."""

from __future__ import annotations

import gc
import json
import warnings
from pathlib import Path
from typing import Any

import duckdb
import joblib
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from matplotlib import font_manager
from matplotlib import pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from howitdelays.config import CONFIG

TARGET = "label_arr_del15"
CATEGORICAL = (
    "airline",
    "origin_iata",
    "dest_iata",
    "origin_airport_type",
    "origin_timezone",
    "dest_airport_type",
    "dest_timezone",
)
E1_FEATURES = (
    "airline",
    "origin_iata",
    "dest_iata",
    "scheduled_elapsed_minutes",
    "distance_miles",
    "planned_departure_hour_local",
    "planned_departure_weekday_local",
    "planned_month",
    "planned_weekend",
    "departure_hour_sin",
    "departure_hour_cos",
    "planned_arrival_hour_local",
    "arriving_hour_utc",
)


def _feature_groups(feature_columns: list[str]) -> dict[str, list[str]]:
    e1 = [name for name in E1_FEATURES if name in feature_columns]
    e2 = [
        name
        for name in feature_columns
        if name.startswith(("origin_", "dest_"))
        and name not in {"origin_iata", "dest_iata"}
        and not name.startswith("wx_")
    ]
    e3 = [name for name in feature_columns if name.startswith("wx_")]
    groups = {"E1_schedule": e1, "E2_airport": e1 + e2, "E3_weather": e1 + e2 + e3}
    if set(groups["E3_weather"]) != set(feature_columns):
        missing = sorted(set(feature_columns) - set(groups["E3_weather"]))
        extra = sorted(set(groups["E3_weather"]) - set(feature_columns))
        raise ValueError(
            f"Feature groups do not cover feature dictionary. Missing={missing}, extra={extra}"
        )
    return groups


def _load_split(
    model_path: Path,
    columns: list[str],
    split: str,
    sample_rows: int | None = None,
    seed: int = CONFIG.random_seed,
) -> pd.DataFrame:
    selected = [*columns, TARGET]
    if split == "test":
        selected.append("flight_date")
    projection = ", ".join(f'"{column}"' for column in selected)
    con = duckdb.connect(":memory:")
    con.execute("SET threads TO 6")
    con.execute("SET memory_limit='8GB'")
    if sample_rows is not None and sample_rows > 0:
        order_columns = ", ".join(
            f'"{column}"'
            for column in (
                "flight_date",
                "airline",
                "origin_iata",
                "dest_iata",
                "scheduled_departure_utc",
                TARGET,
            )
            if column in selected or column in {"flight_date", "scheduled_departure_utc"}
        )
        query = (
            f"SELECT {projection} FROM read_parquet(?) WHERE split = ? "
            f"ORDER BY hash({order_columns}, ?) LIMIT ?"
        )
        frame = con.execute(query, [str(model_path), split, seed, sample_rows]).fetchdf()
    else:
        query = f"SELECT {projection} FROM read_parquet(?) WHERE split = ?"
        frame = con.execute(query, [str(model_path), split]).fetchdf()
    con.close()
    frame[TARGET] = frame[TARGET].astype("int8")
    for column in frame.select_dtypes(include=["float64"]).columns:
        frame[column] = frame[column].astype("float32")
    return frame


def _make_model(name: str, categorical: list[str], numeric: list[str], seed: int) -> Any:
    if name == "lightgbm":
        return LGBMClassifier(
            objective="binary",
            n_estimators=240,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=100,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            max_bin=127,
            random_state=seed,
            n_jobs=8,
            verbosity=-1,
        )

    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if name == "logistic_regression":
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        [("numeric", numeric_pipe, numeric), ("categorical", categorical_pipe, categorical)],
        sparse_threshold=1.0,
        verbose_feature_names_out=False,
    )
    if name == "logistic_regression":
        estimator = LogisticRegression(
            solver="saga",
            C=0.5,
            max_iter=35,
            tol=1e-3,
            random_state=seed,
            n_jobs=8,
            class_weight=None,
        )
    elif name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=80,
            max_depth=16,
            min_samples_leaf=100,
            max_features="sqrt",
            bootstrap=True,
            max_samples=0.35,
            n_jobs=8,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown estimator: {name}")
    return Pipeline([("preprocessor", preprocessor), ("classifier", estimator)])


def _best_f1_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.nanargmax(f1))])


def _metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    predicted = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "rows": len(y_true),
        "positive_rate_pct": round(float(np.mean(y_true) * 100), 6),
        "threshold": round(float(threshold), 8),
        "f1": round(float(f1_score(y_true, predicted, zero_division=0)), 6),
        "precision": round(float(precision_score(y_true, predicted, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, predicted, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 6),
        "pr_auc_average_precision": round(float(average_precision_score(y_true, probabilities)), 6),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _save_curves(y_true: np.ndarray, probabilities: np.ndarray, path: Path) -> None:
    for font_name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei"):
        try:
            font_manager.findfont(font_name, fallback_to_default=False)
        except ValueError:
            continue
        plt.rcParams["font.family"] = [font_name]
        break
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    axes[0].plot(
        fpr, tpr, color="#3977a8", label=f"ROC-AUC {roc_auc_score(y_true, probabilities):.4f}"
    )
    axes[0].plot([0, 1], [0, 1], "--", color="#888888", linewidth=1)
    axes[0].set(title="测试集 ROC 曲线", xlabel="False positive rate", ylabel="True positive rate")
    axes[0].legend()
    axes[1].plot(
        recall,
        precision,
        color="#d06b35",
        label=f"PR-AUC {average_precision_score(y_true, probabilities):.4f}",
    )
    axes[1].set(title="测试集 Precision-Recall 曲线", xlabel="Recall", ylabel="Precision")
    axes[1].legend()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_model_training(
    processed_dir: Path | None = None,
    output_dir: Path | None = None,
    train_sample_rows: int = 1_000_000,
) -> dict[str, Any]:
    """Compare models on validation and evaluate the validation-selected model on test."""
    processed_dir = (processed_dir or CONFIG.project_root / "data" / "processed").resolve()
    output_dir = (output_dir or CONFIG.project_root / "outputs").resolve()
    model_path = processed_dir / "flights_model.parquet"
    dictionary_path = output_dir / "metrics" / "feature_dictionary.json"
    step2_path = output_dir / "metrics" / "step2_fusion_report.json"
    if not model_path.is_file():
        raise FileNotFoundError(f"Step 2 modeling table not found: {model_path}")
    if not dictionary_path.is_file() or not step2_path.is_file():
        raise FileNotFoundError("Step 2 feature dictionary and fusion report are required")

    dictionary = json.loads(dictionary_path.read_text(encoding="utf-8-sig"))
    step2 = json.loads(step2_path.read_text(encoding="utf-8-sig"))
    feature_columns = [item["name"] for item in dictionary["features"]]
    groups = _feature_groups(feature_columns)
    train = _load_split(model_path, groups["E3_weather"], "train", train_sample_rows)
    validation = _load_split(model_path, groups["E3_weather"], "validation")
    if train.empty or validation.empty:
        raise ValueError("Training and validation splits must both contain rows")

    configurations = [
        ("logistic_regression_E3", "logistic_regression", "E3_weather"),
        ("random_forest_E3", "random_forest", "E3_weather"),
        ("lightgbm_E1", "lightgbm", "E1_schedule"),
        ("lightgbm_E2", "lightgbm", "E2_airport"),
        ("lightgbm_E3", "lightgbm", "E3_weather"),
    ]
    metrics_dir = output_dir / "metrics"
    models_dir = output_dir.parent / "artifacts" / "models"
    figures_dir = output_dir / "figures"
    for path in (metrics_dir, models_dir, figures_dir):
        path.mkdir(parents=True, exist_ok=True)

    comparisons: list[dict[str, Any]] = []
    validation_probabilities: dict[str, np.ndarray] = {}
    feature_manifest: dict[str, list[str]] = {}
    train_labels = train[TARGET].to_numpy()
    for config_name, estimator_name, group_name in configurations:
        columns = groups[group_name]
        categorical = [column for column in columns if column in CATEGORICAL]
        numeric = [column for column in columns if column not in categorical]
        x_train = train[columns].copy()
        x_validation = validation[columns].copy()
        y_validation = validation[TARGET].to_numpy()
        model = _make_model(estimator_name, categorical, numeric, CONFIG.random_seed)
        if estimator_name == "lightgbm":
            for column in categorical:
                x_train[column] = x_train[column].astype("category")
                x_validation[column] = pd.Categorical(
                    x_validation[column], categories=x_train[column].cat.categories
                )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(x_train, train_labels)
        probabilities = model.predict_proba(x_validation)[:, 1]
        threshold = _best_f1_threshold(y_validation, probabilities)
        row = {
            "configuration": config_name,
            "estimator": estimator_name,
            "feature_group": group_name,
            "feature_count": len(columns),
            "train_rows": len(train),
            "validation_rows": len(validation),
            "validation_metrics": _metrics(y_validation, probabilities, threshold),
            "fit_warnings": [str(item.message) for item in caught],
        }
        comparisons.append(row)
        validation_probabilities[config_name] = probabilities
        feature_manifest[config_name] = columns
        joblib.dump(model, models_dir / f"{config_name}.joblib", compress=3)
        del x_train, x_validation, model, probabilities
        gc.collect()

    comparisons.sort(
        key=lambda row: (
            row["validation_metrics"]["f1"],
            row["validation_metrics"]["pr_auc_average_precision"],
        ),
        reverse=True,
    )
    best = comparisons[0]
    selected_name = best["configuration"]
    selected = joblib.load(models_dir / f"{selected_name}.joblib")
    selected_features = feature_manifest[selected_name]
    test = _load_split(model_path, selected_features, "test")
    x_test = test[selected_features].copy()
    if best["estimator"] == "lightgbm":
        for column in CATEGORICAL:
            if column in selected_features:
                categories = selected.booster_.pandas_categorical
                category_index = [c for c in CATEGORICAL if c in selected_features].index(column)
                x_test[column] = pd.Categorical(
                    x_test[column], categories=categories[category_index]
                )
    y_test = test[TARGET].to_numpy()
    test_probabilities = selected.predict_proba(x_test)[:, 1]
    threshold = best["validation_metrics"]["threshold"]
    test_metrics = _metrics(y_test, test_probabilities, threshold)

    monthly_rows: list[dict[str, Any]] = []
    test_months = pd.to_datetime(test["flight_date"], errors="raise").dt.month
    for month in sorted(test_months.unique()):
        mask = (test_months == month).to_numpy()
        monthly_rows.append(
            {"month": int(month), **_metrics(y_test[mask], test_probabilities[mask], threshold)}
        )

    _save_curves(y_test, test_probabilities, figures_dir / "step4_test_roc_pr.png")
    monthly = pd.DataFrame(monthly_rows)
    monthly.to_csv(metrics_dir / "step4_monthly_test_metrics.csv", index=False)
    pd.DataFrame(comparisons).to_csv(metrics_dir / "step4_model_compare.csv", index=False)
    pd.DataFrame(
        [
            {
                "configuration": row["configuration"],
                "feature_group": row["feature_group"],
                "feature_count": row["feature_count"],
                "train_rows": row["train_rows"],
                **row["validation_metrics"],
            }
            for row in comparisons
            if row["estimator"] == "lightgbm"
        ]
    ).to_csv(metrics_dir / "step4_ablation.csv", index=False)
    (metrics_dir / "feature_cols.json").write_text(
        json.dumps(feature_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = {
        "step": "Step 4 model training, comparison, and ablation",
        "seed": CONFIG.random_seed,
        "split_rows_from_step2": step2["split_rows"],
        "training_sample": {
            "method": "DuckDB deterministic hash ordering",
            "requested_max_rows": train_sample_rows,
            "actual_rows": len(train),
            "all_models_same_sample": True,
        },
        "validation_rows": len(validation),
        "model_selection": "highest validation F1; ties are broken by validation average precision",
        "selected_configuration": selected_name,
        "selected_feature_columns": selected_features,
        "validation_comparison": comparisons,
        "test_evaluation": test_metrics,
        "monthly_test_metrics": monthly_rows,
        "caveats": [
            "Validation data selected the model and F1 threshold. Test data was used only for the final selected configuration.",
            "The fixed-seed training sample cap is configurable. Validation and test rows are not sampled.",
            "Historical weather observations are not archived operational forecasts.",
        ],
    }
    (metrics_dir / "step4_model_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
