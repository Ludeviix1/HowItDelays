from pathlib import Path

import numpy as np
import pytest

from howitdelays import cli
from howitdelays.modeling import _best_f1_threshold, _feature_groups


def test_train_models_cli_reports_selected_configuration(monkeypatch, tmp_path: Path, capsys):
    expected = {
        "selected_configuration": "lightgbm_E3",
        "test_evaluation": {"f1": 0.42, "pr_auc_average_precision": 0.31},
    }
    monkeypatch.setattr(cli, "run_model_training", lambda *args: expected)
    monkeypatch.setattr(
        "sys.argv", ["howitdelays", "train-models", "--processed-dir", str(tmp_path)]
    )

    assert cli.main() == 0
    assert "Selected configuration: lightgbm_E3" in capsys.readouterr().out


def test_feature_groups_cover_every_feature_without_target_or_split():
    features = [
        "airline",
        "origin_iata",
        "dest_iata",
        "scheduled_elapsed_minutes",
        "origin_max_runway_length_ft",
        "dest_airport_type",
        "wx_rain_sum_3h",
    ]

    groups = _feature_groups(features)

    assert groups["E1_schedule"] == features[:4]
    assert groups["E2_airport"] == features[:4] + features[4:6]
    assert groups["E3_weather"] == features


def test_validation_threshold_is_selected_from_validation_probabilities():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.6, 0.9])

    threshold = _best_f1_threshold(y_true, probabilities)

    assert threshold == pytest.approx(0.6)
