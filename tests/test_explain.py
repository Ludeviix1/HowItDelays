from pathlib import Path

import numpy as np
import pytest

from howitdelays import cli
from howitdelays.explain import _positive_class_shap_values, _select_case_indices


def test_explanation_cli_reports_generated_artifacts(monkeypatch, tmp_path: Path, capsys):
    expected = {
        "selected_configuration": "lightgbm_E3",
        "sample_rows": 20_000,
        "feature_count": 68,
        "case_count": 3,
        "global_csv": str(tmp_path / "shap_global.csv"),
        "cases_json": str(tmp_path / "shap_cases.json"),
    }
    monkeypatch.setattr(cli, "run_shap_explanations", lambda *args: expected)
    monkeypatch.setattr(
        "sys.argv",
        ["howitdelays", "explain-model", "--processed-dir", str(tmp_path)],
    )

    assert cli.main() == 0
    output = capsys.readouterr().out
    assert "Selected configuration: lightgbm_E3" in output
    assert "Explained test rows: 20,000" in output
    assert "shap_cases.json" in output


def test_positive_class_shap_values_accepts_binary_output_shapes():
    two_dimensional = np.arange(12).reshape(3, 4)
    three_dimensional = np.stack([two_dimensional - 1, two_dimensional], axis=-1)

    np.testing.assert_array_equal(_positive_class_shap_values(two_dimensional), two_dimensional)
    np.testing.assert_array_equal(_positive_class_shap_values(three_dimensional), two_dimensional)


def test_positive_class_shap_values_rejects_multiclass_shape():
    with pytest.raises(ValueError, match="binary-class"):
        _positive_class_shap_values(np.zeros((3, 4, 3)))


def test_case_selection_picks_high_risk_low_risk_and_distinct_near_threshold():
    y_true = np.array([0, 1, 0, 1, 0, 1])
    probabilities = np.array([0.02, 0.97, 0.10, 0.70, 0.49, 0.53])

    selected = _select_case_indices(y_true, probabilities, threshold=0.5)

    assert selected["high_risk_delay"] == 1
    assert selected["low_risk_on_time"] == 0
    assert selected["near_threshold"] == 4
    assert len(set(selected.values())) == 3


def test_case_selection_requires_both_classes():
    with pytest.raises(ValueError, match="both target classes"):
        _select_case_indices(np.array([1, 1]), np.array([0.6, 0.8]), 0.5)
