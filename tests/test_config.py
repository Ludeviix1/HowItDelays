from datetime import date, timedelta

from howitdelays.config import CONFIG


def test_project_defaults_match_development_document():
    assert CONFIG.dataset_dir.name == "Dataset"
    assert CONFIG.label_column == "ArrDel15"
    assert CONFIG.prediction_horizon == timedelta(hours=3)
    assert CONFIG.random_seed == 42
    assert CONFIG.airport_code_map()["DJT"] == "PBI"


def test_time_splits_are_contiguous_and_non_overlapping():
    splits = dict(CONFIG.splits)
    assert splits["train"].start == date(2025, 1, 1)
    assert splits["train"].end == date(2026, 3, 31)
    assert splits["validation"].start == date(2026, 4, 1)
    assert splits["validation"].end == date(2026, 6, 30)
    assert splits["test"].start == date(2026, 7, 1)
    assert splits["test"].end == date(2026, 10, 31)
    assert splits["train"].end < splits["validation"].start
    assert splits["validation"].end < splits["test"].start


def test_label_is_in_leakage_blacklist():
    assert CONFIG.label_column in CONFIG.leakage_columns