from pathlib import Path
import pytest
from howitdelays.dashboard import ArtifactError, read_csv, read_json


def test_dashboard_read_json_reports_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ArtifactError, match="缺少文件"):
        read_json(tmp_path / "missing.json")


def test_dashboard_read_csv_checks_required_columns(tmp_path: Path) -> None:
    path = tmp_path / "summary.csv"
    path.write_text("category,count\nA,2\n", encoding="utf-8")
    with pytest.raises(ArtifactError, match="缺少必要字段"):
        read_csv(path, {"category", "delay_rate_pct"})


def test_dashboard_read_csv_accepts_expected_schema(tmp_path: Path) -> None:
    path = tmp_path / "summary.csv"
    path.write_text("category,count\nA,2\n", encoding="utf-8")
    result = read_csv(path, {"category", "count"})
    assert result.to_dict("records") == [{"category": "A", "count": 2}]
