from pathlib import Path

from howitdelays.cli import inspect_dataset


def test_inspect_dataset_reports_present_sources(tmp_path: Path):
    for name in ("BTS", "OpenMeteo", "OurAirports"):
        (tmp_path / name).mkdir()

    success, lines = inspect_dataset(tmp_path)

    assert success is True
    assert any("all required source directories" in line for line in lines)


def test_inspect_dataset_names_missing_sources(tmp_path: Path):
    (tmp_path / "BTS").mkdir()

    success, lines = inspect_dataset(tmp_path)

    assert success is False
    assert any("MISSING: OpenMeteo/" in line for line in lines)
    assert any("MISSING: OurAirports/" in line for line in lines)