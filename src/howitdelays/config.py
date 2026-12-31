"""Shared project settings for paths, labels, time splits, and leakage checks."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DateRange:
    """Inclusive calendar date range."""

    start: date
    end: date

    def contains(self, value: date) -> bool:
        return self.start <= value <= self.end


@dataclass(frozen=True)
class ProjectConfig:
    """Settings that must stay consistent across data and modeling steps."""

    project_root: Path = PROJECT_ROOT
    dataset_dir: Path = Path(
        os.environ.get("HOWITDELAYS_DATASET_DIR", str(PROJECT_ROOT.parent / "Dataset"))
    ).expanduser().resolve()
    label_column: str = "ArrDel15"
    prediction_horizon: timedelta = timedelta(hours=3)
    random_seed: int = 42
    airport_code_mapping: tuple[tuple[str, str], ...] = (("DJT", "PBI"),)
    required_dataset_directories: tuple[str, ...] = ("BTS", "OpenMeteo", "OurAirports")
    splits: tuple[tuple[str, DateRange], ...] = (
        ("train", DateRange(date(2025, 1, 1), date(2026, 3, 31))),
        ("validation", DateRange(date(2026, 4, 1), date(2026, 6, 30))),
        ("test", DateRange(date(2026, 7, 1), date(2026, 10, 31))),
    )
    leakage_columns: frozenset[str] = frozenset(
        {
            "DepTime", "DepDelay", "DepDelayMinutes", "DepDel15", "WheelsOff",
            "WheelsOn", "TaxiOut", "TaxiIn", "ArrTime", "ArrDelay",
            "ArrDelayMinutes", "ArrDel15", "ActualElapsedTime", "AirTime",
            "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay",
            "LateAircraftDelay", "Cancelled", "CancellationCode", "Diverted",
        }
    )

    def airport_code_map(self) -> dict[str, str]:
        """Return the raw-to-canonical airport code mapping."""
        return dict(self.airport_code_mapping)


CONFIG = ProjectConfig()