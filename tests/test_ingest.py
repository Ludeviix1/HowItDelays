from __future__ import annotations

import gzip
import json
import zipfile
from pathlib import Path
from dataclasses import replace

import pandas as pd
import pyarrow.parquet as pq

from howitdelays.config import CONFIG
from howitdelays.ingest import canonical_airport, run_ingestion


def test_canonical_airport_collapses_djt_to_pbi():
    assert canonical_airport("djt") == "PBI"
    assert canonical_airport(" atl ") == "ATL"
    assert canonical_airport(None) is None


def test_run_ingestion_writes_small_fixture_and_report(tmp_path: Path, monkeypatch):
    dataset = tmp_path / "Dataset"
    bts = dataset / "BTS" / "2025"
    meteo = dataset / "OpenMeteo" / "raw"
    ourairports = dataset / "OurAirports"
    for directory in (bts, meteo, ourairports):
        directory.mkdir(parents=True)

    bts_csv = bts / "sample.csv"
    pd.DataFrame({
        "FlightDate": ["2025-01-01", "2025-01-02"],
        "Origin": ["DJT", "ATL"], "Dest": ["ATL", "PBI"],
        "ArrDel15": ["0", "1"], "Distance": ["900", "950"],
    }).to_csv(bts_csv, index=False)
    with zipfile.ZipFile(bts / "sample.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(bts_csv, "sample.csv")
    bts_csv.unlink()

    pd.DataFrame({
        "iata": ["PBI", "DJT", "ATL"], "icao_code": ["KPBI", "KDJT", "KATL"],
        "name": ["PBI", "DJT", "ATL"], "type": ["large_airport"] * 3,
        "latitude_deg": [26.68, 26.68, 33.64], "longitude_deg": [-80.1, -80.1, -84.43],
        "elevation_ft": [19, 19, 1026],
    }).to_csv(dataset / "OpenMeteo" / "airport_coords.csv", index=False)
    pd.DataFrame({
        "ident": ["KPBI", "KATL"], "iata_code": ["PBI", "ATL"],
        "icao_code": ["KPBI", "KATL"], "name": ["PBI", "ATL"], "type": ["large_airport"] * 2,
        "latitude_deg": [26.68, 33.64], "longitude_deg": [-80.1, -84.43], "elevation_ft": [19, 1026],
    }).to_csv(ourairports / "airports.csv", index=False)
    pd.DataFrame({
        "airport_ident": ["KPBI", "KPBI", "KATL"], "length_ft": [10000, 8000, 12000],
        "width_ft": [150, 150, 200], "surface": ["ASP", "CON", "ASP"], "closed": [0, 1, 0],
    }).to_csv(ourairports / "runways.csv", index=False)

    weather = meteo / "PBI_2025.csv.gz"
    with gzip.open(weather, "wt", encoding="utf-8") as stream:
        stream.write("iata,time,temperature_2m\nPBI,2025-01-01T00:00,20.1\nPBI,2025-01-01T00:00,20.1\n")
    with gzip.open(meteo / "ATL_2025.csv.gz", "wt", encoding="utf-8") as stream:
        stream.write(
            "iata,time,temperature_2m\n"
            "ATL,2025-01-01T00:00,5.5\n"
            "ATL,2025-01-01T01:00,6.0,unexpected-field\n"
        )
    atl_weather = meteo / "ATL_2025.csv.gz"
    compressed = bytearray(atl_weather.read_bytes())
    compressed[-8] ^= 1  # damage the gzip CRC while leaving the CSV payload intact
    atl_weather.write_bytes(compressed)
    (dataset / "OpenMeteo" / "manifest.jsonl").write_text(
        json.dumps({"iata": "PBI", "status": 200}) + "\n" + json.dumps({"iata": "ATL", "status": 429}) + "\n",
        encoding="utf-8",
    )

    output = tmp_path / "processed"
    monkeypatch.setattr("howitdelays.ingest.CONFIG", replace(CONFIG, project_root=tmp_path))
    report = run_ingestion(dataset, output)

    assert report["bts"]["rows"] == 2
    assert report["airports"]["canonical_airports"] == 2
    assert report["airports"]["alias_duplicates_collapsed"] == 1
    assert report["weather"]["rows"] == 2
    assert report["weather"]["malformed_rows_skipped"] == 1
    assert sum(item.get("malformed_rows_skipped", 0) for item in report["weather"]["files"]) == 1
    assert report["weather"]["recovery_parser_files"] == ["OpenMeteo\\raw\\ATL_2025.csv.gz"]
    assert report["weather"]["duplicate_rows_removed"] == 1
    assert report["weather"]["airport_codes_without_weather_file"] == []
    assert len(report["weather"]["manifest_non_200_attempts"]) == 1
    assert pq.read_table(output / "flights" / "sample.parquet").column("Origin")[0].as_py() == "PBI"
    airport_table = pq.read_table(output / "dim_airports.parquet").to_pandas().set_index("iata")
    assert airport_table.loc["PBI", "runway_count"] == 1
    assert json.loads((tmp_path / "outputs/metrics/step1_ingest_report.json").read_text(encoding="utf-8"))["source_read_only"]
