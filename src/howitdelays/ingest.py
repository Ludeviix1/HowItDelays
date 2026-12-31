"""Read-only ingestion of BTS, OurAirports, and Open-Meteo source files."""

from __future__ import annotations

import csv
import gzip
import io
import zlib
import json
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import airportsdata
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from howitdelays.config import CONFIG

BTS_REQUIRED = {"FlightDate", "Origin", "Dest", "ArrDel15"}
WEATHER_REQUIRED = {"iata", "time"}
CHUNK_SIZE = 250_000


def canonical_airport(code: Any) -> str | None:
    """Normalize an IATA code using the project-wide alias map."""
    if pd.isna(code):
        return None
    value = str(code).strip().upper()
    return CONFIG.airport_code_map().get(value, value) or None


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                records.append({"_parse_error": f"line {line_number}: {exc}"})
    return records


def _write_bts(dataset_dir: Path, output_dir: Path) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    total_rows = 0
    total_bad_dates = 0
    total_missing_airports = 0
    for path in sorted((dataset_dir / "BTS").glob("*/*.zip")):
        item: dict[str, Any] = {"file": str(path.relative_to(dataset_dir)), "status": "ok"}
        try:
            with zipfile.ZipFile(path) as archive:
                members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
                if len(members) != 1:
                    raise ValueError(f"expected one CSV member, found {len(members)}")
                with archive.open(members[0]) as binary, __import__("io").TextIOWrapper(
                    binary, encoding="utf-8-sig", newline=""
                ) as text:
                    reader = pd.read_csv(text, chunksize=CHUNK_SIZE, low_memory=False, dtype="string")
                    target = output_dir / "flights" / (path.stem + ".parquet")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    writer = None
                    rows, bad_dates, missing_airports = 0, 0, 0
                    try:
                        for chunk in reader:
                            chunk.columns = [str(column).strip() for column in chunk.columns]
                            missing = BTS_REQUIRED - set(chunk.columns)
                            if missing:
                                raise ValueError(f"missing required columns: {sorted(missing)}")
                            parsed = pd.to_datetime(chunk["FlightDate"], errors="coerce")
                            bad_dates += int(parsed.isna().sum())
                            chunk["FlightDate"] = parsed.dt.date
                            for col in ("Origin", "Dest"):
                                chunk[col + "Raw"] = chunk[col].astype("string").str.strip().str.upper()
                                chunk[col] = chunk[col].map(canonical_airport).astype("string")
                            missing_airports += int(chunk[["Origin", "Dest"]].isna().any(axis=1).sum())
                            table = pa.Table.from_pandas(chunk, preserve_index=False)
                            if writer is None:
                                writer = pq.ParquetWriter(target, table.schema, compression="zstd")
                            writer.write_table(table)
                            rows += len(chunk)
                    finally:
                        if writer is not None:
                            writer.close()
                item.update(rows=rows, bad_flight_dates=bad_dates,
                            rows_with_missing_origin_or_dest=missing_airports,
                            output=str(target.relative_to(CONFIG.project_root)))
                total_rows += rows
                total_bad_dates += bad_dates
                total_missing_airports += missing_airports
        except Exception as exc:  # per-file report ensures a bad source does not disappear
            item.update(status="error", error=f"{type(exc).__name__}: {exc}")
        files.append(item)
    return {"files": files, "file_count": len(files), "rows": total_rows,
            "bad_flight_dates": total_bad_dates,
            "rows_with_missing_origin_or_dest": total_missing_airports}


def _read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _number(value: Any) -> float | None:
    try:
        if value in (None, ""):
            return None
        result = float(value)
        return result if pd.notna(result) else None
    except (TypeError, ValueError):
        return None


def _write_airports(dataset_dir: Path, output_dir: Path) -> dict[str, Any]:
    source = dataset_dir / "OpenMeteo" / "airport_coords.csv"
    coords_rows = _read_csv_dicts(source)
    airports_path = dataset_dir / "OurAirports" / "airports.csv"
    runway_path = dataset_dir / "OurAirports" / "runways.csv"
    airport_rows = _read_csv_dicts(airports_path)
    runway_rows = _read_csv_dicts(runway_path)
    aliases = CONFIG.airport_code_map()
    coords: dict[str, dict[str, str]] = {}
    for row in coords_rows:
        code = aliases.get((row.get("iata") or "").strip().upper(), (row.get("iata") or "").strip().upper())
        if code:
            coords.setdefault(code, row)

    airport_by_iata: dict[str, dict[str, str]] = {}
    airport_ident_to_iata: dict[str, str] = {}
    for row in airport_rows:
        iata = (row.get("iata_code") or "").strip().upper()
        ident = (row.get("ident") or "").strip().upper()
        canonical = aliases.get(iata, iata)
        if iata:
            airport_by_iata.setdefault(canonical, row)
        if ident:
            airport_ident_to_iata[ident] = canonical or ""

    runways: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in runway_rows:
        code = airport_ident_to_iata.get((row.get("airport_ident") or "").strip().upper())
        if not code:
            continue
        runways[code].append(row)

    timezones = airportsdata.load("IATA")
    result = []
    missing_tz, missing_ourairports = [], []
    for code, coord in sorted(coords.items()):
        airport = airport_by_iata.get(code, {})
        timezone_info = timezones.get(code, {})
        if not timezone_info.get("tz"):
            missing_tz.append(code)
        if not airport:
            missing_ourairports.append(code)
        valid_runways = [r for r in runways.get(code, []) if str(r.get("closed", "0")) != "1"]
        lengths = [_number(r.get("length_ft")) for r in valid_runways]
        widths = [_number(r.get("width_ft")) for r in valid_runways]
        result.append({
            "iata": code,
            "icao": airport.get("icao_code") or coord.get("icao_code") or timezone_info.get("icao"),
            "airport_name": airport.get("name") or coord.get("name"),
            "airport_type": airport.get("type") or coord.get("type"),
            "latitude_deg": _number(airport.get("latitude_deg")) or _number(coord.get("latitude_deg")),
            "longitude_deg": _number(airport.get("longitude_deg")) or _number(coord.get("longitude_deg")),
            "elevation_ft": _number(airport.get("elevation_ft")) or _number(coord.get("elevation_ft")),
            "timezone": timezone_info.get("tz"),
            "runway_count": len(valid_runways),
            "max_runway_length_ft": max((v for v in lengths if v is not None), default=None),
            "max_runway_width_ft": max((v for v in widths if v is not None), default=None),
            "runway_surfaces": sorted({(r.get("surface") or "").strip() for r in valid_runways if (r.get("surface") or "").strip()}),
        })
    target = output_dir / "dim_airports.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result).to_parquet(target, index=False)
    return {"source_coordinate_rows": len(coords_rows), "canonical_airports": len(result),
            "alias_duplicates_collapsed": len(coords_rows) - len(result),
            "missing_ourairports_match": missing_ourairports,
            "missing_timezone": missing_tz,
            "airport_codes": [row["iata"] for row in result],
            "output": str(target.relative_to(CONFIG.project_root))}


def _decompress_gzip_payload_without_trailer_validation(path: Path) -> bytes:
    """Recover CSV payload when a gzip trailer checksum is damaged."""
    raw = path.read_bytes()
    if len(raw) < 18 or raw[:3] != b"\x1f\x8b\x08":
        raise ValueError("not a supported gzip stream")
    flags = raw[3]
    if flags & 0xE0:
        raise ValueError("gzip stream uses reserved flags")
    offset = 10
    if flags & 0x04:
        if offset + 2 > len(raw):
            raise ValueError("truncated gzip extra-field header")
        extra_length = int.from_bytes(raw[offset : offset + 2], "little")
        offset += 2 + extra_length
    for flag in (0x08, 0x10):
        if flags & flag:
            terminator = raw.find(b"\0", offset)
            if terminator < 0:
                raise ValueError("truncated gzip optional text field")
            offset = terminator + 1
    if flags & 0x02:
        offset += 2
    compressed = raw[offset:-8]
    if not compressed:
        raise ValueError("gzip stream has no compressed payload")
    inflater = zlib.decompressobj(-zlib.MAX_WBITS)
    payload = inflater.decompress(compressed) + inflater.flush()
    if not inflater.eof:
        raise ValueError("truncated deflate payload")
    return payload


def _write_weather(dataset_dir: Path, output_dir: Path) -> dict[str, Any]:
    root = dataset_dir / "OpenMeteo"
    files = sorted(root.rglob("*.csv.gz"))
    manifest_rows = _load_jsonl(root / "manifest.jsonl")
    manifest_errors = [row for row in manifest_rows if "_parse_error" in row]
    status_counts: dict[str, int] = defaultdict(int)
    for row in manifest_rows:
        if "status" in row:
            status_counts[str(row["status"])] += 1
    target = output_dir / "weather.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    file_reports = []
    total_rows = total_duplicates = total_missing = total_bad_times = 0
    total_malformed_rows = 0
    missing_by_column: dict[str, int] = defaultdict(int)
    weather_airports: set[str] = set()
    minimum, maximum = None, None
    try:
        for path in files:
            item: dict[str, Any] = {"file": str(path.relative_to(dataset_dir)), "status": "ok"}
            malformed_rows: list[dict[str, int]] = []
            malformed_count = 0
            try:
                def capture_malformed_row(fields: list[str]) -> None:
                    nonlocal malformed_count
                    malformed_count += 1
                    if len(malformed_rows) < 10:
                        malformed_rows.append({"observed_fields": len(fields)})
                    return None

                used_recovery_parser = False
                try:
                    frame = pd.read_csv(path, compression="gzip", low_memory=False, dtype="string")
                except (OSError, EOFError, pd.errors.ParserError) as source_error:
                    payload = _decompress_gzip_payload_without_trailer_validation(path)
                    frame = pd.read_csv(
                        io.BytesIO(payload),
                        dtype="string",
                        engine="python",
                        on_bad_lines=capture_malformed_row,
                    )
                    used_recovery_parser = True
                frame.columns = [str(column).strip() for column in frame.columns]
                missing_cols = WEATHER_REQUIRED - set(frame.columns)
                if missing_cols:
                    raise ValueError(f"missing required columns: {sorted(missing_cols)}")
                frame["airport_iata"] = frame["iata"].map(canonical_airport).astype("string")
                frame["time_utc"] = pd.to_datetime(frame["time"], errors="coerce", utc=True)
                bad_times = int(frame["time_utc"].isna().sum())
                duplicates = int(frame.duplicated(subset=["airport_iata", "time_utc"]).sum())
                frame = frame.drop_duplicates(subset=["airport_iata", "time_utc"], keep="first")
                missing = int(frame.isna().sum().sum())
                for column, count in frame.isna().sum().items():
                    if count:
                        missing_by_column[column] += int(count)
                frame = frame.drop(columns=["iata", "time"])
                for column in frame.columns:
                    if column not in {"iata", "time", "airport_iata", "time_utc"}:
                        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
                frame["source_file"] = path.name
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(target, table.schema, compression="zstd")
                elif table.schema != writer.schema:
                    table = table.cast(writer.schema, safe=False)
                writer.write_table(table)
                valid_times = frame["time_utc"].dropna()
                if not valid_times.empty:
                    current_min, current_max = valid_times.min().isoformat(), valid_times.max().isoformat()
                    minimum = min(minimum, current_min) if minimum else current_min
                    maximum = max(maximum, current_max) if maximum else current_max
                rows = len(frame)
                weather_airports.update(frame["airport_iata"].dropna().astype(str).unique())
                item.update(rows=rows, duplicate_rows_removed=duplicates, missing_values=missing,
                            invalid_timestamps=bad_times, malformed_rows_skipped=malformed_count,
                            malformed_row_samples=malformed_rows,
                            used_recovery_parser=used_recovery_parser,
                            airport=frame["airport_iata"].dropna().iloc[0] if frame["airport_iata"].notna().any() else None)
                total_rows += rows
                total_duplicates += duplicates
                total_missing += missing
                total_bad_times += bad_times
                total_malformed_rows += malformed_count
            except Exception as exc:
                item.update(status="error", error=f"{type(exc).__name__}: {exc}")
            file_reports.append(item)
    finally:
        if writer is not None:
            writer.close()
    return {"files": file_reports, "file_count": len(files), "rows": total_rows,
            "duplicate_rows_removed": total_duplicates, "missing_values": total_missing,
            "invalid_timestamps": total_bad_times, "malformed_rows_skipped": total_malformed_rows,
            "recovery_parser_files": [
                item["file"] for item in file_reports if item.get("used_recovery_parser")
            ],
            "time_min_utc": minimum, "time_max_utc": maximum,
            "missing_values_by_column": dict(missing_by_column),
            "manifest_status_counts": dict(status_counts), "manifest_parse_errors": manifest_errors,
            "manifest_file_count": len(manifest_rows),
            "manifest_non_200_attempts": [row for row in manifest_rows
                                           if str(row.get("status")) != "200"],
            "airport_codes_without_weather_file": sorted(
                set(_canonical_coord_codes(root / "airport_coords.csv")) - weather_airports
            ),
            "output": str(target.relative_to(CONFIG.project_root)) if writer else None}



def _canonical_coord_codes(path: Path) -> list[str]:
    return sorted({
        code for row in _read_csv_dicts(path)
        if (code := canonical_airport(row.get("iata"))) is not None
    })


def run_ingestion(dataset_dir: Path = CONFIG.dataset_dir, output_dir: Path | None = None) -> dict[str, Any]:
    """Create Step 1 outputs without changing anything inside the source dataset."""
    dataset_dir = dataset_dir.expanduser().resolve()
    output_dir = (output_dir or CONFIG.project_root / "data" / "processed").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": str(dataset_dir),
        "source_read_only": True,
        "expected_ranges": {"bts_monthly_files": 22, "weather_airports": 363,
                            "weather_rows_per_airport": 16056},
        "bts": _write_bts(dataset_dir, output_dir),
        "airports": _write_airports(dataset_dir, output_dir),
        "weather": _write_weather(dataset_dir, output_dir),
    }
    report_path = CONFIG.project_root / "outputs" / "metrics" / "step1_ingest_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
