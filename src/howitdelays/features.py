"""Build leakage-safe Step 2 flight, airport, schedule, and weather features."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from howitdelays.config import CONFIG

BATCH_SIZE = 100_000
WEATHER_COLUMNS = (
    "temperature_2m", "relative_humidity_2m", "dew_point_2m", "precipitation",
    "rain", "snowfall", "snow_depth", "pressure_msl", "cloud_cover",
    "wind_speed_10m", "wind_gusts_10m",
)
FLIGHT_COLUMNS = (
    "FlightDate", "Reporting_Airline", "Origin", "Dest", "CRSDepTime", "CRSArrTime",
    "CRSElapsedTime", "Distance", "Cancelled", "Diverted", "ArrDel15",
)


def _read_airports(path: Path) -> dict[str, dict[str, Any]]:
    frame = pd.read_parquet(path)
    return frame.set_index("iata").to_dict(orient="index")


def _clock_minutes(values: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Parse BTS HHMM clocks, treating 2400 as midnight on the following day."""
    raw = pd.to_numeric(values, errors="coerce")
    valid = raw.notna() & raw.ge(0) & raw.le(2400)
    hours = (raw // 100).astype("Int64")
    minutes = (raw % 100).astype("Int64")
    valid &= minutes.lt(60) & (hours.lt(24) | ((hours.eq(24)) & minutes.eq(0)))
    rollover = valid & hours.eq(24)
    result = hours.fillna(0).replace(24, 0).astype("int16") * 60 + minutes.fillna(0).astype("int16")
    return result.where(valid).astype("Int16"), rollover.fillna(False).astype(bool)


def _local_to_utc(local_naive: pd.Series, zones: pd.Series) -> tuple[pd.Series, int]:
    """Convert local schedule times by airport timezone with deterministic DST rules.

    Repeated fall-back wall times use standard time. Nonexistent spring-forward
    wall times move to the first valid instant. Both choices are reported.
    """
    result = pd.Series(pd.NaT, index=local_naive.index, dtype="datetime64[ns, UTC]")
    ambiguous_count = 0
    for zone in zones.dropna().unique():
        mask = zones.eq(zone) & local_naive.notna()
        naive = pd.to_datetime(local_naive.loc[mask], errors="coerce")
        try:
            localized = naive.dt.tz_localize(str(zone), ambiguous=False, nonexistent="shift_forward")
        except (ValueError, TypeError):
            continue
        result.loc[mask] = localized.dt.tz_convert("UTC")
        # Count wall times in a repeated hour by comparing the selected offset
        # with the alternate fold. This is kept informational, not an exclusion.
        try:
            alternate = naive.dt.tz_localize(str(zone), ambiguous=True, nonexistent="NaT")
            standard = naive.dt.tz_localize(str(zone), ambiguous=False, nonexistent="NaT")
            ambiguous_count += int((alternate.notna() & standard.notna() & alternate.ne(standard)).sum())
        except (ValueError, TypeError):
            pass
    return result, ambiguous_count


def _weather_index(path: Path) -> dict[str, dict[str, Any]]:
    columns = ["airport_iata", "time_utc", *WEATHER_COLUMNS]
    table = pq.read_table(path, columns=columns)
    frame = table.to_pandas()
    frame["time_ns"] = frame["time_utc"].astype("int64")
    result: dict[str, dict[str, Any]] = {}
    for airport, group in frame.groupby("airport_iata", sort=False):
        group = group.sort_values("time_ns", kind="stable")
        times = group["time_ns"].to_numpy(dtype=np.int64)
        vals = {name: pd.to_numeric(group[name], errors="coerce").to_numpy(dtype=np.float64)
                for name in WEATHER_COLUMNS}
        prefix: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, values in vals.items():
            good = np.isfinite(values)
            prefix[name] = (
                np.concatenate(([0.0], np.cumsum(np.where(good, values, 0.0), dtype=np.float64))),
                np.concatenate(([0], np.cumsum(good, dtype=np.int64))),
            )
        result[str(airport)] = {"times": times, "values": vals, "prefix": prefix}
    return result


def _add_weather_features(frame: pd.DataFrame, weather: dict[str, dict[str, Any]]) -> tuple[pd.DataFrame, int]:
    prediction_ns = frame["prediction_time_utc"].astype("int64", copy=False).to_numpy()
    airport_codes = frame["origin_iata"].astype("string").to_numpy()
    matched = np.zeros(len(frame), dtype=bool)
    feature_arrays: dict[str, np.ndarray] = {}
    latest_names = ("temperature_2m", "relative_humidity_2m", "precipitation", "rain",
                    "snowfall", "snow_depth", "pressure_msl", "cloud_cover",
                    "wind_speed_10m", "wind_gusts_10m")
    for name in latest_names:
        feature_arrays[f"wx_{name}_latest"] = np.full(len(frame), np.nan, dtype=np.float64)
    for name in ("temperature_2m", "relative_humidity_2m", "precipitation", "rain",
                 "snowfall", "wind_speed_10m", "cloud_cover"):
        for window in (3, 6, 24):
            feature_arrays[f"wx_{name}_mean_{window}h"] = np.full(len(frame), np.nan, dtype=np.float64)
    for name in ("precipitation", "rain", "snowfall"):
        for window in (3, 6, 24):
            feature_arrays[f"wx_{name}_sum_{window}h"] = np.full(len(frame), np.nan, dtype=np.float64)

    for airport in pd.unique(airport_codes):
        if pd.isna(airport) or str(airport) not in weather:
            continue
        positions = np.flatnonzero(airport_codes == airport)
        item = weather[str(airport)]
        times = item["times"]
        # End is exclusive so observations exactly at the prediction instant
        # cannot enter the feature vector.
        end = np.searchsorted(times, prediction_ns[positions], side="left")
        has_latest = end > 0
        matched[positions[has_latest]] = True
        latest_pos = np.maximum(end - 1, 0)
        for name in latest_names:
            arr = item["values"].get(name)
            if arr is not None:
                selected = arr[latest_pos].copy()
                selected[~has_latest] = np.nan
                feature_arrays[f"wx_{name}_latest"][positions] = selected
        for name in ("temperature_2m", "relative_humidity_2m", "precipitation", "rain",
                     "snowfall", "wind_speed_10m", "cloud_cover"):
            pair = item["prefix"].get(name)
            if pair is None:
                continue
            sums, counts = pair
            for window in (3, 6, 24):
                start = np.searchsorted(times, prediction_ns[positions] - window * 3_600_000_000_000,
                                        side="left")
                total = sums[end] - sums[start]
                count = counts[end] - counts[start]
                mean = np.divide(total, count, out=np.full(len(positions), np.nan), where=count > 0)
                feature_arrays[f"wx_{name}_mean_{window}h"][positions] = mean
                if name in {"precipitation", "rain", "snowfall"}:
                    feature_arrays[f"wx_{name}_sum_{window}h"][positions] = np.where(count > 0, total, np.nan)
    for name, values in feature_arrays.items():
        frame[name] = values
    return frame, int(matched.sum())


def _build_batch(raw: pd.DataFrame, airports: dict[str, dict[str, Any]],
                 weather: dict[str, dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, int]]:
    raw = raw.copy()
    stats = Counter()
    raw["origin_iata"] = raw["Origin"].astype("string").str.strip().str.upper().replace(CONFIG.airport_code_map())
    raw["dest_iata"] = raw["Dest"].astype("string").str.strip().str.upper().replace(CONFIG.airport_code_map())
    raw["flight_date"] = pd.to_datetime(raw["FlightDate"], errors="coerce").dt.normalize()
    dep_min, dep_roll = _clock_minutes(raw["CRSDepTime"])
    arr_min, arr_roll = _clock_minutes(raw["CRSArrTime"])
    dep_local = raw["flight_date"] + pd.to_timedelta(dep_min, unit="m") + pd.to_timedelta(dep_roll.astype("int8"), unit="D")
    arr_local_same_day = raw["flight_date"] + pd.to_timedelta(arr_min, unit="m") + pd.to_timedelta(arr_roll.astype("int8"), unit="D")
    origin_rows = raw["origin_iata"].map(airports)
    dest_rows = raw["dest_iata"].map(airports)
    origin_tz = origin_rows.map(lambda x: x.get("timezone") if isinstance(x, dict) else None)
    dest_tz = dest_rows.map(lambda x: x.get("timezone") if isinstance(x, dict) else None)
    dep_utc, ambiguous = _local_to_utc(dep_local, origin_tz)
    stats["dst_ambiguous_departures_standard_time"] += ambiguous

    # Use CRS elapsed time to resolve the destination calendar day in UTC. This
    # handles overnight flights and cross-zone arrivals consistently. The BTS
    # destination wall-clock schedule is also retained as a local-hour feature.
    elapsed = pd.to_numeric(raw["CRSElapsedTime"], errors="coerce")
    arr_utc = dep_utc + pd.to_timedelta(elapsed, unit="m")
    dep_clock, _ = _clock_minutes(raw["CRSDepTime"])
    arr_clock, _ = _clock_minutes(raw["CRSArrTime"])
    arr_local_date = raw["flight_date"] + pd.to_timedelta((arr_clock < dep_clock).astype("int8"), unit="D")
    arr_local_wall = arr_local_date + pd.to_timedelta(arr_clock, unit="m")
    _, arr_ambiguous = _local_to_utc(arr_local_wall, dest_tz)
    stats["dst_ambiguous_arrivals_standard_time"] += arr_ambiguous

    cancel = pd.to_numeric(raw["Cancelled"], errors="coerce").fillna(0).ne(0)
    divert = pd.to_numeric(raw["Diverted"], errors="coerce").fillna(0).ne(0)
    label = pd.to_numeric(raw["ArrDel15"], errors="coerce")
    flight_day = raw["flight_date"].dt.date
    in_range = pd.Series(False, index=raw.index)
    split = pd.Series(pd.NA, index=raw.index, dtype="string")
    for name, bounds in CONFIG.splits:
        mask = flight_day.between(bounds.start, bounds.end)
        in_range |= mask
        split.loc[mask] = name
    valid_schedule = dep_utc.notna() & arr_utc.notna() & dep_min.notna() & arr_min.notna()
    valid_label = label.isin([0, 1])
    origin_match = raw["origin_iata"].isin(airports)
    dest_match = raw["dest_iata"].isin(airports)
    candidate = ~cancel & ~divert & valid_label & in_range & valid_schedule
    eligible = candidate & origin_match & dest_match
    stats.update({
        "candidate_airport_rows": int(candidate.sum()),
        "origin_airport_matches": int((candidate & origin_match).sum()),
        "destination_airport_matches": int((candidate & dest_match).sum()),
        "input_rows": len(raw), "cancelled_excluded": int(cancel.sum()),
        "diverted_excluded": int((~cancel & divert).sum()),
        "missing_or_invalid_label_excluded": int((~cancel & ~divert & ~valid_label).sum()),
        "outside_configured_dates_excluded": int((~cancel & ~divert & valid_label & ~in_range).sum()),
        "invalid_schedule_excluded": int((~cancel & ~divert & valid_label & in_range & ~valid_schedule).sum()),
        "unmatched_origin_excluded": int((~cancel & ~divert & valid_label & in_range & valid_schedule & ~origin_match).sum()),
        "unmatched_destination_excluded": int((~cancel & ~divert & valid_label & in_range & valid_schedule & origin_match & ~dest_match).sum()),
        "eligible_rows": int(eligible.sum()),
    })
    if not eligible.any():
        return pd.DataFrame(), dict(stats)

    idx = raw.index[eligible]
    result = pd.DataFrame(index=idx)
    result["flight_date"] = raw.loc[idx, "flight_date"].dt.date.astype("string")
    result["airline"] = raw.loc[idx, "Reporting_Airline"].astype("string").str.strip()
    result["origin_iata"] = raw.loc[idx, "origin_iata"].astype("string")
    result["dest_iata"] = raw.loc[idx, "dest_iata"].astype("string")
    result["scheduled_departure_utc"] = dep_utc.loc[idx]
    result["prediction_time_utc"] = dep_utc.loc[idx] - pd.Timedelta(hours=3)
    result["scheduled_arrival_utc"] = arr_utc.loc[idx]
    result["scheduled_elapsed_minutes"] = elapsed.loc[idx].astype("float32")
    result["distance_miles"] = pd.to_numeric(raw.loc[idx, "Distance"], errors="coerce").astype("float32")
    result["planned_departure_hour_local"] = dep_min.loc[idx].floordiv(60).astype("int8")
    result["planned_departure_weekday_local"] = raw.loc[idx, "flight_date"].dt.dayofweek.astype("int8")
    result["planned_month"] = raw.loc[idx, "flight_date"].dt.month.astype("int8")
    result["planned_weekend"] = result["planned_departure_weekday_local"].ge(5).astype("int8")
    result["departure_hour_sin"] = np.sin(2 * np.pi * result["planned_departure_hour_local"] / 24).astype("float32")
    result["departure_hour_cos"] = np.cos(2 * np.pi * result["planned_departure_hour_local"] / 24).astype("float32")
    result["airline"] = result["airline"].fillna("UNKNOWN")

    for prefix, rows in (("origin", origin_rows.loc[idx]), ("dest", dest_rows.loc[idx])):
        for source, target in (("latitude_deg", "latitude"), ("longitude_deg", "longitude"),
                               ("elevation_ft", "elevation_ft"), ("runway_count", "runway_count"),
                               ("max_runway_length_ft", "max_runway_length_ft"),
                               ("max_runway_width_ft", "max_runway_width_ft")):
            result[f"{prefix}_{target}"] = rows.map(lambda x: x.get(source) if isinstance(x, dict) else np.nan).astype("float32")
        result[f"{prefix}_airport_type"] = rows.map(lambda x: x.get("airport_type") if isinstance(x, dict) else None).astype("string")
        result[f"{prefix}_timezone"] = rows.map(lambda x: x.get("timezone") if isinstance(x, dict) else None).astype("string")
    result["planned_arrival_hour_local"] = arr_min.loc[idx].floordiv(60).astype("int8")
    result["arriving_hour_utc"] = arr_utc.loc[idx].dt.hour.astype("int8")
    result["label_arr_del15"] = label.loc[idx].astype("int8")
    result["split"] = split.loc[idx].astype("string")
    result, matched = _add_weather_features(result, weather)
    stats["weather_matched_rows"] = matched
    return result.reset_index(drop=True), dict(stats)


def _feature_columns(frame: pd.DataFrame) -> list[str]:
    metadata = {"flight_date", "scheduled_departure_utc", "prediction_time_utc", "scheduled_arrival_utc",
                "label_arr_del15", "split"}
    features = [name for name in frame.columns if name not in metadata]
    forbidden = set(features) & CONFIG.leakage_columns
    if forbidden:
        raise AssertionError(f"leakage fields included as features: {sorted(forbidden)}")
    if "label_arr_del15" in features:
        raise AssertionError("label cannot be part of feature columns")
    return features


def run_feature_engineering(processed_dir: Path | None = None) -> dict[str, Any]:
    """Fuse processed Step 1 tables into a reproducible modeling table."""
    processed_dir = (processed_dir or CONFIG.project_root / "data" / "processed").resolve()
    flights_dir = processed_dir / "flights"
    airport_path, weather_path = processed_dir / "dim_airports.parquet", processed_dir / "weather.parquet"
    sources = sorted(flights_dir.glob("*.parquet"))
    if not sources or not airport_path.is_file() or not weather_path.is_file():
        raise FileNotFoundError("Step 1 outputs are missing. Run `howitdelays ingest` first.")
    airports = _read_airports(airport_path)
    weather = _weather_index(weather_path)
    target = processed_dir / "flights_model.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    feature_cols: list[str] = []
    total = Counter()
    split_rows = Counter()
    labels: dict[str, Counter] = defaultdict(Counter)
    airport_candidates = airport_origin_matched = airport_dest_matched = weather_matched = 0
    conversion_invalid = 0
    try:
        for source in sources:
            parquet = pq.ParquetFile(source)
            for batch in parquet.iter_batches(batch_size=BATCH_SIZE, columns=list(FLIGHT_COLUMNS)):
                built, stats = _build_batch(batch.to_pandas(), airports, weather)
                total.update(stats)
                conversion_invalid += stats.get("invalid_schedule_excluded", 0)
                if built.empty:
                    continue
                airport_candidates += stats.get("candidate_airport_rows", 0)
                airport_origin_matched += stats.get("origin_airport_matches", 0)
                airport_dest_matched += stats.get("destination_airport_matches", 0)
                weather_matched += stats.get("weather_matched_rows", 0)
                for split_name, group in built.groupby("split", observed=True):
                    split_rows[str(split_name)] += len(group)
                    labels[str(split_name)].update(group["label_arr_del15"].value_counts().to_dict())
                if not feature_cols:
                    feature_cols = _feature_columns(built)
                table = pa.Table.from_pandas(built, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(target, table.schema, compression="zstd", use_dictionary=True)
                else:
                    table = table.cast(writer.schema, safe=False)
                writer.write_table(table, row_group_size=50_000)
    finally:
        if writer is not None:
            writer.close()
    if not feature_cols:
        raise ValueError("No eligible flights were produced")
    forbidden = sorted(set(feature_cols) & CONFIG.leakage_columns)
    if forbidden:
        raise AssertionError(f"feature/leakage blacklist intersection: {forbidden}")
    all_rows = sum(split_rows.values())
    report: dict[str, Any] = {
        "source_read_only": True,
        "source_rows_read": int(total["input_rows"]),
        "eligible_rows_written": all_rows,
        "excluded": {name.removesuffix("_excluded"): int(value) for name, value in total.items() if name.endswith("_excluded")},
        "split_rows": dict(split_rows),
        "label_counts_by_split": {name: {str(int(k)): int(v) for k, v in count.items()} for name, count in labels.items()},
        "date_ranges": {name: {"start": bounds.start.isoformat(), "end": bounds.end.isoformat()}
                        for name, bounds in CONFIG.splits},
        "airport_match_candidate_rows": airport_candidates,
        "airport_origin_match_rate": airport_origin_matched / airport_candidates if airport_candidates else 0,
        "airport_destination_match_rate": airport_dest_matched / airport_candidates if airport_candidates else 0,
        "weather_match_rate": weather_matched / all_rows if all_rows else 0,
        "weather_unmatched_rows": all_rows - weather_matched,
        "weather_unmatched_reason": "No origin-airport weather observation exists strictly before prediction_time_utc.",
        "weather_match_definition": "At least one origin-airport observation strictly before prediction_time_utc",
        "weather_source_limit": "Historical observations are not archived forecasts and may not have been available operationally at prediction time.",
        "weather_missing_policy": "snow_depth missing values were imputed to 0.0 during Step 1; other missing values remain null.",
        "prediction_horizon_hours": 3,
        "dst_policy": "ambiguous local schedule times use standard time; nonexistent local times shift forward to the first valid instant.",
        "dst_ambiguous_departures_standard_time": int(total["dst_ambiguous_departures_standard_time"]),
        "dst_ambiguous_arrivals_standard_time": int(total["dst_ambiguous_arrivals_standard_time"]),
        "leakage_blacklist_intersection": forbidden,
        "feature_columns": feature_cols,
        "output": str(target.relative_to(CONFIG.project_root)) if target.is_relative_to(CONFIG.project_root) else str(target),
    }
    report_dir = CONFIG.project_root / "outputs" / "metrics"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "step2_fusion_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    dictionary = {
        "target": {"name": "label_arr_del15", "description": "BTS ArrDel15. Arrival delay of at least 15 minutes."},
        "prediction_time": "scheduled departure in origin local time converted to UTC, minus 3 hours",
        "features": [{"name": name, "description": _describe_feature(name)} for name in feature_cols],
        "splits": report["date_ranges"],
        "weather_caveat": report["weather_source_limit"],
    }
    (report_dir / "feature_dictionary.json").write_text(json.dumps(dictionary, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _describe_feature(name: str) -> str:
    if name.startswith("wx_"):
        return f"Origin-airport historical weather feature strictly before prediction time: {name[3:].replace('_', ' ')}."
    descriptions = {
        "airline": "Reporting airline code.", "origin_iata": "Canonical departure airport IATA code.",
        "dest_iata": "Canonical arrival airport IATA code.", "scheduled_elapsed_minutes": "Scheduled block time in minutes.",
        "distance_miles": "Scheduled route distance in statute miles.", "planned_departure_hour_local": "Scheduled departure hour at origin local time.",
        "planned_departure_weekday_local": "Scheduled departure weekday at origin local date.",
        "planned_month": "Scheduled departure month.", "planned_weekend": "Whether local departure date is Saturday or Sunday.",
        "planned_arrival_hour_local": "Scheduled arrival wall-clock hour from BTS at the destination airport.",
        "arriving_hour_utc": "UTC hour of scheduled arrival instant, derived using scheduled block time.",
    }
    if name in descriptions:
        return descriptions[name]
    return name.replace("_", " ").capitalize() + "."
