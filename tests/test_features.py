from __future__ import annotations

import numpy as np
import pandas as pd

from howitdelays.features import (
    _add_weather_features, _build_batch, _clock_minutes, _feature_columns, _local_to_utc,
)


def test_clock_parser_handles_2400_and_invalid_minutes():
    minutes, rollover = _clock_minutes(pd.Series(["0000", "2359", "2400", "1260", "-1"]))
    assert minutes.iloc[0] == 0 and not rollover.iloc[0]
    assert minutes.iloc[1] == 23 * 60 + 59
    assert minutes.iloc[2] == 0 and rollover.iloc[2]
    assert pd.isna(minutes.iloc[3])
    assert pd.isna(minutes.iloc[4])


def test_local_to_utc_has_explicit_daylight_saving_policy():
    local = pd.Series(pd.to_datetime(["2025-03-09 02:30", "2025-11-02 01:30"]))
    zones = pd.Series(["America/New_York", "America/New_York"])
    utc, ambiguous = _local_to_utc(local, zones)
    assert utc.iloc[0] == pd.Timestamp("2025-03-09T07:00:00Z")
    assert utc.iloc[1] == pd.Timestamp("2025-11-02T06:30:00Z")
    assert ambiguous == 1


def test_weather_features_exclude_observations_at_prediction_instant():
    prediction = pd.Timestamp("2025-01-01T12:00:00Z")
    times = pd.date_range("2025-01-01T09:00:00Z", periods=4, freq="h").asi8
    temperatures = np.array([5.0, 10.0, 15.0, 999.0])
    precipitation = np.array([1.0, 2.0, 3.0, 100.0])
    values = {name: np.full(4, np.nan) for name in (
        "temperature_2m", "relative_humidity_2m", "dew_point_2m", "precipitation", "rain",
        "snowfall", "snow_depth", "pressure_msl", "cloud_cover", "wind_speed_10m", "wind_gusts_10m",
    )}
    values["temperature_2m"] = temperatures
    values["precipitation"] = precipitation
    prefix = {}
    for name, array in values.items():
        valid = np.isfinite(array)
        prefix[name] = (
            np.concatenate(([0.0], np.cumsum(np.where(valid, array, 0.0)))),
            np.concatenate(([0], np.cumsum(valid))),
        )
    weather = {"ATL": {"times": times, "values": values, "prefix": prefix}}
    frame = pd.DataFrame({
        "origin_iata": ["ATL"], "prediction_time_utc": [prediction],
    })
    result, matched = _add_weather_features(frame, weather)
    assert matched == 1
    assert result.loc[0, "wx_temperature_2m_latest"] == 15.0
    assert result.loc[0, "wx_temperature_2m_mean_3h"] == 10.0
    assert result.loc[0, "wx_precipitation_sum_3h"] == 6.0


def test_weather_is_unmatched_when_airport_has_no_prior_observation():
    frame = pd.DataFrame({
        "origin_iata": ["ATL"],
        "prediction_time_utc": [pd.Timestamp("2025-01-01T08:00:00Z")],
    })
    result, matched = _add_weather_features(frame, {
        "ATL": {"times": np.array([pd.Timestamp("2025-01-01T09:00:00Z").value]),
                "values": {}, "prefix": {}},
    })
    assert matched == 0
    assert pd.isna(result.loc[0, "wx_temperature_2m_latest"])


def test_overnight_cross_timezone_arrival_uses_scheduled_block_time():
    raw = pd.DataFrame({
        "FlightDate": ["2025-01-01"], "Reporting_Airline": ["AA"],
        "Origin": ["JFK"], "Dest": ["LAX"], "CRSDepTime": ["2200"],
        "CRSArrTime": ["0100"], "CRSElapsedTime": ["360"], "Distance": ["2475"],
        "Cancelled": ["0"], "Diverted": ["0"], "ArrDel15": ["0"],
    })
    airports = {
        "JFK": {"timezone": "America/New_York", "latitude_deg": 40.6, "longitude_deg": -73.8},
        "LAX": {"timezone": "America/Los_Angeles", "latitude_deg": 33.9, "longitude_deg": -118.4},
    }
    built, stats = _build_batch(raw, airports, {})
    assert stats["eligible_rows"] == 1
    assert built.loc[0, "scheduled_departure_utc"] == pd.Timestamp("2025-01-02T03:00:00Z")
    assert built.loc[0, "scheduled_arrival_utc"] == pd.Timestamp("2025-01-02T09:00:00Z")
    assert built.loc[0, "planned_arrival_hour_local"] == 1
    assert built.loc[0, "split"] == "train"


def test_feature_list_excludes_label_and_rejects_leakage_fields():
    assert _feature_columns(pd.DataFrame({"airline": ["AA"], "label_arr_del15": [1]})) == ["airline"]
    try:
        _feature_columns(pd.DataFrame({"DepDelay": [0], "label_arr_del15": [1]}))
    except AssertionError as error:
        assert "DepDelay" in str(error)
    else:
        raise AssertionError("leakage feature was not rejected")
