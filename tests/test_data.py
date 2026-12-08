import pandas as pd
import pytest

from forecaster.data import DEFAULT_CSV, UPWIND_CSV, VARIABLES, archive_url, load_csv, parse_response, validate


def test_archive_url_has_location_dates_and_variables():
    url = archive_url("2020-01-01", "2020-12-31")
    assert "latitude=53.5461" in url and "longitude=-113.4938" in url
    assert "start_date=2020-01-01" in url and "end_date=2020-12-31" in url
    assert "temperature_2m_max" in url and "pressure_msl_mean" in url


def test_parse_response_builds_tidy_frame():
    payload = {"daily": {"time": ["2020-01-01", "2020-01-02"], **{v: [1.0, 2.0] for v in VARIABLES}}}
    df = parse_response(payload)
    assert list(df.columns) == ["date", *VARIABLES]
    assert df["date"].dtype.kind == "M"
    assert len(df) == 2


def test_parse_response_raises_on_api_error():
    with pytest.raises(ValueError, match="bad date"):
        parse_response({"error": True, "reason": "bad date"})


def test_validate_rejects_gaps(small_weather):
    df, _ = small_weather
    with pytest.raises(ValueError, match="consecutive"):
        validate(df.drop(index=10).reset_index(drop=True))


def test_validate_rejects_min_above_max(small_weather):
    df = small_weather[0].copy()
    df.loc[5, "temperature_2m_min"] = df.loc[5, "temperature_2m_max"] + 1
    with pytest.raises(ValueError, match="minimum"):
        validate(df)


def test_bundled_data_is_clean():
    df = load_csv(DEFAULT_CSV)
    assert len(df) > 6000
    assert df.isna().sum().sum() == 0
    up = pd.read_csv(UPWIND_CSV, parse_dates=["date"])
    assert up["date"].equals(df["date"])
