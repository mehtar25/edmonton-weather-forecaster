"""Download and load daily weather history from the Open-Meteo archive.

Open-Meteo (https://open-meteo.com) serves free historical weather data
(ERA5 reanalysis) with no API key. Data is licensed CC BY 4.0.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "snowfall_sum",
    "wind_speed_10m_max",
    "pressure_msl_mean",
    "relative_humidity_2m_mean",
    "cloud_cover_mean",
]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_CSV = DATA_DIR / "edmonton_daily_2010_2026.csv"
UPWIND_CSV = DATA_DIR / "upwind_daily_2010_2026.csv"

# Weather systems usually reach Edmonton from the west and northwest, so
# yesterday's weather in these places is an early look at tomorrow's here.
UPWIND_VARIABLES = ["temperature_2m_max", "temperature_2m_mean", "pressure_msl_mean"]


@dataclass(frozen=True)
class Location:
    name: str
    latitude: float
    longitude: float
    timezone: str


EDMONTON = Location("Edmonton, AB", 53.5461, -113.4938, "America/Edmonton")
UPWIND = {
    "jasper": Location("Jasper, AB", 52.8737, -118.0814, "America/Edmonton"),
    "grande_prairie": Location("Grande Prairie, AB", 55.1707, -118.7947, "America/Edmonton"),
    "calgary": Location("Calgary, AB", 51.0447, -114.0719, "America/Edmonton"),
}


def archive_url(start: str, end: str, location: Location = EDMONTON,
                variables: list[str] = VARIABLES) -> str:
    params = {
        "latitude": location.latitude,
        "longitude": location.longitude,
        "start_date": start,
        "end_date": end,
        "daily": ",".join(variables),
        "timezone": location.timezone,
    }
    return f"{ARCHIVE_URL}?{urllib.parse.urlencode(params)}"


def parse_response(payload: dict, variables: list[str] = VARIABLES) -> pd.DataFrame:
    """Turn an Open-Meteo JSON response into a tidy daily DataFrame."""
    if payload.get("error"):
        raise ValueError(f"Open-Meteo error: {payload.get('reason', 'unknown')}")
    daily = payload["daily"]
    df = pd.DataFrame(daily).rename(columns={"time": "date"})
    df["date"] = pd.to_datetime(df["date"])
    return df[["date", *variables]]


def fetch_daily(start: str, end: str | None = None, location: Location = EDMONTON,
                variables: list[str] = VARIABLES, timeout: int = 60) -> pd.DataFrame:
    """Download daily history. The archive lags real time by about 5 days."""
    end = end or (date.today() - timedelta(days=6)).isoformat()
    with urllib.request.urlopen(archive_url(start, end, location, variables), timeout=timeout) as resp:
        return parse_response(json.load(resp), variables)


def fetch_upwind(start: str, end: str | None = None) -> pd.DataFrame:
    """Daily history for every upwind city, as one wide table."""
    frames = []
    for key, loc in UPWIND.items():
        df = fetch_daily(start, end, loc, UPWIND_VARIABLES).set_index("date")
        frames.append(df.add_prefix(f"{key}_"))
    return pd.concat(frames, axis=1).reset_index()


def load_upwind(path: str | Path = UPWIND_CSV) -> pd.DataFrame | None:
    path = Path(path)
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["date"])


def load_csv(path: str | Path = DEFAULT_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    validate(df)
    return df


def validate(df: pd.DataFrame) -> None:
    """Fail loudly on data that would silently corrupt the features."""
    missing = [c for c in ["date", *VARIABLES] if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if not df["date"].is_monotonic_increasing or df["date"].duplicated().any():
        raise ValueError("dates must be unique and sorted")
    gaps = df["date"].diff().dt.days.dropna()
    if (gaps != 1).any():
        first = df["date"][gaps[gaps != 1].index[0]].date()
        raise ValueError(f"dates are not consecutive (gap before {first})")
    if (df["temperature_2m_min"] > df["temperature_2m_max"]).any():
        raise ValueError("found a day where the minimum is above the maximum")


def _append(path: Path, fetch, validator=None) -> pd.DataFrame:
    old = pd.read_csv(path, parse_dates=["date"]) if path.exists() else None
    start = "2010-01-01" if old is None else (old["date"].max() + timedelta(days=1)).date().isoformat()
    if old is not None and start > (date.today() - timedelta(days=6)).isoformat():
        return old  # already up to date
    new = fetch(start)
    df = new if old is None else pd.concat([old, new], ignore_index=True)
    df = df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    if validator:
        validator(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def update_csv(path: str | Path = DEFAULT_CSV, upwind_path: str | Path = UPWIND_CSV) -> pd.DataFrame:
    """Append any new days since the last row of each CSV and save them."""
    df = _append(Path(path), lambda start: fetch_daily(start), validate)
    _append(Path(upwind_path), lambda start: fetch_upwind(start))
    return df
