"""Synthetic weather that behaves like Edmonton's, so tests never need the network."""

import numpy as np
import pandas as pd
import pytest

from forecaster.data import VARIABLES


def synthetic_weather(start="2015-01-01", end="2025-12-31", seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    n = len(dates)
    doy = dates.dayofyear.to_numpy()
    season = -14 * np.cos(2 * np.pi * (doy - 15) / 365.25)
    # a persistent anomaly (AR(1)) so that yesterday carries information
    anomaly = np.zeros(n)
    for i in range(1, n):
        anomaly[i] = 0.7 * anomaly[i - 1] + rng.normal(0, 3)
    tmean = 4 + season + anomaly
    tmax = tmean + 5 + rng.normal(0, 1, n)
    tmin = tmean - 5 - np.abs(rng.normal(0, 1, n))
    df = pd.DataFrame({
        "date": dates,
        "temperature_2m_max": tmax.round(1),
        "temperature_2m_min": tmin.round(1),
        "temperature_2m_mean": tmean.round(1),
        "precipitation_sum": np.clip(rng.gamma(0.4, 2, n) - 0.3, 0, None).round(1),
        "snowfall_sum": np.where(tmean < 0, rng.gamma(0.3, 1, n), 0).round(2),
        "wind_speed_10m_max": rng.uniform(5, 45, n).round(1),
        "pressure_msl_mean": (1015 - 2 * anomaly + rng.normal(0, 4, n)).round(1),
        "relative_humidity_2m_mean": rng.integers(30, 95, n),
        "cloud_cover_mean": rng.integers(0, 100, n),
    })
    # upwind cities see tomorrow's Edmonton anomaly a day early
    lead = np.roll(anomaly, -1)
    up = {"date": dates}
    for city, offset in (("jasper", -3), ("grande_prairie", -2), ("calgary", 2)):
        up[f"{city}_temperature_2m_max"] = (9 + offset + season + lead + rng.normal(0, 1.5, n)).round(1)
        up[f"{city}_temperature_2m_mean"] = (4 + offset + season + lead + rng.normal(0, 1.5, n)).round(1)
        up[f"{city}_pressure_msl_mean"] = (1015 - 2 * lead + rng.normal(0, 3, n)).round(1)
    return df[["date", *VARIABLES]], pd.DataFrame(up)


@pytest.fixture(scope="session")
def weather():
    return synthetic_weather()


@pytest.fixture(scope="session")
def small_weather():
    return synthetic_weather("2020-01-01", "2020-03-31")
