"""Turn daily weather into a supervised learning table.

Each row describes day *t* using only what is known by the end of day *t*,
and the target is the maximum temperature on day *t + 1*. Nothing from
day *t + 1* or later may leak into the features; ``tests/test_features.py``
checks this by changing future values and confirming the features do not move.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_SOURCE = "temperature_2m_max"
TARGET = "target_tmax_next_day"


UPWIND_CITIES = ("jasper", "grande_prairie", "calgary")


def build_features(df: pd.DataFrame, horizon: int = 1, upwind: pd.DataFrame | None = None) -> pd.DataFrame:
    out = pd.DataFrame({"date": df["date"]})

    # what happened today
    out["tmax"] = df["temperature_2m_max"]
    out["tmin"] = df["temperature_2m_min"]
    out["tmean"] = df["temperature_2m_mean"]
    out["precip"] = df["precipitation_sum"]
    out["snow"] = df["snowfall_sum"]
    out["wind_max"] = df["wind_speed_10m_max"]
    out["pressure"] = df["pressure_msl_mean"]
    out["humidity"] = df["relative_humidity_2m_mean"]
    out["cloud"] = df["cloud_cover_mean"]
    out["diurnal_range"] = df["temperature_2m_max"] - df["temperature_2m_min"]

    # recent history (shift(k) looks k days back, never forward)
    for k in (1, 2, 3, 7):
        out[f"tmax_lag{k}"] = df["temperature_2m_max"].shift(k)
    out["tmean_lag1"] = df["temperature_2m_mean"].shift(1)
    out["tmax_change_1d"] = out["tmax"] - out["tmax_lag1"]

    # pressure tendency: a falling barometer often means a change is coming
    out["pressure_change_1d"] = df["pressure_msl_mean"].diff(1)
    out["pressure_change_3d"] = df["pressure_msl_mean"].diff(3)

    # rolling windows end today (inclusive), so they only use the past
    out["tmax_roll7"] = df["temperature_2m_max"].rolling(7).mean()
    out["tmax_roll30"] = df["temperature_2m_max"].rolling(30).mean()
    out["tmax_std7"] = df["temperature_2m_max"].rolling(7).std()
    out["precip_3d"] = df["precipitation_sum"].rolling(3).sum()
    out["snow_7d"] = df["snowfall_sum"].rolling(7).sum()

    # season, encoded on a circle so 31 Dec sits next to 1 Jan
    doy = df["date"].dt.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    if upwind is not None:
        up = df[["date"]].merge(upwind, on="date", how="left")
        for city in UPWIND_CITIES:
            if f"{city}_temperature_2m_max" not in up:
                continue
            tmax = up[f"{city}_temperature_2m_max"]
            pres = up[f"{city}_pressure_msl_mean"]
            out[f"{city}_tmax"] = tmax
            out[f"{city}_tmax_minus_edm"] = tmax - df["temperature_2m_max"]
            out[f"{city}_tmean_change_1d"] = up[f"{city}_temperature_2m_mean"].diff(1)
            out[f"{city}_pressure"] = pres
            out[f"{city}_pressure_change_1d"] = pres.diff(1)

    out[TARGET] = df[TARGET_SOURCE].shift(-horizon)
    return out


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in ("date", TARGET)]


def training_table(df: pd.DataFrame, horizon: int = 1, upwind: pd.DataFrame | None = None) -> pd.DataFrame:
    """Features plus target, with the warm-up rows and the final unlabeled rows removed."""
    return build_features(df, horizon, upwind).dropna().reset_index(drop=True)


def latest_row(df: pd.DataFrame, upwind: pd.DataFrame | None = None) -> pd.DataFrame:
    """Features for the most recent day, used to forecast the next one."""
    feats = build_features(df, upwind=upwind)
    return feats.iloc[[-1]][feature_columns(feats)]
