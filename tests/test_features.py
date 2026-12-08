import numpy as np
import pandas as pd

from forecaster.features import TARGET, build_features, feature_columns, latest_row, training_table


def test_target_is_tomorrows_high(weather):
    df, _ = weather
    feats = build_features(df)
    assert np.allclose(feats[TARGET].iloc[:-1].to_numpy(), df["temperature_2m_max"].iloc[1:].to_numpy())
    assert pd.isna(feats[TARGET].iloc[-1])


def test_no_future_leakage(weather):
    """Scrambling every day after t must not change any feature for day t."""
    df, up = weather
    t = 2000
    before = build_features(df, upwind=up).iloc[t]

    rng = np.random.default_rng(1)
    df2 = df.astype({c: float for c in df.columns if c != "date"})
    up2 = up.astype({c: float for c in up.columns if c != "date"})
    for frame in (df2, up2):
        for col in frame.columns.drop("date"):
            frame.loc[t + 1:, col] = rng.normal(0, 50, len(frame) - t - 1)
    after = build_features(df2, upwind=up2).iloc[t]

    cols = [c for c in before.index if c not in ("date", TARGET)]
    pd.testing.assert_series_equal(before[cols], after[cols])


def test_season_encoding_wraps_around_new_year(weather):
    df, _ = weather
    feats = build_features(df).set_index("date")
    dec31 = feats.loc["2020-12-31", ["doy_sin", "doy_cos"]].to_numpy(dtype=float)
    jan1 = feats.loc["2021-01-01", ["doy_sin", "doy_cos"]].to_numpy(dtype=float)
    jul1 = feats.loc["2021-07-01", ["doy_sin", "doy_cos"]].to_numpy(dtype=float)
    assert np.linalg.norm(dec31 - jan1) < 0.05
    assert np.linalg.norm(jan1 - jul1) > 1.5


def test_upwind_features_only_added_when_given(weather):
    df, up = weather
    local = feature_columns(build_features(df))
    both = feature_columns(build_features(df, upwind=up))
    assert not any(c.startswith("jasper_") for c in local)
    assert {"jasper_tmax", "calgary_pressure_change_1d", "grande_prairie_tmax_minus_edm"} <= set(both)


def test_training_table_has_no_missing_values(weather):
    df, up = weather
    table = training_table(df, upwind=up)
    assert table.isna().sum().sum() == 0
    assert len(table) == len(df) - 30  # 29 warm-up days for the 30-day window, 1 day with no target


def test_latest_row_is_the_last_day(weather):
    df, up = weather
    row = latest_row(df, up)
    assert len(row) == 1
    assert row["tmax"].iloc[0] == df["temperature_2m_max"].iloc[-1]
