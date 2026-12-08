import numpy as np
import pandas as pd

from forecaster.features import TARGET, feature_columns, training_table
from forecaster.models import Climatology, Persistence, make_models


def _season_frame(dates):
    doy = pd.DatetimeIndex(dates).dayofyear.to_numpy()
    return pd.DataFrame({"doy_sin": np.sin(2 * np.pi * doy / 365.25),
                         "doy_cos": np.cos(2 * np.pi * doy / 365.25)})


def test_persistence_returns_todays_high():
    X = pd.DataFrame({"tmax": [1.0, -5.5, 20.0]})
    assert Persistence().fit(X).predict(X).tolist() == [1.0, -5.5, 20.0]


def test_climatology_next_day_wraps_year_end():
    days = Climatology._next_doy(_season_frame(["2021-12-31", "2021-01-01", "2021-06-30"]))
    assert days[0] in (1, 366)  # 31 Dec -> 1 Jan (or leap day 366)
    assert abs(days[1] - 2) <= 1
    assert abs(days[2] - 182) <= 1


def test_climatology_learns_seasonal_cycle():
    dates = pd.date_range("2010-01-01", "2019-12-31")
    X = _season_frame(dates)
    nxt = (pd.DatetimeIndex(dates) + pd.Timedelta(days=1)).dayofyear.to_numpy()
    y = -14 * np.cos(2 * np.pi * (nxt - 15) / 365.25) + 9
    pred = Climatology().fit(X, y).predict(X)
    assert np.abs(pred - y).mean() < 0.5


def test_ml_models_beat_persistence_on_synthetic_data(weather):
    df, up = weather
    table = training_table(df, upwind=up)
    train, test = table[table["date"] < "2024-01-01"], table[table["date"] >= "2024-01-01"]
    cols = feature_columns(table)
    maes = {}
    for name, model in make_models(quick=True).items():
        model.fit(train[cols], train[TARGET])
        maes[name] = np.abs(model.predict(test[cols]) - test[TARGET]).mean()
    for name in ("Ridge regression", "Random forest", "Gradient boosting"):
        assert maes[name] < maes["Persistence (baseline)"], name
