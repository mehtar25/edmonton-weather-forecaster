"""Train every model on the past and score it on later years it never saw.

Weather is a time series, so a random train/test split would let a model
peek at days surrounding the ones it is tested on. Everything here splits
by date:

1. **Model selection** uses expanding-window cross-validation on 2010-2023:
   train on the early years, score on the next year, repeat.
2. The chosen model is refit on all of 2010-2023 and scored **once** on
   2024 onward, which no step above has seen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .features import TARGET, feature_columns, training_table
from .models import make_models

TRAIN_END = "2022-12-31"
VALID_END = "2023-12-31"
CV_YEARS = (2019, 2020, 2021, 2022, 2023)


@dataclass
class Split:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame
    features: list[str] = field(default_factory=list)


def time_split(table: pd.DataFrame, train_end: str = TRAIN_END, valid_end: str = VALID_END) -> Split:
    train = table[table["date"] <= train_end]
    valid = table[(table["date"] > train_end) & (table["date"] <= valid_end)]
    test = table[table["date"] > valid_end]
    if min(len(train), len(valid), len(test)) == 0:
        raise ValueError("each of train, valid and test needs at least one row")
    return Split(train, valid, test, feature_columns(table))


def metrics(y_true, y_pred) -> dict[str, float]:
    err = np.asarray(y_pred) - np.asarray(y_true)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "within_2C": float(np.mean(np.abs(err) <= 2.0)),
        "bias": float(np.mean(err)),
    }


@dataclass
class Results:
    split: Split
    models: dict
    valid_scores: pd.DataFrame  # mean cross-validation scores per model
    test_scores: pd.DataFrame
    test_predictions: pd.DataFrame
    best_model: str
    importance: pd.Series | None = None


def run(df: pd.DataFrame, upwind: pd.DataFrame | None = None, random_state: int = 42,
        importance: bool = True, quick: bool = False) -> Results:
    split = time_split(training_table(df, upwind=upwind))
    Xtr, ytr = split.train[split.features], split.train[TARGET]
    Xva, yva = split.valid[split.features], split.valid[TARGET]
    Xte, yte = split.test[split.features], split.test[TARGET]

    Xtv = pd.concat([Xtr, Xva])
    ytv = pd.concat([ytr, yva])
    dates = pd.concat([split.train["date"], split.valid["date"]])
    valid_scores = cross_validate(Xtv, ytv, dates, random_state, quick=quick)

    # pick the model with the lowest cross-validated error, then refit every
    # model on 2010-2023 and score the untouched test years exactly once
    best = valid_scores["MAE"].idxmin()
    fitted = make_models(random_state, quick)
    test_rows = {}
    preds = pd.DataFrame({"date": split.test["date"].to_numpy(), "actual": yte.to_numpy()})
    for name, model in fitted.items():
        model.fit(Xtv, ytv)
        p = model.predict(Xte)
        preds[name] = p
        test_rows[name] = metrics(yte, p)
    test_scores = pd.DataFrame(test_rows).T

    base = test_scores.loc["Persistence (baseline)", "MAE"]
    test_scores["MAE_vs_persistence"] = 1 - test_scores["MAE"] / base

    imp = None
    if importance:
        r = permutation_importance(fitted[best], Xte, yte, n_repeats=5, random_state=random_state,
                                   scoring="neg_mean_absolute_error")
        imp = pd.Series(r.importances_mean, index=split.features).sort_values(ascending=False)

    return Results(split, fitted, valid_scores, test_scores, preds, best, imp)


def cross_validate(X: pd.DataFrame, y: pd.Series, dates: pd.Series, random_state: int = 42,
                   years: tuple[int, ...] = CV_YEARS, quick: bool = False) -> pd.DataFrame:
    """Expanding-window CV: for each year, train on all earlier years and score on that year."""
    years_of = pd.to_datetime(dates).dt.year.to_numpy()
    scores: dict[str, list[dict]] = {}
    for year in years:
        tr, te = years_of < year, years_of == year
        if not tr.any() or not te.any():
            continue
        for name, model in make_models(random_state, quick).items():
            model.fit(X[tr], y[tr])
            scores.setdefault(name, []).append(metrics(y[te], model.predict(X[te])))
    return pd.DataFrame({name: pd.DataFrame(rows).mean() for name, rows in scores.items()}).T


def error_by_month(preds: pd.DataFrame, model: str) -> pd.Series:
    err = (preds[model] - preds["actual"]).abs()
    return err.groupby(pd.to_datetime(preds["date"]).dt.month).mean()
