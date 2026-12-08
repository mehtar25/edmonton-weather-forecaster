"""Forecasting models, from simple baselines to gradient boosting.

A model is only worth something if it beats the obvious guesses, so two
baselines come first:

* **Persistence**: tomorrow's high equals today's high.
* **Climatology**: tomorrow's high equals the average high for that date
  of the year, learned from the training years only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class Persistence(BaseEstimator, RegressorMixin):
    """Predicts that tomorrow's maximum equals today's."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["tmax"].to_numpy()


class Climatology(BaseEstimator, RegressorMixin):
    """Predicts the long-run average maximum for tomorrow's day of the year.

    Averages are smoothed with a circular window so a single unusual year
    does not create spikes on particular dates.
    """

    def __init__(self, window: int = 15):
        self.window = window

    @staticmethod
    def _next_doy(X: pd.DataFrame) -> np.ndarray:
        doy = np.round(np.arctan2(X["doy_sin"], X["doy_cos"]) / (2 * np.pi) * 365.25).astype(int)
        doy = np.where(doy <= 0, doy + 365, doy)
        return (doy % 366) + 1

    def fit(self, X: pd.DataFrame, y):
        days = self._next_doy(X)
        means = pd.Series(np.asarray(y)).groupby(days).mean().reindex(range(1, 367))
        means = means.interpolate(limit_direction="both")
        padded = pd.concat([means.iloc[-self.window:], means, means.iloc[: self.window]])
        smoothed = padded.rolling(2 * self.window + 1, center=True).mean()
        self.table_ = smoothed.iloc[self.window: -self.window].to_numpy()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.table_[self._next_doy(X) - 1]


def make_models(random_state: int = 42, quick: bool = False) -> dict[str, BaseEstimator]:
    """All models to compare. ``quick`` shrinks the ensembles for fast tests."""
    trees, rounds = (40, 80) if quick else (300, 400)
    return {
        "Persistence (baseline)": Persistence(),
        "Climatology (baseline)": Climatology(),
        "Ridge regression": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "Random forest": RandomForestRegressor(
            n_estimators=trees, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=random_state
        ),
        "Gradient boosting": HistGradientBoostingRegressor(
            max_iter=rounds, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30,
            l2_regularization=1.0, random_state=random_state
        ),
    }
