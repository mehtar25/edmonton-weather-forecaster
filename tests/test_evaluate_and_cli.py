import json

import numpy as np
import pytest

from forecaster.cli import main
from forecaster.evaluate import metrics, run, time_split
from forecaster.features import training_table


def test_metrics_on_known_values():
    m = metrics([0, 0, 0, 0], [1, -1, 3, 0])
    assert m["MAE"] == pytest.approx(1.25)
    assert m["RMSE"] == pytest.approx(np.sqrt(11 / 4))
    assert m["within_2C"] == pytest.approx(0.75)
    assert m["bias"] == pytest.approx(0.75)


def test_time_split_is_ordered_and_disjoint(weather):
    s = time_split(training_table(weather[0]))
    assert s.train["date"].max() < s.valid["date"].min()
    assert s.valid["date"].max() < s.test["date"].min()
    assert str(s.test["date"].min().date()) == "2024-01-01"


def test_run_reports_every_model(weather):
    df, up = weather
    res = run(df, up, importance=False, quick=True)
    assert set(res.test_scores.index) == set(res.valid_scores.index)
    assert res.best_model == res.valid_scores["MAE"].idxmin()
    assert res.test_scores.loc["Persistence (baseline)", "MAE_vs_persistence"] == 0
    assert len(res.test_predictions) == len(res.split.test)


@pytest.fixture
def csv_files(tmp_path, weather):
    df, up = weather
    data, upwind = tmp_path / "edm.csv", tmp_path / "up.csv"
    df.to_csv(data, index=False)
    up.to_csv(upwind, index=False)
    return data, upwind, tmp_path / "results"


def test_cli_train_then_predict(csv_files, capsys):
    data, upwind, out = csv_files
    common = ["--data", str(data), "--upwind", str(upwind), "--out", str(out)]
    assert main([*common, "train", "--quick", "--fast", "--no-charts"]) == 0
    summary = json.loads((out / "metrics.json").read_text())
    assert summary["features"] == "local + upwind"
    assert summary["upwind_ablation"]["best_upwind_MAE"] > 0
    assert (out / "model.joblib").exists()

    assert main([*common, "predict"]) == 0
    assert "Forecast high for 2026-01-01" in capsys.readouterr().out


def test_cli_predict_without_model(csv_files, capsys):
    data, upwind, out = csv_files
    assert main(["--data", str(data), "--upwind", str(upwind), "--out", str(out), "predict"]) == 1
    assert "No trained model" in capsys.readouterr().out
