"""Command-line interface.

    python -m forecaster update      # download any new days into data/
    python -m forecaster train       # evaluate all models, write results/ and charts
    python -m forecaster predict     # forecast tomorrow's high from the latest data
"""

from __future__ import annotations

import argparse
import json
from datetime import timedelta
from pathlib import Path

import joblib

from . import __version__
from .data import DEFAULT_CSV, UPWIND_CSV, load_csv, load_upwind, update_csv
from .evaluate import run
from .features import latest_row
from .plots import all_charts, upwind_effect

ROOT = Path(__file__).resolve().parent.parent


def cmd_update(args) -> int:
    df = update_csv(args.data, args.upwind)
    print(f"{len(df):,} days saved to {args.data} (latest: {df['date'].max().date()})")
    return 0


def cmd_train(args) -> int:
    df = load_csv(args.data)
    upwind = None if args.local_only else load_upwind(args.upwind)
    print(f"Loaded {len(df):,} days ({df['date'].min().date()} to {df['date'].max().date()})"
          + ("" if upwind is None else " + upwind cities (Jasper, Grande Prairie, Calgary)"))
    print("Cross-validating 5 models on 2010-2023, then testing on 2024 onward...")
    res = run(df, upwind, importance=not args.fast, quick=args.quick)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ablation = None
    if upwind is not None:
        local = run(df, None, importance=False, quick=args.quick)
        ablation = {
            "persistence_MAE": float(res.test_scores.loc["Persistence (baseline)", "MAE"]),
            "best_local_model": local.best_model,
            "best_local_MAE": float(local.test_scores.loc[local.best_model, "MAE"]),
            "best_upwind_model": res.best_model,
            "best_upwind_MAE": float(res.test_scores.loc[res.best_model, "MAE"]),
        }

    s = res.split
    print(f"Train {len(s.train):,} days · validation {len(s.valid):,} · test {len(s.test):,} "
          f"({s.test['date'].min().date()} to {s.test['date'].max().date()})\n")
    table = res.test_scores[["MAE", "RMSE", "R2", "within_2C", "MAE_vs_persistence"]].sort_values("MAE")
    print("Test-set results (next-day maximum temperature)")
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\nChosen by cross-validation: {res.best_model}")
    if ablation:
        print(f"Upwind cities cut the best model's error from {ablation['best_local_MAE']:.2f} °C "
              f"(local data only) to {ablation['best_upwind_MAE']:.2f} °C")

    summary = {
        "data": {"days": len(df), "start": str(df["date"].min().date()), "end": str(df["date"].max().date())},
        "split": {"train_days": len(s.train), "valid_days": len(s.valid), "test_days": len(s.test)},
        "features": "local + upwind" if upwind is not None else "local only",
        "best_model": res.best_model,
        "upwind_ablation": ablation,
        "test": res.test_scores.round(4).to_dict(orient="index"),
        "cross_validation": res.valid_scores.round(4).to_dict(orient="index"),
        "top_features": None if res.importance is None else res.importance.head(10).round(4).to_dict(),
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    res.test_predictions.to_csv(out / "test_predictions.csv", index=False)
    joblib.dump({"model": res.models[res.best_model], "name": res.best_model,
                 "uses_upwind": upwind is not None}, out / "model.joblib")

    if not args.no_charts:
        charts = all_charts(df, res, out / "figures")
        if ablation:
            charts.append(upwind_effect(ablation, out / "figures" / "upwind_effect.png"))
        print(f"Charts: {', '.join(p.name for p in charts)}")
    print(f"Saved results to {out}/")
    return 0


def cmd_predict(args) -> int:
    model_path = Path(args.out) / "model.joblib"
    if not model_path.exists():
        print("No trained model yet. Run: python -m forecaster train")
        return 1
    bundle = joblib.load(model_path)
    df = load_csv(args.data)
    upwind = load_upwind(args.upwind) if bundle.get("uses_upwind") else None
    last_day = df["date"].max()
    if upwind is not None and upwind["date"].max() < last_day:
        print("Upwind data is behind the Edmonton data. Run: python -m forecaster update")
        return 1
    pred = float(bundle["model"].predict(latest_row(df, upwind))[0])
    target_day = (last_day + timedelta(days=1)).date()
    print(f"Latest data: {last_day.date()} (high {df['temperature_2m_max'].iloc[-1]:.1f} °C)")
    print(f"Forecast high for {target_day}: {pred:.1f} °C  [{bundle['name']}]")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="forecaster", description="Forecast Edmonton's next-day high temperature.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--data", default=str(DEFAULT_CSV), help="daily weather CSV")
    p.add_argument("--upwind", default=str(UPWIND_CSV), help="upwind cities CSV")
    p.add_argument("--out", default=str(ROOT / "results"), help="results folder")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("update", help="download new days from Open-Meteo").set_defaults(func=cmd_update)
    t = sub.add_parser("train", help="train and evaluate all models")
    t.add_argument("--no-charts", action="store_true", help="skip the PNG charts")
    t.add_argument("--fast", action="store_true", help="skip permutation importance")
    t.add_argument("--local-only", action="store_true", help="use Edmonton's own data only")
    t.add_argument("--quick", action="store_true", help="smaller ensembles (for tests and CI)")
    t.set_defaults(func=cmd_train)
    sub.add_parser("predict", help="forecast the day after the latest data").set_defaults(func=cmd_predict)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
