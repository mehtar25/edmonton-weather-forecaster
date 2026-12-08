"""Charts for the README and the results folder."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .evaluate import Results, error_by_month  # noqa: E402

INK = "#1d2433"
MUTED = "#6b7280"
GRID = "#e5e7eb"
COLORS = {
    "actual": "#1d2433",
    "Persistence (baseline)": "#9ca3af",
    "Climatology (baseline)": "#c4b5fd",
    "Ridge regression": "#60a5fa",
    "Random forest": "#34d399",
    "Gradient boosting": "#f97316",
}


def _style(ax, title: str, ylabel: str = ""):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=12)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)


def climate_overview(df: pd.DataFrame, path: Path) -> None:
    m = df.assign(month=df["date"].dt.month).groupby("month").agg(
        hi=("temperature_2m_max", "mean"), lo=("temperature_2m_min", "mean"),
        rec_hi=("temperature_2m_max", "max"), rec_lo=("temperature_2m_min", "min"))
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.fill_between(range(12), m["rec_lo"], m["rec_hi"], color="#dbeafe", label="Record range")
    ax.fill_between(range(12), m["lo"], m["hi"], color="#60a5fa", alpha=0.85, label="Average low to high")
    ax.axhline(0, color=MUTED, linewidth=0.8, linestyle="--")
    ax.set_xticks(range(12), months)
    ax.legend(frameon=False, loc="upper left")
    y0, y1 = df["date"].dt.year.min(), df["date"].dt.year.max()
    _style(ax, f"Edmonton's climate, {y0}–{y1}", "°C")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def forecast_vs_actual(res: Results, path: Path, days: int = 120) -> None:
    p = res.test_predictions.tail(days)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(p["date"], p["actual"], color=COLORS["actual"], linewidth=2, label="Actual high")
    ax.plot(p["date"], p[res.best_model], color=COLORS[res.best_model], linewidth=1.8,
            label=f"{res.best_model} forecast")
    ax.plot(p["date"], p["Persistence (baseline)"], color=COLORS["Persistence (baseline)"],
            linewidth=1, linestyle=":", label="Persistence (today's high)")
    ax.legend(frameon=False, loc="upper right")
    _style(ax, f"Next-day high: forecast vs actual (last {days} test days)", "°C")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def model_comparison(res: Results, path: Path) -> None:
    s = res.test_scores["MAE"].sort_values()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bars = ax.barh(s.index[::-1], s.values[::-1], color=[COLORS[n] for n in s.index[::-1]])
    for b, v in zip(bars, s.values[::-1]):
        ax.text(v + 0.05, b.get_y() + b.get_height() / 2, f"{v:.2f} °C", va="center", color=INK)
    ax.set_xlim(0, s.max() * 1.18)
    _style(ax, "Mean absolute error on unseen test years (lower is better)")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def error_by_month_chart(res: Results, path: Path) -> None:
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for name in ("Persistence (baseline)", res.best_model):
        e = error_by_month(res.test_predictions, name)
        ax.plot([months[i - 1] for i in e.index], e.values, marker="o", color=COLORS[name], label=name)
    ax.legend(frameon=False)
    _style(ax, "Forecast error by month: winter is hardest", "MAE (°C)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def feature_importance(res: Results, path: Path, top: int = 10) -> None:
    if res.importance is None:
        return
    s = res.importance.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.barh(s.index, s.values, color=COLORS[res.best_model])
    _style(ax, f"What drives the forecast ({res.best_model}, permutation importance)")
    ax.set_xlabel("Increase in MAE when the feature is shuffled (°C)", color=MUTED)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def upwind_effect(ab: dict, path: Path) -> Path:
    labels = ["Persistence\n(today's high)", f"{ab['best_local_model']}\nEdmonton data only",
              f"{ab['best_upwind_model']}\n+ 3 upwind cities"]
    vals = [ab["persistence_MAE"], ab["best_local_MAE"], ab["best_upwind_MAE"]]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    bars = ax.bar(labels, vals, color=["#9ca3af", "#bfdbfe", "#2563eb"], width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f} °C", ha="center", color=INK, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.2)
    _style(ax, "Looking upwind: weather from Jasper, Grande Prairie and Calgary", "Test MAE (°C)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def all_charts(df: pd.DataFrame, res: Results, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "climate_overview.png": lambda p: climate_overview(df, p),
        "model_comparison.png": lambda p: model_comparison(res, p),
        "forecast_vs_actual.png": lambda p: forecast_vs_actual(res, p),
        "error_by_month.png": lambda p: error_by_month_chart(res, p),
        "feature_importance.png": lambda p: feature_importance(res, p),
    }
    for name, fn in paths.items():
        fn(out / name)
    return [out / n for n in paths]
