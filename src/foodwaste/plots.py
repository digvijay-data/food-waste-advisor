"""Static report figures (matplotlib). Shared colours keep every chart consistent."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, INK, INK2, GRID = "#a3a3a3", "#191919", "#666666", "#e6e6e6"
POLICY_COLORS = {
    "Chef's rule (current)": GREY,
    "AI forecast (mean)": AQUA,
    "AI + newsvendor (recommended)": BLUE,
}

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
    }
)


def _inr(x: float) -> str:
    if abs(x) >= 1e5:
        return f"₹{x / 1e5:.1f} L"
    if abs(x) >= 1e3:
        return f"₹{x / 1e3:.0f} K"
    return f"₹{x:.0f}"


def waste_by_category(df: pd.DataFrame, path: Path) -> None:
    g = df.groupby("category")["waste_cost_inr"].sum().sort_values()
    rate = df.groupby("category").apply(
        lambda x: x["wasted_qty"].sum() / x["prepared_qty"].sum(), include_groups=False
    )
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.barh(g.index, g.values, color=BLUE, height=0.6)
    ax.grid(axis="y", visible=False)
    for i, (cat, v) in enumerate(g.items()):
        ax.text(v, i, f"  {_inr(v)} · {100 * rate[cat]:.0f}% of prep", va="center", color=INK, fontsize=9)
    ax.set_xlim(0, g.max() * 1.45)
    ax.xaxis.set_major_formatter(lambda v, _: _inr(v))
    ax.set_title("Food cost wasted by menu category (2 years, 4 outlets)")
    fig.savefig(path)
    plt.close(fig)


def waste_heatmap(df: pd.DataFrame, path: Path) -> None:
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    p = df.groupby(["outlet_name", "day_of_week"])[["wasted_qty", "prepared_qty"]].sum()
    rate = (p["wasted_qty"] / p["prepared_qty"]).unstack() * 100
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    im = ax.imshow(rate.values, cmap="Blues", aspect="auto", vmin=0, vmax=np.nanmax(rate.values) * 1.1)
    ax.set_xticks(range(7), days)
    ax.set_yticks(range(len(rate.index)), rate.index)
    ax.grid(False)
    for (i, j), v in np.ndenumerate(rate.values):
        ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=9,
                color="white" if v > np.nanmax(rate.values) * 0.6 else INK)
    ax.set_title("Waste rate (% of portions prepared) by outlet and weekday")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02).outline.set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def forecast_vs_actual(frame: pd.DataFrame, mean: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                       title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.fill_between(frame["date"], lo, hi, color=BLUE, alpha=0.15, linewidth=0, label="80% forecast range")
    ax.plot(frame["date"], frame["true_demand"], color=INK2, lw=1.2, label="Actual demand")
    ax.plot(frame["date"], mean, color=BLUE, lw=2, label="Forecast")
    ax.set_ylabel("Portions per day")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_ylim(0, max(np.max(hi), frame["true_demand"].max()) * 1.2)
    ax.legend(loc="upper left", ncol=3)
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


def policy_comparison(kpis: pd.DataFrame, path: Path) -> None:
    panels = [
        ("waste_kg", "Food wasted (kg)", lambda v: f"{v / 1000:.1f} t"),
        ("stockout_days_%", "Item-days sold out (%)", lambda v: f"{v:.0f}%"),
        ("contribution_inr", "Contribution margin (₹)", _inr),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    labels = [p.replace(" (", "\n(") for p in kpis.index]
    for ax, (col, title, fmt) in zip(axes, panels):
        vals = kpis[col].to_numpy()
        ax.bar(range(len(vals)), vals, color=[POLICY_COLORS[p] for p in kpis.index], width=0.6)
        ax.set_xticks(range(len(vals)), labels, fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        for i, v in enumerate(vals):
            ax.text(i, v, fmt(v), ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_ylim(0, vals.max() * 1.18)
        ax.set_title(title, fontsize=11)
    fig.suptitle("Test period (Sep-Dec 2025): same customers, three production policies",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


FEATURE_LABELS = {
    "same_dow_mean_4w": "Avg of last 4 same weekdays",
    "roll_mean_28": "28-day average",
    "roll_mean_7": "7-day average",
    "roll_std_7": "7-day volatility",
    "outlet_id": "Outlet",
    "item_id": "Menu item",
    "day_of_week": "Day of week",
    "is_public_holiday": "Public holiday",
    "is_promo": "Promotion running",
    "lag_1": "Yesterday's demand",
    "lag_7": "Same day last week",
    "lag_14": "Same day 2 weeks ago",
    "rain_mm": "Rainfall (mm)",
    "temp_c": "Temperature",
    "stockout_rate_28": "Recent stock-out rate",
    "is_festival": "Festival day",
    "is_festival_eve": "Festival eve",
    "is_navratri": "Navratri",
    "month": "Month",
    "day_of_month": "Day of month",
}


def feature_importance(imp: pd.Series, path: Path) -> None:
    imp = imp.sort_values().tail(12)
    imp.index = [FEATURE_LABELS.get(i, i) for i in imp.index]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(imp.index, imp.values, color=BLUE, height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Increase in MAE when the feature is shuffled (portions)")
    ax.set_title("What drives the demand forecast (permutation importance)")
    fig.savefig(path)
    plt.close(fig)


def waste_pareto(df: pd.DataFrame, path: Path, top: int = 12) -> None:
    g = df.groupby("item_name")["waste_cost_inr"].sum().sort_values(ascending=False)
    cum = 100 * g.cumsum() / g.sum()
    g, cum = g.head(top), cum.head(top)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(range(len(g)), g.values, color=BLUE, width=0.6)
    ax.set_xticks(range(len(g)), g.index, rotation=35, ha="right", fontsize=9)
    ax.yaxis.set_major_formatter(lambda v, _: _inr(v))
    ax.grid(axis="x", visible=False)
    for i, c in enumerate(cum.values):
        if i in (2, 5, top - 1):
            ax.annotate(f"top {i + 1} = {c:.0f}% of waste cost", (i, g.values[i]),
                        xytext=(4, 22), textcoords="offset points", ha="left", fontsize=8, color=INK2,
                        arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    ax.set_title("A few items drive most of the waste cost")
    fig.savefig(path)
    plt.close(fig)
