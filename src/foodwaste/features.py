"""Feature engineering for next-day demand forecasting.

Every lag/rolling feature is shifted so that a forecast for day *D* only uses
information available at closing time on day *D-1* (when tomorrow's prep list
is written). Sales on stock-out days are *censored* (true demand was higher),
so the target is ``demand_est``: sales scaled up by how early the item sold out.
"""

from __future__ import annotations

import pandas as pd

KEYS = ["outlet_id", "item_id"]
TARGET = "demand_est"  # sales unconstrained for stock-outs, see data.py

CATEGORICAL = ["outlet_id", "item_id", "category", "outlet_type"]
NUMERIC = [
    "day_of_week",
    "is_weekend",
    "month",
    "day_of_month",
    "is_public_holiday",
    "is_festival",
    "is_festival_eve",
    "is_navratri",
    "temp_c",
    "rain_mm",
    "is_rainy",
    "is_promo",
    "is_veg",
    "shelf_life_hrs",
    "carryover_allowed",
    "menu_price_inr",
    "lag_1",
    "lag_7",
    "lag_14",
    "roll_mean_7",
    "roll_mean_28",
    "roll_std_7",
    "same_dow_mean_4w",
    "stockout_rate_28",
]
FEATURES = CATEGORICAL + NUMERIC


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with model features added."""
    out = df.sort_values(KEYS + ["date"]).copy()
    out["month"] = out["date"].dt.month
    out["day_of_month"] = out["date"].dt.day
    out["day_of_week"] = out["date"].dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_rainy"] = (out["rain_mm"] > 5).astype(int)

    g = out.groupby(KEYS, sort=False)[TARGET]
    out["lag_1"] = g.shift(1)
    out["lag_7"] = g.shift(7)
    out["lag_14"] = g.shift(14)
    shifted = g.shift(1)
    sg = shifted.groupby([out[k] for k in KEYS], sort=False)
    out["roll_mean_7"] = sg.transform(lambda s: s.rolling(7, min_periods=3).mean())
    out["roll_mean_28"] = sg.transform(lambda s: s.rolling(28, min_periods=7).mean())
    out["roll_std_7"] = sg.transform(lambda s: s.rolling(7, min_periods=3).std())
    out["same_dow_mean_4w"] = (
        out[["lag_7", "lag_14"]]
        .assign(lag_21=g.shift(21), lag_28=g.shift(28))
        .mean(axis=1, skipna=True)
    )
    so = out.groupby(KEYS, sort=False)["stockout"].shift(1)
    out["stockout_rate_28"] = so.groupby([out[k] for k in KEYS], sort=False).transform(
        lambda s: s.rolling(28, min_periods=7).mean()
    )
    for c in CATEGORICAL:
        out[c] = out[c].astype("category")
    return out.sort_index()


def model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Rows with complete history (drop the first four weeks of each series)."""
    return df.dropna(subset=["lag_14", "roll_mean_28", "same_dow_mean_4w"])
