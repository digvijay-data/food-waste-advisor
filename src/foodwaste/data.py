"""Synthetic but realistic daily sales log for a multi-outlet Indian food business.

Why synthetic? Kitchen-level production and waste logs are almost never public.
The generator encodes known demand drivers (weekday pattern by outlet type,
public holidays, festivals, Navratri, monsoon rain, temperature, promotions,
slow growth) and over-dispersed negative-binomial noise. The kitchen's
production decisions follow a typical *chef's rule of thumb*: "average of the
last four same weekdays plus a 20 % buffer". Waste and stock-outs then fall out
of the inventory mechanics in :mod:`foodwaste.simulation`.

The ``true_demand`` column is only possible because the data is simulated. It
is **never** used as a model feature; it is kept so that alternative
production policies can be replayed fairly (see :mod:`foodwaste.advisor`).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FESTIVALS, MENU, NAVRATRI, OUTLETS, PUBLIC_HOLIDAYS, MenuItem, Outlet
from .simulation import inventory_step

DEFAULT_START = date(2024, 1, 1)
DEFAULT_END = date(2025, 12, 31)
NB_DISPERSION = 15.0  # variance = mu + mu^2 / k
CHEF_BUFFER = 1.25
CHEF_STOCKOUT_BUMP = 1.20
SERVICE_HOURS = 14.0  # 08:00 - 22:00
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "kitchen_sales.csv.gz"


def build_calendar(start: date, end: date) -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D")
    cal = pd.DataFrame({"date": dates})
    d = cal["date"].dt.date
    cal["is_public_holiday"] = d.map(lambda x: x in PUBLIC_HOLIDAYS).astype(int)
    cal["event_name"] = d.map(lambda x: PUBLIC_HOLIDAYS.get(x) or FESTIVALS.get(x) or "")
    cal["is_festival"] = (cal["event_name"] != "").astype(int)
    nav = np.zeros(len(cal), dtype=int)
    for s, e in NAVRATRI:
        nav |= ((cal["date"] >= pd.Timestamp(s)) & (cal["date"] <= pd.Timestamp(e))).to_numpy()
    cal["is_navratri"] = nav
    # The day before a festival is busy for sweets.
    cal["is_festival_eve"] = cal["is_festival"].shift(-1, fill_value=0).astype(int)
    return cal


def build_weather(cal: pd.DataFrame, outlet: Outlet, rng: np.random.Generator) -> pd.DataFrame:
    doy = cal["date"].dt.dayofyear.to_numpy()
    month = cal["date"].dt.month.to_numpy()
    monsoon = np.isin(month, outlet.monsoon_months)
    # Indian cities peak in May, cool in Dec-Jan; monsoon cools things down.
    temp = outlet.temp_base + outlet.temp_amp * np.cos(2 * np.pi * (doy - 135) / 365.25)
    temp = temp - 3.0 * monsoon + rng.normal(0, 1.5, len(cal))
    rain_prob = np.where(monsoon, 0.60, 0.08)
    rain = rng.random(len(cal)) < rain_prob
    rain_mm = np.where(rain, rng.exponential(np.where(monsoon, 18.0, 6.0)), 0.0)
    return pd.DataFrame({"temp_c": temp.round(1), "rain_mm": rain_mm.round(1)})


def expected_demand(
    item: MenuItem,
    outlet: Outlet,
    cal: pd.DataFrame,
    weather: pd.DataFrame,
    promo: np.ndarray,
    affinity: float,
) -> np.ndarray:
    """Mean portions per day for one outlet x item, before random noise."""
    dow = cal["date"].dt.dayofweek.to_numpy()
    years = (cal["date"] - cal["date"].iloc[0]).dt.days.to_numpy() / 365.25
    mu = item.base_demand * outlet.scale * affinity * np.asarray(outlet.dow_factors)[dow]
    mu = mu * (1 + 0.08 * years)  # business growth
    mu = mu * np.where(cal["is_public_holiday"] == 1, outlet.holiday_factor, 1.0)

    temp = weather["temp_c"].to_numpy()
    rainy = weather["rain_mm"].to_numpy() > 5
    mu = mu * (1 + outlet.rain_effect * rainy)
    if item.hot_pref:
        mu = mu * np.clip(1 + 0.035 * (24 - temp), 0.7, 1.5) * (1 + 0.20 * rainy)
    if item.cold_pref:
        mu = mu * np.clip(1 + 0.045 * (temp - 27), 0.55, 1.7) * (1 - 0.15 * rainy)
    if item.festive:
        mu = mu * (1 + 1.2 * cal["is_festival"].to_numpy() + 0.6 * cal["is_festival_eve"].to_numpy())
    if not item.is_veg:
        nav_drop = 0.45 if outlet.city == "Gurugram" else 0.25
        mu = mu * (1 - nav_drop * cal["is_navratri"].to_numpy())
    mu = mu * (1 + 0.30 * promo)
    return np.maximum(mu, 0.05)


def _chef_target(
    sold_hist: list[int], out_hist: list[int], t: int, warm_guess: float, is_holiday: bool, outlet: Outlet
) -> int:
    # Chefs remember the days they ran out and assume demand was ~20 % higher.
    same_dow = [
        sold_hist[t - 7 * k] * (CHEF_STOCKOUT_BUMP if out_hist[t - 7 * k] else 1.0)
        for k in range(1, 5)
        if t - 7 * k >= 0
    ]
    base = np.mean(same_dow) if len(same_dow) == 4 else warm_guess
    target = base * CHEF_BUFFER
    if is_holiday and outlet.outlet_type == "Canteen":
        target *= 0.30  # chefs do know the office is closed
    return int(round(target))


def generate_dataset(
    start: date = DEFAULT_START, end: date = DEFAULT_END, seed: int = 42
) -> pd.DataFrame:
    """Generate the full outlet x item x day log."""
    rng = np.random.default_rng(seed)
    cal = build_calendar(start, end)
    dow = cal["date"].dt.dayofweek.to_numpy()
    frames = []
    for outlet in OUTLETS:
        weather = build_weather(cal, outlet, rng)
        for item in MENU:
            if item.item_id in outlet.excluded_items:
                continue
            affinity = float(rng.lognormal(0, 0.25))
            promo = (rng.random(len(cal)) < 0.04).astype(int)
            mu = expected_demand(item, outlet, cal, weather, promo, affinity)
            p = NB_DISPERSION / (NB_DISPERSION + mu)
            demand = rng.negative_binomial(NB_DISPERSION, p)
            warm_guess = item.base_demand * outlet.scale * affinity * outlet.dow_factors[0]

            carry = 0
            rows = {
                k: []
                for k in ("opening_stock", "prepared_qty", "sold_qty", "wasted_qty", "stockout", "hours_on_sale")
            }
            for t in range(len(cal)):
                target = _chef_target(
                    rows["sold_qty"], rows["stockout"], t, warm_guess, bool(cal["is_public_holiday"].iat[t]), outlet)
                prepared = max(target - carry, 0)
                res = inventory_step(carry, prepared, int(demand[t]), item.carryover)
                rows["opening_stock"].append(carry)
                rows["prepared_qty"].append(prepared)
                rows["sold_qty"].append(res.sold)
                rows["wasted_qty"].append(res.wasted)
                rows["stockout"].append(int(res.stockout))
                # The POS knows when the last portion sold. Customers arrive roughly
                # evenly, so the sold-out time reveals how much demand was missed.
                hours = SERVICE_HOURS
                if res.stockout:
                    frac = (carry + prepared) / demand[t] * rng.lognormal(0, 0.08)
                    hours = SERVICE_HOURS * float(np.clip(frac, 0.05, 1.0))
                rows["hours_on_sale"].append(round(hours, 2))
                carry = res.carry_out

            frame = cal.copy()
            frame["day_of_week"] = dow
            frame = pd.concat([frame, weather], axis=1)
            frame["outlet_id"] = outlet.outlet_id
            frame["outlet_name"] = outlet.name
            frame["outlet_type"] = outlet.outlet_type
            frame["city"] = outlet.city
            frame["item_id"] = item.item_id
            frame["item_name"] = item.name
            frame["category"] = item.category
            frame["is_veg"] = int(item.is_veg)
            frame["shelf_life_hrs"] = item.shelf_life_hrs
            frame["carryover_allowed"] = int(item.carryover)
            frame["unit_cost_inr"] = item.unit_cost_inr
            frame["menu_price_inr"] = item.price_inr
            frame["portion_kg"] = item.portion_kg
            frame["is_promo"] = promo
            for k, v in rows.items():
                frame[k] = v
            frame["true_demand"] = demand
            frames.append(frame)

    df = pd.concat(frames, ignore_index=True)
    # "Unconstrained" demand estimate: scale censored sales by the share of the
    # service day the item was actually available.
    df["demand_est"] = (df["sold_qty"] * SERVICE_HOURS / df["hours_on_sale"]).round(1)
    df["waste_kg"] = (df["wasted_qty"] * df["portion_kg"]).round(3)
    df["waste_cost_inr"] = (df["wasted_qty"] * df["unit_cost_inr"]).round(2)
    return df.sort_values(["date", "outlet_id", "item_id"]).reset_index(drop=True)


def load_dataset(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the committed CSV, regenerating it if it is missing."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        generate_dataset().to_csv(path, index=False)
    return pd.read_csv(path, parse_dates=["date"], keep_default_na=False)


if __name__ == "__main__":  # pragma: no cover
    out = generate_dataset()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(DATA_PATH, index=False)
    print(f"wrote {len(out):,} rows to {DATA_PATH}")
