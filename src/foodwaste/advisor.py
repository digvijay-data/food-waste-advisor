"""Turn demand forecasts into production decisions and waste-reduction advice.

Production quantity uses the classic **newsvendor** rule from operations
research. For each item, compare the cost of making one portion too many
(over-production: food cost + cooking overhead + disposal, less if it can be
chilled and sold tomorrow) with the cost of making one too few (lost margin + goodwill). The
best quantity is the demand quantile at the *critical ratio*::

    tau = Cu / (Cu + Co)

An optional *waste penalty* (INR per kg) lets a business put a price on the
environmental cost of waste and shift the plan toward less over-production.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import (
    CARRYOVER_OVERAGE_DISCOUNT,
    CO2E_KG_PER_KG_FOOD_WASTE,
    DISPOSAL_COST_INR_PER_KG,
    GOODWILL_SHARE_OF_PRICE,
    VARIABLE_PREP_OVERHEAD,
)
from .data import CHEF_BUFFER
from .model import DemandModel
from .simulation import simulate_targets

POLICIES = ("Chef's rule (current)", "AI forecast (mean)", "AI + newsvendor (recommended)")


def unit_costs(items: pd.DataFrame, waste_penalty_inr_per_kg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(Cu, Co): cost of one portion too few and one portion too many, per row."""
    price = items["menu_price_inr"].to_numpy(float)
    cost = items["unit_cost_inr"].to_numpy(float)
    kg = items["portion_kg"].to_numpy(float)
    full_cost = cost * (1 + VARIABLE_PREP_OVERHEAD)
    under = price - full_cost + GOODWILL_SHARE_OF_PRICE * price
    over = full_cost + kg * (DISPOSAL_COST_INR_PER_KG + waste_penalty_inr_per_kg)
    over = np.where(items["carryover_allowed"].to_numpy() == 1, over * CARRYOVER_OVERAGE_DISCOUNT, over)
    return under, over


def critical_ratio(items: pd.DataFrame, waste_penalty_inr_per_kg: float = 0.0) -> np.ndarray:
    """Service level that minimises expected cost, per row of ``items``."""
    under, over = unit_costs(items, waste_penalty_inr_per_kg)
    return np.clip(under / (under + over), 0.50, 0.97)


def _nb_params(model: DemandModel, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    mu = model.predict_mean(rows)
    k = rows["category"].astype(str).map(model.dispersion).fillna(model.default_dispersion).to_numpy()
    return mu, k


def expected_outcomes(mu: np.ndarray, k: np.ndarray, qty: np.ndarray) -> pd.DataFrame:
    """Expected leftover, shortage and stock-out probability for quantity ``qty``."""
    leftover, short, p_out = [], [], []
    for m, kk, q in zip(mu, k, qty):
        dist = stats.nbinom(kk, kk / (kk + m))
        grid = np.arange(0, int(q) + 1)
        e_left = float(np.sum((q - grid) * dist.pmf(grid)))
        leftover.append(e_left)
        short.append(e_left - (q - m))  # E[(D-Q)+] = E[(Q-D)+] - (Q - E[D])
        p_out.append(float(dist.sf(q)))
    return pd.DataFrame({"exp_leftover": leftover, "exp_shortage": short, "p_stockout": p_out})


def plan_production(
    model: DemandModel,
    rows: pd.DataFrame,
    waste_penalty_inr_per_kg: float = 0.0,
    carry_in: pd.Series | np.ndarray | None = None,
) -> pd.DataFrame:
    """Recommended prep list for one day. ``rows`` are featurised outlet x item rows."""
    mu, k = _nb_params(model, rows)
    tau = critical_ratio(rows, waste_penalty_inr_per_kg)
    target = stats.nbinom.ppf(tau, k, k / (k + mu))
    carry = np.zeros(len(rows)) if carry_in is None else np.asarray(carry_in, float)
    prep = np.maximum(target - carry, 0)
    # The chef's rule of thumb (see data.py): 4-week weekday average + 25 %, cut on canteen holidays.
    closed = (rows["outlet_type"].astype(str).to_numpy() == "Canteen") & (rows["is_public_holiday"].to_numpy() == 1)
    chef_target = rows["same_dow_mean_4w"].to_numpy() * CHEF_BUFFER * np.where(closed, 0.30, 1.0)
    chef = np.maximum(np.rint(chef_target) - carry, 0)
    exp_ai = expected_outcomes(mu, k, prep + carry)
    exp_chef = expected_outcomes(mu, k, chef + carry)
    kg = rows["portion_kg"].to_numpy()
    cu, co = unit_costs(rows, waste_penalty_inr_per_kg)
    out = pd.DataFrame(
        {
            "item": rows["item_name"].to_numpy(),
            "category": rows["category"].astype(str).to_numpy(),
            "forecast": mu.round(1),
            "range_p10_p90": [
                f"{int(a)}-{int(b)}"
                for a, b in zip(stats.nbinom.ppf(0.1, k, k / (k + mu)), stats.nbinom.ppf(0.9, k, k / (k + mu)))
            ],
            "service_level": (100 * tau).round(0).astype(int),
            "recommended_prep": prep.astype(int),
            "chef_rule_prep": chef.astype(int),
            "exp_waste_kg": (exp_ai["exp_leftover"] * kg).round(2),
            "chef_exp_waste_kg": (exp_chef["exp_leftover"] * kg).round(2),
            "stockout_risk_%": (100 * exp_ai["p_stockout"]).round(0).astype(int),
            "chef_stockout_risk_%": (100 * exp_chef["p_stockout"]).round(0).astype(int),
            # Expected cost of cooking the wrong amount (leftovers + missed sales), in INR.
            "exp_mismatch_cost_inr": (co * exp_ai["exp_leftover"] + cu * exp_ai["exp_shortage"]).round(0),
            "chef_exp_mismatch_cost_inr": (co * exp_chef["exp_leftover"] + cu * exp_chef["exp_shortage"]).round(0),
        }
    )
    return out


def simulate_policies(
    model: DemandModel, test: pd.DataFrame, waste_penalty_inr_per_kg: float = 0.0
) -> pd.DataFrame:
    """Replay the test period under each production policy, item by item.

    The chef's rule replays the kitchen's real historical decisions. AI policies
    use forecasts made the evening before. Outcomes use the simulator's true
    demand, so every policy faces exactly the same customers.
    """
    test = test.sort_values(["outlet_id", "item_id", "date"])
    mu, k = _nb_params(model, test)
    tau = critical_ratio(test, waste_penalty_inr_per_kg)
    targets = {
        POLICIES[0]: (test["opening_stock"] + test["prepared_qty"]).to_numpy(),
        POLICIES[1]: np.rint(mu),
        POLICIES[2]: stats.nbinom.ppf(tau, k, k / (k + mu)),
    }
    frames = []
    for policy, tgt in targets.items():
        tmp = test[["date", "outlet_id", "outlet_name", "item_id", "item_name", "category",
                    "unit_cost_inr", "menu_price_inr", "portion_kg", "true_demand",
                    "carryover_allowed"]].copy()
        tmp["target"] = tgt
        parts = []
        for (_, _), g in tmp.groupby(["outlet_id", "item_id"], sort=False):
            res = simulate_targets(g["true_demand"].to_numpy(), g["target"].to_numpy(), bool(g["carryover_allowed"].iat[0]))
            parts.append(g.assign(**res))
        sim = pd.concat(parts)
        sim["policy"] = policy
        frames.append(sim)
    return pd.concat(frames, ignore_index=True)


def policy_kpis(sim: pd.DataFrame, by: str | list[str] = "policy") -> pd.DataFrame:
    """Summarise simulated outcomes into business KPIs."""
    s = sim.assign(
        waste_kg=sim["wasted"] * sim["portion_kg"],
        waste_cost=sim["wasted"] * sim["unit_cost_inr"],
        revenue=sim["sold"] * sim["menu_price_inr"],
        food_cost=sim["prepared"] * sim["unit_cost_inr"] * (1 + VARIABLE_PREP_OVERHEAD),
        lost_margin=(sim["true_demand"] - sim["sold"]) * (sim["menu_price_inr"] - sim["unit_cost_inr"]),
    )
    g = s.groupby(by, sort=False)
    k = pd.DataFrame(
        {
            "portions_prepared": g["prepared"].sum(),
            "portions_wasted": g["wasted"].sum(),
            "waste_rate_%": 100 * g["wasted"].sum() / g["prepared"].sum(),
            "waste_kg": g["waste_kg"].sum(),
            "waste_cost_inr": g["waste_cost"].sum(),
            "stockout_days_%": 100 * g["stockout"].mean(),
            "fill_rate_%": 100 * g["sold"].sum() / g["true_demand"].sum(),
            "lost_margin_inr": g["lost_margin"].sum(),
            "contribution_inr": g["revenue"].sum() - g["food_cost"].sum()
            - DISPOSAL_COST_INR_PER_KG * g["waste_kg"].sum(),
            "co2e_kg": CO2E_KG_PER_KG_FOOD_WASTE * g["waste_kg"].sum(),
        }
    )
    return k.round(1)


def item_waste_profile(df: pd.DataFrame, last_days: int = 56) -> pd.DataFrame:
    """Recent waste statistics per outlet x item from the sales log."""
    recent = df[df["date"] > df["date"].max() - pd.Timedelta(days=last_days)]
    g = recent.groupby(["outlet_id", "item_id", "item_name", "category"], observed=True)
    prof = pd.DataFrame(
        {
            "prepared": g["prepared_qty"].sum(),
            "wasted": g["wasted_qty"].sum(),
            "waste_kg": g["waste_kg"].sum(),
            "waste_cost_inr": g["waste_cost_inr"].sum(),
            "stockout_rate": g["stockout"].mean(),
            "shelf_life_hrs": g["shelf_life_hrs"].first(),
            "carryover_allowed": g["carryover_allowed"].first(),
            "weekend_waste_share": g.apply(
                lambda x: x.loc[x["date"].dt.dayofweek >= 5, "wasted_qty"].sum() / max(x["wasted_qty"].sum(), 1),
                include_groups=False,
            ),
        }
    ).reset_index()
    prof["waste_rate"] = prof["wasted"] / prof["prepared"].clip(lower=1)
    return prof.sort_values("waste_cost_inr", ascending=False)


def recommendations(profile_row: pd.Series) -> list[str]:
    """Plain-language, food-safety-aware actions for one menu item."""
    tips: list[str] = []
    cat, shelf = profile_row["category"], profile_row["shelf_life_hrs"]
    wr, so = profile_row["waste_rate"], profile_row["stockout_rate"]
    if wr > 0.15 and so < 0.15:
        tips.append("Over-producing: follow the AI prep quantity instead of the 4-week average plus buffer.")
    if wr > 0.12 and so > 0.25:
        tips.append("Both waste and stock-outs are high, so demand is volatile. Cook in two batches: "
                    "about 70 % before service, then top up from the 1 pm sales count.")
    if shelf <= 4:
        tips.append(f"Short hot-holding life ({shelf} h). Cook in smaller, more frequent batches "
                    "rather than one bulk batch.")
    if cat == "Rice & Biryani":
        tips.append("Surplus cooked rice must be cooled and refrigerated within 2 hours; it can then become "
                    "lemon rice or fried rice the next morning. Never hold cooked rice at room temperature.")
    if cat == "Breads":
        tips.append("Keep dough ready and cook rotis to order during the rush; dough keeps far better than cooked bread.")
    if cat == "Curries":
        tips.append("Hold the base gravy and finish proteins to order, so leftover gravy can be chilled and reused.")
    if cat == "Beverages":
        tips.append("Brew and blend in small batches: beverages lose quality within hours but take minutes to make.")
    if profile_row["carryover_allowed"]:
        tips.append("Can be chilled below 5 °C and sold next day. Label with prep date and sell oldest stock first (FIFO).")
    if profile_row["weekend_waste_share"] > 0.45:
        tips.append("Most waste happens at weekends, so trim weekend production first.")
    if wr > 0.10:
        tips.append("Partner with a food-recovery NGO for safe, untouched surplus. FSSAI's Save Food Share Food "
                    "programme lists registered partners.")
    return tips


def co2e_kg(waste_kg: float) -> float:
    return waste_kg * CO2E_KG_PER_KG_FOOD_WASTE
