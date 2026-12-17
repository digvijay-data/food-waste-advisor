import numpy as np

from foodwaste.advisor import (
    POLICIES,
    critical_ratio,
    item_waste_profile,
    plan_production,
    policy_kpis,
    recommendations,
    simulate_policies,
)


def test_waste_penalty_lowers_service_level(featured):
    rows = featured.drop_duplicates("item_id")
    base, green = critical_ratio(rows), critical_ratio(rows, waste_penalty_inr_per_kg=200)
    assert np.all((base >= 0.5) & (base <= 0.97))
    assert np.all(green <= base) and np.any(green < base)


def test_plan_production_output(fitted):
    model, test = fitted
    day = test[(test["date"] == test["date"].max()) & (test["outlet_id"] == "OUT2")]
    plan = plan_production(model, day)
    assert len(plan) == len(day)
    assert (plan["recommended_prep"] >= 0).all()
    assert plan["stockout_risk_%"].between(0, 100).all()
    # Leftover from yesterday reduces what needs to be cooked today.
    plan_carry = plan_production(model, day, carry_in=np.full(len(day), 5))
    assert (plan_carry["recommended_prep"] <= plan["recommended_prep"]).all()


def test_chef_replay_matches_history(fitted):
    model, test = fitted
    sim = simulate_policies(model, test)
    chef = sim[sim["policy"] == POLICIES[0]]
    assert chef["wasted"].sum() == test["wasted_qty"].sum()
    assert chef["sold"].sum() == test["sold_qty"].sum()


def test_recommended_policy_cuts_waste_without_more_stockouts(fitted):
    model, test = fitted
    k = policy_kpis(simulate_policies(model, test))
    chef, rec = k.loc[POLICIES[0]], k.loc[POLICIES[2]]
    assert rec["waste_kg"] < 0.85 * chef["waste_kg"]
    assert rec["stockout_days_%"] < chef["stockout_days_%"] + 3
    assert rec["contribution_inr"] > chef["contribution_inr"]


def test_recommendations_are_food_safety_aware(featured):
    prof = item_waste_profile(featured)
    rice = prof[prof["item_id"] == "RIC01"].iloc[0]
    tips = " ".join(recommendations(rice))
    assert "refrigerated within 2 hours" in tips
