from datetime import date

import numpy as np

from foodwaste.config import MENU, OUTLETS
from foodwaste.data import build_calendar, generate_dataset


def test_shape_and_keys(raw):
    n_series = sum(len([m for m in MENU if m.item_id not in o.excluded_items]) for o in OUTLETS)
    assert len(raw) == n_series * raw["date"].nunique()
    assert not raw.duplicated(["date", "outlet_id", "item_id"]).any()


def test_quantities_are_consistent(raw):
    for col in ["prepared_qty", "sold_qty", "wasted_qty", "true_demand", "opening_stock"]:
        assert (raw[col] >= 0).all()
    assert (raw["sold_qty"] <= raw["true_demand"]).all()
    assert (raw["sold_qty"] <= raw["prepared_qty"] + raw["opening_stock"]).all()
    perishable = raw[raw["carryover_allowed"] == 0]
    assert (perishable["opening_stock"] == 0).all()
    assert (perishable["wasted_qty"] == perishable["prepared_qty"] - perishable["sold_qty"]).all()


def test_stockout_flag_matches_censoring(raw):
    so = raw[raw["stockout"] == 1]
    assert (so["sold_qty"] == so["prepared_qty"] + so["opening_stock"]).all()
    assert (so["demand_est"] >= so["sold_qty"]).all()
    assert (raw.loc[raw["stockout"] == 0, "hours_on_sale"] == 14).all()


def test_deterministic_given_seed():
    a = generate_dataset(date(2024, 1, 1), date(2024, 2, 15), seed=7)
    b = generate_dataset(date(2024, 1, 1), date(2024, 2, 15), seed=7)
    assert a.equals(b)


def test_calendar_flags():
    cal = build_calendar(date(2024, 10, 30), date(2024, 11, 2)).set_index("date")
    assert cal.loc["2024-11-01", "event_name"] == "Diwali"
    assert cal.loc["2024-10-31", "is_festival_eve"] == 1


def test_canteen_is_quiet_on_weekends(raw):
    canteen = raw[raw["outlet_id"] == "OUT1"]
    weekday = canteen[canteen["day_of_week"] < 5]["true_demand"].mean()
    weekend = canteen[canteen["day_of_week"] >= 5]["true_demand"].mean()
    assert weekend < 0.4 * weekday


def test_sweets_spike_on_festivals(raw):
    sweets = raw[raw["item_id"] == "DES01"]
    assert sweets[sweets["is_festival"] == 1]["true_demand"].mean() > 1.5 * np.mean(
        sweets[sweets["is_festival"] == 0]["true_demand"]
    )
