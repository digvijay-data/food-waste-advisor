import numpy as np
import pytest

from foodwaste.simulation import inventory_step, simulate_targets


def test_perishable_leftover_is_wasted():
    r = inventory_step(carry_in=0, prepared=50, demand=40, carryover=False)
    assert (r.sold, r.wasted, r.carry_out, r.stockout) == (40, 10, 0, False)


def test_stockout_when_demand_exceeds_stock():
    r = inventory_step(carry_in=0, prepared=30, demand=45, carryover=False)
    assert r.sold == 30 and r.wasted == 0 and r.stockout


def test_carryover_sells_old_stock_first():
    # 10 old portions + 20 fresh; 15 demanded -> old sells out, 5 fresh sold, 15 fresh carried.
    r = inventory_step(carry_in=10, prepared=20, demand=15, carryover=True)
    assert (r.sold, r.wasted, r.carry_out) == (15, 0, 15)


def test_unsold_carried_stock_is_discarded():
    r = inventory_step(carry_in=10, prepared=20, demand=4, carryover=True)
    assert r.wasted == 6 and r.carry_out == 20


def test_negative_quantities_rejected():
    with pytest.raises(ValueError):
        inventory_step(-1, 5, 5, False)


@pytest.mark.parametrize("carry", [True, False])
def test_mass_balance(carry):
    rng = np.random.default_rng(0)
    demand = rng.poisson(30, 200)
    out = simulate_targets(demand, rng.integers(10, 50, 200), carry)
    # Everything prepared is eventually sold, wasted, or still on the shelf.
    leftover = out["prepared"].sum() - out["sold"].sum() - out["wasted"].sum()
    assert 0 <= leftover <= 50
    assert np.all(out["sold"] <= demand)
