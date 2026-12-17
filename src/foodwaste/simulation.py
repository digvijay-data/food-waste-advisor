"""Kitchen inventory mechanics shared by the data generator and the policy simulator.

One day for one menu item works like this:

1. ``carry_in`` portions are left over from yesterday (only for items that can
   be chilled and resold, e.g. gulab jamun or dosa batter). They sell first (FIFO).
2. The kitchen prepares ``prepared`` fresh portions.
3. Customers want ``demand`` portions; anything above what is available is a stock-out.
4. Unsold carried-over stock is discarded. Unsold fresh stock is carried to the
   next day if the item allows it, otherwise discarded at close.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DayOutcome:
    sold: int
    wasted: int
    carry_out: int
    stockout: bool


def inventory_step(carry_in: int, prepared: int, demand: int, carryover: bool) -> DayOutcome:
    """Advance one item by one day. All quantities are portions."""
    if min(carry_in, prepared, demand) < 0:
        raise ValueError("quantities must be non-negative")
    sold_old = min(demand, carry_in)
    sold_fresh = min(demand - sold_old, prepared)
    fresh_left = prepared - sold_fresh
    wasted = (carry_in - sold_old) + (0 if carryover else fresh_left)
    carry_out = fresh_left if carryover else 0
    return DayOutcome(
        sold=sold_old + sold_fresh,
        wasted=wasted,
        carry_out=carry_out,
        stockout=demand > carry_in + prepared,
    )


def simulate_targets(
    demand: np.ndarray, targets: np.ndarray, carryover: bool
) -> dict[str, np.ndarray]:
    """Run an order-up-to policy: each morning top the shelf up to ``targets[t]``.

    Returns daily arrays of prepared, sold, wasted and stock-out flags.
    """
    demand = np.asarray(demand, dtype=int)
    targets = np.maximum(np.rint(np.asarray(targets, dtype=float)), 0).astype(int)
    n = len(demand)
    out = {k: np.zeros(n, dtype=int) for k in ("prepared", "sold", "wasted", "stockout")}
    carry = 0
    for t in range(n):
        prepared = max(targets[t] - carry, 0)
        res = inventory_step(carry, prepared, int(demand[t]), carryover)
        out["prepared"][t] = prepared
        out["sold"][t] = res.sold
        out["wasted"][t] = res.wasted
        out["stockout"][t] = int(res.stockout)
        carry = res.carry_out
    return out
