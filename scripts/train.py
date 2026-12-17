"""End-to-end pipeline: data -> features -> model -> policy simulation -> report.

Usage::

    python scripts/train.py            # uses data/kitchen_sales.csv.gz (regenerates if missing)
    python scripts/train.py --regen    # regenerate the synthetic dataset first
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from foodwaste import plots  # noqa: E402
from foodwaste.advisor import policy_kpis, simulate_policies  # noqa: E402
from foodwaste.data import DATA_PATH, generate_dataset, load_dataset  # noqa: E402
from foodwaste.features import FEATURES, TARGET  # noqa: E402
from foodwaste.model import save_metrics, split, train_and_evaluate  # noqa: E402

REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"


def main(regen: bool = False) -> dict:
    if regen:
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate_dataset().to_csv(DATA_PATH, index=False)
    raw = load_dataset()
    print(f"Loaded {len(raw):,} rows: {raw['date'].min().date()} to {raw['date'].max().date()}")

    model, feat, metrics = train_and_evaluate(raw)
    _, _, test = split(feat)
    print(pd.DataFrame(metrics["forecast_accuracy"]).set_index("model"))

    sim = simulate_policies(model, test)
    kpis = policy_kpis(sim)
    base, rec = kpis.iloc[0], kpis.iloc[-1]
    days = test["date"].nunique()
    metrics["policy_kpis"] = kpis.reset_index().to_dict(orient="records")
    metrics["headline"] = {
        "test_days": int(days),
        "waste_kg_reduction_%": round(100 * (1 - rec["waste_kg"] / base["waste_kg"]), 1),
        "waste_cost_reduction_%": round(100 * (1 - rec["waste_cost_inr"] / base["waste_cost_inr"]), 1),
        "stockout_days_change_pp": round(rec["stockout_days_%"] - base["stockout_days_%"], 1),
        "contribution_uplift_inr": round(rec["contribution_inr"] - base["contribution_inr"]),
        "contribution_uplift_%": round(100 * (rec["contribution_inr"] / base["contribution_inr"] - 1), 1),
        "annualised_uplift_per_outlet_inr": round(
            (rec["contribution_inr"] - base["contribution_inr"]) * 365 / days / raw["outlet_id"].nunique()
        ),
        "co2e_avoided_kg": round(base["co2e_kg"] - rec["co2e_kg"]),
    }
    print(kpis.T)
    print(metrics["headline"])

    REPORTS.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    kpis.to_csv(REPORTS / "policy_kpis.csv")
    policy_kpis(sim, ["outlet_name", "policy"]).to_csv(REPORTS / "policy_kpis_by_outlet.csv")

    # Figures
    plots.waste_by_category(raw, FIG / "waste_by_category.png")
    plots.waste_heatmap(raw, FIG / "waste_heatmap.png")
    plots.waste_pareto(raw, FIG / "waste_pareto.png")
    plots.policy_comparison(kpis, FIG / "policy_comparison.png")

    series = test[(test["outlet_id"] == "OUT2") & (test["item_id"] == "RIC03")].sort_values("date")
    plots.forecast_vs_actual(
        series,
        model.predict_mean(series),
        model.predict_quantile(series, 0.1),
        model.predict_quantile(series, 0.9),
        "Chicken Biryani at the Pune family restaurant: forecast vs actual demand",
        FIG / "forecast_vs_actual.png",
    )

    sample = test.sample(4000, random_state=0)
    pi = permutation_importance(
        model.estimator, sample[FEATURES], sample[TARGET],
        scoring="neg_mean_absolute_error", n_repeats=3, random_state=0,
    )
    imp = pd.Series(pi.importances_mean, index=FEATURES)
    metrics["feature_importance_mae"] = imp.sort_values(ascending=False).round(3).to_dict()
    plots.feature_importance(imp, FIG / "feature_importance.png")

    save_metrics(metrics, REPORTS / "metrics.json")
    print(f"Saved model, metrics and figures to {REPORTS}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--regen", action="store_true", help="regenerate the synthetic dataset")
    np.random.seed(0)
    main(parser.parse_args().regen)
