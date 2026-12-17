"""Streamlit demo: Food Waste Prediction & Reduction Advisor.

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from foodwaste.advisor import (  # noqa: E402
    POLICIES,
    co2e_kg,
    item_waste_profile,
    plan_production,
    policy_kpis,
    recommendations,
    simulate_policies,
)
from foodwaste.config import OUTLETS, OUTLETS_BY_ID  # noqa: E402
from foodwaste.data import load_dataset  # noqa: E402
from foodwaste.features import add_features, model_frame  # noqa: E402
from foodwaste.model import MODEL_PATH, DemandModel, split, train_and_evaluate  # noqa: E402

BLUE, GREY, AQUA = "#257de0", "#a3a3a3", "#00b894"
POLICY_COLORS = alt.Scale(domain=list(POLICIES), range=[GREY, AQUA, BLUE])

st.set_page_config(page_title="Food Waste Advisor", page_icon="🍛", layout="wide")


@st.cache_resource(show_spinner="Loading data and training the demand model (first run only)...")
def load_everything():
    raw = load_dataset()
    if MODEL_PATH.exists():
        try:
            model = DemandModel.load()
            feat = model_frame(add_features(raw))
            return raw, feat, model
        except Exception:  # e.g. scikit-learn version changed: retrain
            pass
    model, feat, _ = train_and_evaluate(raw)
    return raw, feat, model


@st.cache_data(show_spinner="Replaying the test period under each policy...")
def run_simulation(penalty: float, outlet_id: str | None):
    _, feat, model = load_everything()
    _, _, test = split(feat)
    if outlet_id:
        test = test[test["outlet_id"] == outlet_id]
    sim = simulate_policies(model, test, penalty)
    return policy_kpis(sim), sim


def inr(x: float) -> str:
    if abs(x) >= 1e5:
        return f"₹{x / 1e5:,.2f} L"
    return f"₹{x:,.0f}"


raw, feat, model = load_everything()
_, _, test = split(feat)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    outlet_id = st.selectbox(
        "Outlet",
        [o.outlet_id for o in OUTLETS],
        index=1,
        format_func=lambda x: f"{OUTLETS_BY_ID[x].name} · {OUTLETS_BY_ID[x].city}",
    )
    dates = sorted(test["date"].dt.date.unique())
    plan_date = st.date_input("Plan for date", value=dates[-12], min_value=dates[0], max_value=dates[-1])
    penalty = st.slider(
        "Waste penalty (₹ per kg)", 0, 100, 0, 5,
        help="Extra cost you assign to every kg of food thrown away (environment, brand, "
             "ESG targets). Higher values trade a few more sell-outs for less waste.",
    )
    st.caption("Data: synthetic 2-year sales log for 4 outlets and 23 dishes. See the README for how it was generated.")

outlet = OUTLETS_BY_ID[outlet_id]
st.title("🍛 Food Waste Prediction & Reduction Advisor")
st.markdown(
    f"**{outlet.name}, {outlet.city}** · Forecasts tomorrow's demand for every dish, recommends "
    "how much to cook, and shows where waste comes from."
)

tab_plan, tab_waste, tab_sim, tab_model = st.tabs(
    ["📋 Prep plan", "🗑️ Waste insights", "⚖️ Policy simulator", "🎯 Model performance"]
)

# ---------------------------------------------------------------- prep plan
with tab_plan:
    rows = test[(test["outlet_id"] == outlet_id) & (test["date"].dt.date == plan_date)].copy()
    day = rows.iloc[0]
    event = day["event_name"] or ("Navratri" if day["is_navratri"] else "Regular day")
    st.subheader(f"Production plan for {pd.Timestamp(plan_date):%A, %d %B %Y}")

    with st.expander("🌦️ What-if: change tomorrow's conditions", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        temp = c1.slider("Temperature (°C)", 5.0, 45.0, float(day["temp_c"]), 0.5)
        rain = c2.slider("Rainfall (mm)", 0.0, 80.0, float(day["rain_mm"]), 1.0)
        promo = c3.checkbox("Run a promotion on all dishes", value=False)
        holiday = c4.checkbox("Public holiday", value=bool(day["is_public_holiday"]))
    rows["temp_c"], rows["rain_mm"], rows["is_rainy"] = temp, rain, int(rain > 5)
    rows["is_public_holiday"] = int(holiday)
    if promo:
        rows["is_promo"] = 1

    plan = plan_production(model, rows, penalty)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Occasion · weather", event, f"{temp:.0f} °C, {rain:.0f} mm rain", delta_color="off")
    m2.metric("Portions to cook", f"{plan['recommended_prep'].sum():,}",
              f"{plan['recommended_prep'].sum() - plan['chef_rule_prep'].sum():+,} vs chef's rule", delta_color="off")
    dw = plan["exp_waste_kg"].sum() - plan["chef_exp_waste_kg"].sum()
    m3.metric("Expected waste", f"{plan['exp_waste_kg'].sum():.1f} kg", f"{dw:+.1f} kg vs chef's rule",
              delta_color="inverse")
    gain = plan["chef_exp_mismatch_cost_inr"].sum() - plan["exp_mismatch_cost_inr"].sum()
    m4.metric("Expected saving vs chef's rule", inr(gain),
              help="Expected cost of leftovers plus missed sales under the chef's rule, minus the same for "
                   "the AI plan. Some days the AI cooks more to avoid sell-outs; it always minimises total cost.")
    st.caption(f"Expected dishes selling out: **{plan['stockout_risk_%'].sum() / 100:.1f}** with the AI plan vs "
               f"**{plan['chef_stockout_risk_%'].sum() / 100:.1f}** with the chef's rule · "
               f"CO₂e of expected waste: {co2e_kg(plan['exp_waste_kg'].sum()):.0f} kg")

    st.dataframe(
        plan.drop(columns=["chef_stockout_risk_%", "exp_mismatch_cost_inr", "chef_exp_mismatch_cost_inr"]),
        hide_index=True,
        use_container_width=True,
        column_config={
            "item": "Dish",
            "category": "Category",
            "forecast": st.column_config.NumberColumn("Forecast", format="%.0f", help="Expected portions demanded"),
            "range_p10_p90": st.column_config.TextColumn("Likely range", help="80% of days fall in this range"),
            "service_level": st.column_config.ProgressColumn(
                "Target service level", format="%d%%", min_value=0, max_value=100,
                help="Newsvendor critical ratio: the chance of not selling out that maximises profit"),
            "recommended_prep": st.column_config.NumberColumn("✅ Cook (AI)", format="%d"),
            "chef_rule_prep": st.column_config.NumberColumn("Chef's rule", format="%d"),
            "exp_waste_kg": st.column_config.NumberColumn("Exp. waste kg (AI)", format="%.1f"),
            "chef_exp_waste_kg": st.column_config.NumberColumn("Exp. waste kg (chef)", format="%.1f"),
            "stockout_risk_%": st.column_config.NumberColumn("Sell-out risk", format="%d%%"),
        },
    )
    st.download_button("⬇️ Download prep list (CSV)", plan.to_csv(index=False).encode(),
                       f"prep_plan_{outlet_id}_{plan_date}.csv", "text/csv")

# ---------------------------------------------------------------- waste insights
with tab_waste:
    hist = raw[raw["outlet_id"] == outlet_id]
    last = hist[hist["date"] > hist["date"].max() - pd.Timedelta(days=365)]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Food wasted (last 12 months)", f"{last['waste_kg'].sum() / 1000:,.1f} t")
    c2.metric("Food cost wasted", inr(last["waste_cost_inr"].sum()))
    c3.metric("Waste rate", f"{100 * last['wasted_qty'].sum() / last['prepared_qty'].sum():.1f}%")
    c4.metric("Item-days sold out", f"{100 * last['stockout'].mean():.1f}%")

    left, right = st.columns(2)
    by_item = (last.groupby("item_name", as_index=False)["waste_cost_inr"].sum()
               .sort_values("waste_cost_inr", ascending=False).head(10))
    left.markdown("**Top 10 dishes by food cost wasted**")
    left.altair_chart(
        alt.Chart(by_item).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
            x=alt.X("waste_cost_inr:Q", title="Food cost wasted (₹)"),
            y=alt.Y("item_name:N", sort="-x", title=None),
            tooltip=[alt.Tooltip("item_name", title="Dish"),
                     alt.Tooltip("waste_cost_inr", title="₹ wasted", format=",.0f")],
        ).properties(height=320),
        use_container_width=True,
    )
    weekly = last.set_index("date").resample("W")[["waste_kg"]].sum().reset_index()
    weekly = weekly[weekly["date"] <= last["date"].max()]  # drop the incomplete final week
    right.markdown("**Weekly food waste (kg)**")
    right.altair_chart(
        alt.Chart(weekly).mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(size=20)).encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("waste_kg:Q", title="kg per week"),
            tooltip=[alt.Tooltip("date:T", title="Week ending"), alt.Tooltip("waste_kg", format=",.0f", title="kg")],
        ).properties(height=320),
        use_container_width=True,
    )

    st.markdown("#### 💡 Action plan for the biggest waste items")
    prof = item_waste_profile(feat[feat["outlet_id"] == outlet_id])
    for _, r in prof.head(5).iterrows():
        with st.expander(
            f"**{r['item_name']}**: {100 * r['waste_rate']:.0f}% wasted, {inr(r['waste_cost_inr'])} "
            f"in the last 8 weeks, sells out on {100 * r['stockout_rate']:.0f}% of days"
        ):
            for tip in recommendations(r):
                st.markdown(f"- {tip}")

# ---------------------------------------------------------------- simulator
with tab_sim:
    st.markdown(
        "Replays **Sep to Dec 2025** (data the model never saw) with the *same customers* under three "
        "policies. The chef's rule is the kitchen's real historical decision; the AI policies decide each "
        "evening using only information available then."
    )
    scope = st.radio("Scope", ["This outlet", "All outlets"], horizontal=True)
    kpis, sim = run_simulation(float(penalty), outlet_id if scope == "This outlet" else None)
    chef, rec = kpis.loc[POLICIES[0]], kpis.loc[POLICIES[2]]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Waste reduction", f"{100 * (1 - rec['waste_kg'] / chef['waste_kg']):.0f}%",
              f"{(rec['waste_kg'] - chef['waste_kg']) / 1000:,.1f} t", delta_color="inverse")
    c2.metric("Food cost saved", inr(chef["waste_cost_inr"] - rec["waste_cost_inr"]))
    c3.metric("Extra contribution margin", inr(rec["contribution_inr"] - chef["contribution_inr"]),
              f"{100 * (rec['contribution_inr'] / chef['contribution_inr'] - 1):+.1f}%")
    c4.metric("Sold-out item-days", f"{rec['stockout_days_%']:.1f}%",
              f"{rec['stockout_days_%'] - chef['stockout_days_%']:+.1f} pp vs chef", delta_color="inverse")

    long = kpis.reset_index().melt(id_vars="policy")
    charts = []
    for col, title in [("waste_kg", "Food wasted (kg)"), ("stockout_days_%", "Item-days sold out (%)"),
                       ("contribution_inr", "Contribution margin (₹)")]:
        d = long[long["variable"] == col]
        charts.append(
            alt.Chart(d, title=title).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("policy:N", title=None, sort=list(POLICIES), axis=alt.Axis(labels=False, ticks=False)),
                y=alt.Y("value:Q", title=None),
                color=alt.Color("policy:N", scale=POLICY_COLORS, legend=alt.Legend(orient="bottom", title=None)),
                tooltip=[alt.Tooltip("policy", title="Policy"), alt.Tooltip("value", format=",.1f", title=title)],
            ).properties(width=260, height=260)
        )
    st.altair_chart(alt.hconcat(*charts), use_container_width=False)
    st.dataframe(kpis.T.style.format("{:,.1f}"), use_container_width=True)

    st.markdown("**Weekly waste in the test period**")
    wk = (sim.assign(waste_kg=sim["wasted"] * sim["portion_kg"]).groupby(["policy", pd.Grouper(key="date", freq="W")])
          ["waste_kg"].sum().reset_index())
    wk = wk[wk["date"] <= sim["date"].max()]
    st.altair_chart(
        alt.Chart(wk).mark_line(strokeWidth=2).encode(
            x=alt.X("date:T", title=None), y=alt.Y("waste_kg:Q", title="kg per week"),
            color=alt.Color("policy:N", scale=POLICY_COLORS, legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["policy", alt.Tooltip("date:T", title="Week ending"), alt.Tooltip("waste_kg", format=",.0f")],
        ).properties(height=280),
        use_container_width=True,
    )

# ---------------------------------------------------------------- model
with tab_model:
    metrics_path = ROOT / "reports" / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        st.markdown(
            f"Trained on **{metrics['split']['train'][0]} to {metrics['split']['train'][1]}**, calibrated on "
            f"{metrics['split']['valid'][0]} to {metrics['split']['valid'][1]}, tested on "
            f"**{metrics['split']['test'][0]} to {metrics['split']['test'][1]}**."
        )
        acc = pd.DataFrame(metrics["forecast_accuracy"]).set_index("model")
        st.markdown("**Next-day demand forecast accuracy (test period, lower is better)**")
        st.dataframe(acc, use_container_width=True)
        cov = metrics["quantile_coverage"]
        st.markdown("**Are the uncertainty ranges honest?** Share of days where demand stayed below each forecast quantile:")
        st.dataframe(pd.DataFrame({"Target": [int(k[1:]) / 100 for k in cov], "Observed": list(cov.values())},
                                  index=list(cov)).style.format("{:.1%}"))
    fig_dir = ROOT / "reports" / "figures"
    c1, c2 = st.columns(2)
    for col, name in [(c1, "forecast_vs_actual.png"), (c2, "feature_importance.png")]:
        if (fig_dir / name).exists():
            col.image(str(fig_dir / name), use_container_width=True)
    st.caption(f"Model: HistGradientBoostingRegressor (Poisson loss) + negative-binomial uncertainty. "
               f"{len(feat):,} outlet-dish-days, {feat['item_id'].nunique()} dishes. "
               f"Mean forecast for this outlet tomorrow: {np.round(plan['forecast'].sum()):,.0f} portions.")
