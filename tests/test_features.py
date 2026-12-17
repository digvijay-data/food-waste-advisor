import numpy as np

from foodwaste.features import FEATURES, TARGET


def test_lags_use_only_past_data(featured):
    s = featured[(featured["outlet_id"] == "OUT2") & (featured["item_id"] == "CUR01")].sort_values("date")
    np.testing.assert_allclose(s["lag_1"].to_numpy()[1:], s[TARGET].to_numpy()[:-1])
    np.testing.assert_allclose(s["lag_7"].to_numpy()[7:], s[TARGET].to_numpy()[:-7])
    # The 7-day mean on day t must not include day t itself.
    expected = s[TARGET].shift(1).rolling(7).mean().to_numpy()[10:]
    np.testing.assert_allclose(s["roll_mean_7"].to_numpy()[10:], expected)


def test_no_missing_model_inputs(featured):
    assert featured[FEATURES].drop(columns=["roll_std_7", "lag_1"]).notna().all().all()


def test_target_and_demand_never_used_as_features():
    assert TARGET not in FEATURES
    assert not {"true_demand", "sold_qty", "wasted_qty", "prepared_qty"} & set(FEATURES)
