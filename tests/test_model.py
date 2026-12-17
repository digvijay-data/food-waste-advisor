import numpy as np

from foodwaste.model import evaluate_forecasts


def test_beats_simple_baselines(fitted):
    model, test = fitted
    table = evaluate_forecasts(model, test)
    ml = table.loc["Gradient boosting (this project)", "WAPE_%"]
    assert ml < table.loc["Chef's rule (4-week weekday avg)", "WAPE_%"]
    assert ml < table.loc["Naive (same day last week)", "WAPE_%"]
    assert abs(table.loc["Gradient boosting (this project)", "Bias_%"]) < 8


def test_quantiles_are_monotonic_and_calibrated(fitted):
    model, test = fitted
    q50, q80, q95 = (model.predict_quantile(test, t) for t in (0.5, 0.8, 0.95))
    assert np.all(q50 <= q80) and np.all(q80 <= q95)
    cover = np.mean(test["true_demand"].to_numpy() <= q80)
    assert 0.72 < cover < 0.88


def test_predictions_non_negative(fitted):
    model, test = fitted
    assert (model.predict_mean(test) > 0).all()
