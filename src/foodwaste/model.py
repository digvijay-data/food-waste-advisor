"""Probabilistic next-day demand model.

* **Mean**: gradient-boosted trees (scikit-learn ``HistGradientBoostingRegressor``)
  with a Poisson loss, which suits non-negative count data.
* **Uncertainty**: a negative-binomial dispersion ``k`` per menu category, fitted
  by method of moments on a hold-out month. This turns the point forecast into
  a full distribution, so the advisor can ask for any quantile
  (e.g. "the quantity that covers demand 80 % of the time").
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import FEATURES, TARGET, add_features, model_frame

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "demand_model.joblib"

TRAIN_END = pd.Timestamp("2025-06-30")
VALID_END = pd.Timestamp("2025-08-31")


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological train / validation / test split (no shuffling for time series)."""
    train = df[df["date"] <= TRAIN_END]
    valid = df[(df["date"] > TRAIN_END) & (df["date"] <= VALID_END)]
    test = df[df["date"] > VALID_END]
    return train, valid, test


@dataclass
class DemandModel:
    params: dict = field(
        default_factory=lambda: dict(
            loss="poisson",
            learning_rate=0.05,
            max_iter=500,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            l2_regularization=1.0,
            categorical_features="from_dtype",
            random_state=7,
        )
    )
    estimator: HistGradientBoostingRegressor | None = None
    dispersion: dict[str, float] = field(default_factory=dict)
    default_dispersion: float = 10.0

    def fit(self, train: pd.DataFrame, valid: pd.DataFrame | None = None) -> DemandModel:
        self.estimator = HistGradientBoostingRegressor(**self.params)
        self.estimator.fit(train[FEATURES], train[TARGET])
        if valid is not None:
            self.calibrate(valid)
        return self

    def calibrate(self, valid: pd.DataFrame) -> None:
        """Fit NB dispersion per category: Var(y) = mu + mu^2 / k."""
        va = valid
        mu = self.predict_mean(va)
        resid2 = (va[TARGET].to_numpy() - mu) ** 2
        frame = pd.DataFrame({"cat": va["category"].astype(str).to_numpy(), "mu": mu, "r2": resid2})
        for cat, g in frame.groupby("cat"):
            excess = (g["r2"] - g["mu"]).sum()
            k = (g["mu"] ** 2).sum() / excess if excess > 0 else 200.0
            self.dispersion[cat] = float(np.clip(k, 2.0, 200.0))
        self.default_dispersion = float(np.median(list(self.dispersion.values())))

    def predict_mean(self, df: pd.DataFrame) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("model is not fitted")
        return np.clip(self.estimator.predict(df[FEATURES]), 0.01, None)

    def predict_quantile(self, df: pd.DataFrame, tau: float | np.ndarray) -> np.ndarray:
        """Demand quantile per row; ``tau`` may be a scalar or one value per row."""
        mu = self.predict_mean(df)
        k = df["category"].astype(str).map(self.dispersion).fillna(self.default_dispersion).to_numpy()
        tau = np.broadcast_to(np.asarray(tau, dtype=float), mu.shape)
        return stats.nbinom.ppf(tau, k, k / (k + mu))

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path = MODEL_PATH) -> DemandModel:
        return joblib.load(path)


def regression_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    err = pred - y
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "WAPE_%": float(100 * np.abs(err).sum() / y.sum()),
        "Bias_%": float(100 * err.sum() / y.sum()),
    }


def evaluate_forecasts(model: DemandModel, test: pd.DataFrame) -> pd.DataFrame:
    """Compare the ML model with simple forecasting rules on the test period.

    Scored against the simulator's true demand, which a real kitchen never sees;
    scoring against ``demand_est`` gives nearly identical rankings.
    """
    te = test
    y = te["true_demand"].to_numpy()
    candidates = {
        "Naive (same day last week)": te["lag_7"].to_numpy(),
        "Chef's rule (4-week weekday avg)": te["same_dow_mean_4w"].to_numpy(),
        "7-day moving average": te["roll_mean_7"].to_numpy(),
        "Gradient boosting (this project)": model.predict_mean(te),
    }
    rows = [{"model": name, **regression_metrics(y, p)} for name, p in candidates.items()]
    return pd.DataFrame(rows).set_index("model").round(2)


def coverage(model: DemandModel, test: pd.DataFrame, taus=(0.5, 0.8, 0.9, 0.95)) -> dict[str, float]:
    """Share of days where true demand <= forecast quantile (calibration check)."""
    out = {}
    for tau in taus:
        q = model.predict_quantile(test, tau)
        out[f"P{int(tau * 100)}"] = float(np.mean(test["true_demand"].to_numpy() <= q))
    return out


def train_and_evaluate(raw: pd.DataFrame, save_to: Path | None = MODEL_PATH):
    """End-to-end training. Returns (model, featured_frame, metrics_dict)."""
    feat = model_frame(add_features(raw))
    train, valid, test = split(feat)
    model = DemandModel().fit(train, valid)
    table = evaluate_forecasts(model, test)
    metrics = {
        "split": {
            "train": [str(train["date"].min().date()), str(train["date"].max().date())],
            "valid": [str(valid["date"].min().date()), str(valid["date"].max().date())],
            "test": [str(test["date"].min().date()), str(test["date"].max().date())],
        },
        "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
        "forecast_accuracy": table.reset_index().to_dict(orient="records"),
        "quantile_coverage": coverage(model, test),
        "nb_dispersion": model.dispersion,
    }
    if save_to is not None:
        model.save(save_to)
    return model, feat, metrics


def save_metrics(metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2))
