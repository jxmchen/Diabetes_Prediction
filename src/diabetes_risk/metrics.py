"""Per-fold performance metrics (docs/analysis_plan.md, "Metrics")."""

from __future__ import annotations

import hashlib
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

# Probabilities are clipped this far from 0 and 1 before taking logits.
EPS = 1e-6

METRICS = ["auc", "brier", "log_loss", "avg_precision", "cal_intercept", "cal_slope", "accuracy"]
# Direction of "better" for each metric; calibration is best at 0 (intercept) or 1 (slope).
HIGHER_IS_BETTER = {"auc": True, "brier": False, "log_loss": False, "avg_precision": True}


def calibration_intercept(y: np.ndarray, p: np.ndarray) -> float:
    """Calibration-in-the-large: the a in logit(P(y=1)) = a + logit(p).

    0 means the average predicted risk matches the observed rate; a positive
    value means the model underestimates risk.
    """
    offset = logit(np.clip(p, EPS, 1 - EPS))

    def nll(a: float) -> float:
        q = np.clip(expit(a + offset), 1e-12, 1 - 1e-12)
        return float(-np.sum(y * np.log(q) + (1 - y) * np.log(1 - q)))

    result = minimize_scalar(nll, bounds=(-10, 10), method="bounded")
    return float(result.x)


def calibration_slope(y: np.ndarray, p: np.ndarray) -> float:
    """The b in logit(P(y=1)) = a + b * logit(p).

    1 is ideal; below 1 means predictions are too extreme (overfitting),
    above 1 too timid. Undefined when every prediction is the same.
    """
    lp = logit(np.clip(p, EPS, 1 - EPS))
    if np.ptp(lp) < 1e-9:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # near-separable folds warn; the estimate is still usable
        fit = LogisticRegression(alpha=0.0, max_iter=1000).fit(lp.reshape(-1, 1), y)
    return float(fit.coef_[0, 0])


def fold_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])),
        "avg_precision": float(average_precision_score(y, p)),
        "cal_intercept": calibration_intercept(y, p),
        "cal_slope": calibration_slope(y, p),
        "accuracy": float(accuracy_score(y, p >= 0.5)),
    }


def per_fold(preds: pd.DataFrame) -> pd.DataFrame:
    """One row of metrics per model, feature set and outer test fold."""
    test = preds[preds["part"] == "test"]
    keys = ["model", "feature_set", "repeat", "fold"]
    rows = []
    for key, g in test.groupby(keys, sort=True):
        y = g["y"].to_numpy()
        p = g["p"].to_numpy()
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "n": len(g),
                "n_train": int(g["n_train"].iloc[0]),
                "test_rows": fold_fingerprint(g["row"]),
                **fold_metrics(y, p),
            }
        )
    return pd.DataFrame(rows)


def fold_fingerprint(rows: pd.Series) -> str:
    """Identifies a test fold by its rows, so paired comparisons can check they match."""
    ids = ",".join(map(str, sorted(rows.tolist())))
    return hashlib.sha256(ids.encode()).hexdigest()[:16]
