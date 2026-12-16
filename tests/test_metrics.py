from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from diabetes_risk import metrics


def simulated(n: int = 20000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Outcomes drawn from the predicted probabilities: perfectly calibrated."""
    rng = np.random.default_rng(seed)
    p = expit(rng.normal(-0.6, 1.2, n))
    y = (rng.uniform(size=n) < p).astype(int)
    return y, p


def test_calibrated_predictions_have_intercept_0_and_slope_1() -> None:
    y, p = simulated()
    assert metrics.calibration_intercept(y, p) == pytest.approx(0, abs=0.05)
    assert metrics.calibration_slope(y, p) == pytest.approx(1, abs=0.05)


def test_overconfident_predictions_have_slope_below_1() -> None:
    y, p = simulated()
    too_extreme = expit(2 * logit(p))
    assert metrics.calibration_slope(y, too_extreme) == pytest.approx(0.5, abs=0.05)


def test_underestimated_risk_has_positive_intercept() -> None:
    y, p = simulated()
    too_low = expit(logit(p) - 0.5)
    assert metrics.calibration_intercept(y, too_low) == pytest.approx(0.5, abs=0.05)


def test_intercept_solves_the_offset_model_score_equation() -> None:
    # Independent check: at the maximum-likelihood intercept a, the expected
    # number of positives sum(expit(a + logit(p))) equals the observed number.
    y, p = simulated(3000, seed=3)
    shifted = expit(logit(p) + 0.7)
    a = metrics.calibration_intercept(y, shifted)
    expected = expit(a + logit(np.clip(shifted, metrics.EPS, 1 - metrics.EPS))).sum()
    assert expected == pytest.approx(y.sum(), rel=1e-4)


def test_constant_predictions_have_no_slope() -> None:
    y, _ = simulated(500)
    assert math.isnan(metrics.calibration_slope(y, np.full(500, 0.35)))


def test_fold_metrics_agree_with_sklearn() -> None:
    y, p = simulated(2000)
    m = metrics.fold_metrics(y, p)
    assert m["auc"] == pytest.approx(roc_auc_score(y, p))
    assert m["brier"] == pytest.approx(np.mean((p - y) ** 2))
    assert m["accuracy"] == pytest.approx(np.mean((p >= 0.5) == y))
    assert set(m) == set(metrics.METRICS)


def test_per_fold_uses_test_rows_only() -> None:
    y, p = simulated(400)
    preds = pd.DataFrame(
        {
            "model": "m",
            "feature_set": "full",
            "repeat": 0,
            "fold": np.repeat([0, 1], 200),
            "part": "test",
            "n_train": 1600,
            "row": np.arange(400),
            "y": y,
            "p": p,
        }
    )
    inner = preds.assign(part="inner", p=1 - preds["p"])  # would ruin AUC if counted
    out = metrics.per_fold(pd.concat([preds, inner]))
    assert len(out) == 2
    assert (out["n"] == 200).all()
    assert (out["n_train"] == 1600).all()
    assert out["test_rows"].nunique() == 2
    assert (out["auc"] > 0.6).all()
