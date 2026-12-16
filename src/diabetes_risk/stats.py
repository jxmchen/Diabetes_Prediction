"""Intervals for cross-validated results.

Repeated cross-validation reuses the same rows across folds, so the plain
standard deviation of fold scores understates the uncertainty. The corrected
resampled t-test (Nadeau & Bengio 2003; Bouckaert & Frank 2004) inflates the
variance by the train/test overlap:

    var = (1/J + n_test/n_train) * s^2,   with J - 1 degrees of freedom,

where J is the number of test folds and s^2 the variance of the fold scores
(or of paired fold differences, for a comparison).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float
    p: float  # two-sided p-value for "mean = 0" (meaningful for differences)
    n_folds: int

    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0


def corrected_interval(
    values: np.ndarray | pd.Series, n_train: float, n_test: float, level: float = 0.95
) -> Interval:
    v = np.asarray(values, dtype=float)
    if np.isnan(v).any():
        raise ValueError("fold values contain NaN")
    j = len(v)
    if j < 2:
        raise ValueError("need at least 2 folds")
    mean = float(v.mean())
    var = (1 / j + n_test / n_train) * float(v.var(ddof=1))
    if var == 0:
        return Interval(mean, mean, mean, 1.0 if mean == 0 else 0.0, j)
    se = math.sqrt(var)
    crit = float(stats.t.ppf(0.5 + level / 2, df=j - 1))
    p = float(2 * stats.t.sf(abs(mean) / se, df=j - 1))
    return Interval(mean, mean - crit * se, mean + crit * se, p, j)


def fold_sizes(per_fold: pd.DataFrame) -> tuple[float, float]:
    """Mean outer training and test sizes of these folds, for the correction term."""
    return float(per_fold["n_train"].mean()), float(per_fold["n"].mean())


def summarize(per_fold: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mean and corrected 95% interval of one metric, per model and feature set.

    Folds where the metric is undefined (e.g. the calibration slope of a
    constant prediction) are left out and counted in `undefined`.
    """
    rows = []
    for (model, fs), g in per_fold.groupby(["model", "feature_set"], sort=False):
        values = g[metric].dropna()
        if len(values) < 2:
            continue
        n_train, n_test = fold_sizes(g)
        iv = corrected_interval(values, n_train, n_test)
        rows.append(
            {
                "model": model,
                "feature_set": fs,
                "metric": metric,
                "mean": iv.mean,
                "low": iv.low,
                "high": iv.high,
                "folds": iv.n_folds,
                "undefined": len(g) - len(values),
            }
        )
    return pd.DataFrame(rows)


def paired_difference(
    per_fold: pd.DataFrame, a: tuple[str, str], b: tuple[str, str], metric: str
) -> Interval:
    """Interval for metric(a) - metric(b), paired by outer fold.

    `a` and `b` are (model, feature_set). They must have been evaluated on
    exactly the same test folds: same labels and the same rows in each.
    """
    keys = ["repeat", "fold"]

    def pick(m: tuple[str, str]) -> pd.DataFrame:
        rows = per_fold[(per_fold["model"] == m[0]) & (per_fold["feature_set"] == m[1])]
        if rows.empty:
            raise KeyError(f"no results for {m}")
        return rows.set_index(keys).sort_index()

    left, right = pick(a), pick(b)
    if not (left.index.equals(right.index) and left["test_rows"].equals(right["test_rows"])):
        raise ValueError(f"{a} and {b} weren't run on the same outer splits")
    n_train, n_test = fold_sizes(left)
    return corrected_interval((left[metric] - right[metric]).to_numpy(), n_train, n_test)


def holm(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted
