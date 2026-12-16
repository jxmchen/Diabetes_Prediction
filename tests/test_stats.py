from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from diabetes_risk import stats


def test_corrected_interval_matches_hand_computation() -> None:
    values = np.array([0.80, 0.82, 0.78, 0.84, 0.81, 0.79, 0.83, 0.80, 0.82, 0.81])
    n_train, n_test = 600.0, 150.0
    iv = stats.corrected_interval(values, n_train, n_test)

    j = 10
    s2 = values.var(ddof=1)
    se = math.sqrt((1 / j + n_test / n_train) * s2)
    crit = sps.t.ppf(0.975, df=j - 1)
    assert iv.mean == pytest.approx(values.mean())
    assert iv.low == pytest.approx(values.mean() - crit * se)
    assert iv.high == pytest.approx(values.mean() + crit * se)
    assert iv.n_folds == 10


def test_correction_widens_the_naive_interval() -> None:
    values = np.random.default_rng(0).normal(0.8, 0.03, 50)
    corrected = stats.corrected_interval(values, 614, 154)
    naive_se = values.std(ddof=1) / math.sqrt(50)
    assert (corrected.high - corrected.low) / 2 > 2 * naive_se


def test_p_value_and_zero_variance() -> None:
    iv = stats.corrected_interval(np.array([0.0, 0.0, 0.0]), 600, 150)
    assert (iv.low, iv.high, iv.p) == (0.0, 0.0, 1.0)
    iv = stats.corrected_interval(np.array([0.1, 0.1]), 600, 150)
    assert iv.p == 0.0
    assert iv.excludes_zero()
    small = stats.corrected_interval(np.array([0.01, -0.01, 0.02, -0.02]), 600, 150)
    assert not small.excludes_zero()
    assert small.p > 0.5


def test_rejects_nan_and_single_fold() -> None:
    with pytest.raises(ValueError, match="NaN"):
        stats.corrected_interval(np.array([0.1, np.nan]), 600, 150)
    with pytest.raises(ValueError, match="2 folds"):
        stats.corrected_interval(np.array([0.1]), 600, 150)


def folds(model: str, aucs: list[float], rows: str = "r", n_train: int = 100) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": model,
            "feature_set": "full",
            "repeat": [i // 2 for i in range(len(aucs))],
            "fold": [i % 2 for i in range(len(aucs))],
            "n": 100,
            "n_train": n_train,
            "test_rows": [f"{rows}{i}" for i in range(len(aucs))],
            "auc": aucs,
        }
    )


def test_paired_difference_pairs_by_fold() -> None:
    a = folds("a", [0.80, 0.70, 0.90, 0.60])
    b = folds("b", [0.78, 0.68, 0.88, 0.58])  # always exactly 0.02 lower
    both = pd.concat([a, b])
    iv = stats.paired_difference(both, ("a", "full"), ("b", "full"), "auc")
    assert iv.mean == pytest.approx(0.02)
    assert iv.low == pytest.approx(0.02)  # no variance once paired


def test_paired_difference_needs_the_same_splits() -> None:
    a = folds("a", [0.8, 0.7, 0.9, 0.6])
    b = folds("b", [0.8, 0.7, 0.9])
    with pytest.raises(ValueError, match="same outer splits"):
        stats.paired_difference(pd.concat([a, b]), ("a", "full"), ("b", "full"), "auc")
    with pytest.raises(KeyError):
        stats.paired_difference(a, ("a", "full"), ("c", "full"), "auc")


def test_paired_difference_rejects_same_labels_but_different_rows() -> None:
    # A full-data run and a subset run share fold labels, not fold rows.
    a = folds("a", [0.8, 0.7, 0.9, 0.6], rows="full")
    b = folds("b", [0.8, 0.7, 0.9, 0.6], rows="subset")
    with pytest.raises(ValueError, match="same outer splits"):
        stats.paired_difference(pd.concat([a, b]), ("a", "full"), ("b", "full"), "auc")


def test_summarize_uses_each_runs_own_fold_sizes() -> None:
    values = [0.80, 0.70, 0.90, 0.60]
    big = stats.summarize(folds("big", values, n_train=600), "auc").iloc[0]
    small = stats.summarize(folds("small", values, n_train=300), "auc").iloc[0]
    # n_test/n_train is larger for the small run, so its interval is wider
    assert (small["high"] - small["low"]) > (big["high"] - big["low"])


def test_summarize_counts_undefined_folds() -> None:
    f = folds("a", [0.8, 0.7, 0.9, 0.6])
    f.loc[0, "auc"] = np.nan
    row = stats.summarize(f, "auc").iloc[0]
    assert (row["folds"], row["undefined"]) == (3, 1)


def test_holm() -> None:
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    # ties: both get the same adjusted value, and the order is kept
    assert stats.holm([0.02, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
