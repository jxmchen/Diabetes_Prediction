"""Are the probabilities trustworthy, and what would screening with them give?

Follows docs/analysis_plan.md: "Metrics" (calibration), "Screening threshold"
and "Subgroups". Everything here reads the saved cross-validation
predictions; nothing is refitted.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import SEED, TARGET

SENSITIVITY_TARGET = 0.85
DECISION_THRESHOLDS = np.round(np.arange(0.05, 0.5001, 0.01), 2)
AGE_BANDS = [(21, 29, "21-29"), (30, 44, "30-44"), (45, 200, "45+")]
BOOTSTRAP = 2000


def _select(preds: pd.DataFrame, model: str, feature_set: str, part: str) -> pd.DataFrame:
    rows = preds[
        (preds["model"] == model) & (preds["feature_set"] == feature_set) & (preds["part"] == part)
    ]
    if rows.empty:
        raise KeyError(f"no {part} predictions for {model}/{feature_set}")
    return rows


# --- calibration -----------------------------------------------------------


def reliability(preds: pd.DataFrame, model: str, feature_set: str, bins: int = 10) -> pd.DataFrame:
    """Observed vs predicted risk in tenths of predicted risk, averaged over repeats.

    In each repeat every person has one out-of-fold prediction; people are
    split into `bins` equal-sized groups by predicted risk.
    """
    test = _select(preds, model, feature_set, "test")
    per_repeat = []
    for _, g in test.groupby("repeat"):
        group = pd.qcut(g["p"].rank(method="first"), bins, labels=False)
        per_repeat.append(
            g.groupby(group).agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
        )
    out = pd.concat(per_repeat).groupby(level=0).mean()
    out.index.name = "bin"
    return out.reset_index().assign(model=model, feature_set=feature_set)


# --- screening threshold ---------------------------------------------------


def choose_threshold(y: np.ndarray, p: np.ndarray, target: float = SENSITIVITY_TARGET) -> float:
    """The highest threshold whose sensitivity on (y, p) is at least `target`.

    With positives' probabilities sorted from high to low, flagging everyone
    at or above the k-th one catches k positives; k = ceil(target * positives).
    """
    if len(y) == 0:
        raise ValueError("no rows to set a threshold on")
    positives = np.sort(p[y == 1])[::-1]
    if len(positives) == 0:
        raise ValueError("no positive cases to set a threshold on")
    k = max(1, math.ceil(target * len(positives) - 1e-9))  # 0.7 * 10 is 7.000000000000001
    return float(positives[k - 1])


def _confusion(y: np.ndarray, flagged: np.ndarray) -> dict[str, float]:
    tp = float(np.sum(flagged & (y == 1)))
    fp = float(np.sum(flagged & (y == 0)))
    fn = float(np.sum(~flagged & (y == 1)))
    tn = float(np.sum(~flagged & (y == 0)))
    nan = float("nan")
    return {
        "sensitivity": tp / (tp + fn) if tp + fn else nan,
        "specificity": tn / (tn + fp) if tn + fp else nan,
        "ppv": tp / (tp + fp) if tp + fp else nan,
        "npv": tn / (tn + fn) if tn + fn else nan,
        "flagged": (tp + fp) / len(y),
        "tests_per_case": (tp + fp) / tp if tp else nan,
    }


def screening_folds(
    preds: pd.DataFrame, model: str, feature_set: str, target: float = SENSITIVITY_TARGET
) -> pd.DataFrame:
    """Per outer fold: threshold from the inner predictions, results on the test fold."""
    inner = _select(preds, model, feature_set, "inner")
    test = _select(preds, model, feature_set, "test")
    rows = []
    for (r, f), t in test.groupby(["repeat", "fold"]):
        i = inner[(inner["repeat"] == r) & (inner["fold"] == f)]
        threshold = choose_threshold(i["y"].to_numpy(), i["p"].to_numpy(), target)
        y = t["y"].to_numpy()
        rows.append(
            {
                "model": model,
                "feature_set": feature_set,
                "repeat": r,
                "fold": f,
                "n": len(t),
                "n_train": int(t["n_train"].iloc[0]),
                "threshold": threshold,
                **_confusion(y, t["p"].to_numpy() >= threshold),
            }
        )
    return pd.DataFrame(rows)


# --- decision curve --------------------------------------------------------


def net_benefit(y: np.ndarray, p: np.ndarray, pt: float) -> float:
    """Net benefit of testing everyone with risk >= pt: TP/n - FP/n * pt/(1-pt)."""
    flagged = p >= pt
    n = len(y)
    tp = np.sum(flagged & (y == 1))
    fp = np.sum(flagged & (y == 0))
    return float(tp / n - fp / n * pt / (1 - pt))


def decision_curve(
    preds: pd.DataFrame, model: str, feature_set: str, thresholds: np.ndarray = DECISION_THRESHOLDS
) -> pd.DataFrame:
    """Net benefit by threshold probability, averaged over repeats.

    Includes the two default policies: test everyone, and test no one (0).
    """
    test = _select(preds, model, feature_set, "test")
    rows = []
    for pt in thresholds:
        model_nb = [
            net_benefit(g["y"].to_numpy(), g["p"].to_numpy(), pt) for _, g in test.groupby("repeat")
        ]
        prevalence = float(test["y"].mean())
        rows.append(
            {
                "model": model,
                "feature_set": feature_set,
                "threshold": float(pt),
                "net_benefit": float(np.mean(model_nb)),
                "test_everyone": prevalence - (1 - prevalence) * pt / (1 - pt),
                "test_no_one": 0.0,
            }
        )
    return pd.DataFrame(rows)


# --- age subgroups ---------------------------------------------------------


def person_predictions(preds: pd.DataFrame, model: str, feature_set: str) -> pd.DataFrame:
    """Each person's out-of-fold prediction, averaged over the repeats."""
    test = _select(preds, model, feature_set, "test")
    return test.groupby("row").agg(y=("y", "first"), p=("p", "mean"))


def age_band(age: pd.Series) -> pd.Series:
    labels = pd.Series(pd.NA, index=age.index, dtype="object")
    for lo, hi, name in AGE_BANDS:
        labels[(age >= lo) & (age <= hi)] = name
    return labels


def subgroups(
    preds: pd.DataFrame,
    df: pd.DataFrame,
    model: str,
    feature_set: str,
    n_boot: int = BOOTSTRAP,
    seed: int = SEED,
) -> pd.DataFrame:
    """AUC and observed vs predicted positive rate by age band, with bootstrap intervals."""
    people = person_predictions(preds, model, feature_set)
    people["band"] = age_band(df.loc[people.index, "age"])
    if people["band"].isna().any():
        raise ValueError("some ages fall outside every age band")
    if not (people["y"] == df.loc[people.index, TARGET]).all():
        raise ValueError("predictions don't line up with the data rows")
    rng = np.random.default_rng(seed)
    rows = []
    for _, _, name in AGE_BANDS:
        g = people[people["band"] == name]
        y, p = g["y"].to_numpy(), g["p"].to_numpy()
        aucs, gaps = [], []
        for _ in range(n_boot):
            idx = rng.integers(0, len(g), len(g))
            yb, pb = y[idx], p[idx]
            if 0 < yb.sum() < len(yb):
                aucs.append(roc_auc_score(yb, pb))
            gaps.append(yb.mean() - pb.mean())
        if len(aucs) < 0.95 * n_boot:
            raise ValueError(f"age {name}: too many one-class resamples for a stable AUC interval")
        rows.append(
            {
                "model": model,
                "feature_set": feature_set,
                "age": name,
                "n": len(g),
                "positives": int(y.sum()),
                "auc": float(roc_auc_score(y, p)),
                "auc_low": float(np.percentile(aucs, 2.5)),
                "auc_high": float(np.percentile(aucs, 97.5)),
                "observed": float(y.mean()),
                "predicted": float(p.mean()),
                "gap": float(y.mean() - p.mean()),
                "gap_low": float(np.percentile(gaps, 2.5)),
                "gap_high": float(np.percentile(gaps, 97.5)),
                "auc_resamples": len(aucs),
            }
        )
    return pd.DataFrame(rows)
