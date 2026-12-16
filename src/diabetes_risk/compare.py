"""The planned comparisons and the preferred-model rule (docs/analysis_plan.md,
"Comparisons and decision rules"), applied mechanically to the per-fold results.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd

from . import stats
from .models import FLEXIBLE, MODELS, SIMPLICITY

BASELINE = "prevalence"

GLUCOSE = ("glucose_logit", "glucose_only")
PRIMARY = ["auc", "brier"]


def _present(folds: pd.DataFrame, feature_set: str) -> list[str]:
    have = set(folds.loc[folds["feature_set"] == feature_set, "model"])
    return [m for m in SIMPLICITY if m in have]


def row(
    a: tuple[str, str], b: tuple[str, str], metric: str, iv: stats.Interval
) -> dict[str, object]:
    return {
        "a": a[0],
        "a_set": a[1],
        "b": b[0],
        "b_set": b[1],
        "metric": metric,
        "diff": iv.mean,
        "low": iv.low,
        "high": iv.high,
        "p": iv.p,
    }


def versus_glucose(folds: pd.DataFrame) -> pd.DataFrame:
    """Comparison 1: each full-feature model (and the prevalence floor) minus glucose alone."""
    have = set(folds.loc[folds["feature_set"] == "full", "model"])
    models = [m for m in [BASELINE, *SIMPLICITY] if m in have]
    rows = [
        row(
            (m, "full"),
            GLUCOSE,
            metric,
            stats.paired_difference(folds, (m, "full"), GLUCOSE, metric),
        )
        for m in models
        for metric in PRIMARY
    ]
    return pd.DataFrame(rows)


def pairwise(folds: pd.DataFrame, feature_set: str = "full") -> pd.DataFrame:
    """Comparison 2: every pair of candidate models, with Holm-adjusted p-values per metric."""
    models = _present(folds, feature_set)
    if len(models) < 2:
        columns = ["a", "a_set", "b", "b_set", "metric", "diff", "low", "high", "p", "p_holm"]
        return pd.DataFrame(columns=columns)
    rows = [
        row(
            (a, feature_set),
            (b, feature_set),
            metric,
            stats.paired_difference(folds, (a, feature_set), (b, feature_set), metric),
        )
        for metric in PRIMARY
        for i, a in enumerate(models)
        for b in models[i + 1 :]
    ]
    table = pd.DataFrame(rows)
    table["p_holm"] = 0.0
    for metric in PRIMARY:
        mask = table["metric"] == metric
        table.loc[mask, "p_holm"] = stats.holm(table.loc[mask, "p"].tolist())
    return table


def calibration_slopes(folds: pd.DataFrame) -> pd.DataFrame:
    out = stats.summarize(folds, "cal_slope")
    out["contains_1"] = (out["low"] <= 1) & (out["high"] >= 1)
    return out


@dataclass(frozen=True)
class Choice:
    feature_set: str
    best_auc: str
    candidates: list[str]  # not worse than the best by the AUC rule
    preferred: str
    reason: str


def preferred(folds: pd.DataFrame, feature_set: str) -> Choice:
    """The preferred model for a feature set.

    1. Find the model with the highest mean AUC.
    2. Candidates: models whose AUC isn't worse than it (the interval of
       best - model includes 0), plus the best itself.
    3. Take the simplest candidate whose calibration-slope interval contains 1;
       if none does, the candidate whose mean slope is closest to 1.

    "Not worse" uses each pair's unadjusted 95% interval, as the plan's rule
    states; Holm-adjusted p-values are reported in the pairwise table.
    """
    models = _present(folds, feature_set)
    if not models:
        raise ValueError(f"no candidate models evaluated on {feature_set}")
    in_set = folds[(folds["feature_set"] == feature_set) & folds["model"].isin(models)]
    means = in_set.groupby("model")["auc"].mean()
    top = means.max()
    best = next(m for m in models if means[m] == top)  # ties go to the simplest

    candidates = []
    for m in models:
        if m == best:
            candidates.append(m)
            continue
        iv = stats.paired_difference(folds, (best, feature_set), (m, feature_set), "auc")
        if not iv.low > 0:  # not clearly worse than the best
            candidates.append(m)

    slopes = calibration_slopes(folds[folds["feature_set"] == feature_set]).set_index("model")
    slope_ok = {str(k): bool(v) for k, v in slopes["contains_1"].items()}
    slope_mean = {str(k): float(v) for k, v in slopes["mean"].items()}
    calibrated = [m for m in candidates if slope_ok[m]]
    if calibrated:
        pick = calibrated[0]
        reason = (
            "simplest model not worse than the best, with calibration slope interval containing 1"
        )
    else:
        pick = min(candidates, key=lambda m: abs(slope_mean[m] - 1))
        reason = "no candidate's slope interval contains 1; the one with mean slope closest to 1"
    return Choice(feature_set, best, candidates, pick, reason)


def needs_recalibration(folds: pd.DataFrame) -> list[tuple[str, str]]:
    """Flexible models whose calibration-slope interval excludes 1."""
    slopes = calibration_slopes(folds)
    flagged = slopes[slopes["model"].isin(FLEXIBLE) & ~slopes["contains_1"]]
    return list(zip(flagged["model"], flagged["feature_set"], strict=True))


def no_lab_vs_full(folds: pd.DataFrame, full: Choice, no_lab: Choice) -> pd.DataFrame:
    """Comparison 3: the preferred no-lab model minus the preferred full model."""
    a, b = (no_lab.preferred, "no_lab"), (full.preferred, "full")
    return pd.DataFrame(
        [row(a, b, metric, stats.paired_difference(folds, a, b, metric)) for metric in PRIMARY]
    )


def chosen_params(params: pd.DataFrame) -> pd.DataFrame:
    """How often each hyperparameter value was chosen across the outer folds.

    Values at the edge of a pre-set grid are flagged: there the grid didn't
    show where the optimum lies, which matters when reading effects.
    """
    rows = []
    for (model, fs), g in params.groupby(["model", "feature_set"], sort=False):
        chosen = [json.loads(p) for p in g["params"]]
        grid = MODELS[model].grid if model in MODELS else {}
        for name, values in grid.items():
            counts = pd.Series([c[name] for c in chosen]).value_counts()
            for value, n in counts.items():
                rows.append(
                    {
                        "model": model,
                        "feature_set": fs,
                        "param": name,
                        "value": str(value),
                        "folds": int(n),
                        "share": n / len(chosen),
                        "grid_edge": len(values) > 1 and value in (values[0], values[-1]),
                    }
                )
    return pd.DataFrame(rows)
