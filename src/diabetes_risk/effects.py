"""What the models say about each measurement (docs/analysis_plan.md, "Interpretation").

Odds ratios and effect shapes come from models refitted on all rows with the
hyperparameters chosen most often in the outer loop; those fits describe
effects only, and their performance is never reported. Importance is measured
on the outer test folds, refitting each split with its own chosen settings.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import roc_auc_score

from . import stats
from .config import FEATURE_SETS, FEATURES, SEED, TARGET
from .models import MODELS, SPLINE_FEATURES
from .validate import outer_splits

# Odds ratios are reported per these units (the plan's table).
UNITS = {
    "glucose": 20.0,
    "bmi": 5.0,
    "age": 10.0,
    "blood_pressure": 10.0,
    "pregnancies": 1.0,
    "pedigree": 0.25,
    "skin_fold": 10.0,
    "insulin": 50.0,
}
GROUPS = {
    "pregnancies + age": ["pregnancies", "age"],
    "skin fold + BMI": ["skin_fold", "bmi"],
    "glucose + insulin": ["glucose", "insulin"],
}
BOOTSTRAP = 2000
PERMUTATIONS = 10
SHAPE_POINTS = 50


def most_chosen(params: pd.DataFrame, model: str, feature_set: str) -> dict[str, Any]:
    """The hyperparameter combination chosen in the most outer folds.

    Ties go to the combination that comes first in the grid's own order
    (for the logistic models the grid lists C from small to large, so the
    stronger penalty wins), so the result is stable and documented.
    """
    rows = params[(params["model"] == model) & (params["feature_set"] == feature_set)]
    if rows.empty:
        raise KeyError(f"no chosen parameters for {model}/{feature_set}")
    counts = rows["params"].value_counts()
    grid = MODELS[model].grid if model in MODELS else {}

    def grid_order(text: str) -> tuple[int, ...]:
        chosen = json.loads(text)
        return tuple(
            list(values).index(chosen[k]) if chosen.get(k) in list(values) else len(values)
            for k, values in sorted(grid.items())
        )

    top = min(counts[counts == counts.max()].index, key=lambda t: (grid_order(t), t))
    chosen: dict[str, Any] = json.loads(top)
    return chosen


def fit(
    model: str, columns: list[str], X: pd.DataFrame, y: pd.Series, params: dict[str, Any]
) -> Any:
    estimator: BaseEstimator = MODELS[model].build(columns)
    return clone(estimator).set_params(**params).fit(X[columns], y)


# --- odds ratios -----------------------------------------------------------


def logit_coefficients(fitted: Any) -> pd.Series:
    """Log odds per one unit of each input column (undoing the standardization)."""
    names = fitted[:-1].get_feature_names_out()
    coef = fitted["model"].coef_[0] / fitted["scale"].scale_
    return pd.Series(coef, index=names)


def _boot_coefficients(
    X: pd.DataFrame, y: pd.Series, params: dict[str, Any], idx: np.ndarray
) -> pd.Series:
    return logit_coefficients(fit("logit", FEATURES, X.iloc[idx], y.iloc[idx], params))


def odds_ratios(
    df: pd.DataFrame,
    params: dict[str, Any],
    *,
    n_boot: int = BOOTSTRAP,
    seed: int = SEED,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Odds ratio per planned unit for each measurement, with bootstrap intervals.

    Each resample refits the whole pipeline (imputation, scaling, model).
    Missing-value indicators are reported per "value missing". An indicator
    is absent from a resample that happens to contain no missing values for
    that measurement; `resamples` counts where it was estimable.
    """
    X, y = df[FEATURES], df[TARGET]
    point = logit_coefficients(fit("logit", FEATURES, X, y, params))
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, len(df), len(df)) for _ in range(n_boot)]
    boots = Parallel(n_jobs=n_jobs)(delayed(_boot_coefficients)(X, y, params, i) for i in draws)
    table = pd.DataFrame(list(boots)).reindex(columns=point.index)
    rows = []
    for name, beta in point.items():
        name = str(name)
        indicator = name.startswith("missingindicator_")
        feature = name.removeprefix("missingindicator_")
        unit = 1.0 if indicator else UNITS[feature]
        b = table[name].dropna().to_numpy()
        rows.append(
            {
                "term": f"{feature} missing" if indicator else feature,
                "feature": feature,
                "indicator": indicator,
                "unit": unit,
                "odds_ratio": float(np.exp(beta * unit)),
                "low": float(np.exp(np.percentile(b * unit, 2.5))),
                "high": float(np.exp(np.percentile(b * unit, 97.5))),
                "resamples": len(b),
                "missing_rows": int(df[feature].isna().sum()) if indicator else 0,
            }
        )
    return pd.DataFrame(rows)


# --- shapes ----------------------------------------------------------------


def partial_dependence(
    fitted: Any, X: pd.DataFrame, feature: str, points: int = SHAPE_POINTS
) -> pd.DataFrame:
    """Average predicted risk when everyone's `feature` is set to each value.

    Also the average log-odds, centred on its mean over the curve: for an
    additive model (spline_logit) that is exactly the feature's own term,
    untouched by correlated features. Values span the 2.5th to 97.5th
    percentile of the observed data.
    """
    lo, hi = np.nanpercentile(X[feature], [2.5, 97.5])
    rows = []
    for v in np.linspace(lo, hi, points):
        changed = X.assign(**{feature: v})
        p = np.clip(fitted.predict_proba(changed)[:, 1], 1e-12, 1 - 1e-12)
        rows.append(
            {
                "feature": feature,
                "value": float(v),
                "risk": float(p.mean()),
                "log_odds": float(np.mean(np.log(p / (1 - p)))),
            }
        )
    out = pd.DataFrame(rows)
    out["log_odds"] -= out["log_odds"].mean()
    return out


def shapes(df: pd.DataFrame, params: pd.DataFrame) -> pd.DataFrame:
    """Effect shapes of glucose, BMI and age from spline_logit and from boosting.

    Both are saved as partial dependence on the risk scale and as centred
    log-odds; the charts use the log-odds (for spline_logit, exactly its own
    additive term), so the two models can be compared directly.
    """
    X, y = df[FEATURES], df[TARGET]
    frames = []
    have = set(params.loc[params["feature_set"] == "full", "model"])
    for model in [m for m in ("spline_logit", "boosting") if m in have]:
        fitted = fit(model, FEATURES, X, y, most_chosen(params, model, "full"))
        for feature in SPLINE_FEATURES:
            frames.append(partial_dependence(fitted, X, feature).assign(model=model))
    return pd.concat(frames, ignore_index=True)


# --- permutation importance ------------------------------------------------


def _split_importance(
    model: str,
    columns: list[str],
    X: pd.DataFrame,
    y: pd.Series,
    split: Any,
    params: dict[str, Any],
    n_perm: int,
    seed: int,
) -> list[dict[str, Any]]:
    fitted = fit(model, columns, X.iloc[split.train], y.iloc[split.train], params)
    X_test, y_test = X.iloc[split.test][columns], y.iloc[split.test].to_numpy()
    base = roc_auc_score(y_test, fitted.predict_proba(X_test)[:, 1])
    rng = np.random.default_rng([seed, split.repeat, split.fold])
    targets = [(c, "single", [c]) for c in columns] + [
        (name, "group", cols) for name, cols in GROUPS.items() if set(cols) <= set(columns)
    ]
    rows = []
    for name, kind, cols in targets:
        drops = []
        for _ in range(n_perm):
            order = rng.permutation(len(X_test))
            shuffled = X_test.copy()
            # a group is permuted together, so the pair keeps its own relation
            shuffled[cols] = X_test[cols].to_numpy()[order]
            drops.append(base - roc_auc_score(y_test, fitted.predict_proba(shuffled)[:, 1]))
        rows.append(
            {
                "repeat": split.repeat,
                "fold": split.fold,
                "n": len(split.test),
                "n_train": len(split.train),
                "feature": name,
                "kind": kind,
                "auc_drop": float(np.mean(drops)),
            }
        )
    return rows


def importance_folds(
    df: pd.DataFrame,
    params: pd.DataFrame,
    model: str,
    feature_set: str,
    n_repeats: int,
    *,
    n_perm: int = PERMUTATIONS,
    seed: int = SEED,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Drop in test-fold AUC when a feature (or group) is permuted, per outer fold."""
    columns = FEATURE_SETS[feature_set]
    X, y = df[columns], df[TARGET]
    chosen = params[(params["model"] == model) & (params["feature_set"] == feature_set)]
    by_split = {
        (r, f): json.loads(p)
        for r, f, p in zip(chosen["repeat"], chosen["fold"], chosen["params"], strict=True)
    }
    splits = outer_splits(y, n_repeats)
    if set(by_split) != {(s.repeat, s.fold) for s in splits}:
        raise ValueError("saved parameters don't match the outer splits")
    results = Parallel(n_jobs=n_jobs)(
        delayed(_split_importance)(
            model, columns, X, y, s, by_split[s.repeat, s.fold], n_perm, seed
        )
        for s in splits
    )
    out = pd.DataFrame([row for rows in results for row in rows])
    out.insert(0, "feature_set", feature_set)
    out.insert(0, "model", model)
    return out


def importance(folds: pd.DataFrame) -> pd.DataFrame:
    """Mean drop in AUC with a corrected 95% interval, per feature or group."""
    rows = []
    for (model, fs, feature, kind), g in folds.groupby(
        ["model", "feature_set", "feature", "kind"], sort=False
    ):
        n_train, n_test = stats.fold_sizes(g)
        iv = stats.corrected_interval(g["auc_drop"], n_train, n_test)
        rows.append(
            {
                "model": model,
                "feature_set": fs,
                "feature": feature,
                "kind": kind,
                "auc_drop": iv.mean,
                "low": iv.low,
                "high": iv.high,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["kind", "auc_drop"], ascending=[False, False], ignore_index=True
    )
