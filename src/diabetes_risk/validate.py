"""Nested, repeated cross-validation.

The outer loop (5 folds x 10 repeats) measures performance; the inner loop
(5 folds, inside each outer training set) tunes hyperparameters by log loss.
Every model sees the same outer splits, so comparisons are paired. Outer test
rows never reach training, tuning or threshold choice.

For each outer split this keeps the test-fold probabilities and also the
inner-loop out-of-fold probabilities on the training rows, which the
screening threshold is chosen from (docs/analysis_plan.md, "Screening threshold").
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
)

from . import models
from .config import (
    FEATURE_SETS,
    INNER_SPLITS,
    OUTER_REPEATS,
    OUTER_SPLITS,
    RESULTS_DIR,
    SEED,
    TARGET,
)
from .models import ModelSpec


@dataclass(frozen=True)
class Split:
    repeat: int
    fold: int
    train: np.ndarray
    test: np.ndarray


def outer_splits(y: pd.Series, n_repeats: int = OUTER_REPEATS) -> list[Split]:
    """The outer splits every model shares."""
    cv = RepeatedStratifiedKFold(n_splits=OUTER_SPLITS, n_repeats=n_repeats, random_state=SEED)
    return [
        Split(i // OUTER_SPLITS, i % OUTER_SPLITS, train, test)
        for i, (train, test) in enumerate(cv.split(np.zeros(len(y)), y))
    ]


def inner_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SEED)


def fit_split(
    spec: ModelSpec, X: pd.DataFrame, y: pd.Series, split: Split, *, inner_oof: bool = True
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Tunes and fits on one outer training set; predicts its test fold.

    Returns long-format predictions (test fold, plus inner out-of-fold
    predictions on the training rows) and the chosen hyperparameters.
    """
    X_train, y_train = X.iloc[split.train], y.iloc[split.train]
    estimator = spec.build(list(X.columns))
    params: dict[str, Any] = {}
    if spec.grid:
        # error_score="raise": a failing grid point stops the run instead of
        # silently scoring NaN, which is how the 2020 grids hid invalid settings.
        search = GridSearchCV(
            estimator,
            spec.grid,
            scoring="neg_log_loss",
            cv=inner_cv(),
            refit=True,
            error_score="raise",
            n_jobs=1,
        )
        search.fit(X_train, y_train)
        fitted = search.best_estimator_
        params = dict(search.best_params_)
    else:
        fitted = clone(estimator).fit(X_train, y_train)

    # `row` is the input's index label, so results map back to the original
    # rows even when the input is a subset (e.g. complete cases).
    test_p = fitted.predict_proba(X.iloc[split.test])[:, 1]
    frames = [
        pd.DataFrame(
            {
                "part": "test",
                "row": X.index[split.test],
                "y": y.iloc[split.test].to_numpy(),
                "p": test_p,
            }
        )
    ]
    if inner_oof:
        tuned = clone(estimator).set_params(**params)
        oof = cross_val_predict(tuned, X_train, y_train, cv=inner_cv(), method="predict_proba")
        frames.append(
            pd.DataFrame(
                {
                    "part": "inner",
                    "row": X.index[split.train],
                    "y": y_train.to_numpy(),
                    "p": oof[:, 1],
                }
            )
        )
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "n_train", len(split.train))
    out.insert(0, "fold", split.fold)
    out.insert(0, "repeat", split.repeat)
    return out, params


def evaluate(
    spec: ModelSpec,
    feature_set: str,
    df: pd.DataFrame,
    *,
    n_repeats: int = OUTER_REPEATS,
    n_jobs: int = -1,
    inner_oof: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs one model on one feature set over all outer splits.

    Returns (predictions, chosen hyperparameters per split).
    """
    X = df[FEATURE_SETS[feature_set]]
    y = df[TARGET]
    splits = outer_splits(y, n_repeats)
    results = Parallel(n_jobs=n_jobs)(
        delayed(fit_split)(spec, X, y, s, inner_oof=inner_oof) for s in splits
    )
    preds = pd.concat([r[0] for r in results], ignore_index=True)
    params = pd.DataFrame(
        [
            {"repeat": s.repeat, "fold": s.fold, "params": json.dumps(r[1], sort_keys=True)}
            for s, r in zip(splits, results, strict=True)
        ]
    )
    for frame in (preds, params):
        frame.insert(0, "feature_set", feature_set)
        frame.insert(0, "model", spec.name)
    return preds, params


# Bump when the meaning of saved results changes in a way the source hash
# below wouldn't see (e.g. a change in a dependency's behaviour).
ENGINE_VERSION = 1


def _params_fingerprint(estimator: BaseEstimator) -> dict[str, str]:
    """Every parameter, flattened; nested estimators appear through their own params.

    Used instead of repr(), which scikit-learn shortens with "..." for long pipelines.
    """
    out = {}
    for name, value in estimator.get_params(deep=True).items():
        if isinstance(value, BaseEstimator):
            out[name] = type(value).__name__
        elif isinstance(value, list) and value and isinstance(value[0], tuple):
            out[name] = repr([step[0] for step in value])  # pipeline steps: names only
        else:
            out[name] = repr(value)
    return out


def data_fingerprint(df: pd.DataFrame) -> str:
    """Changes if any value, row label or column of the input changes."""
    h = hashlib.sha256()
    h.update(repr(list(df.columns)).encode())
    h.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    return h.hexdigest()


def _source_fingerprint() -> str:
    """The code that produces results: this engine and the model definitions."""
    h = hashlib.sha256()
    for module in (sys.modules[__name__], models):
        h.update(inspect.getsource(module).encode())
    return h.hexdigest()


def cache_key(
    spec: ModelSpec, feature_set: str, df: pd.DataFrame, n_repeats: int, inner_oof: bool
) -> str:
    """Changes whenever anything that affects the results changes."""
    columns = [*FEATURE_SETS[feature_set], TARGET]
    payload = {
        "model": spec.name,
        "estimator": _params_fingerprint(spec.build(FEATURE_SETS[feature_set])),
        "grid": repr(sorted(spec.grid.items())),
        "feature_set": FEATURE_SETS[feature_set],
        "data": data_fingerprint(df[columns]),
        "n_repeats": n_repeats,
        "inner_oof": inner_oof,
        "seed": SEED,
        "splits": [OUTER_SPLITS, INNER_SPLITS],
        "sklearn": sklearn.__version__,
        "engine": ENGINE_VERSION,
        "source": _source_fingerprint(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def evaluate_cached(
    spec: ModelSpec,
    feature_set: str,
    df: pd.DataFrame,
    *,
    n_repeats: int = OUTER_REPEATS,
    n_jobs: int = -1,
    inner_oof: bool = True,
    cache_dir: Path = RESULTS_DIR / "cv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`evaluate`, reusing saved results when nothing relevant has changed."""
    key = cache_key(spec, feature_set, df, n_repeats, inner_oof)
    stem = f"{spec.name}__{feature_set}__{key}"
    preds_path = cache_dir / f"{stem}.predictions.parquet"
    params_path = cache_dir / f"{stem}.params.parquet"
    if preds_path.exists() and params_path.exists():
        return pd.read_parquet(preds_path), pd.read_parquet(params_path)
    preds, params = evaluate(
        spec, feature_set, df, n_repeats=n_repeats, n_jobs=n_jobs, inner_oof=inner_oof
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    for frame, path in ((preds, preds_path), (params, params_path)):
        tmp = path.with_name(path.name + ".part")
        frame.to_parquet(tmp, index=False)
        tmp.replace(path)
    return preds, params
