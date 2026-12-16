"""Analysis stages, each reading the previous stage's saved output.

Results for each repeat count live in their own folder (data/results/repeats10/
for the full analysis), so a quick run (e.g. CI with 2 repeats) never replaces
the full results. Within a folder, running some models updates their rows and
keeps the others.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import data, metrics, stats
from .config import OUTER_REPEATS, RESULTS_DIR
from .models import MODELS
from .validate import evaluate_cached

PREDICTIONS = "predictions.parquet"
PARAMS = "params.parquet"
FOLD_METRICS = "fold_metrics.parquet"


def results_path(n_repeats: int = OUTER_REPEATS, results_dir: Path = RESULTS_DIR) -> Path:
    return results_dir / f"repeats{n_repeats}"


def _merge(path: Path, new: pd.DataFrame) -> pd.DataFrame:
    """Replaces the rows of the models in `new`, keeps everyone else's."""
    if not path.exists():
        return new
    old = pd.read_parquet(path)
    done = set(zip(new["model"], new["feature_set"], strict=True))
    keep = [(m, f) not in done for m, f in zip(old["model"], old["feature_set"], strict=True)]
    return pd.concat([old[keep], new], ignore_index=True)


def _save(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".part")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def run_evaluate(
    model_names: list[str] | None = None,
    *,
    n_repeats: int = OUTER_REPEATS,
    n_jobs: int = -1,
    results_dir: Path = RESULTS_DIR,
    df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Cross-validates the chosen models (default: all) and saves the results.

    Returns the per-fold metrics of every model saved for this repeat count.
    """
    df = data.load() if df is None else df
    names = model_names or list(MODELS)
    unknown = sorted(set(names) - set(MODELS))
    if unknown:
        raise ValueError(f"unknown models {unknown}; choose from {sorted(MODELS)}")
    preds, params = [], []
    for name in names:
        spec = MODELS[name]
        for fs in spec.feature_sets:
            p, q = evaluate_cached(
                spec, fs, df, n_repeats=n_repeats, n_jobs=n_jobs, cache_dir=results_dir / "cv"
            )
            preds.append(p)
            params.append(q)
    new_preds = pd.concat(preds, ignore_index=True)
    out = results_path(n_repeats, results_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_preds = _merge(out / PREDICTIONS, new_preds)
    all_params = _merge(out / PARAMS, pd.concat(params, ignore_index=True))
    folds = _merge(out / FOLD_METRICS, metrics.per_fold(new_preds))
    _save(all_preds, out / PREDICTIONS)
    _save(all_params, out / PARAMS)
    _save(folds, out / FOLD_METRICS)
    return folds


def summary(folds: pd.DataFrame, metric_names: list[str]) -> pd.DataFrame:
    return pd.concat([stats.summarize(folds, m) for m in metric_names], ignore_index=True)
