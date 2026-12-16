"""Analysis stages, each reading the previous stage's saved output.

Results for each repeat count live in their own folder (data/results/repeats10/
for the full analysis), so a quick run (e.g. CI with 2 repeats) never replaces
the full results. Within a folder, running some models updates their rows and
keeps the others.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from . import compare, data, metrics, screening, stats
from .config import OUTER_REPEATS, RESULTS_DIR
from .models import MODELS, recalibrated
from .validate import evaluate_cached, inner_cv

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


COMPARISONS = "comparisons.parquet"
CHOICES = "choices.json"


def load_folds(n_repeats: int = OUTER_REPEATS, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    path = results_path(n_repeats, results_dir) / FOLD_METRICS
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `uv run diabetes evaluate` first")
    return pd.read_parquet(path)


PARAM_CHOICES = "param_choices.parquet"


def run_recalibration(
    flagged: list[tuple[str, str]],
    *,
    n_repeats: int = OUTER_REPEATS,
    n_jobs: int = -1,
    results_dir: Path = RESULTS_DIR,
    df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Adds a sigmoid-recalibrated version of each flagged (model, feature set).

    Saved next to the originals; never used as a candidate for the preferred
    model. Returns the updated per-fold metrics.
    """
    folds = load_folds(n_repeats, results_dir)
    if not flagged:
        return folds
    df = data.load() if df is None else df
    preds, params = [], []
    for model, fs in flagged:
        spec = replace(recalibrated(MODELS[model], inner_cv()), feature_sets=(fs,))
        p, q = evaluate_cached(
            spec, fs, df, n_repeats=n_repeats, n_jobs=n_jobs, cache_dir=results_dir / "cv"
        )
        preds.append(p)
        params.append(q)
    out = results_path(n_repeats, results_dir)
    new_preds = pd.concat(preds, ignore_index=True)
    _save(_merge(out / PREDICTIONS, new_preds), out / PREDICTIONS)
    _save(_merge(out / PARAMS, pd.concat(params, ignore_index=True)), out / PARAMS)
    folds = _merge(out / FOLD_METRICS, metrics.per_fold(new_preds))
    _save(folds, out / FOLD_METRICS)
    return folds


def run_compare(
    n_repeats: int = OUTER_REPEATS,
    results_dir: Path = RESULTS_DIR,
    *,
    n_jobs: int = -1,
    df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, compare.Choice], list[tuple[str, str]]]:
    """The planned comparisons, preferred models and recalibration; all saved."""
    folds = load_folds(n_repeats, results_dir)
    choices = {fs: compare.preferred(folds, fs) for fs in ("full", "no_lab")}
    recal = compare.needs_recalibration(folds)
    folds = run_recalibration(
        recal, n_repeats=n_repeats, n_jobs=n_jobs, results_dir=results_dir, df=df
    )
    tables = [
        compare.versus_glucose(folds).assign(comparison="vs glucose alone"),
        compare.pairwise(folds, "full").assign(comparison="pairwise, full"),
        compare.no_lab_vs_full(folds, choices["full"], choices["no_lab"]).assign(
            comparison="no-lab vs full"
        ),
    ]
    for model, fs in recal:
        a, b = (f"{model}_recal", fs), (model, fs)
        tables.append(
            pd.DataFrame(
                [
                    compare.row(a, b, m, stats.paired_difference(folds, a, b, m))
                    for m in [*compare.PRIMARY, "cal_slope"]
                ]
            ).assign(comparison="recalibrated vs original")
        )
    table = pd.concat(tables, ignore_index=True)
    out = results_path(n_repeats, results_dir)
    _save(table, out / COMPARISONS)
    _save(compare.chosen_params(pd.read_parquet(out / PARAMS)), out / PARAM_CHOICES)
    payload = {
        "choices": {fs: asdict(c) for fs, c in choices.items()},
        "needs_recalibration": [list(x) for x in recal],
    }
    (out / CHOICES).write_text(json.dumps(payload, indent=2) + "\n")
    return table, choices, recal


RELIABILITY = "reliability.parquet"
SCREENING_FOLDS = "screening_folds.parquet"
SCREENING = "screening.parquet"
DECISION_CURVE = "decision_curve.parquet"
SUBGROUPS = "subgroups.parquet"
SCREENING_METRICS = ["sensitivity", "specificity", "ppv", "npv", "flagged", "tests_per_case"]


def run_screening(
    n_repeats: int = OUTER_REPEATS,
    results_dir: Path = RESULTS_DIR,
    *,
    df: pd.DataFrame | None = None,
    screened: list[tuple[str, str]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Calibration curves, the screening threshold, decision curves and age subgroups.

    The preferred models are recomputed from the saved per-fold results,
    so this never relies on a stale choices file.
    """
    df = data.load() if df is None else df
    out = results_path(n_repeats, results_dir)
    folds = load_folds(n_repeats, results_dir)
    preds = pd.read_parquet(out / PREDICTIONS)
    full = compare.preferred(folds, "full").preferred
    has_no_lab = (folds["feature_set"] == "no_lab").any()
    no_lab = compare.preferred(folds, "no_lab").preferred if has_no_lab else full
    # Default: both preferred models, and glucose alone as a reference.
    if screened is None:
        screened = [(full, "full"), (no_lab, "no_lab"), compare.GLUCOSE]
    present = set(zip(folds["model"], folds["feature_set"], strict=True))
    screened = [x for x in screened if x in present]
    calibrated = sorted(
        {(m, fs) for m, fs in zip(folds["model"], folds["feature_set"], strict=True)}
        - {("prevalence", "full")}
    )

    reliability = pd.concat(
        [screening.reliability(preds, m, fs) for m, fs in calibrated], ignore_index=True
    )
    threshold_folds = pd.concat(
        [screening.screening_folds(preds, m, fs) for m, fs in screened], ignore_index=True
    )
    summary = pd.concat(
        [stats.summarize(threshold_folds, metric) for metric in ["threshold", *SCREENING_METRICS]],
        ignore_index=True,
    )
    curve = pd.concat(
        [screening.decision_curve(preds, m, fs) for m, fs in screened], ignore_index=True
    )
    groups = screening.subgroups(preds, df, full, "full")
    results = {
        RELIABILITY: reliability,
        SCREENING_FOLDS: threshold_folds,
        SCREENING: summary,
        DECISION_CURVE: curve,
        SUBGROUPS: groups,
    }
    for name, frame in results.items():
        _save(frame, out / name)
    return results
