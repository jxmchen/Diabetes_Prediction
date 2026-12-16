from __future__ import annotations

from pathlib import Path

import pandas as pd

from diabetes_risk import pipeline

from .test_validate import toy


def test_runs_keep_other_models_and_other_repeat_counts(tmp_path: Path) -> None:
    df = toy()
    pipeline.run_evaluate(["glucose_logit"], n_repeats=1, n_jobs=1, results_dir=tmp_path, df=df)
    folds = pipeline.run_evaluate(["logit"], n_repeats=1, n_jobs=1, results_dir=tmp_path, df=df)
    assert set(folds["model"]) == {"glucose_logit", "logit"}
    assert len(folds) == 5 * 3  # glucose_only, plus logit on full and no_lab

    # rerunning a model replaces its rows instead of duplicating them
    again = pipeline.run_evaluate(["logit"], n_repeats=1, n_jobs=1, results_dir=tmp_path, df=df)
    assert len(again) == len(folds)

    # a 2-repeat run goes to its own folder and leaves the 1-repeat results alone
    pipeline.run_evaluate(["logit"], n_repeats=2, n_jobs=1, results_dir=tmp_path, df=df)
    one = pd.read_parquet(pipeline.results_path(1, tmp_path) / pipeline.FOLD_METRICS)
    assert len(one) == len(folds)
    two = pd.read_parquet(pipeline.results_path(2, tmp_path) / pipeline.FOLD_METRICS)
    assert set(two["model"]) == {"logit"}


def test_compare_stage_and_recalibrated_rows(tmp_path: Path) -> None:
    df = toy()
    models = ["prevalence", "glucose_logit", "logit", "spline_logit"]
    pipeline.run_evaluate(models, n_repeats=1, n_jobs=1, results_dir=tmp_path, df=df)
    table, choices, _ = pipeline.run_compare(1, tmp_path, n_jobs=1, df=df)
    assert {"vs glucose alone", "pairwise, full", "no-lab vs full"} <= set(table["comparison"])
    assert choices["full"].preferred in {"logit", "spline_logit"}
    out = pipeline.results_path(1, tmp_path)
    assert (out / pipeline.CHOICES).exists()
    assert (out / pipeline.PARAM_CHOICES).exists()

    folds = pipeline.run_recalibration(
        [("spline_logit", "full")], n_repeats=1, n_jobs=1, results_dir=tmp_path, df=df
    )
    recal = folds[folds["model"] == "spline_logit_recal"]
    assert len(recal) == 5
    assert (
        recal["test_rows"].tolist()
        == folds.loc[
            (folds["model"] == "spline_logit") & (folds["feature_set"] == "full"), "test_rows"
        ].tolist()
    )
