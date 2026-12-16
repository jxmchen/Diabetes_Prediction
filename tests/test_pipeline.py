from __future__ import annotations

from pathlib import Path

import numpy as np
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


def test_screening_stage(tmp_path: Path) -> None:
    df = toy()
    df["age"] = np.tile([25.0, 35.0, 50.0], len(df) // 3 + 1)[: len(df)]
    models = ["prevalence", "glucose_logit", "logit", "spline_logit"]
    pipeline.run_evaluate(models, n_repeats=1, n_jobs=1, results_dir=tmp_path, df=df)
    results = pipeline.run_screening(1, tmp_path, df=df)
    out = pipeline.results_path(1, tmp_path)
    for name in results:
        assert (out / name).exists()
    screened = results[pipeline.SCREENING]
    assert {"threshold", "sensitivity", "tests_per_case"} <= set(screened["metric"])
    assert set(screened["model"]) == {"logit", "spline_logit", "glucose_logit"} & set(
        screened["model"]
    )
    assert "glucose_logit" in set(screened["model"])
    assert screened["undefined"].eq(0).all()
    groups = results[pipeline.SUBGROUPS]
    assert groups["n"].sum() == len(df)

    # a reduced model set (as in robustness runs) skips what isn't there
    only = tmp_path / "subset"
    pipeline.run_evaluate(["logit"], n_repeats=1, n_jobs=1, results_dir=only, df=df)
    reduced = pipeline.run_screening(1, only, df=df)
    assert set(reduced[pipeline.SCREENING]["model"]) == {"logit"}
    assert ("prevalence", "full") not in set(
        zip(
            results[pipeline.RELIABILITY]["model"],
            results[pipeline.RELIABILITY]["feature_set"],
            strict=True,
        )
    )


def test_effects_and_robustness_stages(tmp_path: Path) -> None:
    from .test_effects import plausible

    df = plausible(300)
    df.loc[0, "blood_pressure"] = 24
    pipeline.run_evaluate(
        ["logit", "boosting"], n_repeats=1, n_jobs=-1, results_dir=tmp_path, df=df
    )
    eff = pipeline.run_effects(1, tmp_path, df=df, n_boot=20)
    out = pipeline.results_path(1, tmp_path)
    for name in eff:
        assert (out / name).exists()
    assert set(eff[pipeline.SHAPES]["model"]) == {"boosting"}  # spline_logit wasn't run
    table = pipeline.run_robustness(1, tmp_path, df=df)
    assert len(table) == 14
    rows = table.set_index(["model", "name"])
    assert not rows.loc[("boosting", "iterative"), "applies"]
    assert rows.loc[("logit", "in_range"), "rows"] == 299
    # same rows -> compared pairwise with the main analysis; fewer rows -> not
    assert pd.notna(rows.loc[("logit", "balanced"), "auc_diff"])
    assert pd.isna(rows.loc[("logit", "in_range"), "auc_diff"])
