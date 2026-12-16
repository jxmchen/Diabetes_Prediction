from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from diabetes_risk import compare, stats


def fake(models: dict[tuple[str, str], tuple[list[float], list[float]]]) -> pd.DataFrame:
    """Per-fold rows for each (model, feature set): (auc per fold, calibration slope per fold)."""
    frames = []
    for (model, fs), (aucs, slopes) in models.items():
        n = len(aucs)
        frames.append(
            pd.DataFrame(
                {
                    "model": model,
                    "feature_set": fs,
                    "repeat": np.arange(n) // 5,
                    "fold": np.arange(n) % 5,
                    "n": 150,
                    "n_train": 600,
                    "test_rows": [f"f{i}" for i in range(n)],
                    "auc": aucs,
                    "brier": [0.2] * n,
                    "cal_slope": slopes,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


rng = np.random.default_rng(0)
NOISE = rng.normal(0, 0.03, 20)
SLOPE_OK = list(1 + rng.normal(0, 0.1, 20))
SLOPE_BAD = list(0.6 + rng.normal(0, 0.02, 20))


def test_simplest_non_worse_calibrated_model_is_preferred() -> None:
    folds = fake(
        {
            ("logit", "full"): (list(0.80 + NOISE), SLOPE_OK),
            ("boosting", "full"): (list(0.81 + NOISE + rng.normal(0, 0.01, 20)), SLOPE_OK),
        }
    )
    choice = compare.preferred(folds, "full")
    assert choice.best_auc == "boosting"
    assert choice.candidates == ["logit", "boosting"]
    assert choice.preferred == "logit"


def test_clearly_worse_model_is_not_a_candidate() -> None:
    folds = fake(
        {
            ("logit", "full"): (list(0.70 + NOISE), SLOPE_OK),
            ("boosting", "full"): (list(0.85 + NOISE), SLOPE_OK),
        }
    )
    choice = compare.preferred(folds, "full")
    assert choice.candidates == ["boosting"]
    assert choice.preferred == "boosting"


def test_miscalibrated_simple_model_is_passed_over() -> None:
    folds = fake(
        {
            ("logit", "full"): (list(0.80 + NOISE), SLOPE_BAD),
            ("spline_logit", "full"): (list(0.80 + NOISE), SLOPE_OK),
        }
    )
    assert compare.preferred(folds, "full").preferred == "spline_logit"


def test_when_none_is_calibrated_the_closest_slope_wins() -> None:
    folds = fake(
        {
            ("logit", "full"): (list(0.80 + NOISE), SLOPE_BAD),
            ("forest", "full"): (list(0.80 + NOISE), [s + 0.2 for s in SLOPE_BAD]),
        }
    )
    choice = compare.preferred(folds, "full")
    assert choice.preferred == "forest"
    assert "closest" in choice.reason


def test_baselines_are_never_candidates() -> None:
    folds = fake(
        {
            ("logit", "full"): (list(0.80 + NOISE), SLOPE_OK),
            ("prevalence", "full"): ([0.5] * 20, [np.nan] * 20),
        }
    )
    assert compare.preferred(folds, "full").candidates == ["logit"]
    with pytest.raises(ValueError, match="no candidate"):
        compare.preferred(folds, "no_lab")


def test_pairwise_applies_holm_per_metric() -> None:
    folds = fake(
        {
            ("logit", "full"): (list(0.80 + NOISE), SLOPE_OK),
            ("spline_logit", "full"): (list(0.82 + NOISE), SLOPE_OK),
            ("forest", "full"): (list(0.79 + NOISE), SLOPE_OK),
        }
    )
    table = compare.pairwise(folds)
    assert len(table) == 3 * 2  # 3 pairs x (auc, brier)
    auc = table[table["metric"] == "auc"]
    assert (auc["p_holm"] >= auc["p"]).all()
    assert (auc["p_holm"] <= 1).all()


def test_recalibration_flags_only_flexible_models() -> None:
    folds = fake(
        {
            ("logit", "full"): (list(0.80 + NOISE), SLOPE_BAD),
            ("forest", "full"): (list(0.80 + NOISE), SLOPE_BAD),
            ("boosting", "full"): (list(0.80 + NOISE), SLOPE_OK),
        }
    )
    assert compare.needs_recalibration(folds) == [("forest", "full")]


FIVE = ["logit", "spline_logit", "boosting", "forest", "svm"]


def five_models(offsets: list[float]) -> pd.DataFrame:
    spread = np.random.default_rng(1)
    return fake(
        {
            (m, "full"): (list(0.80 + off + NOISE + spread.normal(0, 0.01, 20)), SLOPE_OK)
            for m, off in zip(FIVE, offsets, strict=True)
        }
    )


def test_pairwise_holm_family_is_the_ten_pairs_per_metric() -> None:
    table = compare.pairwise(five_models([0, 0.01, 0.02, 0.0, -0.01]))
    assert len(table) == 10 * 2
    for metric in ("auc", "brier"):
        part = table[table["metric"] == metric]
        assert part["p_holm"].tolist() == pytest.approx(stats.holm(part["p"].tolist()))


def test_pairwise_with_fewer_than_two_models_is_empty() -> None:
    folds = fake({("logit", "full"): (list(0.8 + NOISE), SLOPE_OK)})
    assert compare.pairwise(folds).empty


def test_fallback_stays_within_the_candidates() -> None:
    folds = fake(
        {
            ("logit", "full"): (list(0.85 + NOISE), SLOPE_BAD),
            # clearly worse, but perfectly calibrated: must not be picked
            ("spline_logit", "full"): (list(0.65 + NOISE), [1.0] * 20),
        }
    )
    choice = compare.preferred(folds, "full")
    assert choice.candidates == ["logit"]
    assert choice.preferred == "logit"


def test_ties_in_mean_auc_go_to_the_simplest_model() -> None:
    folds = fake(
        {
            ("forest", "full"): (list(0.80 + NOISE), SLOPE_OK),
            ("logit", "full"): (list(0.80 + NOISE), SLOPE_OK),
        }
    )
    assert compare.preferred(folds, "full").best_auc == "logit"


def test_versus_glucose_and_no_lab_vs_full() -> None:
    folds = fake(
        {
            ("prevalence", "full"): ([0.5] * 20, [np.nan] * 20),
            ("logit", "full"): (list(0.84 + NOISE), SLOPE_OK),
            ("logit", "no_lab"): (list(0.75 + NOISE), SLOPE_OK),
            ("glucose_logit", "glucose_only"): (list(0.79 + NOISE), SLOPE_OK),
        }
    )
    vs = compare.versus_glucose(folds)
    assert set(vs["a"]) == {"prevalence", "logit"}
    auc = vs[(vs["a"] == "logit") & (vs["metric"] == "auc")].iloc[0]
    assert auc["diff"] == pytest.approx(0.05)
    choices = {fs: compare.preferred(folds, fs) for fs in ("full", "no_lab")}
    diff = compare.no_lab_vs_full(folds, choices["full"], choices["no_lab"])
    assert diff.loc[diff["metric"] == "auc", "diff"].iloc[0] == pytest.approx(-0.09)


def test_recalibration_check_covers_spline_and_no_lab() -> None:
    folds = fake(
        {
            ("spline_logit", "no_lab"): (list(0.8 + NOISE), SLOPE_BAD),
            ("logit", "no_lab"): (list(0.8 + NOISE), SLOPE_BAD),
        }
    )
    assert compare.needs_recalibration(folds) == [("spline_logit", "no_lab")]


def test_chosen_params_flags_grid_edges() -> None:
    params = pd.DataFrame(
        {
            "model": "logit",
            "feature_set": "full",
            "params": ['{"model__alpha": 100.0}'] * 3 + ['{"model__alpha": 1.0}'],
        }
    )
    table = compare.chosen_params(params).set_index("value")
    assert table.loc["100.0", "grid_edge"]  # C = 0.01, the grid's first value
    assert not table.loc["1.0", "grid_edge"]
    assert table.loc["100.0", "folds"] == 3
