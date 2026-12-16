from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from diabetes_risk import checks, effects, robustness
from diabetes_risk.config import FEATURES, TARGET
from diabetes_risk.models import MODELS

from .test_validate import toy


def plausible(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Toy data inside every plausible range, with a known glucose and BMI effect."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            c: lo + (hi - lo) * np.clip(0.3 + 0.08 * rng.normal(size=n), 0.01, 0.99)
            for c, (lo, hi) in checks.PLAUSIBLE.items()
        }
    )
    lin = 0.03 * (df["glucose"] - df["glucose"].mean()) + 0.08 * (df["bmi"] - df["bmi"].mean())
    df[TARGET] = (rng.uniform(size=n) < expit(lin - 0.5)).astype(int)
    df.loc[df.sample(frac=0.1, random_state=1).index, "insulin"] = np.nan
    return df


def params_table(model: str, chosen: list[dict[str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": model,
            "feature_set": "full",
            "repeat": 0,
            "fold": range(len(chosen)),
            "params": [json.dumps(c, sort_keys=True) for c in chosen],
        }
    )


def test_most_chosen_takes_the_mode_and_breaks_ties_stably() -> None:
    table = params_table("logit", [{"model__alpha": 10.0}] * 3 + [{"model__alpha": 1.0}] * 2)
    assert effects.most_chosen(table, "logit", "full") == {"model__alpha": 10.0}
    tie = params_table("logit", [{"model__alpha": 3.0}, {"model__alpha": 1.0}])
    assert effects.most_chosen(tie, "logit", "full") == {"model__alpha": 1.0}
    with pytest.raises(KeyError):
        effects.most_chosen(table, "boosting", "full")


def test_coefficients_are_per_original_unit() -> None:
    df = plausible(20000)
    fitted = effects.fit("logit", FEATURES, df[FEATURES], df[TARGET], {"model__alpha": 0.0})
    coef = effects.logit_coefficients(fitted)
    assert coef["glucose"] == pytest.approx(0.03, rel=0.15)
    assert coef["bmi"] == pytest.approx(0.08, rel=0.15)
    assert abs(coef["age"]) < 0.01
    assert "missingindicator_insulin" in coef.index


def test_odds_ratios_use_the_planned_units() -> None:
    df = plausible(600)
    table = effects.odds_ratios(df, {"model__alpha": 0.0}, n_boot=50, n_jobs=1)
    glucose = table.set_index("term").loc["glucose"]
    assert glucose["unit"] == 20
    assert glucose["odds_ratio"] == pytest.approx(np.exp(20 * 0.03), rel=0.3)
    assert (table["low"] <= table["odds_ratio"]).all()
    assert (table["odds_ratio"] <= table["high"]).all()
    assert set(table.loc[~table["indicator"], "feature"]) == set(FEATURES)
    assert table.loc[table["indicator"], "term"].tolist() == ["insulin missing"]
    assert (table["resamples"] == 50).all()


def test_partial_dependence_follows_the_effect() -> None:
    df = plausible(2000)
    fitted = effects.fit("logit", FEATURES, df[FEATURES], df[TARGET], {"model__alpha": 0.0})
    curve = effects.partial_dependence(fitted, df[FEATURES], "glucose", points=10)
    assert len(curve) == 10
    assert curve["risk"].is_monotonic_increasing
    flat = effects.partial_dependence(fitted, df[FEATURES], "age", points=10)
    assert np.ptp(flat["risk"]) < np.ptp(curve["risk"]) / 3


def test_permutation_importance_finds_the_signal() -> None:
    df = toy(400)
    chosen = params_table("logit", [{"model__alpha": 1.0}] * 5)
    folds = effects.importance_folds(df, chosen, "logit", "full", 1, n_perm=5, n_jobs=1)
    assert len(folds) == 5 * (len(FEATURES) + len(effects.GROUPS))
    table = effects.importance(folds).set_index("feature")
    drop = {str(k): float(v) for k, v in table["auc_drop"].items()}
    assert drop["glucose"] > 0.1
    assert abs(drop["pedigree"]) < 0.03
    assert table["kind"].to_dict()["glucose + insulin"] == "group"
    again = effects.importance_folds(df, chosen, "logit", "full", 1, n_perm=5, n_jobs=2)
    pd.testing.assert_frame_equal(folds, again)
    with pytest.raises(ValueError, match="don't match"):
        effects.importance_folds(df, chosen.iloc[:4], "logit", "full", 1, n_jobs=1)


def test_robustness_variants() -> None:
    by_name = {v.name: v for v in robustness.VARIANTS}
    assert [v.number for v in robustness.VARIANTS] == list(range(1, 8))
    # imputation variants don't apply to boosting, which has no imputer
    assert robustness.variant_spec(MODELS["boosting"], by_name["no_indicators"]) is None
    assert robustness.variant_spec(MODELS["boosting"], by_name["iterative"]) is None
    logit = robustness.variant_spec(MODELS["logit"], by_name["no_indicators"])
    assert logit is not None
    assert logit.name == "logit~no_indicators"
    assert logit.build(FEATURES).get_params()["impute__add_indicator"] is False
    assert MODELS["logit"].build(FEATURES).get_params()["impute__add_indicator"] is True
    iterative = robustness.variant_spec(MODELS["logit"], by_name["iterative"])
    assert iterative is not None
    assert type(iterative.build(FEATURES).named_steps["impute"]).__name__ == "IterativeImputer"
    balanced = robustness.variant_spec(MODELS["boosting"], by_name["balanced"])
    assert balanced is not None
    assert balanced.build(FEATURES).get_params()["class_weight"] == "balanced"


def test_robustness_row_filters() -> None:
    df = plausible(100)
    df.loc[0, "blood_pressure"] = 24
    df.loc[1, "skin_fold"] = 99
    assert checks.out_of_range(df).sum() == 2
    by_name = {v.name: v for v in robustness.VARIANTS}
    assert len(robustness.variant_data(df, by_name["in_range"])) == 98
    complete = robustness.variant_data(df, by_name["complete_cases"])
    assert len(complete) == 90
    assert complete[FEATURES].notna().all().all()


def test_most_chosen_ties_follow_grid_order() -> None:
    # C = 0.1 (alpha 10) comes before C = 0.3 (alpha 3.33) in the grid
    tie = params_table("logit", [{"model__alpha": 1 / 0.3}, {"model__alpha": 10.0}])
    assert effects.most_chosen(tie, "logit", "full") == {"model__alpha": 10.0}


def test_indicator_odds_ratio_is_per_missing_value_and_tolerates_absent_columns() -> None:
    rng = np.random.default_rng(3)
    df = plausible(3000)
    df["insulin"] = 100.0
    # missing insulin doubles the odds; only 4 rows missing in one fit's sample
    missing = rng.uniform(size=len(df)) < 0.3
    df.loc[missing, "insulin"] = np.nan
    lin = 0.03 * (df["glucose"] - df["glucose"].mean()) + np.log(2) * missing - 0.5
    df[TARGET] = (rng.uniform(size=len(df)) < expit(lin)).astype(int)
    df.loc[df.index[:4], "bmi"] = np.nan
    table = effects.odds_ratios(df, {"model__alpha": 0.0}, n_boot=60, n_jobs=1)
    t = table.set_index("term").to_dict("index")
    assert t["insulin missing"]["odds_ratio"] == pytest.approx(2, rel=0.25)
    assert t["insulin missing"]["missing_rows"] == missing.sum()
    # some resamples contain none of the 4 missing BMI rows: counted, not crashed
    assert t["bmi missing"]["resamples"] < 60
    assert t["bmi missing"]["missing_rows"] == 4


def test_spline_shapes_have_a_centred_log_odds_curve() -> None:
    df = plausible(500)
    chosen = pd.concat(
        [
            params_table("spline_logit", [{"model__alpha": 1.0, "splines__spline__n_knots": 4}]),
            params_table(
                "boosting",
                [{"learning_rate": 0.1, "max_depth": 2, "max_iter": 100, "min_samples_leaf": 20}],
            ),
        ]
    )
    table = effects.shapes(df, chosen)
    assert set(table["model"]) == {"spline_logit", "boosting"}
    for _, g in table.groupby(["model", "feature"]):
        assert g["log_odds"].mean() == pytest.approx(0, abs=1e-9)
    glucose = table[(table["model"] == "spline_logit") & (table["feature"] == "glucose")]
    assert glucose["log_odds"].iloc[-1] > glucose["log_odds"].iloc[0]


def test_importance_refit_reproduces_the_saved_test_predictions() -> None:
    from diabetes_risk import validate

    df = toy(300)
    spec = MODELS["logit"]
    preds, params = validate.evaluate(spec, "full", df, n_repeats=1, n_jobs=1, inner_oof=False)
    split = validate.outer_splits(df[TARGET], 1)[2]
    chosen = json.loads(params.loc[params["fold"] == 2, "params"].iloc[0])
    fitted = effects.fit(
        "logit", FEATURES, df.iloc[split.train], df[TARGET].iloc[split.train], chosen
    )
    saved = preds[(preds["fold"] == 2) & (preds["part"] == "test")]["p"].to_numpy()
    assert np.allclose(fitted.predict_proba(df.iloc[split.test][FEATURES])[:, 1], saved)


def test_variant_cache_keys_differ_from_the_main_model() -> None:
    from diabetes_risk import validate

    df = toy(100)
    main = validate.cache_key(MODELS["logit"], "full", df, 1, False)
    keys = {main}
    for v in robustness.VARIANTS[1:]:
        spec = robustness.variant_spec(MODELS["logit"], v)
        assert spec is not None
        keys.add(validate.cache_key(spec, v.feature_set, robustness.variant_data(df, v), 1, False))
    assert len(keys) == len(robustness.VARIANTS)
