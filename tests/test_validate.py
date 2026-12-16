from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from diabetes_risk import validate
from diabetes_risk.config import DATA_FILE, FEATURE_SETS, FEATURES, RAW_DIR, TARGET
from diabetes_risk.models import MODELS, ModelSpec, impute


def toy(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Data shaped like the real table, with some missing values."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    df[TARGET] = (df["glucose"] + 0.5 * df["bmi"] + rng.normal(size=n) > 0.3).astype(int)
    df.loc[df.sample(frac=0.2, random_state=1).index, "insulin"] = np.nan
    return df


class Spy(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Records which rows every fit sees."""

    seen: ClassVar[list[set[int]]] = []

    def fit(self, X: pd.DataFrame, y: Any = None) -> Spy:
        Spy.seen.append(set(X.index))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X


def spy_spec() -> ModelSpec:
    return ModelSpec(
        "spy",
        lambda _: Pipeline([("spy", Spy()), ("impute", impute()), ("model", LogisticRegression())]),
        grid={"model__alpha": [0.1, 10.0]},
    )


def test_outer_splits_cover_every_row_once_per_repeat() -> None:
    y = toy()[TARGET]
    splits = validate.outer_splits(y, n_repeats=3)
    assert len(splits) == 15
    for r in range(3):
        tests = np.concatenate([s.test for s in splits if s.repeat == r])
        assert sorted(tests) == list(range(len(y)))
    for s in splits:
        assert not set(s.train) & set(s.test)
        # stratified: each test fold's positive rate is close to the overall rate
        assert abs(y.iloc[s.test].mean() - y.mean()) < 0.05
    again = validate.outer_splits(y, n_repeats=3)
    assert all(np.array_equal(a.test, b.test) for a, b in zip(splits, again, strict=True))


def test_no_fit_ever_sees_the_outer_test_rows() -> None:
    df = toy()
    X, y = df[FEATURES], df[TARGET]
    for split in validate.outer_splits(y, n_repeats=2):
        Spy.seen.clear()
        validate.fit_split(spy_spec(), X, y, split)
        # grid search (2 values x 5 folds), its refit, and the inner predictions (5 folds)
        assert len(Spy.seen) == 2 * 5 + 1 + 5
        test_rows = set(X.index[split.test])
        assert all(not rows & test_rows for rows in Spy.seen)


def test_inner_predictions_cover_the_training_rows_once() -> None:
    df = toy()
    split = validate.outer_splits(df[TARGET], n_repeats=1)[0]
    preds, params = validate.fit_split(MODELS["logit"], df[FEATURES], df[TARGET], split)
    inner = preds[preds["part"] == "inner"]
    test = preds[preds["part"] == "test"]
    assert sorted(inner["row"]) == sorted(split.train)
    assert sorted(test["row"]) == sorted(split.test)
    assert "model__alpha" in params


def test_invalid_grid_values_raise_instead_of_scoring_nan() -> None:
    df = toy()
    bad = ModelSpec("bad", MODELS["logit"].build, grid={"model__alpha": [-1.0]})
    split = validate.outer_splits(df[TARGET], n_repeats=1)[0]
    with pytest.raises(ValueError, match="alpha"):
        validate.fit_split(bad, df[FEATURES], df[TARGET], split)


def test_results_are_identical_across_runs_and_parallelism() -> None:
    df = toy()
    a, pa = validate.evaluate(MODELS["logit"], "full", df, n_repeats=2, n_jobs=1)
    b, pb = validate.evaluate(MODELS["logit"], "full", df, n_repeats=2, n_jobs=2)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(pa, pb)


def test_cache_is_reused_and_keyed_on_settings(tmp_path: Path) -> None:
    df = toy()
    spec = MODELS["glucose_logit"]
    first, _ = validate.evaluate_cached(spec, "glucose_only", df, n_repeats=1, cache_dir=tmp_path)
    files = sorted(p.name for p in tmp_path.iterdir())
    second, _ = validate.evaluate_cached(spec, "glucose_only", df, n_repeats=1, cache_dir=tmp_path)
    pd.testing.assert_frame_equal(first, second)
    assert sorted(p.name for p in tmp_path.iterdir()) == files
    validate.evaluate_cached(spec, "glucose_only", df, n_repeats=2, cache_dir=tmp_path)
    assert len(list(tmp_path.iterdir())) == 4
    k1 = validate.cache_key(spec, "glucose_only", df, 1, inner_oof=True)
    assert k1 != validate.cache_key(spec, "glucose_only", df, 1, inner_oof=False)


def test_cache_key_changes_with_the_data(tmp_path: Path) -> None:
    df = toy()
    spec = MODELS["logit"]
    full, _ = validate.evaluate_cached(spec, "full", df, n_repeats=1, cache_dir=tmp_path)
    subset = df.dropna()  # like the complete-case robustness run
    part, _ = validate.evaluate_cached(spec, "full", subset, n_repeats=1, cache_dir=tmp_path)
    assert set(part["row"]) == set(subset.index)
    assert set(full["row"]) == set(df.index)
    changed = df.copy()
    changed["glucose"] = changed["glucose"] + (changed.index == 0)
    assert validate.cache_key(spec, "full", df, 1, True) != validate.cache_key(
        spec, "full", changed, 1, True
    )


def test_cache_key_sees_parameters_hidden_by_repr() -> None:
    long = Pipeline([(f"s{i}", Spy()) for i in range(12)] + [("model", LogisticRegression())])
    a = ModelSpec("x", lambda _: long)
    b = ModelSpec("x", lambda _: clone(long).set_params(model__tol=1e-9))
    df = toy()
    assert validate.cache_key(a, "full", df, 1, True) != validate.cache_key(b, "full", df, 1, True)


def test_rows_are_the_inputs_index_labels() -> None:
    df = toy().iloc[50:].copy()  # index starts at 50, so positions != labels
    preds, _ = validate.evaluate(MODELS["logit"], "full", df, n_repeats=1, n_jobs=1)
    test = preds[preds["part"] == "test"]
    assert sorted(test["row"]) == sorted(df.index)
    joined = test.set_index("row")["y"]
    assert (joined == df.loc[joined.index, TARGET]).all()
    assert (preds["n_train"] == preds.groupby(["repeat", "fold"])["n_train"].transform("max")).all()


@pytest.mark.skipif(not (RAW_DIR / DATA_FILE).exists(), reason="real data not downloaded")
def test_glucose_baseline_on_real_data() -> None:
    from diabetes_risk import data, metrics

    preds, _ = validate.evaluate(
        MODELS["glucose_logit"], "glucose_only", data.load(), n_repeats=1, inner_oof=False
    )
    auc = metrics.per_fold(preds)["auc"].mean()
    assert 0.74 < auc < 0.84  # glucose alone: about 0.79


@pytest.mark.parametrize("name", list(MODELS))
def test_every_model_is_seeded_and_deterministic(name: str) -> None:
    spec = MODELS[name]
    fs = spec.feature_sets[0]
    estimator = spec.build(FEATURE_SETS[fs])
    seeds = {k: v for k, v in estimator.get_params(deep=True).items() if k.endswith("random_state")}
    assert all(v is not None for v in seeds.values()), seeds
    df = toy(200)
    small = ModelSpec(
        spec.name, spec.build, {k: v[:1] for k, v in spec.grid.items()}, spec.feature_sets
    )
    a, _ = validate.evaluate(small, fs, df, n_repeats=1, n_jobs=1)
    b, _ = validate.evaluate(small, fs, df, n_repeats=1, n_jobs=1)
    pd.testing.assert_frame_equal(a, b)
    assert a["p"].between(0, 1).all()


@pytest.mark.parametrize("fs", ["full", "no_lab"])
def test_spline_model_handles_missing_values_and_both_feature_sets(fs: str) -> None:
    df = toy()
    df.loc[df.sample(frac=0.1, random_state=2).index, "bmi"] = np.nan
    split = validate.outer_splits(df[TARGET], n_repeats=1)[0]
    preds, params = validate.fit_split(
        MODELS["spline_logit"], df[FEATURE_SETS[fs]], df[TARGET], split
    )
    assert preds["p"].notna().all()
    assert "splines__spline__n_knots" in params
