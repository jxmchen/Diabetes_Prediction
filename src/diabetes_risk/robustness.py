"""The planned robustness checks (docs/analysis_plan.md, "Robustness checks").

Each variant reruns the full nested cross-validation for the preferred full
model and for boosting, changing one thing. Variants that only change the
model (2, 3, 7) or the columns (5) use the same outer splits as the main
analysis, so they are also compared with it pairwise. Variants that drop rows
(4, 6) use different splits; they get their own intervals only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import pandas as pd
from sklearn.impute import IterativeImputer
from sklearn.pipeline import Pipeline

from . import checks
from .config import FEATURES, SEED
from .models import ModelSpec


@dataclass(frozen=True)
class Variant:
    number: int
    name: str
    description: str
    feature_set: str = "full"
    rows: Callable[[pd.DataFrame], pd.Series] | None = None  # which rows to keep
    change: Callable[[Any], Any | None] | None = None  # returns None if not applicable


def _no_indicators(estimator: Any) -> Any | None:
    if not (isinstance(estimator, Pipeline) and "impute" in estimator.named_steps):
        return None
    return estimator.set_params(impute__add_indicator=False)


def _iterative(estimator: Any) -> Any | None:
    if not (isinstance(estimator, Pipeline) and "impute" in estimator.named_steps):
        return None
    imputer = IterativeImputer(add_indicator=True, max_iter=25, min_value=0, random_state=SEED)
    return estimator.set_params(impute=imputer.set_output(transform="pandas"))


def _balanced(estimator: Any) -> Any:
    if isinstance(estimator, Pipeline):
        return estimator.set_params(model__class_weight="balanced")
    return estimator.set_params(class_weight="balanced")


VARIANTS = [
    Variant(1, "main", "median imputation with missing indicators (main analysis)"),
    Variant(
        2, "no_indicators", "median imputation without missing indicators", change=_no_indicators
    ),
    Variant(
        3, "iterative", "iterative (model-based) imputation with indicators", change=_iterative
    ),
    Variant(
        4,
        "complete_cases",
        "complete cases only",
        rows=lambda df: df[FEATURES].notna().all(axis=1),
    ),
    Variant(5, "no_insulin_skin", "insulin and skin fold dropped", feature_set="no_insulin_skin"),
    Variant(
        6,
        "in_range",
        "rows with out-of-range values excluded",
        rows=lambda df: ~checks.out_of_range(df),
    ),
    Variant(7, "balanced", "balanced class weights", change=_balanced),
]


def variant_spec(base: ModelSpec, variant: Variant) -> ModelSpec | None:
    """`base` changed as the variant says; None when the variant doesn't apply.

    Boosting has no imputation step (it handles missing values itself), so
    the two imputation variants don't apply to it.
    """
    if variant.change is None:
        return replace(base, name=f"{base.name}~{variant.name}")
    if variant.change(base.build(FEATURES)) is None:
        return None
    change = variant.change
    return replace(
        base,
        name=f"{base.name}~{variant.name}",
        build=lambda columns: change(base.build(columns)),
    )


def variant_data(df: pd.DataFrame, variant: Variant) -> pd.DataFrame:
    return df if variant.rows is None else df[variant.rows(df)]
