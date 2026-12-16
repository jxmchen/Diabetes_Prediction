"""The candidate models: each a full pipeline plus the grid tuned in the inner loop.

Every preprocessing step lives inside the pipeline, so cross-validation fits
it on training rows only. Grids follow docs/analysis_plan.md. scikit-learn
1.10 replaced logistic regression's `C` with `alpha = 1 / C`; the grids below
are the planned C values, converted.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

Builder = Callable[[list[str]], BaseEstimator]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    build: Builder  # feature columns -> unfitted estimator
    grid: dict[str, list[Any]] = field(default_factory=dict)
    feature_sets: tuple[str, ...] = ("full",)
    description: str = ""


def alphas(cs: list[float]) -> list[float]:
    """The planned C values as scikit-learn 1.10's alpha (= 1 / C)."""
    return [1.0 / c for c in cs]


def impute() -> SimpleImputer:
    """Median imputation plus a 0/1 column for each feature that had missing values."""
    return SimpleImputer(strategy="median", add_indicator=True)


def _prevalence(_: list[str]) -> BaseEstimator:
    return DummyClassifier(strategy="prior")


def _glucose_logit(_: list[str]) -> BaseEstimator:
    return Pipeline(
        [
            ("impute", impute()),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(alpha=0.0, max_iter=1000)),
        ]
    )


def _logit(_: list[str]) -> BaseEstimator:
    return Pipeline(
        [
            ("impute", impute()),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000)),
        ]
    )


MODELS: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in [
        ModelSpec(
            "prevalence",
            _prevalence,
            feature_sets=("full",),
            description="Always predicts the training positive rate",
        ),
        ModelSpec(
            "glucose_logit",
            _glucose_logit,
            feature_sets=("glucose_only",),
            description="Glucose alone, unpenalized logistic regression",
        ),
        ModelSpec(
            "logit",
            _logit,
            grid={"model__alpha": alphas([0.01, 0.03, 0.1, 0.3, 1, 3])},
            feature_sets=("full", "no_lab"),
            description="Logistic regression (L2)",
        ),
    ]
}
