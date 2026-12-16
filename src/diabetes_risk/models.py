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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVC

from .config import SEED

# Features allowed a curved effect in spline_logit (where present in the feature set).
SPLINE_FEATURES = ("glucose", "bmi", "age")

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
    """Median imputation plus a 0/1 column for each feature that had missing values.

    Outputs a DataFrame, so later steps can select columns by name.
    """
    return SimpleImputer(strategy="median", add_indicator=True).set_output(transform="pandas")


def _prevalence(_: list[str]) -> BaseEstimator:
    return DummyClassifier(strategy="prior", random_state=SEED)


def _glucose_logit(_: list[str]) -> BaseEstimator:
    return Pipeline(
        [
            ("impute", impute()),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(alpha=0.0, max_iter=1000, random_state=SEED)),
        ]
    )


def _logit(_: list[str]) -> BaseEstimator:
    return Pipeline(
        [
            ("impute", impute()),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=SEED)),
        ]
    )


def _spline_logit(columns: list[str]) -> BaseEstimator:
    curved = [c for c in SPLINE_FEATURES if c in columns]
    # Knots at quantiles, so they follow the data where it is (glucose and
    # BMI are skewed); cubic pieces; flat beyond the training range.
    splines = ColumnTransformer(
        [("spline", SplineTransformer(degree=3, knots="quantile"), curved)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [
            ("impute", impute()),
            ("splines", splines),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000, random_state=SEED)),
        ]
    )


def _boosting(_: list[str]) -> BaseEstimator:
    # Handles missing values itself, so no imputation. Early stopping off:
    # the number of trees is tuned, not chosen from an internal split.
    return HistGradientBoostingClassifier(early_stopping=False, random_state=SEED)


def _forest(_: list[str]) -> BaseEstimator:
    return Pipeline(
        [
            ("impute", impute()),
            ("model", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1)),
        ]
    )


def _svm(_: list[str]) -> BaseEstimator:
    # Platt scaling (sigmoid) fitted by internal 5-fold CV: scikit-learn 1.10's
    # replacement for the deprecated SVC(probability=True).
    platt = CalibratedClassifierCV(
        SVC(kernel="rbf", random_state=SEED), method="sigmoid", cv=5, ensemble=False
    )
    return Pipeline([("impute", impute()), ("scale", StandardScaler()), ("model", platt)])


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
        ModelSpec(
            "spline_logit",
            _spline_logit,
            grid={
                "splines__spline__n_knots": [3, 4, 5],
                "model__alpha": alphas([0.1, 1, 10]),
            },
            feature_sets=("full", "no_lab"),
            description="Logistic regression with cubic splines on glucose, BMI and age",
        ),
        ModelSpec(
            "boosting",
            _boosting,
            grid={
                "max_depth": [2, 3],
                "learning_rate": [0.03, 0.1],
                "max_iter": [100, 300],
                "min_samples_leaf": [20, 40],
            },
            feature_sets=("full", "no_lab"),
            description="Gradient boosting (HistGradientBoosting)",
        ),
        ModelSpec(
            "forest",
            _forest,
            grid={"model__max_features": ["sqrt", 0.5], "model__min_samples_leaf": [1, 5, 10]},
            description="Random forest, 300 trees",
        ),
        ModelSpec(
            "svm",
            _svm,
            grid={
                "model__estimator__C": [0.3, 1, 3],
                "model__estimator__gamma": ["scale", 0.03, 0.1],
            },
            description="RBF support vector machine with Platt probabilities",
        ),
    ]
}

# Simplest first: the order the preferred-model rule breaks ties in.
SIMPLICITY = ["logit", "spline_logit", "boosting", "forest", "svm"]
# Models whose calibration is checked for possible recalibration: everything
# beyond plain logistic regression, including the spline model.
FLEXIBLE = ["spline_logit", "boosting", "forest", "svm"]


def recalibrated(spec: ModelSpec, cv: Any) -> ModelSpec:
    """`spec` wrapped in sigmoid recalibration, fitted by `cv` inside each training set.

    Its grid is the original's, tuned through the wrapper.
    """
    return ModelSpec(
        f"{spec.name}_recal",
        lambda columns: CalibratedClassifierCV(
            spec.build(columns), method="sigmoid", cv=cv, ensemble=False
        ),
        grid={f"estimator__{k}": v for k, v in spec.grid.items()},
        feature_sets=spec.feature_sets,
        description=f"{spec.description}, sigmoid-recalibrated",
    )
