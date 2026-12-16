"""Paths, the pinned data source, and what each column means."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RESULTS_DIR = DATA_DIR / "results"

USER_AGENT = "diabetes-risk-analysis/0.1 (reproducible research)"

# OpenML dataset 37: the UCI Pima Indians Diabetes Database, the same 768 rows as
# the Kaggle copy the 2020 notebook used. The MD5 matches OpenML's published
# checksum (3cbaa3e54586aa88cf6aacb4033e4470); SHA-256 pins it here.
DATA_URL = "https://www.openml.org/data/v1/download/37/diabetes.arff"
DATA_FILE = "diabetes.arff"
DATA_SHA256 = "4eddd5b2b64679e8888348e306520a393d6a28e1ddc9643cfb76fc5d912d6d40"

# Source column -> readable name, in file order.
COLUMNS = {
    "preg": "pregnancies",
    "plas": "glucose",  # 2-hour plasma glucose in an oral glucose tolerance test (mg/dl)
    "pres": "blood_pressure",  # diastolic (mm Hg)
    "skin": "skin_fold",  # triceps skin fold thickness (mm)
    "insu": "insulin",  # 2-hour serum insulin (mu U/ml)
    "mass": "bmi",  # kg/m^2
    "pedi": "pedigree",  # the study's diabetes pedigree function (family history)
    "age": "age",  # years
}
FEATURES = list(COLUMNS.values())
TARGET = "diabetes"
POSITIVE_LABEL = "tested_positive"

# In the source file a missing measurement is recorded as 0. Zero is impossible
# for these (a living person has non-zero blood pressure); it stays valid for
# pregnancies.
ZERO_MEANS_MISSING = ["glucose", "blood_pressure", "skin_fold", "insulin", "bmi"]

# Glucose and insulin both come from a 2-hour lab test. "no_lab" is what's known
# before that test: the screening question of who should get it.
FEATURE_SETS: dict[str, list[str]] = {
    "full": FEATURES,
    "no_lab": [f for f in FEATURES if f not in ("glucose", "insulin")],
    "glucose_only": ["glucose"],
    # robustness check 5 only
    "no_insulin_skin": [f for f in FEATURES if f not in ("insulin", "skin_fold")],
}

# Validation design (docs/analysis_plan.md, "Validation").
SEED = 2026
OUTER_SPLITS = 5
OUTER_REPEATS = 10
INNER_SPLITS = 5

DOCS_DIR = PROJECT_ROOT / "docs"
FIGURES_DIR = DOCS_DIR / "figures"
RESULTS_FILE = DOCS_DIR / "results.md"
