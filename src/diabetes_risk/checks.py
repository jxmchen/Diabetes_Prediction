"""Data checks against facts known about this dataset.

Errors stop the analysis: the file isn't the dataset the results describe.
Warnings are recorded and reported: odd values the analysis keeps on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from .config import FEATURES, TARGET, ZERO_MEANS_MISSING

# Published facts: 768 women, 268 positive (UCI documentation).
EXPECTED_ROWS = 768
EXPECTED_POSITIVE = 268

# Zeros standing in for missing values, counted in the source file.
EXPECTED_ZEROS = {"glucose": 5, "blood_pressure": 35, "skin_fold": 227, "insulin": 374, "bmi": 11}

# Physiologically plausible ranges for adults. Values outside are kept but
# reported, because removing them would be a choice made after seeing the data.
PLAUSIBLE = {
    "pregnancies": (0, 20),
    "glucose": (40, 300),
    "blood_pressure": (30, 130),
    "skin_fold": (3, 60),
    "insulin": (2, 900),
    "bmi": (15, 70),
    "pedigree": (0, 3),
    "age": (21, 90),
}


@dataclass
class Check:
    name: str
    problems: list[str] = field(default_factory=list)
    level: Literal["error", "warning"] = "error"

    @property
    def ok(self) -> bool:
        return not self.problems


def out_of_range(df: pd.DataFrame) -> pd.Series:
    """True for rows with any (non-missing) value outside its plausible range."""
    mask = pd.Series(False, index=df.index)
    for col, (lo, hi) in PLAUSIBLE.items():
        mask |= df[col].notna() & ~df[col].between(lo, hi)
    return mask


def check_raw(raw: pd.DataFrame) -> list[Check]:
    """Checks on the table as stored, zeros still in place."""
    shape = Check("rows and classes")
    if len(raw) != EXPECTED_ROWS:
        shape.problems.append(f"{len(raw)} rows, expected {EXPECTED_ROWS}")
    positives = int(raw[TARGET].sum())
    if positives != EXPECTED_POSITIVE:
        shape.problems.append(f"{positives} positive, expected {EXPECTED_POSITIVE}")
    if raw[FEATURES].isna().any().any():
        shape.problems.append("the source file has blank values; it records missing as 0")

    zeros = Check("zeros that mean missing")
    for col, n in EXPECTED_ZEROS.items():
        found = int((raw[col] == 0).sum())
        if found != n:
            zeros.problems.append(f"{col}: {found} zeros, expected {n}")

    dupes = Check("duplicate rows")
    n_dupes = int(raw.duplicated().sum())
    if n_dupes:
        dupes.problems.append(f"{n_dupes} duplicate rows")
    return [shape, zeros, dupes]


def check_clean(df: pd.DataFrame) -> list[Check]:
    """Checks on the analysis table, after zeros became missing values."""
    missing = Check("missing values only where expected")
    for col in FEATURES:
        n = int(df[col].isna().sum())
        expected = EXPECTED_ZEROS.get(col, 0) if col in ZERO_MEANS_MISSING else 0
        if n != expected:
            missing.problems.append(f"{col}: {n} missing, expected {expected}")

    ranges = Check("values in plausible ranges", level="warning")
    for col, (lo, hi) in PLAUSIBLE.items():
        values = df[col].dropna()
        outside = values[(values < lo) | (values > hi)]
        for v in sorted(outside.unique()):
            ranges.problems.append(
                f"{col} = {v:g} ({int((outside == v).sum())} row(s)), outside {lo}-{hi}"
            )
    return [missing, ranges]


def run(raw: pd.DataFrame, df: pd.DataFrame) -> list[Check]:
    return [*check_raw(raw), *check_clean(df)]
