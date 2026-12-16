from __future__ import annotations

import numpy as np
import pandas as pd

from diabetes_risk import checks
from diabetes_risk.config import FEATURES, TARGET, ZERO_MEANS_MISSING


def known_good() -> pd.DataFrame:
    """A table with the published shape: 768 rows, 268 positive, known zero counts."""
    rng = np.random.default_rng(0)
    n = checks.EXPECTED_ROWS
    df = pd.DataFrame(
        {
            "pregnancies": rng.integers(0, 10, n).astype(float),
            "glucose": rng.uniform(60, 190, n),
            "blood_pressure": rng.uniform(50, 100, n),
            "skin_fold": rng.uniform(10, 50, n),
            "insulin": rng.uniform(20, 400, n),
            "bmi": rng.uniform(20, 50, n),
            "pedigree": rng.uniform(0.1, 2, n),
            "age": rng.integers(21, 80, n).astype(float),
        }
    )
    for col, k in checks.EXPECTED_ZEROS.items():
        df.loc[df.index[:k], col] = 0.0
    df[TARGET] = [1] * checks.EXPECTED_POSITIVE + [0] * (n - checks.EXPECTED_POSITIVE)
    return df


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df[ZERO_MEANS_MISSING] = df[ZERO_MEANS_MISSING].replace(0.0, np.nan)
    return df


def by_name(results: list[checks.Check]) -> dict[str, checks.Check]:
    return {c.name: c for c in results}


def test_known_good_data_passes() -> None:
    raw = known_good()
    assert all(c.ok for c in checks.run(raw, clean(raw)))


def test_wrong_row_or_class_counts_fail() -> None:
    raw = known_good().iloc[:-1]
    result = by_name(checks.check_raw(raw))["rows and classes"]
    assert not result.ok
    assert result.level == "error"


def test_changed_zero_counts_fail() -> None:
    raw = known_good()
    raw.loc[raw.index[-1], "insulin"] = 0.0
    result = by_name(checks.check_raw(raw))["zeros that mean missing"]
    assert result.problems == ["insulin: 375 zeros, expected 374"]


def test_duplicates_fail() -> None:
    raw = known_good()
    raw.iloc[1] = raw.iloc[0]
    assert not by_name(checks.check_raw(raw))["duplicate rows"].ok


def test_out_of_range_values_are_warnings_not_errors() -> None:
    raw = known_good()
    raw.loc[raw.index[-1], "skin_fold"] = 99.0
    result = by_name(checks.check_clean(clean(raw)))["values in plausible ranges"]
    assert result.level == "warning"
    assert result.problems == ["skin_fold = 99 (1 row(s)), outside 3-60"]


def test_unexpected_missing_values_fail() -> None:
    raw = known_good()
    df = clean(raw)
    df.loc[df.index[-1], "age"] = np.nan
    result = by_name(checks.check_clean(df))["missing values only where expected"]
    assert result.problems == ["age: 1 missing, expected 0"]
    assert set(FEATURES) >= set(checks.PLAUSIBLE)
