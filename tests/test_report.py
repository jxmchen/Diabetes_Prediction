from __future__ import annotations

import pandas as pd

from diabetes_risk.report import figures, results


def test_markdown_table_formats_floats_and_custom_columns() -> None:
    df = pd.DataFrame({"a": ["x", "y"], "b": [0.12345, float("nan")], "c": [1, 2]})
    text = results._table(df, {"c": lambda v: f"#{v}"})
    assert text.splitlines() == [
        "| a | b | c |",
        "|---|---|---|",
        "| x | 0.123 | #1 |",
        "| y |  | #2 |",
    ]


def test_interval_text() -> None:
    assert results._iv(0.5, 0.4, 0.6) == "0.500 [0.400, 0.600]"
    assert results._iv(0.01, -0.02, 0.04, "{:+.3f}") == "+0.010 [-0.020, +0.040]"
    assert results._iv(float("nan"), 0, 0) == ""


def test_names_and_colors_follow_the_feature_set() -> None:
    assert results._name("glucose_logit", "glucose_only") == "Glucose alone"
    assert results._name("logit", "no_lab") == "Logistic regression, no lab tests"
    assert results._name("svm_recal", "full") == "SVM (recalibrated), all 8"
    for theme in figures.THEMES:
        assert figures.set_color(theme, "full") == theme.full
        assert figures.set_color(theme, "no_lab") == theme.no_lab
        assert figures.set_color(theme, "glucose_only") == theme.glucose
        assert figures.set_color(theme, "other") == theme.text_secondary
