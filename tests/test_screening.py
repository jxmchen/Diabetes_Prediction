from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from diabetes_risk import screening


def test_threshold_is_the_highest_reaching_the_target() -> None:
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 1])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.65, 0.3, 0.2, 0.1, 0.5, 0.4])
    t = screening.choose_threshold(y, p, target=0.5)  # 6 positives -> catch 3
    assert t == 0.7
    assert np.mean(p[y == 1] >= t) >= 0.5
    # any higher threshold misses the target
    assert np.mean(p[y == 1] >= np.nextafter(t, 1)) < 0.5
    assert screening.choose_threshold(y, p, target=1.0) == 0.4
    with pytest.raises(ValueError, match="no positive"):
        screening.choose_threshold(np.zeros(3), np.ones(3))


def test_confusion_counts() -> None:
    y = np.array([1, 1, 0, 0, 0])
    flagged = np.array([True, False, True, False, False])
    c = screening._confusion(y, flagged)
    assert c["sensitivity"] == 0.5
    assert c["specificity"] == pytest.approx(2 / 3)
    assert c["ppv"] == 0.5
    assert c["npv"] == pytest.approx(2 / 3)
    assert c["flagged"] == 0.4
    assert c["tests_per_case"] == 2.0


def test_net_benefit_by_hand() -> None:
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.2, 0.6, 0.1])
    # pt = 0.5: flags rows 0 and 2 -> TP 1, FP 1 -> 1/4 - 1/4 * 1 = 0
    assert screening.net_benefit(y, p, 0.5) == pytest.approx(0.0)
    # pt = 0.15: flags 0, 1, 2 -> TP 2, FP 1 -> 2/4 - 1/4 * 0.15/0.85
    assert screening.net_benefit(y, p, 0.15) == pytest.approx(0.5 - 0.25 * 0.15 / 0.85)


def predictions(n: int = 3000, repeats: int = 2, seed: int = 0) -> pd.DataFrame:
    """Calibrated fake out-of-fold predictions: same people in each repeat."""
    rng = np.random.default_rng(seed)
    risk = expit(rng.normal(-0.6, 1.3, n))
    y = (rng.uniform(size=n) < risk).astype(int)
    frames = []
    for r in range(repeats):
        fold = rng.integers(0, 5, n)
        noisy = expit(np.log(risk / (1 - risk)) + rng.normal(0, 0.05, n))
        frames.append(
            pd.DataFrame(
                {
                    "model": "m",
                    "feature_set": "full",
                    "repeat": r,
                    "fold": fold,
                    "part": "test",
                    "n_train": 4 * n // 5,
                    "row": np.arange(n),
                    "y": y,
                    "p": noisy,
                }
            )
        )
        for f in range(5):
            train = fold != f
            frames.append(
                pd.DataFrame(
                    {
                        "model": "m",
                        "feature_set": "full",
                        "repeat": r,
                        "fold": f,
                        "part": "inner",
                        "n_train": int(train.sum()),
                        "row": np.arange(n)[train],
                        "y": y[train],
                        "p": noisy[train],
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def test_reliability_of_calibrated_predictions_follows_the_diagonal() -> None:
    table = screening.reliability(predictions(), "m", "full")
    assert len(table) == 10
    assert (table["predicted"].diff().dropna() > 0).all()
    assert np.allclose(table["observed"], table["predicted"], atol=0.06)


def test_screening_folds_take_the_threshold_from_inner_rows() -> None:
    preds = predictions()
    folds = screening.screening_folds(preds, "m", "full")
    assert len(folds) == 10
    assert folds["sensitivity"].mean() == pytest.approx(0.85, abs=0.04)
    # shifting only the inner predictions moves the threshold
    shifted = preds.copy()
    inner = shifted["part"] == "inner"
    shifted.loc[inner, "p"] = shifted.loc[inner, "p"] * 0.5
    assert (screening.screening_folds(shifted, "m", "full")["threshold"] < folds["threshold"]).all()


def test_decision_curve_includes_the_default_policies() -> None:
    curve = screening.decision_curve(predictions(), "m", "full")
    assert len(curve) == len(screening.DECISION_THRESHOLDS)
    prev = predictions()["y"].iloc[:3000].mean()
    at = curve.set_index("threshold").loc[0.2]
    assert at["test_everyone"] == pytest.approx(prev - (1 - prev) * 0.25)
    # calibrated predictions beat both default policies
    assert (
        curve["net_benefit"] >= curve[["test_everyone", "test_no_one"]].max(axis=1) - 1e-9
    ).all()


def test_subgroups_use_each_persons_averaged_prediction() -> None:
    preds = predictions(900)
    ages = pd.Series(np.tile([25, 35, 50], 300), name="age")
    df = pd.DataFrame(
        {
            "age": ages,
            "diabetes": preds.loc[preds["repeat"] == 0].query("part == 'test'")["y"].to_numpy(),
        }
    )
    table = screening.subgroups(preds, df, "m", "full", n_boot=200)
    assert table["age"].tolist() == ["21-29", "30-44", "45+"]
    assert (table["n"] == 300).all()
    assert (table["auc_low"] <= table["auc"]).all() and (table["auc"] <= table["auc_high"]).all()
    bad = df.assign(diabetes=1 - df["diabetes"])
    with pytest.raises(ValueError, match="line up"):
        screening.subgroups(preds, bad, "m", "full", n_boot=10)


def test_age_bands_cover_every_adult() -> None:
    bands = screening.age_band(pd.Series([21, 29, 30, 44, 45, 81]))
    assert bands.tolist() == ["21-29", "21-29", "30-44", "30-44", "45+", "45+"]


def test_threshold_ignores_the_test_fold() -> None:
    preds = predictions()
    before = screening.screening_folds(preds, "m", "full")
    changed = preds.copy()
    test = changed["part"] == "test"
    changed.loc[test, "p"] = 1 - changed.loc[test, "p"]
    changed.loc[test, "y"] = 1 - changed.loc[test, "y"]
    after = screening.screening_folds(changed, "m", "full")
    assert after["threshold"].tolist() == before["threshold"].tolist()
    assert not np.allclose(after["sensitivity"], before["sensitivity"])


def test_threshold_with_ties_and_awkward_targets() -> None:
    y = np.array([1, 1, 1, 1, 0])
    p = np.array([0.5, 0.5, 0.5, 0.2, 0.5])
    assert screening.choose_threshold(y, p, target=0.5) == 0.5  # ties only add sensitivity
    y10 = np.ones(10, dtype=int)
    p10 = np.linspace(1, 0.1, 10)
    # 0.7 * 10 is 7.000000000000001 in floating point: still 7 positives, not 8
    assert screening.choose_threshold(y10, p10, target=0.7) == pytest.approx(p10[6])
    with pytest.raises(ValueError, match="no rows"):
        screening.choose_threshold(np.array([]), np.array([]))


def test_subgroups_average_predictions_and_bound_the_gap() -> None:
    preds = predictions(900)
    # make the two repeats disagree, so averaging is visible
    second = preds["repeat"] == 1
    preds.loc[second, "p"] = preds.loc[second, "p"] * 0.5
    test = preds[preds["part"] == "test"]
    ages = np.tile([25, 35, 50], 300)
    df = pd.DataFrame({"age": ages, "diabetes": test[test["repeat"] == 0]["y"].to_numpy()})
    table = screening.subgroups(preds, df, "m", "full", n_boot=200).set_index("age")
    expected = test.groupby("row")["p"].mean().to_numpy()
    by_band = table.to_dict("index")
    for i, band in enumerate(["21-29", "30-44", "45+"]):
        row = by_band[band]
        assert row["predicted"] == pytest.approx(expected[i::3].mean())
        assert row["gap_low"] <= row["gap"] <= row["gap_high"]
        assert row["auc_resamples"] == 200
    with pytest.raises(ValueError, match="outside every age band"):
        screening.subgroups(preds, df.assign(age=18), "m", "full", n_boot=10)
