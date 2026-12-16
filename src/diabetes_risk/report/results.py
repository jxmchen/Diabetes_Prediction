"""docs/results.md: every number the README quotes, generated from the saved results."""

from __future__ import annotations

import json
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from .. import compare, pipeline
from ..config import OUTER_REPEATS, OUTER_SPLITS, SEED, TARGET, ZERO_MEANS_MISSING
from .figures import FEATURE_NAMES, MODEL_NAMES, SET_NAMES

METRICS = ["auc", "brier", "log_loss", "cal_intercept", "cal_slope", "accuracy"]


def _table(df: pd.DataFrame, formats: dict[str, Callable[[object], str]] | None = None) -> str:
    formats = formats or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if c in formats:
                cells.append(formats[c](v))
            elif isinstance(v, float):
                cells.append("" if pd.isna(v) else f"{v:.3f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _iv(mean: float, low: float, high: float, fmt: str = "{:.3f}") -> str:
    if pd.isna(mean):
        return ""
    return f"{fmt.format(mean)} [{fmt.format(low)}, {fmt.format(high)}]"


def _p(v: float) -> str:
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def _name(model: str, fs: str) -> str:
    base = model.removesuffix("_recal")
    name = MODEL_NAMES.get(base, base) + (" (recalibrated)" if model.endswith("_recal") else "")
    if fs == "glucose_only" or base == "prevalence":
        return name
    return f"{name}, {SET_NAMES.get(fs, fs)}"


def _data_section(df: pd.DataFrame) -> str:
    missing = pd.DataFrame(
        {
            "Measurement": [FEATURE_NAMES[c] for c in ZERO_MEANS_MISSING],
            "Recorded as 0 (missing)": [int(df[c].isna().sum()) for c in ZERO_MEANS_MISSING],
        }
    )
    complete = int(df.notna().all(axis=1).sum())
    return (
        f"- Rows: {len(df)}; with diabetes: {int(df[TARGET].sum())} ({df[TARGET].mean():.1%}).\n"
        f"- Complete rows (no missing measurement): {complete}.\n\n" + _table(missing)
    )


def _models_section(folds: pd.DataFrame) -> str:
    s = pipeline.summary(folds, METRICS)
    wide = []
    for (m, fs), g in s.groupby(["model", "feature_set"], sort=False):
        row = {"Model": _name(str(m), str(fs))}
        for _, r in g.iterrows():
            row[str(r["metric"])] = _iv(r["mean"], r["low"], r["high"])
        wide.append(row)
    table = pd.DataFrame(wide).fillna("").sort_values("auc", ascending=False)
    return _table(table)


def _comparisons_section(results: Path) -> str:
    c = pd.read_parquet(results / pipeline.COMPARISONS)
    rows = pd.DataFrame(
        {
            "Comparison": c["comparison"],
            "A": [_name(a, s) for a, s in zip(c["a"], c["a_set"], strict=True)],
            "B": [_name(b, s) for b, s in zip(c["b"], c["b_set"], strict=True)],
            "Metric": c["metric"],
            "A − B": [
                _iv(d, lo, hi, "{:+.4f}")
                for d, lo, hi in zip(c["diff"], c["low"], c["high"], strict=True)
            ],
            "p": c["p"].map(_p),
            "p (Holm)": c["p_holm"].map(lambda v: "" if pd.isna(v) else _p(v))
            if "p_holm" in c
            else "",
        }
    )
    return _table(rows)


def _choices_section(results: Path) -> str:
    payload = json.loads((results / pipeline.CHOICES).read_text())
    lines = []
    for fs, c in payload["choices"].items():
        lines.append(
            f"- **{SET_NAMES[fs]}:** preferred {MODEL_NAMES[c['preferred']]}; highest mean AUC "
            f"{MODEL_NAMES[c['best_auc']]}; not worse than the best: "
            f"{', '.join(MODEL_NAMES[m] for m in c['candidates'])}. Rule: {c['reason']}."
        )
    recal = payload["needs_recalibration"]
    lines.append(
        f"- Models needing recalibration: {', '.join(map(str, recal)) if recal else 'none'}."
    )
    return "\n".join(lines)


def _params_section(results: Path) -> str:
    t = pd.read_parquet(results / pipeline.PARAM_CHOICES)
    t = t.assign(Model=[_name(m, s) for m, s in zip(t["model"], t["feature_set"], strict=True)])
    t["value"] = [
        f"{float(v):g} (C = {1 / float(v):g})" if str(p).endswith("alpha") else str(v)
        for p, v in zip(t["param"], t["value"], strict=True)
    ]
    t = t[["Model", "param", "value", "folds", "grid_edge"]].rename(
        columns={
            "param": "Setting",
            "value": "Value",
            "folds": "Folds chosen",
            "grid_edge": "Edge of grid",
        }
    )
    return _table(t, {"Edge of grid": lambda v: "yes" if v else ""})


def _screening_section(results: Path) -> str:
    s = pd.read_parquet(results / pipeline.SCREENING)
    wide = []
    for (m, fs), g in s.groupby(["model", "feature_set"], sort=False):
        row = {"Model": _name(str(m), str(fs))}
        for _, r in g.iterrows():
            row[str(r["metric"])] = _iv(r["mean"], r["low"], r["high"])
        wide.append(row)
    return _table(pd.DataFrame(wide))


def _decision_section(results: Path) -> str:
    d = pd.read_parquet(results / pipeline.DECISION_CURVE)
    d = d[d["threshold"].isin([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5])]
    wide = d.pivot_table(index="threshold", columns=["model", "feature_set"], values="net_benefit")
    wide.columns = [_name(str(key[0]), str(key[1])) for key in wide.columns]
    everyone = d.groupby("threshold")["test_everyone"].first()
    wide["Test everyone"] = everyone
    wide = wide.reset_index().rename(columns={"threshold": "Threshold"})
    return _table(wide, {"Threshold": lambda v: f"{float(v):.2f}"})  # type: ignore[arg-type]


def _subgroups_section(results: Path) -> str:
    g = pd.read_parquet(results / pipeline.SUBGROUPS)
    t = pd.DataFrame(
        {
            "Age": g["age"],
            "People": g["n"],
            "With diabetes": g["positives"],
            "AUC": [
                _iv(a, lo, hi)
                for a, lo, hi in zip(g["auc"], g["auc_low"], g["auc_high"], strict=True)
            ],
            "Observed": g["observed"].map(lambda v: f"{v:.3f}"),
            "Predicted": g["predicted"].map(lambda v: f"{v:.3f}"),
            "Observed − predicted": [
                _iv(a, lo, hi, "{:+.3f}")
                for a, lo, hi in zip(g["gap"], g["gap_low"], g["gap_high"], strict=True)
            ],
        }
    )
    model = _name(str(g["model"].iloc[0]), str(g["feature_set"].iloc[0]))
    note = (
        "Each person's prediction is averaged over the repeats;"
        " 95% bootstrap intervals, 2,000 resamples of people."
    )
    return f"Model: {model}. {note}\n\n" + _table(t)


def _reliability_section(results: Path, model: str) -> str:
    r = pd.read_parquet(results / pipeline.RELIABILITY)
    r = r[r["model"] == model]
    out = []
    for fs, g in r.groupby("feature_set", sort=False):
        t = g[["bin", "predicted", "observed"]].rename(columns={"bin": "Tenth"})
        t["Tenth"] = (t["Tenth"].astype(int) + 1).astype(str)
        out.append(f"**{_name(model, str(fs))}**\n\n" + _table(t))
    return "\n\n".join(out)


def _odds_section(results: Path) -> str:
    o = pd.read_parquet(results / pipeline.ODDS_RATIOS)
    t = pd.DataFrame(
        {
            "Term": [
                f"{FEATURE_NAMES[f]} not recorded" if ind else FEATURE_NAMES[f]
                for f, ind in zip(o["feature"], o["indicator"], strict=True)
            ],
            "Unit": [
                "missing vs recorded" if ind else f"{u:g}"
                for u, ind in zip(o["unit"], o["indicator"], strict=True)
            ],
            "Odds ratio": [
                _iv(a, lo, hi, "{:.2f}")
                for a, lo, hi in zip(o["odds_ratio"], o["low"], o["high"], strict=True)
            ],
            "Missing rows": [
                str(n) if ind else ""
                for n, ind in zip(o["missing_rows"], o["indicator"], strict=True)
            ],
            "Resamples": o["resamples"],
        }
    )
    note = (
        "Penalized logistic regression on all rows, with the most often chosen setting."
        " 95% bootstrap intervals, 2,000 resamples, each refitting the whole pipeline; they show"
        " how the penalized estimate varies, not confidence intervals for a true odds ratio."
    )
    return note + "\n\n" + _table(t)


def _accuracy_section(folds: pd.DataFrame, model: str) -> str:
    acc = folds[(folds["model"] == model) & (folds["feature_set"] == "full")]["accuracy"]
    return (
        f"{_name(model, 'full')}, accuracy at a 0.5 cutoff on each of the {len(acc)} outer test"
        f" folds: mean {acc.mean():.3f}, SD {acc.std(ddof=1):.3f}, range {acc.min():.3f} to"
        f" {acc.max():.3f}. Each fold holds a fifth of the rows, about one single test split,"
        " so this shows how much one split's accuracy can vary."
    )


def _importance_section(results: Path) -> str:
    i = pd.read_parquet(results / pipeline.IMPORTANCE)
    t = pd.DataFrame(
        {
            "Feature or group": [FEATURE_NAMES.get(f, f) for f in i["feature"]],
            "Permuted": i["kind"],
            "Drop in AUC": [
                _iv(a, lo, hi, "{:+.3f}")
                for a, lo, hi in zip(i["auc_drop"], i["low"], i["high"], strict=True)
            ],
        }
    )
    return f"Model: {_name(str(i['model'].iloc[0]), str(i['feature_set'].iloc[0]))}.\n\n" + _table(
        t
    )


def _robustness_section(results: Path) -> str:
    r = pd.read_parquet(results / pipeline.ROBUSTNESS)
    t = pd.DataFrame(
        {
            "Model": [MODEL_NAMES[m] for m in r["model"]],
            "Check": [f"{n}. {d}" for n, d in zip(r["variant"], r["description"], strict=True)],
            "Rows": r["rows"],
            "AUC": [
                _iv(a, lo, hi) if ok else "n/a"
                for a, lo, hi, ok in zip(
                    r["auc"], r["auc_low"], r["auc_high"], r["applies"], strict=True
                )
            ],
            "Brier": [
                _iv(a, lo, hi) if ok else "n/a"
                for a, lo, hi, ok in zip(
                    r["brier"], r["brier_low"], r["brier_high"], r["applies"], strict=True
                )
            ],
            "AUC vs main": [
                _iv(a, lo, hi, "{:+.3f}")
                for a, lo, hi in zip(
                    r["auc_diff"], r["auc_diff_low"], r["auc_diff_high"], strict=True
                )
            ],
            "Brier vs main": [
                _iv(a, lo, hi, "{:+.3f}")
                for a, lo, hi in zip(
                    r["brier_diff"], r["brier_diff_low"], r["brier_diff_high"], strict=True
                )
            ],
        }
    )
    return _table(t)


def write(results: Path, df: pd.DataFrame, path: Path, n_repeats: int = OUTER_REPEATS) -> Path:
    folds = pd.read_parquet(results / pipeline.FOLD_METRICS)
    preferred = compare.preferred(folds, "full").preferred
    sections = [
        ("Data", _data_section(df)),
        (
            "Every model (mean over outer test folds, 95% corrected interval)",
            _models_section(folds),
        ),
        ("Planned comparisons", _comparisons_section(results)),
        ("Accuracy spread across single test folds", _accuracy_section(folds, preferred)),
        ("Preferred models", _choices_section(results)),
        ("Chosen hyperparameters", _params_section(results)),
        ("Screening at sensitivity ≥ 0.85", _screening_section(results)),
        ("Decision curve (net benefit)", _decision_section(results)),
        ("Calibration by tenth of predicted risk", _reliability_section(results, preferred)),
        ("Age groups", _subgroups_section(results)),
        ("Odds ratios", _odds_section(results)),
        ("Permutation importance", _importance_section(results)),
        ("Robustness checks", _robustness_section(results)),
    ]
    header = (
        "# Results\n\n"
        "Generated by `uv run diabetes report` from the saved results; don't edit by hand. "
        "Methods and decision rules are in [analysis_plan.md](analysis_plan.md).\n\n"
        f"- Outer cross-validation: {OUTER_SPLITS} folds × {n_repeats} repeats, seed {SEED}.\n"
        f"- scikit-learn {version('scikit-learn')}, pandas {version('pandas')},"
        f" numpy {version('numpy')}.\n"
        "- Intervals: corrected resampled t (Nadeau and Bengio) over outer folds,"
        " unless marked bootstrap.\n"
    )
    body = "\n\n".join(f"## {title}\n\n{text}" for title, text in sections)
    path.write_text(header + "\n" + body + "\n")
    return path
