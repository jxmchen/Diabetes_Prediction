"""Charts for the README, each drawn twice: for light and dark GitHub themes.

Design rules (applied to every chart):
- Color follows the feature set everywhere: all 8 measurements blue, no lab
  tests orange, glucose alone aqua; reference policies and baselines gray.
  Checked for color-vision deficiency in both themes; in light mode orange
  and aqua are below 3:1 contrast, so every mark is labeled directly and
  every number is also in docs/results.md.
- One x- and one y-axis per panel, 2px lines, >= 8px markers, recessive grid.
- Intervals are drawn as whiskers or bands wherever the analysis has them.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")  # files only, no window
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, NullLocator

from .. import compare, pipeline


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    text: str
    text_secondary: str
    grid: str
    baseline: str
    full: str
    no_lab: str
    glucose: str


LIGHT = Theme(
    "light", "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#f47230", "#00b894"
)
DARK = Theme(
    "dark", "#191919", "#efefef", "#9c9c9c", "#303030", "#474747", "#338ced", "#e76624", "#00a888"
)
THEMES = (LIGHT, DARK)

MODEL_NAMES = {
    "prevalence": "Prevalence only",
    "glucose_logit": "Glucose alone",
    "logit": "Logistic regression",
    "spline_logit": "Spline logistic",
    "boosting": "Gradient boosting",
    "forest": "Random forest",
    "svm": "SVM",
}
SET_NAMES = {"full": "all 8", "no_lab": "no lab tests", "glucose_only": "glucose only"}
FEATURE_NAMES = {
    "glucose": "Glucose",
    "bmi": "BMI",
    "age": "Age",
    "blood_pressure": "Blood pressure",
    "pregnancies": "Pregnancies",
    "pedigree": "Family history score",
    "skin_fold": "Skin fold",
    "insulin": "Insulin",
}
UNIT_TEXT = {
    "glucose": "per 20 mg/dl",
    "bmi": "per 5 kg/m²",
    "age": "per 10 years",
    "blood_pressure": "per 10 mm Hg",
    "pregnancies": "per pregnancy",
    "pedigree": "per 0.25",
    "skin_fold": "per 10 mm",
    "insulin": "per 50 µU/ml",
}
MIN_MISSING_ROWS = 20  # indicator odds ratios on fewer missing rows aren't shown


def set_color(theme: Theme, feature_set: str) -> str:
    return {"full": theme.full, "no_lab": theme.no_lab, "glucose_only": theme.glucose}.get(
        feature_set, theme.text_secondary
    )


@contextmanager
def _figure(
    theme: Theme, width: float = 8.0, height: float = 4.2, ncols: int = 1
) -> Iterator[tuple[Figure, list[Axes]]]:
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": theme.text,
            "axes.labelcolor": theme.text_secondary,
            "xtick.color": theme.text_secondary,
            "ytick.color": theme.text_secondary,
            "axes.edgecolor": theme.baseline,
            "figure.facecolor": theme.surface,
            "axes.facecolor": theme.surface,
            "savefig.facecolor": theme.surface,
        }
    ):
        fig, axes = plt.subplots(
            1, ncols, figsize=(width, height), layout="constrained", squeeze=False
        )
        for ax in axes[0]:
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(length=0)
        try:
            yield fig, list(axes[0])
        finally:
            plt.close(fig)


def _title(ax: Axes, theme: Theme, title: str, subtitle: str) -> None:
    """Title and subtitle at the figure's left edge, a fixed distance above the plot."""
    ax.set_title(" ", pad=34)
    anchor = transforms.blended_transform_factory(ax.figure.transFigure, ax.transAxes)
    styles: tuple[tuple[str, int, dict[str, Any]], ...] = (
        (title, 27, {"fontsize": 12.5, "fontweight": "bold", "color": theme.text}),
        (subtitle, 9, {"fontsize": 9.5, "color": theme.text_secondary}),
    )
    for text, offset, style in styles:
        note = ax.annotate(
            text,
            xy=(0.012, 1),
            xycoords=anchor,
            xytext=(0, offset),
            textcoords="offset points",
            va="bottom",
            ha="left",
            annotation_clip=False,
            **style,
        )
        note.set_in_layout(False)  # the plot keeps its width; the title just sits above it


def _dot_whisker(
    ax: Axes,
    theme: Theme,
    labels: list[str],
    mean: list[float],
    low: list[float],
    high: list[float],
    colors: list[str],
    fmt: str,
) -> None:
    """Horizontal rows: a dot for the estimate, a whisker for its interval, value at right."""
    y = np.arange(len(labels))[::-1]
    for yi, m, lo, hi, c in zip(y, mean, low, high, colors, strict=True):
        ax.plot([lo, hi], [yi, yi], color=c, linewidth=2, solid_capstyle="round", zorder=2)
        ax.plot(
            m,
            yi,
            "o",
            markersize=8,
            color=c,
            markeredgecolor=theme.surface,
            markeredgewidth=2,
            zorder=3,
        )
        ax.annotate(
            fmt.format(m).replace("-", "\u2212"),
            (hi, yi),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=theme.text,
        )
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.7, len(labels) - 0.3)
    ax.grid(axis="x", color=theme.grid, linewidth=0.8)
    ax.spines["left"].set_visible(False)


def _span(low: list[float], high: list[float], *include: float) -> tuple[float, float]:
    """x-limits covering every interval (and reference values), with room for value labels."""
    lo, hi = min([*low, *include]), max([*high, *include])
    width = hi - lo
    return lo - 0.06 * width, hi + 0.2 * width


def _save(fig: Figure, out_dir: Path, stem: str, theme: Theme) -> Path:
    path = out_dir / (f"{stem}.png" if theme.name == "light" else f"{stem}-dark.png")
    fig.savefig(path, dpi=200)
    return path


# --- the charts --------------------------------------------------------------


def models_chart(results: Path, out_dir: Path, theme: Theme, n_repeats: int) -> Path:
    folds = pd.read_parquet(results / pipeline.FOLD_METRICS)
    auc = pipeline.summary(folds, ["auc"])
    auc = auc[~auc["model"].str.endswith("_recal")]
    order = {"full": 0, "glucose_only": 1, "no_lab": 2}
    auc = auc.assign(
        rank=auc["feature_set"].map(order).fillna(3) + (auc["model"] == "prevalence") * 10,
    ).sort_values(["rank", "mean"], ascending=[True, False])
    labels = [
        MODEL_NAMES[m]
        if fs in ("full", "glucose_only") and m != "prevalence"
        else (
            "Prevalence only (no information)"
            if m == "prevalence"
            else f"{MODEL_NAMES[m]}, no lab tests"
        )
        for m, fs in zip(auc["model"], auc["feature_set"], strict=True)
    ]
    colors = [
        theme.text_secondary if m == "prevalence" else set_color(theme, fs)
        for m, fs in zip(auc["model"], auc["feature_set"], strict=True)
    ]
    with _figure(theme, height=4.6) as (fig, (ax,)):
        _dot_whisker(
            ax,
            theme,
            labels,
            auc["mean"].tolist(),
            auc["low"].tolist(),
            auc["high"].tolist(),
            colors,
            "{:.3f}",
        )
        ax.set_xlim(*_span(auc["low"].tolist(), auc["high"].tolist(), 0.5))
        ax.set_xlabel("AUC (0.5 = coin flip, 1 = perfect ranking)")
        _title(
            ax,
            theme,
            "Every full model beats glucose alone; the five full models are close",
            f"Mean AUC over {5 * n_repeats} outer test folds, with 95% corrected intervals",
        )
        return _save(fig, out_dir, "models", theme)


def screening_chart(results: Path, out_dir: Path, theme: Theme) -> Path:
    table = pd.read_parquet(results / pipeline.SCREENING)
    rows = table[table["metric"] == "tests_per_case"]
    flagged = table[table["metric"] == "flagged"].set_index(["model", "feature_set"])["mean"]
    labels = []
    for m, fs in zip(rows["model"], rows["feature_set"], strict=True):
        name = "Glucose alone" if fs == "glucose_only" else f"{MODEL_NAMES[m]}, {SET_NAMES[fs]}"
        labels.append(f"{name}\nflags {flagged[(m, fs)]:.0%} of people")
    colors = [set_color(theme, fs) for fs in rows["feature_set"]]
    with _figure(theme, height=3.3) as (fig, (ax,)):
        _dot_whisker(
            ax,
            theme,
            labels,
            rows["mean"].tolist(),
            rows["low"].tolist(),
            rows["high"].tolist(),
            colors,
            "{:.2f}",
        )
        ax.set_xlim(*_span(rows["low"].tolist(), rows["high"].tolist()))
        ax.set_xlabel("People sent for a confirmatory test per case found (1 / PPV)")
        _title(
            ax,
            theme,
            "Without lab tests, screening needs about 14% more tests per case",
            "Threshold set in each training set to catch ≥ 85% of cases; measured on test folds",
        )
        return _save(fig, out_dir, "screening", theme)


def calibration_chart(
    results: Path, out_dir: Path, theme: Theme, n_repeats: int, model: str
) -> Path:
    rel = pd.read_parquet(results / pipeline.RELIABILITY)
    with _figure(theme, width=5.6, height=5.0) as (fig, (ax,)):
        ax.plot([0, 1], [0, 1], color=theme.baseline, linewidth=1, zorder=1)
        ax.text(
            0.83,
            0.79,
            "perfect\ncalibration",
            color=theme.text_secondary,
            fontsize=8.5,
            ha="left",
            va="top",
        )
        for fs in ("full", "no_lab"):
            r = rel[(rel["model"] == model) & (rel["feature_set"] == fs)]
            if r.empty:
                continue
            c = set_color(theme, fs)
            ax.plot(
                r["predicted"],
                r["observed"],
                "-o",
                color=c,
                linewidth=2,
                markersize=8,
                markeredgecolor=theme.surface,
                markeredgewidth=2,
                zorder=3,
                label=f"{MODEL_NAMES[model]}, {SET_NAMES[fs]}",
            )
        ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=theme.text)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.grid(color=theme.grid, linewidth=0.8)
        ax.set_xlabel("Predicted risk (mean in each tenth of people)")
        ax.set_ylabel("Observed share with diabetes")
        _title(
            ax,
            theme,
            "Predicted risks match observed rates",
            f"Out-of-fold predictions in tenths of risk, averaged over {n_repeats} repeats",
        )
        return _save(fig, out_dir, "calibration", theme)


def decision_curve_chart(results: Path, out_dir: Path, theme: Theme, n_repeats: int) -> Path:
    curve = pd.read_parquet(results / pipeline.DECISION_CURVE)
    with _figure(theme, height=4.4) as (fig, (ax,)):
        ax.axhline(0, color=theme.baseline, linewidth=1, zorder=1)
        first = curve[
            (curve["model"] == curve["model"].iloc[0])
            & (curve["feature_set"] == curve["feature_set"].iloc[0])
        ]
        ax.plot(
            first["threshold"],
            first["test_everyone"],
            color=theme.text_secondary,
            linewidth=2,
            linestyle=(0, (4, 3)),
            zorder=2,
        )
        ends: list[tuple[str, float, str]] = []
        for (model, feature_set), g in curve.groupby(["model", "feature_set"], sort=False):
            m, fs = str(model), str(feature_set)
            c = set_color(theme, fs)
            ax.plot(g["threshold"], g["net_benefit"], color=c, linewidth=2, zorder=3)
            name = "Glucose alone" if fs == "glucose_only" else f"{MODEL_NAMES[m]}, {SET_NAMES[fs]}"
            ends.append((name, float(g["net_benefit"].iloc[-1]), c))
        ax.annotate(
            "Test everyone", (0.39, -0.045), color=theme.text_secondary, fontsize=9, ha="left"
        )
        ax.annotate(
            "Test no one",
            (0.505, 0.0),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=theme.text_secondary,
            fontsize=9,
        )
        # end labels, nudged apart
        placed: list[float] = []
        for name, y, _ in sorted(ends, key=lambda e: e[1]):
            y_text = y if not placed or y - placed[-1] > 0.022 else placed[-1] + 0.022
            placed.append(y_text)
            ax.annotate(
                name,
                (0.5, y),
                xytext=(0.505, y_text),
                textcoords="data",
                va="center",
                fontsize=9,
                color=theme.text,
            )
        # room on the right for the line names, inside the axes
        ax.set_xlim(0.05, 0.68)
        ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
        ax.spines["bottom"].set_bounds(0.05, 0.5)
        ax.set_ylim(-0.06, 0.32)
        ax.grid(axis="y", color=theme.grid, linewidth=0.8)
        ax.set_xlabel("Threshold risk for sending someone to a confirmatory test")
        ax.set_ylabel("Net benefit\n(cases found per person, minus\nweighted false alarms)")
        _title(
            ax,
            theme,
            "Above a 10% threshold, the full model gives the most net benefit",
            f"Net benefit from out-of-fold predictions, averaged over {n_repeats} repeats",
        )
        return _save(fig, out_dir, "decision-curve", theme)


def odds_ratio_chart(results: Path, out_dir: Path, theme: Theme) -> Path:
    table = pd.read_parquet(results / pipeline.ODDS_RATIOS)
    features = table[~table["indicator"]].sort_values("odds_ratio", ascending=False)
    indicators = table[
        table["indicator"] & (table["missing_rows"] >= MIN_MISSING_ROWS)
    ].sort_values("odds_ratio", ascending=False)
    labels = [f"{FEATURE_NAMES[f]}, {UNIT_TEXT[f]}" for f in features["feature"]] + [
        f"{FEATURE_NAMES[f]} not recorded ({n} rows)"
        for f, n in zip(indicators["feature"], indicators["missing_rows"], strict=True)
    ]
    rows = pd.concat([features, indicators])
    colors = [theme.full] * len(features) + [theme.text_secondary] * len(indicators)
    with _figure(theme, height=4.8) as (fig, (ax,)):
        ax.axvline(1, color=theme.baseline, linewidth=1, zorder=1)
        _dot_whisker(
            ax,
            theme,
            labels,
            rows["odds_ratio"].tolist(),
            rows["low"].tolist(),
            rows["high"].tolist(),
            colors,
            "{:.2f}",
        )
        ax.set_xscale("log")
        ticks = [0.5, 0.75, 1, 1.5, 2, 3, 5]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.set_xlim(
            min(0.5, float(rows["low"].min()) * 0.9), max(6.5, float(rows["high"].max()) * 1.6)
        )
        ax.axhline(len(indicators) - 0.5, color=theme.grid, linewidth=0.8)
        ax.set_xlabel("Odds ratio (log scale; 1 = no association)")
        _title(
            ax,
            theme,
            "Glucose and BMI carry most of the risk",
            "Penalized logistic regression on all 768 rows;"
            " 95% bootstrap intervals (2,000 resamples)",
        )
        return _save(fig, out_dir, "odds-ratios", theme)


def shapes_chart(results: Path, out_dir: Path, theme: Theme) -> Path:
    shapes = pd.read_parquet(results / pipeline.SHAPES)
    feats = [f for f in ("glucose", "bmi", "age") if f in set(shapes["feature"])]
    units = {"glucose": "mg/dl", "bmi": "kg/m²", "age": "years"}
    colors = {"spline_logit": theme.full, "boosting": theme.text_secondary}
    names = {"spline_logit": "Spline logistic", "boosting": "Gradient boosting"}
    odds = np.exp(shapes["log_odds"])
    y_lo, y_hi = float(odds.min()) / 1.25, float(odds.max()) * 1.25
    ticks = [t for t in (0.125, 0.25, 0.5, 1, 2, 4, 8) if y_lo <= t <= y_hi]
    with _figure(theme, width=9.0, height=3.9, ncols=len(feats)) as (fig, axes):
        for i, (ax, f) in enumerate(zip(axes, feats, strict=True)):
            ax.axhline(1, color=theme.baseline, linewidth=1, zorder=1)
            for model, g in shapes[shapes["feature"] == f].groupby("model", sort=False):
                ax.plot(
                    g["value"],
                    np.exp(g["log_odds"]),
                    color=colors[str(model)],
                    linewidth=2,
                    zorder=2,
                )
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_yticklabels([f"{t:g}" for t in ticks] if i == 0 else [])
            ax.set_ylim(y_lo, y_hi)
            ax.grid(axis="y", color=theme.grid, linewidth=0.8)
            ax.set_xlabel(f"{FEATURE_NAMES[f]} ({units[f]})")
        axes[0].set_ylabel("Odds relative to the curve's average")
        handles = [
            mpl.lines.Line2D([], [], color=colors[m], linewidth=2, label=names[m]) for m in colors
        ]
        axes[0].legend(
            handles=handles, loc="upper left", frameon=False, fontsize=9, labelcolor=theme.text
        )
        _title(
            axes[0],
            theme,
            "Two very different models agree in the middle, less so at the extremes",
            "Centred log-odds with the other measurements as observed; models fitted on all rows",
        )
        return _save(fig, out_dir, "shapes", theme)


def importance_chart(results: Path, out_dir: Path, theme: Theme, n_repeats: int) -> Path:
    table = pd.read_parquet(results / pipeline.IMPORTANCE)
    single = table[table["kind"] == "single"].sort_values("auc_drop", ascending=False)
    labels = [FEATURE_NAMES[f] for f in single["feature"]]
    with _figure(theme, height=3.9) as (fig, (ax,)):
        ax.axvline(0, color=theme.baseline, linewidth=1, zorder=1)
        _dot_whisker(
            ax,
            theme,
            labels,
            single["auc_drop"].tolist(),
            single["low"].tolist(),
            single["high"].tolist(),
            [theme.full] * len(single),
            "{:+.3f}",
        )
        ax.set_xlim(*_span(single["low"].tolist(), single["high"].tolist(), 0.0))
        ax.set_xlabel("Drop in test-fold AUC when the measurement is shuffled")
        _title(
            ax,
            theme,
            "Glucose matters most, then BMI; four measurements add little",
            f"Logistic regression, {5 * n_repeats} outer test folds, 95% corrected intervals",
        )
        return _save(fig, out_dir, "importance", theme)


def draw_all(results: Path, out_dir: Path, n_repeats: int) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    folds = pd.read_parquet(results / pipeline.FOLD_METRICS)
    preferred = compare.preferred(folds, "full").preferred
    paths = []
    for theme in THEMES:
        paths += [
            models_chart(results, out_dir, theme, n_repeats),
            screening_chart(results, out_dir, theme),
            calibration_chart(results, out_dir, theme, n_repeats, preferred),
            decision_curve_chart(results, out_dir, theme, n_repeats),
            odds_ratio_chart(results, out_dir, theme),
            shapes_chart(results, out_dir, theme),
            importance_chart(results, out_dir, theme, n_repeats),
        ]
    return paths
