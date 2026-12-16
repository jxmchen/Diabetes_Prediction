"""Command line: `uv run diabetes <stage>`."""

from __future__ import annotations

import argparse
import sys

from . import checks, data, pipeline, screening
from .config import OUTER_REPEATS


def _fetch(_: argparse.Namespace) -> int:
    path = data.fetch()
    print(f"data ready: {path}")
    return 0


def _check(_: argparse.Namespace) -> int:
    results = checks.run(data.load(zeros_as_missing=False), data.load())
    failed = False
    for c in results:
        label = "ok  " if c.ok else ("WARN" if c.level == "warning" else "FAIL")
        print(f"  {label} {c.name}")
        for p in c.problems:
            print(f"       - {p}")
        failed |= not c.ok and c.level == "error"
    return 1 if failed else 0


def _evaluate(args: argparse.Namespace) -> int:
    folds = pipeline.run_evaluate(args.models, n_repeats=args.repeats, n_jobs=args.jobs)
    table = pipeline.summary(folds, ["auc", "brier"])
    for _, r in table.iterrows():
        print(
            f"  {r['model']:<14} {r['feature_set']:<13} {r['metric']:<6}"
            f" {r['mean']:.3f}  [{r['low']:.3f}, {r['high']:.3f}]  ({r['folds']} folds)"
        )
    return 0


def _compare(args: argparse.Namespace) -> int:
    table, choices, recal = pipeline.run_compare(args.repeats)
    for name, g in table.groupby("comparison", sort=False):
        print(f"\n{name}")
        for _, r in g.iterrows():
            holm = f"  p_holm {r['p_holm']:.3f}" if r.get("p_holm") == r.get("p_holm") else ""
            print(
                f"  {r['a']}/{r['a_set']} - {r['b']}/{r['b_set']}  {r['metric']:<5}"
                f" {r['diff']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}]  p {r['p']:.3f}{holm}"
            )
    print()
    for fs, c in choices.items():
        print(f"preferred ({fs}): {c.preferred}; best AUC {c.best_auc}; candidates {c.candidates}")
        print(f"  {c.reason}")
    print(f"needs recalibration: {recal or 'none'}")
    return 0


def _screen(args: argparse.Namespace) -> int:
    r = pipeline.run_screening(args.repeats)
    s = r[pipeline.SCREENING]
    print(f"screening at sensitivity >= {screening.SENSITIVITY_TARGET} (outer test folds):")
    for (model, fs), g in s.groupby(["model", "feature_set"], sort=False):
        print(f"  {model}/{fs}")
        for _, row in g.iterrows():
            missing = f"  ({row['undefined']} folds undefined)" if row["undefined"] else ""
            print(
                f"    {row['metric']:<15} {row['mean']:.3f} [{row['low']:.3f}, {row['high']:.3f}]"
                f"{missing}"
            )
    print("\nage subgroups:")
    for _, row in r[pipeline.SUBGROUPS].iterrows():
        print(
            f"  {row['age']:<6} n={row['n']:<4} AUC {row['auc']:.3f} [{row['auc_low']:.3f},"
            f" {row['auc_high']:.3f}]  observed {row['observed']:.3f}"
            f" predicted {row['predicted']:.3f}"
            f" gap {row['gap']:+.3f} [{row['gap_low']:+.3f}, {row['gap_high']:+.3f}]"
        )
    curve = r[pipeline.DECISION_CURVE]
    print("\nnet benefit at threshold probabilities 0.10 / 0.20 / 0.30 / 0.40:")
    for (model, fs), g in curve.groupby(["model", "feature_set"], sort=False):
        at = g[g["threshold"].isin([0.1, 0.2, 0.3, 0.4])]
        nb = " / ".join(f"{v:.3f}" for v in at["net_benefit"])
        everyone = " / ".join(f"{v:.3f}" for v in at["test_everyone"])
        print(f"  {model}/{fs}: {nb}   (test everyone: {everyone})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="diabetes", description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("fetch", help="download the data once (checksum-pinned)").set_defaults(
        run=_fetch
    )
    sub.add_parser("check", help="run the data checks").set_defaults(run=_check)
    ev = sub.add_parser("evaluate", help="nested cross-validation of the models")
    ev.add_argument("--models", nargs="+", help="model names (default: all)")
    ev.add_argument("--repeats", type=int, default=OUTER_REPEATS, help="outer CV repeats")
    ev.add_argument("--jobs", type=int, default=-1, help="parallel jobs (-1: all cores)")
    ev.set_defaults(run=_evaluate)
    cmp = sub.add_parser("compare", help="planned comparisons and the preferred models")
    cmp.add_argument("--repeats", type=int, default=OUTER_REPEATS, help="which results to use")
    cmp.set_defaults(run=_compare)
    scr = sub.add_parser("screen", help="calibration, screening threshold, decision curve, age")
    scr.add_argument("--repeats", type=int, default=OUTER_REPEATS, help="which results to use")
    scr.set_defaults(run=_screen)
    args = parser.parse_args(argv)
    code: int = args.run(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
