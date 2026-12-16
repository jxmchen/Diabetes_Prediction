"""Command line: `uv run diabetes <stage>`."""

from __future__ import annotations

import argparse
import sys

from . import checks, data, pipeline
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
    args = parser.parse_args(argv)
    code: int = args.run(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
