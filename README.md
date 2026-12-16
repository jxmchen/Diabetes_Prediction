# Diabetes risk in the Pima Indians Diabetes data

**Work in progress:** a rebuild of a 2020 class project. The original notebook is in [`original-2020/`](original-2020/), and the analysis plan, written before any results, is in [`docs/analysis_plan.md`](docs/analysis_plan.md).

## Setup

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync                  # Python 3.13 and the exact package versions
uv run diabetes fetch    # download the data once (checksum-pinned)
uv run diabetes check    # data checks
uv run diabetes evaluate # nested cross-validation of every model (a few minutes)
uv run diabetes compare  # planned comparisons and the preferred models
uv run diabetes screen   # calibration, screening threshold, decision curve, age groups
uv run diabetes effects  # odds ratios, effect shapes, permutation importance
uv run diabetes robustness  # the seven robustness checks (about a minute)
uv run pytest            # tests (offline)
```

## License

[MIT](LICENSE)
