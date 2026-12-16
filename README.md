# Diabetes risk in the Pima Indians Diabetes data

A 2026 rebuild of a 2020 class project. The 2020 notebook asked *which classifier gets the best accuracy?* This version asks the question that comes first: **what is the prediction for, and what does it have to beat?**

- **The bar is one lab value, not 50%.** The 2-hour glucose test alone ranks people with an AUC of 0.789. Models using all eight measurements add about 0.05 (logistic regression 0.836).
- **The five full models are close.** Spline logistic regression scores highest (0.851). By the plan's rule it beats boosting and the SVM, but neither difference survives adjustment for the 10 comparisons. The preferred model is plain logistic regression: the simplest one that isn't worse than the best.
- **Without lab tests, risk is still predictable, but screening costs more.** From age, BMI, pregnancies, blood pressure, skin fold and family history, AUC is 0.750. Set to catch 85% of cases, that model sends 2.04 people for a confirmatory test per case found, against 1.79 with the full model.
- **No model shows clear miscalibration.** Every calibration slope interval contains 1, so the planned recalibration step never triggered. One age group (30 to 44) is underestimated.

Every number below comes from [`docs/results.md`](docs/results.md), which is generated from the saved results. The methods and decision rules were fixed in advance in [`docs/analysis_plan.md`](docs/analysis_plan.md) (see its disclosure of one exploratory check). The 2020 notebook is unchanged in [`original-2020/`](original-2020/).

> **Not for clinical use.** This is a teaching analysis of a 1990s research sample from one community. See [Limitations](#limitations).

## Finding 1: models vs the glucose test alone

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/models-dark.png">
  <img alt="Dot plot of mean AUC with 95% intervals. Full models: spline logistic 0.851, random forest 0.839, logistic regression 0.836, gradient boosting 0.834, SVM 0.831. Glucose alone 0.789. Without lab tests: spline 0.772, boosting 0.753, logistic 0.750. Prevalence only 0.500." src="docs/figures/models.png">
</picture>

- **Every full model beats glucose alone,** with paired 95% intervals that exclude zero. Logistic regression adds +0.047 AUC [+0.021, +0.073] and lowers the Brier score by 0.016.
- **Among the five full models, differences are small.** The plan calls a model better when the 95% interval of the difference excludes zero. By that rule, spline logistic beats the SVM (+0.020 [+0.003, +0.038]) and boosting (+0.018 [+0.003, +0.032]). After Holm adjustment across the 10 pairs, p is about 0.2 for both, so neither is firm. Logistic regression, spline logistic and the random forest can't be separated: spline vs plain logistic is +0.015 [−0.0003, +0.031].
- **Preferred model:** logistic regression. Under the plan's rule it's the simplest model whose AUC isn't worse than the best (spline logistic), and its calibration slope interval contains 1.
- **For comparison with 2020:** accuracy at a 0.5 cutoff is 0.771 for logistic regression. The 2020 notebook reported 0.74 to 0.77 from a single split. Across the 50 test folds here, one fold's accuracy ranges from 0.708 to 0.831 (SD 0.028), so a single split can't rank models that close.

All results use nested cross-validation:
- Outer loop: 5 folds × 10 repeats, so each model is measured on 50 test folds it never saw.
- Inner loop: 5 folds inside each training set, to tune the model.
- Intervals use the Nadeau–Bengio correction, because repeated cross-validation folds overlap and naive intervals would be too narrow.

## Finding 2: screening without a lab test

The glucose and insulin values come from a 2-hour lab test. The question a screening program faces comes earlier: who should get that test? So the "no lab tests" models use only age, BMI, pregnancies, blood pressure, skin fold and the family-history score.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/screening-dark.png">
  <img alt="People sent for a confirmatory test per case found, at sensitivity 0.85: logistic regression with all 8 measurements 1.79 (flags 53% of people), without lab tests 2.04 (60%), glucose alone 2.03 (60%)." src="docs/figures/screening.png">
</picture>

- **The no-lab model's AUC is 0.086 lower** than the full model's [0.054, 0.117]. It still ranks risk far better than chance (0.750).
- **At the planned screening target,** each threshold is chosen inside the training set to catch at least 85% of cases. On the test folds:

  | Model | Sensitivity | Specificity | PPV | Share flagged | Tests per case found |
  |---|---|---|---|---|---|
  | Logistic regression, all 8 | 0.843 | 0.644 | 0.560 | 53% | 1.79 [1.68, 1.90] |
  | Logistic regression, no lab tests | 0.848 | 0.528 | 0.492 | 60% | 2.04 [1.91, 2.18] |
  | Glucose alone | 0.847 | 0.531 | 0.493 | 60% | 2.03 [1.91, 2.16] |

- **Without the lab test, the model screens about as well as the glucose test does alone.** (Screening with glucose alone is a reference the plan lists as an extra.) That suggests a use case: a questionnaire-and-scale model could triage who gets the lab test, at about 14% more tests per case than the full model.
- PPV depends on how common diabetes is. Here it's 35%, which reflects how the study chose its participants, so these PPVs won't transfer to other settings.

## Finding 3: calibration and usefulness

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/calibration-dark.png">
  <img alt="Reliability curve: observed share with diabetes against mean predicted risk in tenths of people, for logistic regression with all 8 measurements and without lab tests. Both follow the diagonal." src="docs/figures/calibration.png">
</picture>

- **Predicted risks track observed rates.** For logistic regression the calibration slope is 1.07 [0.83, 1.30] and the intercept is 0.01 [−0.13, 0.15]. Every model's slope interval contains 1, so the planned recalibration step never triggered. The intervals are wide (about ±0.25), and in the no-lab model's top tenth predicted risk (0.73) runs above the observed rate (0.64).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/decision-curve-dark.png">
  <img alt="Decision curve: net benefit against threshold risk from 5% to 50%. The full logistic model is highest above about 10%; glucose alone and the no-lab model are lower; testing everyone falls below zero at about 35%." src="docs/figures/decision-curve.png">
</picture>

- **Decision curve.** Suppose you'd send someone for a confirmatory test once their risk passes a threshold. Net benefit counts the cases found per person, minus the false alarms weighted by that threshold.
  - Below a threshold of about 10%, every strategy is close to testing everyone.
  - Above it, the full model gives the most net benefit at every threshold. At a 20% threshold it's 0.241, against 0.222 for glucose alone and 0.186 for testing everyone.
  - The plan didn't ask for intervals on net benefit, and the gap over glucose alone is small (0.019 at 20%), so read this as a direction rather than a firm margin.
- **By age** (logistic regression, people's predictions averaged over repeats, 2,000-resample bootstrap):

  | Age | People | AUC | Observed | Predicted |
  |---|---|---|---|---|
  | 21–29 | 396 | 0.862 [0.819, 0.901] | 0.212 | 0.244 |
  | 30–44 | 239 | 0.786 [0.727, 0.841] | 0.494 | 0.430 |
  | 45+ | 133 | 0.728 [0.640, 0.814] | 0.496 | 0.511 |

  - Discrimination falls with age.
  - The model underestimates risk for ages 30 to 44 by 6.4 points [+0.9, +11.5]. That's the one subgroup gap whose interval excludes zero.

## Finding 4: what drives risk

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/odds-ratios-dark.png">
  <img alt="Odds ratios with 95% bootstrap intervals: glucose per 20 mg/dl 1.94, BMI per 5 kg/m² 1.51, family history per 0.25 1.24, age per 10 years 1.14, pregnancies 1.11, skin fold 1.08, insulin 1.00, blood pressure 0.94; blood pressure not recorded 2.40, insulin not recorded 1.28, skin fold not recorded 1.02." src="docs/figures/odds-ratios.png">
</picture>

- **Glucose** (odds ×1.94 per 20 mg/dl) and **BMI** (×1.51 per 5 kg/m²) carry most of the risk, followed by family history (×1.24 per 0.25) and pregnancies (×1.11 each).
- **Blood pressure, insulin and skin fold** show no clear association once the rest are known (intervals include 1). **Age** per 10 years also includes 1 (×1.14 [0.97, 1.35]), but its effect isn't a straight line (see the shapes below).
- **A missing blood-pressure reading goes with higher risk** (×2.40 [1.13, 5.07], 35 rows). That likely reflects how data were collected rather than biology.
- **How to read these intervals:** the model is penalized (C = 0.1, chosen in 46 of 50 folds), so the odds ratios are shrunk somewhat toward 1. The intervals describe how much that model varies, not exact confidence intervals for a true effect.
- **Associations only.** These describe this sample and say nothing about causes.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/shapes-dark.png">
  <img alt="Effect shapes for glucose, BMI and age from spline logistic regression and gradient boosting. Glucose rises in both, with boosting flat at the extremes. BMI rises steeply up to about 30 in both; above that the spline keeps rising while boosting levels off. Age rises in both up to about 30; the spline peaks near 45 and falls, while boosting stays nearly flat." src="docs/figures/shapes.png">
</picture>

- **Effect shapes.** Two very different models agree in the middle of the data. Glucose rises steadily, and BMI rises steeply up to about 30. At the extremes they part: above a BMI of 30 the spline keeps rising while boosting levels off, and boosting is flat at very low and very high glucose.
- **Age is less settled.** Risk rises through the 20s in both models. After that, boosting is nearly flat, while the spline keeps rising to a peak near 45 and then turns down. Few people in the data are that old.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/importance-dark.png">
  <img alt="Permutation importance as the drop in test-fold AUC: glucose 0.186, BMI 0.050, pregnancies 0.021, family history 0.015, blood pressure 0.004, age 0.003, insulin 0.001, skin fold −0.001." src="docs/figures/importance.png">
</picture>

- **Permutation importance on the test folds** agrees. Shuffling glucose costs 0.186 AUC, and BMI 0.050.
- Shuffling correlated pairs together changes little: pregnancies + age costs 0.035, and skin fold + BMI 0.056.

## Robustness

Each check reruns the whole nested cross-validation with one thing changed. "vs main" is a paired difference, available when the rows are the same as in the main analysis.

| Check | Logistic regression AUC | vs main | Gradient boosting AUC | vs main |
|---|---|---|---|---|
| 1. Main analysis | 0.836 | | 0.834 | |
| 2. Median imputation, no missing indicators | 0.837 | +0.001 [−0.008, +0.010] | n/a* | |
| 3. Iterative imputation | 0.837 | +0.001 [−0.002, +0.004] | n/a* | |
| 4. Complete cases only (392 rows) | 0.846 | different rows | 0.854 | different rows |
| 5. Insulin and skin fold dropped | 0.839 | +0.003 [−0.003, +0.008] | 0.833 | −0.001 [−0.006, +0.005] |
| 6. 3 out-of-range rows excluded | 0.835 | different rows | 0.831 | different rows |
| 7. Balanced class weights | 0.836 | +0.000 [−0.002, +0.002] | 0.833 | −0.001 [−0.006, +0.004] |

\* Boosting handles missing values itself, so the imputation checks don't apply to it.

- **None of these choices changes the ranking quality.**
- Balanced class weights make the Brier score worse (+0.009 [+0.003, +0.015]). They inflate predicted risks by design, and the threshold already handles the trade-off.
- Complete cases score slightly higher, but on a different, smaller sample, so the numbers can't be compared directly.

## What changed since 2020

| 2020 | Problem | Now |
|---|---|---|
| Zeros in glucose, blood pressure, skin fold, insulin and BMI used as real values | Half the insulin column was "0", which is physically impossible | Zeros become missing; imputation and missing indicators sit inside each training fold |
| Scaler fitted on all rows before the split | Test rows leaked into preprocessing | Every step is in a pipeline fitted on training rows only; a test checks this |
| One 67/33 split | A single split's accuracy swings by several points | 5 × 10 repeated nested cross-validation with corrected intervals |
| Tuned on accuracy; compared on single-split accuracy, F1 and AUC | Accuracy ignores ranking quality and probabilities; one split can't separate close models | Tuned on log loss; compared on AUC and Brier score; calibration checked |
| Logistic grid with `C = 0` and `l1` with `lbfgs` | Invalid settings failed and were scored as NaN, so the search quietly skipped them | Small valid grids; any failing fit stops the run |
| TPOT AUC from `roc_auc_score(autoML_pred, y_test)` | Predicted 0/1 labels passed where the true labels go, and true labels where scores go: the 0.73 wasn't an AUC | TPOT dropped; every AUC uses predicted probabilities |
| "Best model" from a leaderboard | Differences were within noise | Planned paired comparisons with Holm adjustment and a stated decision rule |
| Random-forest impurity importance; advice such as a healthier diet | Impurity importance favors continuous features; the data show associations, not causes | Permutation importance on test folds; effects worded as associations |

## Methods in brief

- **Data:** OpenML dataset 37, the same 768 rows as the Kaggle copy, downloaded with a pinned checksum.
  - 268 women (34.9%) have diabetes by WHO criteria.
  - Only 392 rows are complete. Insulin is missing for 374 people and skin fold for 227.
- **Models:**
  - Prevalence only, and glucose-only logistic regression, as baselines.
  - Penalized logistic regression, and logistic regression with cubic splines on glucose, BMI and age.
  - Histogram gradient boosting, a random forest, and an RBF SVM with Platt scaling.
  - All are tuned in the inner loop on small grids fixed in advance.
- **Checks:** data checks, leakage and determinism tests, hand-computed interval tests, plus ruff and strict mypy.
- **Deviations from the plan:** none. Implementation details the plan left open, and a few extras reported beyond it (such as screening with glucose alone), are listed in its "Deviations" section.

## Limitations

- **One population.** The participants are women aged 21 and over, of Pima (Akimel O'odham) heritage, from a long-running NIH study near Phoenix. The community has a long history of research on its health data. Results shouldn't be generalized beyond it.
- **Label timing isn't fully documented.** The source study describes its task as forecasting onset. The highest glucose in the data is 199, below the 200 mg/dl diagnostic cutoff, which fits that description, but it's not confirmed.
- **Selection.** How these 768 rows were drawn from the larger study isn't documented. Prevalence and PPV therefore don't transfer.
- **Small sample.** Subgroup results, the age curve past 45, and the indicators for rare missing values are uncertain.
- **The family-history score** (diabetes pedigree function) is the source study's own construct, not a standard clinical measure.

## Reproduce

You need [uv](https://docs.astral.sh/uv/). `uv run diabetes all` runs every stage below in order (about 5 minutes on 10 cores); each stage can also run on its own:

```bash
uv sync                     # Python 3.13 and the exact package versions
uv run diabetes fetch       # download the data once (checksum-pinned)
uv run diabetes check       # data checks
uv run diabetes evaluate    # nested cross-validation of every model (about 2 minutes on 10 cores)
uv run diabetes compare     # planned comparisons and the preferred models
uv run diabetes screen      # calibration, screening threshold, decision curve, age groups
uv run diabetes effects     # odds ratios, effect shapes, permutation importance
uv run diabetes robustness  # the seven robustness checks (about a minute)
uv run diabetes report      # charts and docs/results.md
uv run pytest               # tests (offline)
```

Results are cached under `data/` (not in git). A rerun reuses them unless the data, a model's settings or the code changes.

CI runs formatting, lint, strict types and the tests, then the tests that need the real data and the whole pipeline with 2 repeats instead of 10 (`uv run diabetes all --repeats 2`). That job needs openml.org to be reachable. Runs other than the full one write their report under `data/`, so they never overwrite `docs/`.

## Data source

Smith, J. W., Everhart, J. E., Dickson, W. C., Knowler, W. C., and Johannes, R. S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. *Proceedings of the Annual Symposium on Computer Applications in Medical Care*, 261–265. The data was collected by the National Institute of Diabetes and Digestive and Kidney Diseases and is distributed by [OpenML (dataset 37)](https://www.openml.org/d/37).

## License

[MIT](LICENSE)
