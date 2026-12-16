# Analysis plan

*Written 2026-12-15, before the analysis code exists. Every choice below is fixed. Any later change is listed under [Deviations](#deviations) with its reason, so readers can tell planned results from afterthoughts.*

## Disclosure

Before writing this plan I ran one quick exploratory check, to make sure the questions were worth asking. It used 5-fold cross-validation repeated 10 times, with median imputation:

| Check | Result |
|---|---|
| Logistic regression | AUC 0.83 |
| Gradient boosting | AUC 0.82 |
| Same two models without glucose and insulin | AUC 0.75 and 0.74 |
| Glucose alone | AUC 0.79 |
| Zeros standing in for missing values | Counted per column |

Nothing else was run. These numbers informed which questions to ask, not which answers to report. The final analysis below uses its own design and reports whatever it finds.

## Data

- **Source:** the Pima Indians Diabetes Database, OpenML dataset 37, via the [OpenML download](https://www.openml.org/data/v1/download/37/diabetes.arff).
  - Pinned by SHA-256 `4eddd5b2…6d40`. The MD5 matches OpenML's published checksum.
  - It has the same 768 rows as the Kaggle copy used in 2020.
- **Who is in it:** women aged 21 and over, of Pima (Akimel O'odham) heritage, living near Phoenix, Arizona. The data was collected by the National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK) and donated in 1990.
- **Outcome:** `diabetes` = 1 for the 268 women who tested positive by WHO criteria. That means a 2-hour post-load glucose of at least 200 mg/dl at any survey exam, or diabetes found in routine care.
  - The source study describes its task as *forecasting onset*.
  - The highest glucose value in the data is 199, so no row is diagnosed by its own measurement.
  - That fits measurements taken before diagnosis, but the timing isn't documented, and the report says so.
- **Missing values:** zeros in glucose (5), blood pressure (35), skin fold (227), insulin (374) and BMI (11) are recorded as missing. Zero pregnancies is a real value. 392 rows are complete.
- **Unusual values:** blood pressure 24, and skin folds of 63 and 99 (one row each). **They are kept.** A robustness check (below) re-runs the analysis without them.
- **Not done:** no rows are removed. No outliers are clipped, and no features are selected or engineered beyond what's listed here.

## Questions

1. How much do multi-feature models add over the 2-hour glucose value alone?
2. How well can risk be predicted without the 2-hour lab test (feature set *no-lab*)?
3. Which candidate models differ in performance, and by how much?
4. Are the predicted probabilities calibrated, overall and by age?
5. What would a screening threshold give in sensitivity, specificity and tests per case found? And is the model's net benefit higher than testing everyone or no one?
6. Which factors are associated with risk, by how much, and in what shape?

## Feature sets

| Set | Features |
|---|---|
| full | pregnancies, glucose, blood pressure, skin fold, insulin, BMI, pedigree, age |
| no_lab | pregnancies, blood pressure, skin fold, BMI, pedigree, age |
| glucose_only | glucose |

## Validation

**Outer loop**
- `RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=2026)`: 50 train/test splits.
- Every model uses the **same splits**, so comparisons are paired.

**Inner loop**
- `StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)` inside each outer training set. It's used for tuning and for choosing the threshold.

**What's fitted where**
- All preprocessing is fitted inside the pipeline, on training rows only: imputation, missing indicators, scaling and splines.
- Nothing from an outer test fold is used for training, tuning or the threshold.

**Tuning criterion:** log loss, a proper scoring rule. It rewards good probabilities, not just a good ranking.

**Uncertainty**
- For any metric averaged over the 50 test folds, the 95% interval uses the corrected resampled t-test (Nadeau & Bengio 2003, in the repeated-CV form of Bouckaert & Frank 2004). The variance is s² × (1/50 + n_test/n_train), with 49 degrees of freedom.
- Model-vs-model differences are computed fold by fold, and the same interval is applied to the differences.

**No separate hold-out set**
- With 768 rows, a fixed test set would be smaller and noisier than 50 repeated test folds.
- A final model fitted on all rows is used only to describe effects (odds ratios, curves). Its own performance is never reported.

## Models

All models are scikit-learn pipelines. "Impute" means median imputation with missing-value indicators, both learned from training rows.

| Model | Pipeline | Inner-CV grid |
|---|---|---|
| prevalence | always predicts the training positive rate | none |
| glucose_logit | glucose only: impute → logistic regression (no penalty) | none |
| logit | impute → standardize → logistic regression (L2) | C ∈ {0.01, 0.03, 0.1, 0.3, 1, 3} |
| spline_logit | impute → cubic splines on glucose, BMI and age (no-lab: BMI and age) → standardize → logistic regression (L2) | knots ∈ {3, 4, 5}, C ∈ {0.1, 1, 10} |
| boosting | HistGradientBoosting (handles missing values natively, no imputation) | max_depth ∈ {2, 3}, learning_rate ∈ {0.03, 0.1}, max_iter ∈ {100, 300}, min_samples_leaf ∈ {20, 40} |
| forest | impute → random forest, 300 trees | max_features ∈ {sqrt, 0.5}, min_samples_leaf ∈ {1, 5, 10} |
| svm | impute → standardize → RBF SVM with Platt probabilities | C ∈ {0.3, 1, 3}, gamma ∈ {scale, 0.03, 0.1} |

- **All seven models** are fitted on *full*.
- **On *no_lab*:** logit, spline_logit and boosting.
- **Not used:** TPOT and neural networks, because neither is warranted at n = 768. SMOTE and other resampling are also out, because they distort calibration; the threshold handles the trade-off between missed cases and false alarms.

## Metrics

**Per outer test fold**
- **Primary:** ROC-AUC and Brier score.
- **Secondary:** log loss, average precision (PR-AUC), and calibration intercept and slope. The slope comes from a logistic regression of the outcome on logit(p); the intercept is the same fit with the slope fixed at 1.
- **For comparison with 2020 only:** accuracy at a 0.5 cutoff.

## Comparisons and decision rules

**Planned comparisons, of AUC and Brier score**
1. Each *full* model vs glucose_logit (question 1).
2. Every pair among logit, spline_logit, boosting, forest and svm on *full* (10 pairs, question 3).
3. The preferred *no_lab* model vs the preferred *full* model (question 2).

**Decision rules**
- **Reporting:** all intervals are shown. For the 10 pairs, Holm-adjusted p-values are also reported.
- **"Better":** a model is called better than another only if the 95% interval of its AUC difference excludes 0.
- **Preferred model,** chosen within each feature set:
  - Candidates are the models not worse than the best one, by the rule above.
  - Among those, the simplest is chosen, in this order: logit, spline_logit, boosting, forest, svm.
  - It must also have a calibration-slope interval that contains 1.
  - If no candidate passes the slope condition, the most calibrated one is chosen.

**Recalibration**
- If a flexible model's calibration slope interval excludes 1, a sigmoid-recalibrated version is added as an extra row (calibrated in the inner CV).
- It's reported next to the original and never silently replaces it.

## Screening threshold

**How the threshold is chosen**
- **Target:** sensitivity ≥ 0.85. Missing a case costs more than a false alarm, because the follow-up is a cheap, safe blood test.
- **Where:** in each outer training set, using the inner-CV out-of-fold probabilities.
- **Which one:** the highest threshold that reaches the target sensitivity, so that specificity is as high as it can be.

**What's reported on the outer test folds**
- The sensitivity actually achieved (it may fall below 0.85, and that is reported), plus specificity, PPV, NPV, and tests per case found (1/PPV).
- PPV depends on the 35% positive rate in this sample, which reflects how the study selected people. It won't carry over to other populations.

**Decision curve**
- Net benefit = TP/n − FP/n × pₜ/(1 − pₜ), for threshold probabilities pₜ from 0.05 to 0.50 in steps of 0.01.
- It's computed from out-of-fold predictions in each repeat and averaged over the 10 repeats.
- The comparisons are "test everyone" and "test no one".

## Subgroups

- Age 21–29, 30–44, and 45 and over.
- **Reported for the preferred *full* model:** AUC, and observed vs predicted positive rate.
- **Interval:** 95% bootstrap, 2,000 resamples of people, on out-of-fold predictions averaged over repeats.
- These groups are small, and wide intervals are expected.

## Interpretation

**Odds ratios**
- From the logit pipeline fitted on all 768 rows, on *full*, with C fixed at the value chosen most often in the outer loop.
- Each is reported per meaningful unit:

  | Feature | Unit |
  |---|---|
  | Glucose | 20 mg/dl |
  | BMI | 5 kg/m² |
  | Age | 10 years |
  | Blood pressure | 10 mm Hg |
  | Pregnancies | 1 |
  | Pedigree | 0.25 |
  | Skin fold | 10 mm |
  | Insulin | 50 µU/ml |

- **Interval:** 95% bootstrap, 2,000 resamples. Each resample refits the whole pipeline, including imputation.

**Shapes**
- Spline curves for glucose, BMI and age, from spline_logit.
- Partial dependence from boosting, to check that the two models agree.

**Importance**
- Permutation importance on the outer test folds, measured as the drop in AUC, with 10 permutations.
- Permuted one feature at a time, and also in correlated groups: pregnancies + age, skin fold + BMI, and glucose + insulin.

**Wording:** associations in this sample, not causes.

## Robustness checks

These are run for the preferred *full* model and for boosting. Each reports AUC and Brier score with intervals:

1. Main analysis: median imputation with missing indicators.
2. Median imputation without missing indicators.
3. Iterative (model-based) imputation with indicators.
4. Complete cases only (392 rows).
5. Insulin and skin fold dropped.
6. The 3 rows with out-of-range values excluded.
7. Balanced class weights.

## Reproducibility

- Seeds are fixed everywhere (2026).
- The full analysis runs from one command and writes every number to `docs/results.md`.
- A test checks that two runs give identical results.
- CI runs a shortened version (2 repeats).

## Deviations

*No changes to the analysis so far.*

Implementation note (not a change): scikit-learn 1.10 replaced logistic regression's `C` with `alpha = 1 / C`. The planned C grids are used as written, converted to alpha in code.

Implementation note (not a change): glucose_logit standardizes glucose before the unpenalized fit. This only improves numerical conditioning; an unpenalized fit gives the same predictions either way.

Implementation note (not a change): the inner out-of-fold probabilities used for the threshold come from the same inner folds that chose the hyperparameters, so they are very slightly optimistic. With grids this small the effect is negligible; the threshold's real performance is always measured on the outer test folds.

Implementation notes on the decision rules (not changes; they resolve details the plan left open):
- "Flexible models" for the recalibration check means every model beyond plain logistic regression: spline_logit, boosting, forest and svm.
- "Not worse than the best" uses each pair's unadjusted 95% interval, as the rule states. Holm-adjusted p-values are reported for the 10 pairs but don't enter the rule.
- "Most calibrated" (the fallback) means the mean calibration slope closest to 1.
- A tie in mean AUC goes to the simpler model.
- The prevalence model is included in the comparison with glucose alone, as a floor.

Extras beyond the plan, reported but not used in any decision:
- Glucose alone is screened and given a decision curve alongside the two preferred models, as a reference point.
- Reliability curves are drawn for every model, not only the preferred ones.
- The chosen screening threshold is itself summarized with a corrected interval.

Implementation notes on screening and subgroups:
- Tests per case is the mean of each fold's 1/PPV (1.79 here; 1/mean PPV is 1.785).
- Subgroup AUCs use each person's out-of-fold prediction averaged over the 10 repeats, as planned. The average acts as a small ensemble, so these AUCs run about 0.002–0.004 above the per-repeat mean; the observed-minus-predicted gap is unaffected. The bootstrap treats the predictions as fixed, so it leaves out refitting variation (small here: SD 0.002–0.005 across repeats).
- An AUC resample with only one outcome class is skipped; the number of usable resamples is recorded, and the run stops if more than 5% are lost.

Implementation notes on interpretation and robustness:
- The odds ratios use C = 0.1 (alpha = 10), chosen in 46 of 50 outer folds; it is the third-strongest of the six penalties in the grid. The odds ratios are therefore shrunk somewhat toward 1: they describe the model as used, not unpenalized estimates. Their bootstrap intervals show how much that penalized estimate varies; they are not confidence intervals for a true odds ratio.
- Missing-value indicators are reported as odds ratios for "value missing", with the number of missing rows. Glucose and BMI are missing in only 5 and 11 rows; their indicator odds ratios are uninformative and are left out of the charts and README (kept in the saved table).
- When several hyperparameter combinations were chosen equally often, the first in the grid's own order is used (for C: the stronger penalty).
- Shapes: for spline_logit, the curve is its centred log-odds term for each feature (the "spline curve"; additive, so unaffected by correlated features). Boosting is shown the same way, for comparison: partial dependence (average prediction with the feature set to each value, from the 2.5th to the 97.5th percentile) on the centred log-odds scale. Risk-scale partial dependence for both is saved too. Partial dependence mixes in correlated features (age with pregnancies, r = 0.54) and, for boosting, may extrapolate to unusual combinations. The curves have no uncertainty bands; the plan didn't ask for them.
- Permutation importance is computed for the preferred full model. Each split is refitted with the settings its own inner loop chose, and a group is permuted together so the pair keeps its internal relation.
- Robustness variants skip the inner out-of-fold predictions (no threshold is set for them). The two imputation variants don't apply to boosting, which handles missing values itself. Complete-case and in-range variants use different rows and so different splits; they get their own intervals but no paired difference with the main analysis.
- The out-of-range variant drops 3 rows: one blood pressure of 24 and skin folds of 63 and 99.
- Iterative imputation uses scikit-learn's IterativeImputer (Bayesian ridge, up to 25 rounds, no negative values), fitted inside each training set.
- Balanced class weights don't change the ranking (AUC) but inflate predicted risks, so the Brier score gets worse by design; that is not a lack of robustness.
