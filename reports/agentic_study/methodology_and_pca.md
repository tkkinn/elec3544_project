# Methodology and PCA experiment (course-grounded)

Compiled 2026-11-10. Course reference: **ELEC3544 Data Science with Foundation
Models (Section 1A, 2026)** — L2 (linear algebra / PCA), L3 (statistics),
L4 (data applications & professional data wrangling), L5 (regression),
L6 (classification). Project proposal: predict output token length from
pre-run features; log-transformed target; original-scale metrics; aggregate
workload error; naive per-task-type median baseline; no target leakage.

## 1. Course-material mapping

| Course element | How it is used here |
|---|---|
| L2 — PCA / linear algebra | Standardise the feature matrix, fit PCA, scree/explained variance, 2-D projection coloured by outcome and length; PCA(95%) variants of every model |
| L3 — statistics | Distributions and correlations (EDA), bootstrap confidence intervals for MAE and AUC |
| L4 — data wrangling / EDA | Build the modeling table from the bench-eval database, feature inventory, leakage audit, per-benchmark EDA |
| L5 — regression | Linear, Ridge, Lasso, decision tree, random forest, gradient boosting on log1p tokens; train/test split, RMSE/R²/MAPE, residual diagnostics, overfitting checks |
| L6 — classification | Logistic regression (imbalanced), random forest, gradient boosting; confusion matrix, precision/recall/F1, ROC/AUC, PR-AUC, threshold tuning, isotonic calibration |
| Proposal | Pre-run features only; heavy-tailed target modelled in log space; metrics on the original token scale; aggregate workload error; per-task-type median baseline |

## 2. End-to-end methodology

**Step 1 — problem definition.** Two targets: (a) total generated tokens per
run (cost proxy), (b) run failure (pass/fail). Predictors must be observable
before the run starts.

**Step 2 — data assembly and leakage audit.** Join runs, tasks, benchmarks,
grades and first-turn request data from the bench-eval v2 database into one
modeling table (5,692 runs). Exclude post-run fields (steps, request count,
latency, wall time, censoring flag, response length) from the feature matrix;
they are used only for explanatory analysis.

**Step 3 — EDA (L4).** Target distribution (heavy tail: median 1,310 tokens,
90th percentile 6,893, max ~1.9M), failure rate by benchmark (0–100%),
feature correlations, censoring by configuration.

**Step 4 — feature engineering.** Prompt statistics (length, code, digits,
questions, bullets, language mix), instruction-complexity counts, task
metadata (difficulty/level, number of APIs/apps, link/evaluation counts,
answer length, category/domain), agent configuration (step budget, max tokens,
prompt sizes), and a TF-IDF→SVD text representation.

**Step 5 — dimensionality reduction (L2).** Standardise the full feature matrix
and fit PCA; report the scree curve and the 2-D projection; run every model
family both with PCA(95%) and without PCA on identical splits and seeds.

**Step 6 — modelling (L5/L6).**
- Regression: linear, RidgeCV, LassoCV, decision tree, random forest,
  HistGradientBoosting with a pinball(q=0.5) loss on log1p(tokens) — i.e. the
  previous repo's v1/v2 family.
- Classification: logistic regression (balanced), random forest (balanced),
  HistGradientBoosting; CV-tuned thresholds; isotonic calibration.

**Step 7 — evaluation protocol.** 80/20 holdout with a fixed seed, 5-fold CV on
the training portion, metrics on the original token scale (MAE, RMSE, R²,
MAPE, median APE, aggregate workload error), ROC/AUC, PR-AUC, precision/recall/
F1, Brier score, bootstrap 95% confidence intervals, residual and calibration
diagnostics, and leave-one-benchmark-out (LOBO) generalization.

**Step 8 — iterations.** 1: baselines + model family. 2: metadata/text
features, calibration, LOBO. 3: no-benchmark-identity generalization and error
analysis. 4 (this document): PCA and course-material dimensionality reduction.

## 3. PCA experiment (iteration 4) — results

Protocol: identical splits/seeds to iteration 2; PCA fitted on training data
only; 95% variance target.

**PCA diagnostics:** the 199-feature matrix needs **117 components** to reach
95% of variance; PC1 explains 8.0% and PC2 3.4% — the variance is spread out,
with no dominant low-dimensional structure. The 2-D projection shows failed
runs clustered in a region of PC space, but passed and failed runs overlap
heavily, so PCA alone is not a clean separator.

**Regression (holdout, non-censored runs, 95% bootstrap CI for MAE):**

| model | MAE | 95% CI | MAPE | MedAPE | R² | aggregate error |
|---|---|---|---|---|---|---|
| no-PCA + RF | **1,005** | [867, 1,145] | 46.9% | 35.0% | 0.42 | 16.6% |
| no-PCA + HGB | 1,027 | [892, 1,166] | 46.9% | 34.0% | 0.38 | 23.1% |
| PCA95 + RF | 1,039 | [899, 1,178] | 47.3% | 35.1% | 0.37 | 17.5% |
| PCA95 + HGB | 1,043 | [902, 1,188] | 47.1% | 34.5% | 0.36 | 22.4% |
| PCA95 + lasso | 1,120 | [976, 1,268] | 56.8% | 39.5% | 0.33 | 19.8% |
| PCA95 + ridge | 1,122 | [977, 1,270] | 57.0% | 39.8% | 0.33 | 19.9% |
| PCA95 + linear | 1,126 | [982, 1,270] | 57.0% | 39.6% | 0.33 | 18.8% |

**Classification (holdout, 95% bootstrap CI for AUC):**

| model | AUC | 95% CI | PR-AUC | accuracy | F1 | Brier |
|---|---|---|---|---|---|---|
| no-PCA + HGB | **0.864** | [0.842, 0.883] | 0.899 | 0.782 | 0.812 | 0.153 |
| PCA95 + HGB | 0.831 | [0.806, 0.854] | 0.874 | 0.764 | 0.797 | 0.171 |
| PCA95 + RF | 0.829 | [0.803, 0.849] | 0.873 | 0.753 | 0.784 | 0.168 |
| PCA95 + logistic | 0.776 | [0.747, 0.801] | 0.841 | 0.697 | 0.719 | 0.194 |

**Interpretation.**
- PCA does **not** help and slightly hurts: +3.3% MAE for RF, +1.5% for HGB,
  −0.033 AUC for the failure model. The variance is spread across 117
  components, so PCA discards small-variance directions that carry
  benchmark-specific signal (one-hot benchmark and metadata indicators have
  low variance but high predictive value).
- Linear/Ridge/Lasso on PCA are much worse (~1,120 MAE) than tree ensembles
  (~1,005–1,043): nonlinear benchmark×configuration interactions matter, as L5
  predicts for tree models.
- This reproduces the previous repository's finding exactly: its v1 used
  PCA(95%) + Ridge/RF/HGB, and v2 dropped PCA ("PCA costs accuracy; the
  encoded matrix is kept as-is"). The same conclusion holds on the agentic
  corpus.
- PCA remains useful as a **diagnostic and visualization** tool (scree,
  2-D projection), not as an accuracy-improving modelling step.

## 4. Relation to the previous method (repo v1–v9)

The previous repository's progression was: v1 PCA(95%) + Ridge/RF/HGB on a
goose chat corpus → v2 quantile HGB without PCA → v3–v8 logprob/self-estimate/
difficulty/probe/embedding features → v9 repeated-run reliability. This study
transfers that pipeline to real agentic traces, adds the classification task
(failure prediction, L6), and adds calibration, bootstrap CIs, and
leave-one-benchmark-out generalization tests. The PCA experiment (iteration 4)
confirms the repo's v2 decision on the new corpus: keep the full feature
matrix and use tree ensembles; use PCA only for diagnostics.

## 5. Recommendations

1. Use the no-PCA tree ensemble (RF/HGB) for both cost and failure prediction;
   keep PCA for exploratory visualization and variance diagnostics.
2. If a compact deployment model is needed, prefer supervised selection
   (permutation importance or Lasso) over unsupervised PCA — the predictive
   signal is not concentrated in the top principal components.
3. Report bootstrap intervals with every headline metric (the MAE CI is wide,
   ~[867, 1,145]; the AUC CI is tight, ~[0.842, 0.883]).
4. Recalibrate per benchmark before deploying to a new benchmark family.

## 6. Reproduction

Script: `tools/agentic_study_iter4_pca.py`; outputs:
`reports/agentic_study/iteration4/` (CSVs + figures
`01_pca_variance.png`, `02_pca_projection.png`,
`03_regression_pca_vs_nopca.png`, `04_classification_pca_vs_nopca.png`).
