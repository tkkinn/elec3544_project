# Predicting agentic run cost and failure — course-grounded study (iterations 1–3)

Compiled 2026-11-10. Course reference: **ELEC3544 Data Science with Foundation
Models (Section 1A, 2026)** — L4 (data applications & professional data
wrangling), L5 (regression: train/test split, RMSE/R², residual analysis,
Ridge/Lasso, overfitting detection), L6 (classification: class imbalance,
logistic regression, confusion matrix, precision/recall, ROC/AUC, calibration).
Project proposal: predict output token length from pre-run features for cost
estimation; log-transformed target, metrics on the original token scale,
aggregate-workload error, naive per-task-type median baseline, no target
leakage.

Data: bench-eval v2 agent-trace corpus (5,692 graded runs, 20 benchmarks,
58.4% failure rate). All predictors are **pre-run** (benchmark identity, task
text, task metadata, agent configuration). Post-run fields (steps, request
count, latency, wall time, censoring flag, response length) are excluded from
the feature matrix and used only for explanatory analysis — the proposal calls
post-hoc features a fatal leakage risk.

## 1. Executive summary — what is actually meaningful

**Cost (token-output) prediction works for budgeting within known benchmarks.**
The best in-distribution model reaches MAE **1,027 tokens** (13% better than
the naive per-task-type median baseline, 1,185) and median APE **34%**; with an
aggregate calibration factor the total-workload estimate is within **3.9%** of
the true total (vs 23.3% for the baseline). That is directly usable for
pre-run budget planning.

**Failure prediction works as a triage filter within known benchmarks.** The
best in-distribution classifier reaches ROC-AUC **0.864**, PR-AUC 0.899, and
F1 0.812; at a CV-tuned threshold it catches **86%** of failing runs at **79%**
precision, and after isotonic calibration **92%** at 73% precision. A majority
baseline shows F1 0.737 with AUC 0.500 — the L6 lesson that accuracy/F1 alone
is misleading under imbalance.

**The models do not transfer to unseen benchmark families.** Leave-one-
benchmark-out: regression median MAPE **87%** (vs 47% in-distribution);
failure median AUC **0.512** (chance). Removing benchmark identity improves
failure transfer only to **0.579** and makes regression slightly worse
(90.6%). The power comes largely from benchmark-specific priors.

**A weak but real risk signal exists:** predicted token length correlates with
failure (Spearman 0.122, p=3.7e-5), and the top predicted-length quintile has
a **75.4%** failure rate vs 48.5–57.7% for lower quintiles — the cost model can
also flag likely failures.

## 2. Data and protocol (L4/L5/L6)

- Modeling table: 5,692 runs (one rollout per task), 20 benchmarks, 58.4%
  failed. Regression uses the 5,442 non-censored runs (250 runs hit a turn cap
  and are censored observations; the earlier pipeline dropped them for the same
  reason).
- Features: benchmark identity, tier, max-tokens configuration, max step
  budget, first-turn prompt tokens, system/user prompt character counts, tool
  schema size, instruction text statistics (length, code, digits, questions,
  bullets, language mix), instruction-complexity counts, task metadata
  (difficulty/level, number of APIs/apps, links/evaluation items, answer
  length, category/domain), and TF-IDF→SVD text features.
- Leakage audit: steps, request_count, latency, wall_s, any_length, response
  text length are excluded from predictors. Task metadata (including the gold
  answer length) is known before the run and is legitimate.
- Protocol: 80/20 holdout with fixed seed; 5-fold CV on the training portion for
  model comparison and threshold selection (L5/L6); metrics on the original
  token scale; residual and calibration diagnostics.

## 3. Iteration 1 — baselines and the course model family

**Regression (holdout, n=1,089):**

| model | MAE | RMSE | R² | MAPE | MedAPE | aggregate ratio | aggregate error |
|---|---|---|---|---|---|---|---|
| random forest | 1,076.6 | 2,454.3 | 0.408 | 56.9% | 37.7% | 0.85 | 15.2% |
| gradient boosting | 1,106.5 | 2,586.0 | 0.343 | 53.5% | 36.9% | 0.80 | 19.6% |
| lasso / ridge / linear (log target) | 1,153–1,157 | 2,610–2,616 | 0.33 | 60.4% | 41.5% | 0.81 | 18.7–18.9% |
| baseline: per-task-type median | 1,185.2 | 2,660.9 | 0.304 | 68.4% | 43.0% | 0.77 | 23.3% |
| baseline: global median | 1,682.6 | 3,376.8 | −0.121 | 100.4% | 65.2% | 0.52 | 47.8% |

**Classification (holdout, n=1,137):**

| model | accuracy | precision | recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|
| random forest | 0.675 | 0.758 | 0.652 | 0.701 | 0.756 | 0.827 | 0.200 |
| gradient boosting | 0.667 | 0.707 | 0.733 | 0.720 | 0.751 | 0.821 | 0.203 |
| decision tree | 0.656 | 0.757 | 0.605 | 0.673 | 0.728 | 0.781 | 0.217 |
| logistic regression | 0.664 | 0.748 | 0.640 | 0.690 | 0.724 | 0.802 | 0.212 |
| baseline: benchmark prior | 0.652 | 0.681 | 0.759 | 0.718 | 0.705 | 0.767 | 0.209 |
| baseline: majority class | 0.584 | 0.584 | 1.000 | 0.737 | 0.500 | 0.584 | 0.243 |

Feature importance (permutation, regression): **max_steps 0.49**, then
instruction word count 0.056, benchmark 0.025, uppercase/commas/unique-word
ratio. In-distribution per-benchmark failure AUC ranged 0.37 (bfcl) to 0.83
(dsbench) — within-benchmark discrimination is inconsistent.

Tuned threshold (CV 0.27): recall 92.5%, precision 64.4%, F1 0.759.

## 4. Iteration 2 — feature engineering, calibration, generalization

**Regression (holdout):**

| model | MAE | RMSE | R² | MAPE | MedAPE | aggregate ratio | aggregate error |
|---|---|---|---|---|---|---|---|
| HGB structural + text/meta | **1,027.3** | 2,519.7 | 0.376 | **46.9%** | 34.0% | 0.77 | 23.1% |
| HGB structural (bench+config) | 1,129.4 | 2,607.6 | 0.332 | 56.2% | 39.6% | 0.79 | 20.9% |
| HGB + aggregate calibration | 1,161.9 | 2,405.6 | 0.431 | 72.1% | 48.7% | **1.04** | **3.9%** |
| baseline: per-task-type median | 1,185.2 | 2,660.9 | 0.304 | 68.4% | 43.0% | 0.77 | 23.3% |

**Classification (holdout):**

| model | accuracy | precision | recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|
| HGB structural + text/meta | 0.782 | 0.819 | 0.804 | 0.812 | **0.864** | 0.899 | 0.153 |
| HGB + text/meta @ CV-threshold | 0.782 | 0.787 | 0.860 | **0.822** | 0.864 | 0.899 | 0.153 |
| HGB + text/meta + isotonic | 0.753 | 0.729 | **0.919** | 0.813 | 0.863 | 0.891 | **0.147** |
| HGB structural (bench+config) | 0.654 | 0.691 | 0.738 | 0.714 | 0.726 | 0.805 | 0.210 |
| baseline: benchmark prior | 0.652 | 0.681 | 0.759 | 0.718 | 0.705 | 0.767 | 0.209 |

Text/meta features add **+0.14 AUC** over the benchmark prior and reduce
regression MAPE by 9 percentage points over structural-only. Calibration is
over-confident in the mid range (predicted 0.75 vs observed 0.52) and
under-confident at the extremes; isotonic calibration fixes Brier to 0.147 but
costs precision.

**Generalization (leave-one-benchmark-out):** regression median MAE 1,673 /
MAPE 87.3% (worst: tau2 MAPE 1,151%, mind2web 685%, bfcl 382%); failure median
AUC 0.512 (best locomo 0.744, dsbench 0.720; worst corebench 0.114, tau2 0.387).

## 5. Iteration 3 — generalization without benchmark identity, error analysis

- In-distribution without benchmark identity: failure AUC **0.854** (vs 0.864
  with bench) — the text/meta signal is not merely a benchmark proxy.
- LOBO without benchmark identity: failure median AUC **0.579** (vs 0.512 with
  bench) — modest improvement in transfer, still far from in-distribution.
- LOBO regression without bench: median MAPE **90.6%** (vs 87.3%) — benchmark
  identity helps rather than hurts the regression prior.
- Residual diagnostics: systematic **under-prediction** in every predicted
  bucket (predicted/actual ratio 0.68–0.85), worst for the shortest bucket —
  the heavy tail is under-weighted, as the proposal warned.
- Failure risk vs predicted length: Spearman **0.122** (p=3.7e-5); failure rate
  by predicted-length quintile: 54.8%, 57.7%, 48.5%, 55.5%, **75.4%**.

## 6. What is meaningful, and what is not

**Meaningful (deployable within known benchmarks):**
1. Pre-run cost estimation: per-run MAE ~1,027 tokens (MAPE 47%, median APE
   34%), 13% better than the naive per-task-type median; aggregate workload
   error 3.9% after calibration.
2. Failure triage: AUC 0.864, PR-AUC 0.899; tuned-threshold recall 86–92% at
   73–79% precision — usable for flagging risky runs for review.
3. Method finding (course-relevant): explicit task metadata and instruction
   text carry real signal (+0.14 AUC); majority-class baselines look good on
   accuracy/F1 but are useless on AUC (L6); implicit "difficulty" proxies are
   weaker than directly asking for difficulty/level metadata.
4. Risk coupling: predicted cost is weakly but significantly associated with
   failure risk; the most expensive predicted quintile is also the riskiest.

**Not meaningful (yet):**
1. Cross-benchmark generalization: failure AUC ~0.51–0.58 and regression MAPE
   ~87–91% on unseen benchmarks — do not deploy to a new benchmark family
   without recalibration.
2. Absolute per-run precision is coarse (MAPE ~47%); the point estimate is a
   planning aid, not a quote.
3. The 250 censored runs are excluded from regression; true long-run costs are
   therefore under-represented (the earlier trace-length analysis showed runs
   up to 1.86M tokens).
4. One rollout per task: no label-noise/reliability estimate (the v9 question).

## 7. Recommendations

1. **Budgeting:** use the calibrated aggregate model (3.9% workload error) for
   cost planning; use per-run point estimates only as order-of-magnitude
   guidance, and prefer quantile intervals (P10–P90) for risk-aware budgets.
2. **Triage:** deploy the failure classifier per benchmark with a CV-tuned
   threshold; recalibrate on a held-out slice of each benchmark before use.
3. **New benchmarks:** train a benchmark-specific model (or recalibrate the
   global model) — the global model does not transfer reliably.
4. **Data:** collect multiple rollouts per task (e.g., seed ROLLOUTS>1) to
   estimate label noise and enable censoring-aware targets; keep post-hoc
   fields out of predictors.
5. **Next modeling iteration:** quantile regression for prediction intervals,
   per-benchmark hierarchical models, and a combined cost×risk decision rule.

## 8. Reproduction

Scripts (in `tools/`): `build_modeling_table.py`, `agentic_study_iter1.py`,
`agentic_study_iter2.py`, `agentic_study_iter3.py`,
`agentic_study_iter3b.py`. Outputs under `reports/agentic_study/`
(iteration1/, iteration2/, iteration3/ CSVs and figures).
