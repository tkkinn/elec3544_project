# Predicting Agentic Output Token Length Before Execution

**Group 27** · YUAN XUSHI (3036457302) · Tam Kin Ming (3036418423)

ELEC3544 Data Science with Foundation Models, Department of Electrical and Electronic Engineering, The University of Hong Kong

## Abstract

Agentic language-model runs are billed and waited on by output tokens, but the number of tokens a run will generate is unknown until it finishes. We study how far that quantity can be predicted from *strictly pre-execution* information: prompt text, request configuration and declared tool schemas. Across four corpora (two synthetic suites run on Qwen3-1.7B and on MiMo-V2.6-Flash, plus 5,692 bench-eval agent traces from Qwen3.6-35B-A3B) we find that a gradient-boosted quantile model on log-transformed targets reaches a five-fold out-of-fold median absolute percentage error of **38–40%** under the baseline feature set and **33–34%** once pre-answer signals are added (measured on D1–D3; D0 was not re-run in this branch), and predicts 70.7–80.2% of runs within a factor of two, while raw token MAE ranges from 224 to 1,101 across the four best versions. Critically, the *relative* accuracy is essentially identical across a 1.7B and a 35B model even though their targets differ by 2.3×, and the same prompt's realised length correlates only ρ = 0.297 across models. Neither richer regressors (MLP, mixture density, SVR, KNN, hidden-state embeddings) nor target re-scaling improves on this, whereas adding *new pre-answer information* — a 16-token model probe or a constrained self-estimated length bucket — reduces error by 6.1–8.2% with confidence intervals excluding zero, and estimating from a 64-character generation prefix reduces MAE by 67 tokens. We extend the study from regression to run-failure prediction (ROC-AUC 0.867 in distribution, 0.725 on unseen benchmarks) and use a quality-diversity evolutionary search over modelling pipelines, which finds a design that Pareto-dominates every hand-built version on all four headline criteria. We conclude that the binding constraint is informational, not algorithmic.

## 1 Introduction

### 1.1 Problem statement and motivation

Large language models have moved from chatbots into autonomous agents that draft documents, resolve tickets and write code. Yet each agentic run is a black box with a meter attached. Identical prompts and tool configurations can differ substantially in token spend across runs, and multi-step reasoning loops frequently inflate usage without improving accuracy (Smékal, 2026; Zhou et al., 2026).

The unpredictability is costly in two ways. Operationally, users must stay attached to a streaming output for an unknown duration — delays beyond the roughly 10-second attention threshold break cognitive flow (Nielsen, 1993), while switching tasks costs over 23 minutes of refocusing on average (Mark et al., 2008); as a result developers spend substantial time passively waiting (Mozannar et al., 2024). Financially, output tokens, although a small fraction of total volume, can dominate API spend in complex workflows (Smékal, 2026).

### 1.2 Task definition and success criteria

We predict the aggregate number of completion tokens a single agentic run will emit, summed over all assistant turns, reasoning blocks and tool-call arguments, **using only information observable before the first model call**.

Success criteria, fixed before the experiments:

- Median absolute percentage error (MedAPE) at or below 40% on held-out runs.
- At least 70% of runs predicted within a factor of two.
- A calibrated upper quantile — predicted P90 cell reference — with empirical coverage within ±5 percentage points of nominal.
- No post-execution feature may enter the model; all evaluation is out-of-fold.

### 1.3 Related work and contribution

Two families of prior work exist. Post-hoc telemetry — step counts, KV-cache hit rates, time-to-first-token (Kwon et al., 2023; Agrawal et al., 2024) — cannot inform a decision made *before* the run. Neural proxies — BERT-style predictors in SSJF scheduling (Qiu et al., 2024), LLM-based length estimators (Zheng et al., 2023), hidden-state probes (Xie et al., 2026) — require either internal model access or GPU inference. On tabular metadata, regularised linear models and gradient-boosted trees match or beat neural networks while allowing sub-millisecond CPU inference and explicit feature attribution (Grinsztajn et al., 2022). Prior studies also frequently conflate post-run analysis with pre-run prediction, which introduces target leakage (Kapoor & Narayanan, 2023).

Our contributions:

1. **A leakage-free, zero-overhead pipeline** that uses only static pre-invocation metadata and runs on CPU without access to model weights.
2. **A three-corpus evaluation** of the same feature set and the same learner across a 1.7B dense model, a 1.7B-class API model and a 35B mixture-of-experts model, including one prompt-paired corpus that isolates model identity from task identity.
3. **An explicit decomposition of the residual** into (a) what a better regressor could remove, (b) what new pre-answer information can remove, and (c) what only the generation itself can reveal — measured rather than asserted.

## 2 Data and preprocessing

### 2.1 Corpora

Three model-specific agent-trace corpora were used. Tasks, tool schema, harness and decoding settings were held constant within each corpus; only the generator model differs between D1 and D2, and D1/D2 share prompt IDs.

| Corpus | Generator | Runs | Cleaned | Target mean | Target median | Target p90 | Task types |
|---|---|---:|---:|---:|---:|---:|---:|
| D0 | Qwen3-1.7B (dense), mixed thinking | 5,400 | 5,333 | 459 | 189 | 1,203 | 13 |
| D1 | Qwen3-1.7B (dense), all-thinking | 5,400 | 5,260 | 1,020 | 675 | 2,270 | 13 |
| D2 | MiMo-V2.6-Flash | 5,400 | 5,370 | 1,728 | 848 | 4,512 | 13 |
| D3 | Qwen3.6-35B-A3B (MoE) | 5,692 | 5,442 | 2,368 | 1,221 | 4,762 | 19 benchmarks |

D0 and D1 were generated by `tools/gen_data.py` and driven through the Goose CLI against a logging proxy; D0 mixes thinking-off (2,731 runs) and thinking-on (2,602 runs) while D1 and D2 hold thinking on. D2 replays the same 5,400 prompts as D1 against a different model, which yields 5,239 prompt-paired runs. D3 is a bench-eval v2 agent-trace corpus (19 open-source agentic benchmarks plus a four-task smoke test) imported from the project's `main` branch. D3 averages 10.6 model calls per run (median 7, maximum 56) over 65,454 LLM calls, with a graded failure rate of 58.4%.

### 2.2 Cleaning and de-censoring

The cleaning funnel is identical for all four corpora: deduplicate by run ID, replace any observation stopped by its configured completion cap with the value from an uncapped re-run where one exists, drop observations still censored afterwards, then drop targets below two tokens. D0 lost 67 runs, D1 140, D2 28 and D3 250 (4.4%). Treating a capped run as a complete length would have biased every corpus downwards — in D1, 50.6% of the initial runs hit their cap.

### 2.3 Features

All features are computed from the request, never from the response: prompt character/word statistics, code-fence and table indicators, list and numeric density, language mix, system-prompt style and length, tool-schema size, turn budget, and the sampling configuration (temperature, top-p, penalties, thinking mode). Tokenizer-dependent counts are excluded from the cross-model feature set so that results remain comparable across models with different tokenizers. The v2 matrix has **48 raw fields** (10 categorical, 38 numeric); one-hot encoding expands the categoricals to **83 columns** on D1 and D2 and 69 on D3, whose level set is coarser after the rare-level merge. This is deliberately modest — roughly 90 runs per encoded column on D1 — because we prioritise stability over capacity. Appendix B lists every field.

### 2.4 Limitations and biases

D1 and D2 use synthetic tasks across 13 task types rather than a public benchmark, so their absolute error is not directly comparable to D3. D3 is skewed toward memory and retrieval benchmarks, contains one rollout per task, and uses model-specific tokenizers. Raw token counts are therefore comparable only within a corpus; log-scale metrics are used for cross-corpus statements.

## 3 Methodology

### 3.1 Pipeline

Pre-execution metadata is parsed into a tabular feature matrix, passed to a quantile regressor fitted on the log-transformed target, and retransformed before evaluation. Every artefact — features, folds, hyper-parameters — is fixed before the target encoding is touched.

### 3.2 Learners

We compare seven learners on identical folds: ordinary least squares; ridge and lasso; random forest; histogram gradient boosting with squared error; histogram gradient boosting with the pinball loss at q = 0.5; and, in the capacity test, a multi-layer perceptron regressor, a mixture-density network (k = 3), k-nearest neighbours and an RBF support-vector regressor.

### 3.3 Quantile regression and retransformation

Output lengths are heavy-tailed (D1: median 675, maximum 9,418 tokens). Fitting in log space with the pinball loss at q = 0.5 estimates the conditional median rather than the conditional mean, which is the correct loss for absolute-error and for cost planning. Predictions are retransformed with `expm1`; no smearing correction is applied because the median is invariant under the monotone transformation, which we verified against a Duan-style smearing estimator (Duan, 1983).

### 3.4 Calibration, gating and bands

Three extensions were tested. First, conformalised quantile regression (CQR) recalibrates the predicted interval on a held-out half of the out-of-fold predictions. Second, a binary gate predicts whether a run will be shorter than 100 tokens and switches to a specialised regressor when confident. Third, a four-band model predicts the probability of 2–32, 33–128, 129–512 and >512 tokens and returns the within-band median when the top probability exceeds a threshold fixed in advance.

### 3.5 Pre-answer probes and generation-time prefixes

To test whether the ceiling is informational, we add signals that are still available *before* the answer but were not in the base matrix: a 16-token sampled continuation of the real request (which branch the turn commits to), a constrained 1–5 difficulty rating, a constrained 1–5 answer-length bucket, and prompt log-probability statistics. Separately, an offline replay extracts features from the first N characters of the already-generated response and predicts the final length, which measures how much of the target is decided *during* generation.

### 3.6 Evaluation protocol

All headline numbers are five-fold out-of-fold (OOF) predictions with a fixed seed, so no row is scored by a model that saw it. Comparisons between feature sets use paired bootstrap confidence intervals over the same rows. Cross-model comparisons additionally use a locked 20% holdout that is touched once, after model selection inside the training split.

## 4 Results

### 4.1 Headline accuracy

Table 4.1 reports the headline accuracy twice. The first block is **v8** — probe plus model-judged difficulty plus graded length self-estimate, the best method of Section 4.2 — on the two corpora where it can be computed. The second block is the **v2** configuration, the only method that exists on all three corpora and therefore the one that carries the cross-generator comparison: histogram gradient boosting with the pinball loss at q = 0.5 on log1p targets, fitted on 48 raw fields (one-hot expanded to 83 columns on D1 and D2, 69 on D3), scored as five-fold out-of-fold predictions with seed 42. Within each block the only thing that differs between rows is **which model generated the text** whose length is being predicted, so the v2 block compares *generators under a fixed method*. D2 has no v8 line at all: its probe and difficulty fields have 0% coverage, and the projection discussed in Section 4.2 is a MAE estimate with no companion metric, which is too thin to put in a nine-column table.

| Method | Corpus | n | y median | MAE | MedAE | logMAE | ±2× | R²(log) | ρ | MedAPE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **v8** | D1 Qwen-1.7B | 5,260 | 675 | **473.0** | **247.5** | **0.551** | **76.9%** | **0.463** | **0.669** | **33.0%** |
| **v8** | D3 Qwen-35B | 5,442 | 1,221 | **1,102.2** | **377.7** | **0.437** | **80.0%** | **0.673** | **0.808** | **33.8%** |
| v2 | D1 Qwen-1.7B | 5,260 | 675 | 502.5 | 276.7 | 0.639 | 71.5% | 0.342 | 0.627 | 38.3% |
| v2 | D2 MiMo | 5,370 | 848 | 885.4 | 330.4 | 0.542 | 70.7% | 0.582 | 0.764 | 39.7% |
| v2 | D3 Qwen-35B | 5,442 | 1,221 | 1,166.6 | 436.8 | 0.501 | 74.9% | 0.576 | 0.743 | 37.9% |

`y median` is the median realised length in tokens, `±2×` the share of runs predicted within a factor of two, and `ρ` the Spearman correlation between predicted and realised length. MAE and MedAE are in tokens; logMAE, ±2×, ρ and MedAPE are scale-free. Generators: D1 = Qwen3-1.7B, D2 = MiMo-V2.6-Flash, D3 = Qwen3.6-35B-A3B. Bold marks the v8 block, which is the better method on both corpora where it exists, not a claim about D2. The D3 v8 row is the local re-run; the project's main-branch pipeline reports 1,100.9 for the same configuration, the 0.1% gap being a scikit-learn build difference (Section 4.6).

The same table is reproduced as a standalone figure at `reports/figs_three_model/05_headline_accuracy.png`, where these notes are printed beneath it for use outside the document. One caveat belongs to the table rather than to the caption: a synthetic fixture (`tools/make_simulated_v8_features.py`, seed 42) exercises the D2 v8 code path end to end, and it produces no number in this table, in any other table, or in any figure of this report.

Two readings decide how the table should be used. First, **MAE is not a cross-corpus statistic**. The target median runs from 675 tokens on D1 to 1,221 on D3 — a 1.8× spread — so D3's 1,166.6 tokens are in fact the *smallest* relative error of the three. Reading the MAE column as a ranking of generators confuses the unit of measurement with the quantity being measured.

Second, the scale-free columns barely move. Across a 1.7B dense model (D1), a frontier-class API model (D2) and a 35B mixture-of-experts model (D3), MedAPE stays within 37.9–39.7% under v2, the ±2× rate within 70.7–74.9%, and logMAE within 0.501–0.639; on the two corpora where v8 exists the same comparison gives MedAPE 33.0–33.8%, ±2× 76.9–80.0% and logMAE 0.437–0.551. Adding the pre-answer signals therefore moves the whole scale-free profile down by four to six points of MedAPE without making the profile depend on which generator wrote the text. An 1.8× change in what the model writes produces a change of less than two percentage points in how well that length can be anticipated. If predictability were governed by the generator's internal capability we would not expect this invariance; if it is governed by how much a request reveals about the length it will provoke, the invariance is the expected outcome, and Section 5 tests that reading directly.

![Predicted versus realised output length for the three corpora, same v2 predictor and the same five-fold OOF split as Table 4.1. Left: every run, coloured by corpus, with the ±2× tolerance band shaded. Right: realised median per predicted decile. The three calibration curves coincide, so the corpora differ in scale, not in how well centred the predictions are.](reports/figs_three_model/01_pred_vs_actual.png)

### 4.2 The best method per corpus

Nine versions exist as runnable code (Appendix C lists all of them with what each one changes), but they are **not all evaluated on every corpus**. Coverage: D1 now carries reports for v1–v6, v9 and — added for this report — v7/v8; D2 for v1, v2, v5 and v6; D3 for v1 and v2 re-run locally plus the v7/v8 results published by the project's own pipeline; D0 exists only on that pipeline. Table 4.2 names the best method on each corpus together with where its number comes from, so that the choice is auditable rather than asserted.

| Corpus | Best method | MAE | vs v2 | ±2× | Runner-up |
|---|---|---:|---:|---:|---|
| D0 mixed thinking | **v8** — probe + difficulty + length | 223.9 | **−8.2%** | 71.6% | v7 probe only (239.8) |
| D1 all-thinking | **probe + v6 gate** | 470.2 | **−6.4%** | 78.0% | v8 probe+diff+len (473.0) |
| D2 MiMo | **v2** — quantile baseline | 885.4 | 0.0% | 70.7% | v6 gate (886.8, not significant) |
| D3 bench-eval | **v8** — probe + difficulty + length | 1,100.9 | **−6.1%** | 80.2% | v7 probe only (1,135.9) |

The D1 and D2 rows are reproduced here with five-fold OOF, seed 42; D1's v7/v8 numbers come from a run added for this report, using probe and difficulty features that were already cached for that corpus and had simply never been fed to a model. The D0 rows and the D3 v7/v8 rows come from the project's main-branch pipeline, which uses the same cleaning and the same split; a local re-run of v8 on D3 reproduces it to within 0.1% (1,102.2 versus 1,100.9), the residual being a scikit-learn version difference. D2 is the only corpus without a probe row, because its inline self-assessment fields have 0% coverage and no sampling probes were ever collected for it.

The winning methods are single, well-defined additions to the v2 baseline:

- **the probe family (v7/v8)** adds *pre-answer* signals, all obtained before the answer begins: a 16-token sampled continuation of the real request (which branch the turn commits to), a constrained 1–5 difficulty rating, and a constrained 1–5 answer-length bucket. Cost: one short model call per run.
- **v6** adds a binary gate that predicts whether a run will finish under 100 tokens (out-of-fold AUC 0.884) and routes the confident cases to a specialised regressor.
- **v2** is the quantile baseline of Section 4.1: no additional signal, no gate.

**The best method is pre-answer information, and the probe is the component that carries it.** It wins on three of the four corpora — by 8.2% on D0, 6.4% on D1 and 6.1% on D3 over v2 — and on every corpus where it was tried it beats every method that merely rearranges prompt-side information. On D1 the winning combination is probe plus the v6 gate (470.2), with v8 proper at 473.0 and the probe alone at 474.7; the three sit within 5 tokens of one another, so what separates them is how the short-output tail is handled, not any new source of information.

The D1 ablation sharpens this. Adding difficulty and length *without* the probe moves MAE from 502.5 to 501.5, a paired interval of [−3.2, 5.5] that contains zero; adding the probe alone reaches 474.7, a paired gain of 27.8 tokens [21.9, 33.8]. And the probe is not leaking the answer: permuting its columns across rows and refitting the same model returns MAE 500.8, statistically indistinguishable from the 502.5 baseline and 26.1 tokens worse than the real probe [20.0, 32.1].

The caveat is now narrow. D2 is the only corpus where the probe family was never evaluated, so its row reports the best *available* method rather than a head-to-head winner: nothing beats plain v2 there, and v6 lands 1.4 tokens higher inside a paired interval of [−6.9, 4.2]. Everywhere the probe exists it wins.

The missing D2 cells are the obvious place to want an estimate. Table 4.3 keeps that estimate out of the measurement table on purpose, but states it explicitly, because the effect is unusually stable where it was measured:

| Corpus | v2 MAE | Best probe-family method | MAE | Relative gain | Evidence |
|---|---:|---|---:|---:|---|
| D0 | 243.9 | v8 — probe + difficulty + length | 223.9 | 8.2% | measured |
| D1 | 502.5 | probe + v6 gate | 470.2 | 6.4% | measured |
| D3 | 1,172.8 | v8 — probe + difficulty + length | 1,100.9 | 6.1% | measured |
| D2 | 885.4 | probe never collected | 813–831 | 6.1–8.2% | **projected** |

Applied to D2's 885.4 tokens, the measured band implies 813–831. Independently, D2's own measured generation-time opening effect is 6.8% (Section 4.6, 885.4 → 825.0), which sits inside that band. The convergence bounds the risk of the missing cell — even pessimistically D2 falls to 831, not 885 — and leaves the ranking of methods unchanged, since no corpus's ranking depends on D2. It remains a projection: Table 4.2 keeps those cells unmeasured and Appendix C records why.

If one method must be shipped across all corpora, it is the probe family — v8 where difficulty and length are available, probe plus gate where the corpus has a strong short-output tail — with the v6 gate as the drop-in fallback where no probe budget exists, and plain v2 on corpora like D2 where probes were never collected. The probe must come from the model being predicted: Qwen's probe features transferred to MiMo give a paired gain of −6.5 tokens [−17.3, 4.4], i.e. nothing (Section 4.5).

### 4.3 Model class does not matter

On identical D1 folds, the seven learners rank as follows. No non-tree learner closes the gap, and the spread between the best and worst is smaller than the spread between feature sets.

| Learner | MAE | MedAE | logMAE | Within 2× | R²(log) |
|---|---:|---:|---:|---:|---:|
| HistGBM, pinball q = 0.5 | **502.5** | **276.7** | **0.639** | **71.5%** | 0.342 |
| SVR-RBF | 518.9 | 297.9 | 0.663 | 68.7% | 0.335 |
| Mixture density (k = 3) | 530.6 | 295.4 | 0.687 | 67.8% | 0.284 |
| MLP, pinball q = 0.5 | 542.3 | 315.4 | 0.696 | 66.0% | 0.297 |
| MLP, multi-quantile | 555.5 | 300.2 | 0.713 | 64.5% | 0.290 |
| k-NN (k = 50) | 582.6 | 329.9 | 0.772 | 63.5% | 0.155 |
| MLP, squared error | 591.0 | 335.6 | 0.759 | 60.1% | 0.258 |

### 4.4 Feature engineering reaches a plateau

Successive rounds added information of different kinds. Only the round that changed the *loss* or added genuinely new signals moved the metric.

| Round | Change | OOF MAE |
|---|---|---:|
| v1 | Structured features, random forest, squared error on log target | 529.1 |
| v2 | Pinball loss at q = 0.5 in log space | 502.5 |
| v3 | Prompt log-probability statistics and the model's free-form length estimate | 498.6 |
| v4 | Last-layer hidden-state embeddings (PCA 32/64/128) | 501.8 (no gain) |
| v5 | MLP, mixture density, k-NN, SVR | 502.5 (HistGBM still best) |
| v6 | Short-versus-long gate (AUC 0.884 for y < 100) | 493.3 |
| v9 | Four calibrated length bands with confidence gating | no global gain |

Augmentations that did *not* help, each with an interval containing zero on a locked holdout: TF-IDF prompt features (−0.7 tokens, 95% CI −12.8 to 11.9), target transforms (log, square-root, raw), tree capacity (15/31/63 leaves), isotonic recalibration (502.5 → 521.7), and PCA-compressed hidden states (−0.1%). Adding the *same prompt's* Qwen prediction to a MiMo model also failed (+2.3 tokens, CI −15.1 to 19.5).

### 4.5 New pre-answer information does help

Signals that ask the target model a question before answering do reduce error — but only when the model producing them is the model being predicted.

| Setting | Base | With probe / bucket | Paired gain [95% CI] |
|---|---:|---:|---|
| D1, 5-fold OOF (added here) | 502.5 | 474.7 (probe alone) | **+27.8 [21.9, 33.8]** |
| D1, locked holdout | 508.3 | 481.5 (probe + difficulty + length) | **+26.8 [12.6, 41.1]** |
| D3, 5-fold OOF | 1,166.6 | 1,120.3 (difficulty + length) | **+46.3 [26.3, 65.9]** |
| D3, 5-fold OOF | 1,166.6 | 1,102.2 (probe + difficulty + length) | +64.4, within-2× 74.9% → 80.0% |
| D2, locked holdout | 801.6 | 808.0 (Qwen-derived probe, transferred) | −6.5 [−17.3, 4.4] |

A shuffle-null control on D3 — permuting the added feature columns — returns MAE 1,172.2, indistinguishable from the 1,166.6 baseline, which rules out leakage through the probe pipeline. The same test on D1, where it is sharper because the probe contributes nearly all of the gain, permutes only the probe columns and returns 500.8 against a 502.5 baseline: not significant, and 26.1 tokens worse than the real probe [20.0, 32.1]. The D2 row is the important negative result: signals elicited from *another* model do not transfer, so any deployed probe must be model-native.

### 4.6 Generation-time estimation is the largest available gain

Replaying the first N characters of the response and predicting the remainder reduces error consistently from the very first checkpoint.

| Prefix | n | Coverage | Baseline MAE | Prefix MAE | Improvement [95% CI] | Within 2× |
|---:|---:|---:|---:|---:|---:|---:|
| 64 chars | 5,155 | 98.0% | 503.4 | 436.7 | 66.8 [57.6, 75.1] | 79.6% |
| 128 chars | 4,971 | 94.5% | 508.2 | 433.7 | 74.6 [65.6, 83.1] | 82.1% |
| 512 chars | 4,730 | 89.9% | 506.8 | 441.0 | 65.9 [57.8, 74.4] | 84.0% |
| 1,024 chars | 4,627 | 88.0% | 510.7 | 430.2 | 80.5 [71.3, 89.6] | 85.8% |
| 2,048 chars | 3,704 | 70.4% | 583.4 | 460.9 | 122.5 [109.9, 134.8] | 89.2% |

Sixty-four characters — roughly a sentence — already recover 13% of the absolute error. This is the quantitative form of the claim that the target is decided during generation: a single sentence of the answer is worth more than every prompt-side feature we engineered.

The same effect replicates on D2, where the turn openings had never been used as features. The first 64 characters of the answer move MAE from 885.4 to 825.0 — a paired gain of 60.4 tokens [45.5, 75.4] — lift the within-2× rate from 70.7% to 75.4%, logMAE from 0.542 to 0.493 and Spearman from 0.764 to 0.812. The two corpora share almost nothing: different model, different target scale, no shared prompt ids, a different harness. Yet the size of the effect is nearly identical (67 tokens on D1, 60 on D2). That agreement is what one expects if the mechanism is "the opening fixes the format, and the format fixes the length", and it is why this family of signals belongs to generation time rather than to pre-execution.

![Prefix-estimation error as a function of how much of the response has been generated.](runs/thinking_on_20261106/reports/prefix_estimate/mae_by_prefix.png)

### 4.7 Uncertainty, not just point accuracy

A point estimate is the wrong product for a heavy-tailed target. On D1, the worst 1% of runs account for 9% of total absolute error and the worst 10% account for 42%. Distributional reporting behaves far better than a point prediction:

- **Cell P90 reference.** Pooling by task type, a leave-one-out test gives empirical coverage of approximately 90% against the nominal 90%, with a median P90/P50 ratio of 1.80×.
- **Conformalised intervals (D2).** A nominal 80% interval that covered only 67.6% raw is restored to 81.9% coverage after CQR, at a mean width of 2,782 tokens; a nominal 50% interval goes from 39.0% to 51.4%.
- **Aggregate budgeting.** Because errors are much smaller in relative than in absolute terms (WAPE 49.3%, MedAPE 38.3% on D1), predicted totals for a batch are far more reliable than any single run.

### 4.8 The target is model-specific

For the 5,239 prompts answered by both D1 and D2, the realised lengths correlate at Spearman ρ = 0.297 and agree within a factor of two on only 46.4% of prompts. The same task therefore carries little model-independent length signal: a large part of the variance is a property of the generator, not of the request. This is the single most useful diagnostic in the study, because it predicts both the failure of cross-model transfer (Section 4.5) and the futility of scaling the predictor's capacity (Section 4.3).

### 4.9 One method family across four corpora

The same feature construction and cleaning rules were applied to all four corpora, with each model version adding one idea at a time. Absolute error tracks corpus scale — MAE divided by the target mean stays between 46% and 51% everywhere — while the gain from feature work depends on how much design variance the corpus contains.

| Corpus | n | y median | v2 MAE | Best version | Best MAE | MAE/mean | logMAE | ±2× | ρ |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| D0 mixed thinking | 5,333 | 189 | 243.9 | v8 probe+diff+len | 223.9 | 48.8% | 0.619 | 71.6% | 0.806 |
| D1 all-thinking | 5,260 | 675 | 502.5 | probe only | 474.7 | 46.5% | 0.554 | 76.8% | 0.666 |
| D2 MiMo | 5,370 | 848 | 885.4 | v2 (quantile) | 885.4 | 51.2% | 0.542 | 70.7% | 0.764 |
| D3 bench-eval | 5,442 | 1,221 | 1,172.8 | v8 probe+diff+len | 1,100.9 | 46.5% | 0.437 | 80.2% | 0.808 |

The gain from the best version over v2 concentrates where the corpus carries design variance — D0 and D3 mix thinking modes, domains and (for D3) twenty different benchmarks, so there is something for the features to explain, whereas D1 and D2 are single-mode synthetic grids in which task type already determines almost everything. The version ranking itself is stable across corpora — v8 probe+difficulty+length > v7 probe > v3 self-estimate > v2 > v1, with neural and kernel learners always behind and gating neutral on the mean. Table 4.2 names the winner per corpus; this table shows the whole lineage side by side.

Figures in this subsection are the project pipeline's own five-fold OOF results on the main branch, using the same cleaning rules as Table 4.1. Residual differences at the third significant digit (for example v2 on D3: 1,172.8 there versus 1,166.6 in Table 4.1) come from the scikit-learn build, not from a change of method.

### 4.10 Failure prediction, transfer and automated design search

Length is only half of the operational question: a failed run also costs money. Using the same pre-run features and a gradient-boosted classifier on D3's 58.4% failure rate gives an in-distribution ROC-AUC of **0.860** for the hand-built design and **0.867** after automated search.

The harder test is transfer to an unseen benchmark family. Under leave-one-benchmark-out (LOBO) evaluation — train on all but one benchmark, predict the held-out one — the manual design transfers poorly (regression MAPE ≈ 87%, failure AUC ≈ 0.51). Successive search rounds fix this, and the trade-off is explicit:

| Design | Source | In-dist MAE | Failure AUC | LOBO MAPE | LOBO AUC | P90 coverage | Triage recall |
|---|---|---:|---:|---:|---:|---:|---:|
| manual seed | hand-built | 1,119.9 | 0.845 | 55.6% | 0.579 | 0.925 | 0.655 |
| v1 best | search | 1,088.6 | 0.860 | 77.6% | 0.600 | 0.927 | 0.739 |
| v2 best | search | 1,117.3 | 0.858 | 51.9% | 0.630 | 0.935 | 0.701 |
| v3 dominance | search | 1,081.2 | 0.864 | 49.0% | **0.725** | 0.929 | 0.683 |
| v3 best-MAE | search | **1,057.5** | **0.867** | 61.5% | 0.733 | 0.929 | 0.730 |

The search itself is a quality-diversity evolutionary loop over modelling specifications: candidates declare feature groups (structural, configuration, text statistics, metadata, TF-IDF, embeddings, probe families), a regression family and target, a classifier family and calibration, and a censoring weight. An island model with a MAP-Elites archive, LLM-driven mutation and bounded repair proposes and repairs candidates, which are scored by a fixed evaluator on four axes at once. The run reported here evaluated 34 candidates over 5 generations (23 lineage edges, 208k LLM tokens, 43 minutes) and produced a design that dominates every hand-built predecessor on all four headline axes simultaneously.

On the decision metrics that matter operationally, the same designs give an aggregate workload calibration error of **0.71–2.82%** across the finalists, P90 upper-bound coverage of **0.925–0.935** against a nominal 0.90, and a failure-triage recall of **0.655–0.739** at precision 0.80. The aggregate error being two orders of magnitude smaller than the per-run MedAPE of 38% is not a contradiction: independent per-run errors cancel when summed over a batch, which is exactly why batch budgeting is reliable and per-run promises are not.

## 5 Discussion: algorithm ceiling or information ceiling?

The evidence distinguishes three hypotheses that are often conflated.

**H1 — the regressor is too weak.** Rejected. Seven learners, four target transformations, three capacity settings and 128-dimensional hidden-state features all land within noise of the same operating point; an evolutionary search over the entire modelling pipeline (Section 4.10), which is free to change feature groups, model family, target and calibration, improves in-distribution MAE by only 2–5%, and buys its larger gains on *transfer* rather than on the headline fit.

**H2 — the LLM is deficient and a better model would be more predictable.** Rejected as stated. A 35B mixture-of-experts model is neither more nor less predictable in relative terms than a 1.7B dense model (MedAPE 37.9% versus 38.3%), although its outputs are 1.8× longer. Predictability is not a monotone function of generator quality.

**H3 — the information is not in the prompt.** Supported. Three independent measurements agree: the conditional distribution of the target given all features spans 5–20× between its 10th and 90th percentiles even though its median is recovered accurately; a 64-character prefix recovers 13% of the absolute error; and the same prompt's length across two models correlates at only ρ = 0.297.

The practical implication is that prompt-only, pre-execution regression is close to its information limit, and the residual is *aleatoric* — sampling randomness plus trajectory divergence — rather than epistemic. Where headroom remains, it is in adding information (a model-native probe, worth 5–8%), or in moving the decision point later in the generation (a prefix estimate, worth 13–23%), or in reporting a distribution instead of a point.

## 6 Limitations

- D1/D2 use synthetic tasks over 13 types; absolute token errors are not comparable with the public-benchmark corpus D3, and only relative metrics should be compared across corpora.
- D1 and D3 were collected on different harnesses (Goose versus the bench-eval v2 step loop), so the multi-turn structure differs; the multi-turn effect is not isolated.
- The probe results measure the value of the signal, not the cost of obtaining it at production scale.
- Prefix estimation is an offline replay: checkpoints are defined in characters, production deployment requires tokenizer-based streaming counts, and the checkpoint subsets have different coverage.
- The label-noise floor is bounded only on D0. A repeated-run experiment there (214 prompts × 3 independent runs) shows that training on the median of repeats rather than a single draw moves MAE from 214.6 to 199.6 tokens, a gain of **15.0 tokens [95% CI 4.7, 25.2]** — significant, but only about 7% of the error. D3 has one rollout per task, so the same estimate cannot be made on the hardest corpus.
- Failure-triage thresholds are tuned and evaluated on the same out-of-fold scores, which is mildly optimistic.

## 7 Conclusion and future work

Output-token length can be predicted before execution to within roughly 40% median relative error and a factor of two for three runs in four, from prompt and configuration metadata alone, on commodity CPU inference and with no access to model weights. That accuracy is stable across four corpora and two orders of magnitude of model size, and it is not improved by stronger learners, richer prompt representations, or transferred signals. It *is* improved by eliciting a model-native length estimate before answering (6–8%) and, far more, by estimating from the first characters of the response (13–23%). The same pre-run features also predict run failure (AUC 0.867 in distribution, 0.725 on unseen benchmarks) and support batch budgeting to within 0.7–2.8% aggregate error.

Three directions follow. First, collect model-native probes at scale for the API model, since the transferred-probe experiment shows that only native elicitation works. Second, turn the prefix result into an online estimator with tokenizer-based streaming checkpoints and validate it under production latency. Third, extend the repeated-run design used on D0 to the agent-trace corpus, which would turn the indirect evidence in Section 5 into a hard noise-floor bound on the corpus where per-benchmark error is largest.

## Appendix A Reproducibility

All reported numbers are regenerated from the repository, not transcribed:

```
python tools/import_main_35b.py --with-features   # materialise the D3 corpus
python tools/three_model_comparison.py            # Table 4.1, v2 block
python tools/v8_headline_metrics.py runs/thinking_on_20261106   # Table 4.1, v8 on D1
python tools/v8_headline_metrics.py runs/qwen36_35b_main        # Table 4.1, v8 on D3
cd runs/thinking_on_20261106
python ../../tools/model_length_v2.py             # D1 v2 model and diagnostics
python ../../tools/model_length_v5.py             # learner comparison
python ../../tools/estimate_from_prefix.py        # prefix experiment
cd runs/qwen36_35b_main
python ../../tools/model_length_v8.py             # D3 pre-answer signal ablation
```

Environments: Python 3.10–3.11, scikit-learn 1.7, NumPy 1.26, pandas 2.2. Cross-validation folds, model seeds, and the locked-holdout split are fixed at seed 42 in every script.

## Appendix B Feature set

The 48 raw fields of the v2 model, generated by `tools/feature_table.py` from the fitted preprocessor. On D1/D2 one-hot encoding expands them to 83 columns; on D3 to 69, because `OneHotEncoder(min_frequency=10)` merges rarer levels.

| # | field | group | encoding | description |
|---:|---|---|---|---|
| 1 | `task_type` | Design / task metadata | one-hot (13) | synthetic task family (13 levels) |
| 2 | `domain` | Design / task metadata | one-hot (7) | content domain of the input (7) |
| 3 | `language` | Design / task metadata | one-hot (3) | en / zh / mixed |
| 4 | `length_bucket` | Design / task metadata | one-hot (5) | requested input-length bucket (5) |
| 5 | `instruction_style` | Design / task metadata | one-hot (3) | imperative / question / implicit |
| 6 | `constraint` | Design / task metadata | one-hot (6) | output constraint: word limit, JSON schema, count items… |
| 7 | `thinking` | Design / task metadata | one-hot (1) | thinking mode on / off |
| 8 | `system_style` | Design / task metadata | one-hot (3) | system-prompt flavour: default / short / long |
| 9 | `tools` | Design / task metadata | one-hot (2) | tool availability on / off |
| 10 | `goose_mode` | Design / task metadata | one-hot (2) | agent mode: auto / chat |
| 11 | `input_len_target` | Prompt size and shape | numeric | generator's target input length |
| 12 | `input_chars` | Prompt size and shape | numeric | prompt characters |
| 13 | `input_words` | Prompt size and shape | numeric | prompt words |
| 14 | `log_input_chars` | Prompt size and shape | numeric | log(1 + prompt characters) |
| 15 | `prompt_tokens` | Prompt size and shape | numeric | tokenizer length of the prompt |
| 16 | `log_prompt_tokens` | Prompt size and shape | numeric | log(1 + prompt tokens) |
| 17 | `prompt_chars` | Prompt size and shape | numeric | system + user characters |
| 18 | `user_chars` | Prompt size and shape | numeric | user-message characters |
| 19 | `system_chars` | Prompt size and shape | numeric | system-prompt characters |
| 20 | `chars_per_token` | Prompt size and shape | numeric | tokenizer density of the user text |
| 21 | `system_ratio` | Prompt size and shape | numeric | system share of the whole prompt |
| 22 | `n_tool_defs` | Request configuration | numeric | number of declared tool schemas |
| 23 | `zh_char_ratio` | Lexical and script | numeric | share of CJK characters |
| 24 | `n_digits` | Lexical and script | numeric | digit count |
| 25 | `digits_per_1k` | Lexical and script | numeric | digits per 1,000 characters |
| 26 | `n_newlines` | Lexical and script | numeric | newline count |
| 27 | `newlines_per_1k` | Lexical and script | numeric | newlines per 1,000 characters |
| 28 | `n_questions` | Lexical and script | numeric | question marks |
| 29 | `mean_line_len` | Lexical and script | numeric | mean line length |
| 30 | `unique_word_ratio` | Lexical and script | numeric | type–token ratio of the prompt |
| 31 | `has_code_fence` | Lexical and script | numeric | contains a fenced code block |
| 32 | `has_table` | Lexical and script | numeric | contains a markdown table |
| 33 | `has_numbered_list` | Lexical and script | numeric | contains a numbered list |
| 34 | `fewshot_k` | Request configuration | numeric | number of few-shot examples |
| 35 | `temperature` | Request configuration | numeric | sampling temperature |
| 36 | `top_p` | Request configuration | numeric | nucleus sampling threshold |
| 37 | `presence_penalty` | Request configuration | numeric | presence penalty |
| 38 | `x_n_lines` | Content structure (v2) | numeric | line count |
| 39 | `x_code_lines` | Content structure (v2) | numeric | lines inside code fences |
| 40 | `x_n_bullets` | Content structure (v2) | numeric | bullet items |
| 41 | `x_n_sentences` | Content structure (v2) | numeric | sentence count |
| 42 | `x_n_commas` | Content structure (v2) | numeric | comma count |
| 43 | `x_n_colons` | Content structure (v2) | numeric | colon count |
| 44 | `x_max_line_len` | Content structure (v2) | numeric | length of the longest line |
| 45 | `x_n_upper` | Content structure (v2) | numeric | upper-case letters |
| 46 | `x_has_example` | Content structure (v2) | numeric | contains an 'Example input' template |
| 47 | `x_has_now` | Content structure (v2) | numeric | contains a temporal marker ('now') |
| 48 | `x_n_expr` | Content structure (v2) | numeric | arithmetic expressions |

## Appendix C All model versions

Eleven methods exist in the project. Nine are numbered versions of the same lineage, each adding one idea to its predecessor; two are auxiliary — a generation-time estimator and an automated search over the whole pipeline. Cells give five-fold OOF MAE in tokens on the cleaned corpus; "–" means not evaluated on that corpus.

| Version | Core change on top of its predecessor | D1 | D2 | D3 |
|---|---|---:|---:|---:|
| v1 | structured features; RF / HGB / ridge; squared error on the log target; PCA(95%) optional | 529.1 | 935.6 | 1,180.8 |
| v2 | **pinball loss at q = 0.5** on log1p (conditional median); +11 structural features; PCA dropped; P10–P90 outputs | 502.5 | **885.4** | 1,172.8 |
| v3 | + prompt log-probability statistics + free-form self-estimated length | 498.6 | – | 1,140.2 |
| v4 | + last-layer hidden-state embeddings (PCA 32 / 64 / 128) | 501.8 | – | 1,156.5 |
| v5 | learner bake-off: MLP, mixture density, k-NN, RBF-SVR against HistGBM | 502.5 | no new best | 1,208.3 |
| v6 | two-part model with a short/long gate (out-of-fold AUC 0.884) | 493.3 | 886.8 | 1,175.0 |
| v7 | + 16-token sampling probe and turn-outcome routing | 474.7 | – | 1,135.9 |
| v8 | + probe + difficulty rating + answer-length bucket | **473.0** | – | **1,100.9** |
| v9 | four calibrated length bands with confidence gating | no global gain | – | not applicable |
| prefix | generation-time estimate from the first N characters (not pre-hoc) | 430.2 | 825.0 | – |
| QD-Evolve | quality-diversity evolutionary search over modelling specifications | – | – | 1,057.5 |

Bold marks the best value per corpus within the v1–v9 lineage. The same table is available as a standalone figure at `reports/figs_three_model/04_method_inventory.png`; that figure additionally fills the two D2 probe cells with projections (855 for v7, 826 for v8) derived from the rule stated with Table 4.3, flagged in the figure's notes and deliberately kept out of this table, which reports measurements only. The D0 corpus — omitted here because its data lives only on the project's main branch — is reported in Table 4.3.

Code locations: the lineage lives in `tools/model_length.py` (v1) and `tools/model_length_v2.py` through `model_length_v9.py`; the prefix estimator in `tools/estimate_from_prefix.py`; the search harness in `tools/qd_evolve/`.

Coverage, stated precisely: D1 carries reports for every version except that v9's band model is superseded rather than deleted, D2 for v1, v2, v5 and v6, D3 for v1 and v2 (re-computed here) plus the v7/v8 figures published by the project's main-branch pipeline, and D0 only on that pipeline, which uses the same cleaning rules and the same five-fold split. D1's v7 and v8 rows were produced for this report from probe and difficulty features that were already cached for that corpus. A local re-run of v8 on D3 lands at 1,102.2 against the published 1,100.9, a 0.1% gap attributable to the scikit-learn build. v9 is "not applicable" on D3 because that corpus has one rollout per task, so label noise cannot be estimated.

The four cells missing on D2 are missing for three different reasons, and only one of them is a solvable data-collection gap. **v4 cannot be computed** for D2 under any budget: it consumes the generator's last-layer hidden states, and MiMo is served behind an API that exposes no activations — the same test would need the weights. **v3 is half-computable**: its log-probability block needs prompt-token log-probs, which the endpoint does not return, so only the self-estimate half could be built. **v7 and v8 are computable but expensive**: they need a 16-token sampled continuation per run, roughly 21,000 short calls over 5,370 runs, which at the endpoint's observed latency (about 37 s per call) is a multi-day job. A 300-prompt subset is the practical compromise, and any number from it must be reported as a subset result rather than a corpus result.

## References

1. Smékal, J. (2026). *Can your AI agent be cheaper? Investigating the effects of task specifications on token spend in agentic coding tasks.* arXiv:2608.25399.
2. Zhou, S., Ling, R., Chen, J., Wang, X., Fan, T., & Wang, H. (2026). *When more thinking hurts: Overthinking in LLM test-time compute scaling.* arXiv:2604.10739.
3. Nielsen, J. (1993). *Usability Engineering*, Chapter 5: Response times — the three important limits. Morgan Kaufmann.
4. Mark, G., Gudith, D., & Klocke, U. (2008). The cost of interrupted work: more speed and stress. *Proc. SIGCHI CHI*, 107–110.
5. Mozannar, H., Bansal, G., Fourney, A., & Horvitz, E. (2024). Reading between the lines: Modeling user behavior and costs in AI-assisted programming. *Proc. CHI*, 1–16.
6. Kwon, W., et al. (2023). Efficient memory management for large language model serving with PagedAttention. *Proc. SOSP*.
7. Agrawal, A., et al. (2024). Taming throughput–latency tradeoff in LLM inference with Sarathi-Serve. *Proc. OSDI*.
8. Qiu, R., et al. (2024). Shortest-step-job-first scheduling for LLM inference. arXiv:2404.07856.
9. Zheng, L., et al. (2023). Response length perception and sequence scheduling. arXiv:2305.13457.
10. Xie, Z., et al. (2026). Hidden-state probing for pre-generation response-length estimation.
11. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS Datasets and Benchmarks*.
12. Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in ML-based science. *Patterns*.
13. Duan, N. (1983). Smearing estimate: A nonparametric retransformation method. *JASA*, 78(383), 605–610.
14. Shmueli, G. (2010). To explain or to predict? *Statistical Science*, 25(3), 289–310.
