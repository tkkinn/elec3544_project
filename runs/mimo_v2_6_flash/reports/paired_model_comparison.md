# Paired output-length prediction comparison

- Common prompt IDs: **5239**; identical 80/20 split (seed 42), with 4191 train and 1048 locked holdout rows.
- Same feature matrix, excluding model-tokenizer-specific prompt-token counts; all five-fold candidate selection uses training data only.
- Target: uncensored cumulative generated tokens (including thinking); only IDs with a usable uncensored target for both models are included.

## Baseline model-to-model comparison (locked holdout)

| model           |     MAE |   MedAE |   logMAE |   within_2x |   Spearman |
|:----------------|--------:|--------:|---------:|------------:|-----------:|
| Qwen3-1.7B      | 508.285 | 267.955 |   0.6318 |      0.7242 |     0.612  |
| MiMo-v2.6-Flash | 801.568 | 312.754 |   0.5317 |      0.7281 |     0.7519 |

## Candidate models

The training OOF table is used for model selection; the locked holdout is the only estimate for the selected candidate. Variants change target scale, tree capacity, or add prompt TF-IDF features.

| model           | split              | candidate        | selected   |     MAE |   MedAE |   logMAE |   within_2x |   R2_log |   Spearman |   mae_gain |   mae_ci_low |   mae_ci_high |   within2x_gain |   within2x_ci_low |   within2x_ci_high |
|:----------------|:-------------------|:-----------------|:-----------|--------:|--------:|---------:|------------:|---------:|-----------:|-----------:|-------------:|--------------:|----------------:|------------------:|-------------------:|
| Qwen3-1.7B      | training_5fold_oof | q50-log          | False      | 503.308 | 276.065 |   0.6422 |      0.7134 |   0.3442 |     0.6318 |   nan      |     nan      |      nan      |        nan      |          nan      |           nan      |
| Qwen3-1.7B      | training_5fold_oof | q50-sqrt         | False      | 502.245 | 285.752 |   0.6491 |      0.711  |   0.3216 |     0.6259 |   nan      |     nan      |      nan      |        nan      |          nan      |           nan      |
| Qwen3-1.7B      | training_5fold_oof | q50-raw          | False      | 504.988 | 304.917 |   0.6683 |      0.7141 |   0.2618 |     0.6243 |   nan      |     nan      |      nan      |        nan      |          nan      |           nan      |
| Qwen3-1.7B      | training_5fold_oof | q50-log-leaves15 | False      | 503.447 | 277.474 |   0.6455 |      0.7113 |   0.3396 |     0.6281 |   nan      |     nan      |      nan      |        nan      |          nan      |           nan      |
| Qwen3-1.7B      | training_5fold_oof | q50-log-leaves63 | False      | 506.748 | 282.718 |   0.6461 |      0.7063 |   0.3422 |     0.6221 |   nan      |     nan      |      nan      |        nan      |          nan      |           nan      |
| Qwen3-1.7B      | training_5fold_oof | q50-log-text     | True       | 499.889 | 276.354 |   0.6546 |      0.7139 |   0.3152 |     0.6335 |   nan      |     nan      |      nan      |        nan      |          nan      |           nan      |
| Qwen3-1.7B      | locked_holdout     | q50-log          | False      | 508.285 | 267.955 |   0.6318 |      0.7242 |   0.3462 |     0.612  |   nan      |     nan      |      nan      |        nan      |          nan      |           nan      |
| Qwen3-1.7B      | locked_holdout     | q50-log-text     | True       | 508.994 | 253.788 |   0.6542 |      0.7118 |   0.3083 |     0.6072 |    -0.7097 |     -12.8172 |       11.8709 |         -0.0124 |           -0.0334 |             0.0086 |
| MiMo-v2.6-Flash | training_5fold_oof | q50-log          | False      | 858.287 | 333.047 |   0.5491 |      0.7053 |   0.564  |     0.7507 |   nan      |     nan      |      nan      |        nan      |          nan      |           nan      |
| MiMo-v2.6-Flash | training_5fold_oof | q50-sqrt         | False      | 862.883 | 344.947 |   0.5542 |      0.6948 |   0.556  |     0.745  |   nan      |     nan      |      nan      |        nan      |          nan      |           nan      |
| MiMo-v2.6-Flash | training_5fold_oof | q50-raw          | False      | 876.085 | 365.065 |   0.5812 |      0.6831 |   0.4683 |     0.7327 |   nan      |     nan      |      nan      |        nan      |          nan      |           nan      |
| MiMo-v2.6-Flash | training_5fold_oof | q50-log-leaves15 | False      | 859.414 | 334.102 |   0.548  |      0.7077 |   0.5627 |     0.751  |   nan      |     nan      |      nan      |        nan      |          nan      |           nan      |
| MiMo-v2.6-Flash | training_5fold_oof | q50-log-leaves63 | False      | 862.649 | 337.929 |   0.5524 |      0.706  |   0.5597 |     0.7476 |   nan      |     nan      |      nan      |        nan      |          nan      |           nan      |
| MiMo-v2.6-Flash | training_5fold_oof | q50-log-text     | True       | 853.093 | 311.141 |   0.5311 |      0.7137 |   0.5902 |     0.7714 |   nan      |     nan      |      nan      |        nan      |          nan      |           nan      |
| MiMo-v2.6-Flash | locked_holdout     | q50-log          | False      | 801.568 | 312.754 |   0.5317 |      0.7281 |   0.5674 |     0.7519 |   nan      |     nan      |      nan      |        nan      |          nan      |           nan      |
| MiMo-v2.6-Flash | locked_holdout     | q50-log-text     | True       | 819.15  | 310.656 |   0.5277 |      0.7252 |   0.5811 |     0.7613 |   -17.5817 |     -40.3795 |        6.841  |         -0.0029 |           -0.0229 |             0.0172 |

## Cross-model target relationship

- Spearman correlation of true lengths for the same prompts: **0.297**.
- Fraction of shared prompts where MiMo and Qwen target lengths are within 2x: **46.4%**.
- Low agreement indicates output length is substantially model-specific for identical prompts; cross-model disagreement alone is not a measure of prediction error.

## Accuracy interpretation

The MiMo holdout MAE is larger in tokens, but its logMAE is lower and its within-2x rate is essentially the same as Qwen's. The common-prompt target means/medians are also larger for MiMo (1,661/834 tokens) than Qwen (1,019/675), so raw-token MAE is not a fair standalone comparison.

TF-IDF was selected by training-fold CV for both targets, but did not improve locked-holdout MAE: the paired estimated gains (baseline MAE minus TF-IDF MAE) are -0.7 tokens for Qwen (95% CI [-12.8, 11.9]) and -17.6 for MiMo (95% CI [-40.4, 6.8]). Both intervals include zero. These tests found no reliable improvement from the attempted changes.

This is evidence that the tested feature/model variations have reached a plateau on these data, not proof of a universal method ceiling. Model identity matters to the target (low cross-model correlation), but on this shared feature set the relative prediction scores are similar; the larger MiMo MAE mainly reflects a different target scale and tail.

## 35B-source data from main (separate corpus)

The fetched `origin/main` commit `c3af3783a4b994948cc779c313d1a1d5daaa3a95` contains a bench-eval v2 agent-trace corpus generated by **Qwen3.6-35B-A3B**. It has 5,692 runs; the same cleaning rule excludes 250 runs containing a capped turn, leaving 5,442. These are multi-turn agent traces, not the 5,239 shared one-prompt examples above, so this is a same-method benchmark on a separate corpus, not a paired model-size experiment.

The fixed v2 HGB q50 predictor was rerun on this corpus with the same model-agnostic features and a seed-42 80/20 split:

| Target corpus | Clean n | Holdout n | MAE | MedAE | logMAE | Within 2x | Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B agent traces | 5,442 | 1,089 | 1,138.2 | 398.2 | 0.491 | 76.4% | 0.729 |

This absolute MAE is not directly comparable to the 1.7B/MiMo rows: the 35B corpus sums generated tokens over multi-turn agent runs, and its uncensored target has mean 2,368 and median 1,221 tokens. The repository's 5-fold OOF v2 result on that corpus is MAE 1,172.8 / within-2x 75.1%. Its richer v8 feature set (`probe+diff+len`) reaches OOF MAE 1,100.9 / within-2x 80.2%; those added pre-run signals include model self-estimates and difficulty probes. The Qwen3-1.7B corpus also shows a small v2-to-v3 OOF improvement (MAE 502.5 to 498.6; within-2x 71.5% to 71.9%) when adding its available pre-run features.

## What this says about the limit

- The evidence does **not** support a universal ceiling of the v2 prediction method: on the 35B-source corpus, richer pre-generation difficulty/length signals improve the published OOF scores, and the 1.7B corpus shows a smaller gain.
- On the shared Qwen/MiMo prompt cohort, changing target scale/tree capacity or adding TF-IDF did not improve locked-holdout scores reliably. Model identity changes the target substantially (cross-model length Spearman 0.297), but relative prediction quality is similar on these shared features.
- Therefore the current MiMo plateau is more consistent with **missing predictive signals plus model-specific output behavior** than with a proven hard limit of the algorithm or a demonstrated defect in MiMo. A causal model-size comparison still requires the 35B model to answer the same prompt IDs under matching settings; the main-branch trace corpus does not provide those paired labels.

Reproduce the two analyses with [`compare_length_models.py`](../../../tools/compare_length_models.py) and [`evaluate_main_35b.py`](../../../tools/evaluate_main_35b.py). The 35B holdout metrics are in [`main_35b_holdout.csv`](./main_35b_holdout.csv); the Qwen/MiMo paired rows are in [`paired_model_comparison.csv`](./paired_model_comparison.csv).

## Follow-up: existing pre-generation signals

A further paired ablation reused Qwen's cached short-generation probe, difficulty/length estimates, prompt log-probabilities, and hidden-state embeddings. On the same locked holdout, Qwen's CV-selected feature set improved MAE from 508.3 to 481.5 tokens (paired gain 26.8; 95% CI 12.6 to 41.1) and within-2x from 72.4% to 76.1% (+3.72 pp; 95% CI 1.43 to 5.92). Most of that gain comes from the Qwen 16-token probe.

The same Qwen-derived features did not transfer to MiMo: its training-OOF-selected probe model had holdout MAE 808.0 versus the 801.6 baseline (paired gain -6.5; 95% CI -17.3 to 4.4). PCA-compressed Qwen embeddings and cross-fitted Qwen length/residual corrections also showed no reliable MiMo improvement. This is consistent with the models taking different output branches, not evidence that the feature method itself cannot help.

There are no usable MiMo-native pre-answer self-assessment features in the paired clean cohort. The full ablation, paired intervals, and row-level holdout predictions are in [`pre_generation_signal_report.md`](./pre_generation_signal_report.md), [`pre_generation_signal_ablation.csv`](./pre_generation_signal_ablation.csv), and [`pre_generation_signal_predictions.csv`](./pre_generation_signal_predictions.csv); reproduce with [`compare_pregen_signals.py`](../../../tools/compare_pregen_signals.py).
