# Pre-generation signal ablation on paired prompts

- Paired clean prompts: **5239**; split seed **42**, 4191 train / 1048 locked holdout.
- Feature/model selection uses only 5-fold OOF predictions within the training split; the holdout was not used for selection.
- Qwen probe/difficulty/self-estimate feature coverage: 98.1%.
- Qwen prompt embeddings available for all paired prompts; each embedding view is compressed to 32 PCA components fit separately inside each training fold.
- The design matrix remains tokenizer-agnostic. The Qwen-specific feature families are treated as optional pre-generation auxiliary signals for both targets. For MiMo, both the Qwen-length feature and the Qwen-to-MiMo residual correction use cross-fitted Qwen predictions to prevent target leakage.

## Training-fold OOF

|                                                              |     MAE |   logMAE |   within_2x |
|:-------------------------------------------------------------|--------:|---------:|------------:|
| ('Qwen3-1.7B', 'base')                                       | 503.308 |    0.642 |       0.713 |
| ('Qwen3-1.7B', '+qwen difficulty/self-estimate')             | 496.907 |    0.633 |       0.72  |
| ('Qwen3-1.7B', '+qwen 16-token probe')                       | 476.045 |    0.559 |       0.766 |
| ('Qwen3-1.7B', '+all qwen pre-generation signals')           | 471.895 |    0.556 |       0.768 |
| ('Qwen3-1.7B', '+qwen prompt embeddings')                    | 499.056 |    0.647 |       0.708 |
| ('Qwen3-1.7B', '+all signals and embeddings')                | 472.177 |    0.559 |       0.77  |
| ('MiMo-v2.6-Flash', 'base')                                  | 858.286 |    0.549 |       0.705 |
| ('MiMo-v2.6-Flash', '+qwen difficulty/self-estimate')        | 863.542 |    0.543 |       0.712 |
| ('MiMo-v2.6-Flash', '+qwen 16-token probe')                  | 856.389 |    0.549 |       0.704 |
| ('MiMo-v2.6-Flash', '+all qwen pre-generation signals')      | 868.902 |    0.546 |       0.701 |
| ('MiMo-v2.6-Flash', '+qwen prompt embeddings')               | 870.844 |    0.547 |       0.702 |
| ('MiMo-v2.6-Flash', '+all signals and embeddings')           | 872.608 |    0.545 |       0.706 |
| ('MiMo-v2.6-Flash', '+cross-fitted Qwen length')             | 866.624 |    0.552 |       0.699 |
| ('MiMo-v2.6-Flash', '+all signals, embeddings, Qwen length') | 876.179 |    0.549 |       0.703 |
| ('MiMo-v2.6-Flash', '+Qwen residual correction')             | 884.148 |    0.564 |       0.686 |
| ('MiMo-v2.6-Flash', '+all signals, Qwen residual')           | 906.238 |    0.57  |       0.685 |

## Locked holdout

|                                                              |     MAE |   MedAE |   logMAE |   within_2x |   Spearman |
|:-------------------------------------------------------------|--------:|--------:|---------:|------------:|-----------:|
| ('Qwen3-1.7B', 'base')                                       | 508.285 | 267.956 |    0.632 |       0.724 |      0.612 |
| ('Qwen3-1.7B', '+qwen difficulty/self-estimate')             | 508.603 | 262.629 |    0.637 |       0.719 |      0.605 |
| ('Qwen3-1.7B', '+qwen 16-token probe')                       | 481.57  | 237.706 |    0.548 |       0.76  |      0.657 |
| ('Qwen3-1.7B', '+all qwen pre-generation signals')           | 481.468 | 242.807 |    0.549 |       0.761 |      0.654 |
| ('Qwen3-1.7B', '+qwen prompt embeddings')                    | 517.657 | 271.69  |    0.66  |       0.703 |      0.592 |
| ('Qwen3-1.7B', '+all signals and embeddings')                | 485.568 | 249.841 |    0.557 |       0.761 |      0.635 |
| ('MiMo-v2.6-Flash', 'base')                                  | 801.569 | 312.754 |    0.532 |       0.728 |      0.752 |
| ('MiMo-v2.6-Flash', '+qwen difficulty/self-estimate')        | 828.012 | 325.003 |    0.538 |       0.719 |      0.747 |
| ('MiMo-v2.6-Flash', '+qwen 16-token probe')                  | 808.042 | 320.185 |    0.536 |       0.719 |      0.748 |
| ('MiMo-v2.6-Flash', '+all qwen pre-generation signals')      | 828.867 | 331.058 |    0.54  |       0.718 |      0.745 |
| ('MiMo-v2.6-Flash', '+qwen prompt embeddings')               | 819.746 | 309.31  |    0.535 |       0.729 |      0.754 |
| ('MiMo-v2.6-Flash', '+all signals and embeddings')           | 811.127 | 322.047 |    0.529 |       0.729 |      0.757 |
| ('MiMo-v2.6-Flash', '+cross-fitted Qwen length')             | 799.294 | 318.295 |    0.535 |       0.723 |      0.745 |
| ('MiMo-v2.6-Flash', '+all signals, embeddings, Qwen length') | 814.256 | 308.749 |    0.534 |       0.727 |      0.755 |
| ('MiMo-v2.6-Flash', '+Qwen residual correction')             | 819.913 | 310.466 |    0.549 |       0.712 |      0.73  |
| ('MiMo-v2.6-Flash', '+all signals, Qwen residual')           | 842.332 | 321.232 |    0.554 |       0.699 |      0.728 |

## Paired holdout deltas vs baseline

Positive MAE/logMAE gain means lower error than the base feature set; positive within-2x gain means a higher hit rate. Intervals are paired bootstrap 95% CIs.

|                                                              |   mae_gain |   mae_gain_ci_low |   mae_gain_ci_high |   logmae_gain |   logmae_gain_ci_low |   logmae_gain_ci_high |   within2x_gain |   within2x_gain_ci_low |   within2x_gain_ci_high |
|:-------------------------------------------------------------|-----------:|------------------:|-------------------:|--------------:|---------------------:|----------------------:|----------------:|-----------------------:|------------------------:|
| ('Qwen3-1.7B', 'base')                                       |     0      |            0      |             0      |        0      |               0      |                0      |          0      |                 0      |                  0      |
| ('Qwen3-1.7B', '+qwen difficulty/self-estimate')             |    -0.3185 |          -10.6609 |             9.7267 |       -0.0052 |              -0.0179 |                0.0082 |         -0.0057 |                -0.0248 |                  0.0124 |
| ('Qwen3-1.7B', '+qwen 16-token probe')                       |    26.7146 |           14.5497 |            38.8188 |        0.0836 |               0.0564 |                0.1129 |          0.0363 |                 0.0143 |                  0.0573 |
| ('Qwen3-1.7B', '+all qwen pre-generation signals')           |    26.8162 |           12.5863 |            41.0967 |        0.0831 |               0.0558 |                0.1124 |          0.0372 |                 0.0143 |                  0.0592 |
| ('Qwen3-1.7B', '+qwen prompt embeddings')                    |    -9.3721 |          -21.3806 |             2.0053 |       -0.0287 |              -0.0461 |               -0.0124 |         -0.021  |                -0.042  |                  0      |
| ('Qwen3-1.7B', '+all signals and embeddings')                |    22.7162 |            8.2003 |            37.518  |        0.0749 |               0.0471 |                0.104  |          0.0372 |                 0.0143 |                  0.0601 |
| ('MiMo-v2.6-Flash', 'base')                                  |     0      |            0      |             0      |        0      |               0      |                0      |          0      |                 0      |                  0      |
| ('MiMo-v2.6-Flash', '+qwen difficulty/self-estimate')        |   -26.4434 |          -44.6506 |            -7.4877 |       -0.0061 |              -0.0171 |                0.0054 |         -0.0086 |                -0.0267 |                  0.0095 |
| ('MiMo-v2.6-Flash', '+qwen 16-token probe')                  |    -6.473  |          -17.35   |             4.4263 |       -0.0038 |              -0.0096 |                0.0018 |         -0.0086 |                -0.02   |                  0.0029 |
| ('MiMo-v2.6-Flash', '+all qwen pre-generation signals')      |   -27.2983 |          -45.1987 |            -8.9185 |       -0.0087 |              -0.0194 |                0.0021 |         -0.0105 |                -0.0286 |                  0.0076 |
| ('MiMo-v2.6-Flash', '+qwen prompt embeddings')               |   -18.1772 |          -40.0345 |             4.9417 |       -0.0029 |              -0.0161 |                0.0105 |          0.001  |                -0.0191 |                  0.021  |
| ('MiMo-v2.6-Flash', '+all signals and embeddings')           |    -9.5588 |          -31.0561 |            12.0652 |        0.0023 |              -0.0114 |                0.0161 |          0.001  |                -0.0191 |                  0.021  |
| ('MiMo-v2.6-Flash', '+cross-fitted Qwen length')             |     2.2743 |          -15.1109 |            19.4907 |       -0.0032 |              -0.0134 |                0.0069 |         -0.0048 |                -0.0229 |                  0.0134 |
| ('MiMo-v2.6-Flash', '+all signals, embeddings, Qwen length') |   -12.6879 |          -37.1191 |            12.8817 |       -0.0022 |              -0.018  |                0.0137 |         -0.001  |                -0.0219 |                  0.021  |
| ('MiMo-v2.6-Flash', '+Qwen residual correction')             |   -18.3442 |          -42.8107 |             6.1766 |       -0.0176 |              -0.0317 |               -0.0036 |         -0.0162 |                -0.0363 |                  0.0038 |
| ('MiMo-v2.6-Flash', '+all signals, Qwen residual')           |   -40.7631 |          -70.6056 |           -11.469  |       -0.022  |              -0.0398 |               -0.0038 |         -0.0286 |                -0.0534 |                 -0.0048 |

## CV-selected candidate and paired holdout delta vs baseline

- **Qwen3-1.7B** selected `+all qwen pre-generation signals` (training OOF MAE 471.9); holdout MAE 481.5, logMAE 0.549, within-2x 76.1%. Paired MAE gain (baseline minus selected) 26.8 [95% CI 12.6, 41.1]; within-2x gain 3.72 pp [1.43, 5.92].
- **MiMo-v2.6-Flash** selected `+qwen 16-token probe` (training OOF MAE 856.4); holdout MAE 808.0, logMAE 0.536, within-2x 71.9%. Paired MAE gain (baseline minus selected) -6.5 [95% CI -17.3, 4.4]; within-2x gain -0.86 pp [-2.00, 0.29].

## Interpretation and limits

The Qwen probe, explicit difficulty rating, graded length estimate, and hidden-state embeddings are all available before the target answer, but they are **Qwen-derived signals**, not MiMo-native self-assessments. The cross-fitted Qwen length estimate is an auxiliary-model feature and requires a Qwen prediction at inference. The residual-correction candidates learn the paired log-length difference between MiMo and the cross-fitted Qwen estimate.
MiMo's existing `d_inline_*` fields have no usable coverage in this paired clean cohort, so they cannot be evaluated as MiMo-native difficulty features here. The report therefore distinguishes measured gains from unavailable MiMo-specific evidence.
A gain is credible only if the locked-holdout paired confidence interval excludes zero and the CV-selected model improves the relevant metric. Otherwise, the next data collection should be a MiMo-native pre-answer probe (difficulty distribution, constrained length bucket, or short sampled continuation) on the same prompt IDs.

OOF and holdout row-level predictions are in `pre_generation_signal_predictions.csv`; full scores and paired bootstrap intervals are in `pre_generation_signal_ablation.csv`.
