# MiMo Flash model retraining

The four retrained model families use the same cleaned dataset and 5-fold
out-of-fold evaluation. The uncapped reruns raised output limits stepwise up
to 32,768 tokens. Of the 2,984 originally capped prompts, 28 still reached the
highest limit and were excluded rather than treated as complete targets.

The final training set contains **5,370 examples**: of 5,400 prompts, 5,398
had complete usage after deduplication; subtracting the 28 remaining censored
observations leaves 5,370. The target is cumulative generated tokens
(`total_tokens - prompt_tokens`), including thinking tokens.

## Re-trained model families

Five-fold OOF metrics (token-scale MAE):

| Model | OOF MAE | MedAE | Within 2x | Spearman |
|---|---:|---:|---:|---:|
| v1 HistGBM (no PCA) | 902.8 | 343.3 | 70.0% | 0.757 |
| v2 HistGBM q50 | **885.4** | **330.4** | **70.7%** | **0.764** |
| v5 best neural (MLP-q50) | 944.2 | 355.2 | 67.5% | 0.731 |
| v6 gated two-part | 886.8 | 334.3 | 70.4% | 0.762 |

The current best point predictor is **v2**, with OOF MAE 885.4 tokens and
70.7% of predictions within a factor of two of the true length. The v6 gate
does not improve MAE over v2; its 1.4-token difference is not significant
(paired-bootstrap 95% CI for v2 MAE minus v6 MAE: [-6.94, 4.17]).

## Interpreting the change from the earlier result

The previous v2 result (MAE 239.1, within-2x 78.3%) used only 2,414 uncensored
examples. After restoring most formerly capped outputs, the sample grows to
5,370 and the target distribution has a much longer tail (mean 1,729; median
848 tokens). Therefore the new MAE and within-2x score are not a like-for-like
change in model quality: the earlier metrics were measured on a smaller,
selection-biased subset. The new score is the relevant result for the
completed dataset.

The Qwen3-1.7B report uses 5,260 examples, but its results have not yet been
recomputed on the exact same prompt IDs and folds. The MiMo and Qwen scores
should not be treated as a strict head-to-head comparison until that paired
evaluation is done.

## Other findings

- v5 alternatives: SVR-RBF MAE 935.5; MLP-MSE 955.0; MLP-multiQ 944.4;
  MDN-k3 944.9; KNN-50 1,191.1.
- v5's best neural point model is MLP-q50. Its raw interval collapses to a
  point; after CQR, the 80% interval covers 81.97% with mean width 2,932
  tokens.
- v6 short-mode classifier AUC is 0.914, but routing does not improve overall
  MAE.
- v3, v4, and v8 require model-specific log-probability, embedding, or
  difficulty features unavailable for MiMo. v7's outcome label collapses to
  `answer_plain`; v9 lacks enough examples in its `2–32` token band.

Detailed reports are in `model_report.md`, `model_report_v2.md`,
`model_report_v5.md`, and `model_report_v6.md`; metric CSVs are in
`model/`, `model_v2/`, `model_v5/`, and `model_v6/`.
