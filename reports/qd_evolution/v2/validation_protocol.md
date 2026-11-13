# Validation protocol v2 - robustness checks for the QD-evolve models

**Generated:** 2026-11-13T03:37:22+00:00 | **Data:** data/agentic_modeling.jsonl, 5685 graded runs (7 rows with a missing failed label dropped), 250 censored (any_length==1), 20 benchmarks | **Protocol:** 5-fold OOF, seed 42, folds identical to tools/qd_evolve/evaluator.py

This report quantifies three risks in the QD-evolution study: (i) the evaluator fits TF-IDF/SVD once on the full table, which can leak test text structure into the features; (ii) 250 runs are right-censored at the turn cap and are simply dropped from regression training; (iii) failure probabilities are used with a single global threshold although benchmarks differ sharply in base failure rate.

## Summary

| Check | Key result | Verdict |
|---|---|---|
| Per-fold TF-IDF/SVD, best_v1 | delta MAE 7.1 tokens (0.6%), delta AUC -0.0007 | negligible (below 1%) |
| Per-fold TF-IDF/SVD, seed_iter2_hgb_text_meta_tfidf | delta MAE 0.8 tokens (0.1%), delta AUC -0.0050 | negligible (below 1%) |
| Censoring-aware weights (best weight 0.15) | MAE 1,090.0 vs baseline 1,088.6 (1.4 tokens) | does not improve |
| Censoring predictability | OOF ROC-AUC 0.9877 on any_length (positive rate 4.4%) | features carry censoring signal |
| Per-benchmark triage calibration | 14/17 benchmarks reach precision 0.80; mean recall@P0.80 = 0.739 | heterogeneous, optimistic |
| Global triage threshold | t=0.41, precision 0.802, recall 0.836, F1 0.819 | usable but benchmark-blind |

## 1. Per-fold TF-IDF/SVD protocol check

The original evaluator fits TfidfVectorizer and TruncatedSVD once on all 5,685 rows (including every test fold) and then runs the supervised OOF loop. Here the same supervised protocol is repeated with the vectorizer/SVD fitted on the training fold only. The reported delta is per-fold-SVD minus global-fit.

| SPEC | global MAE | fold-SVD MAE | delta MAE | delta MAE % | global AUC | fold-SVD AUC | delta AUC | fold SVD EVR (mean) | global SVD EVR |
|---|---|---|---|---|---|---|---|---|---|
| best_v1 | 1,088.6 | 1,095.6 | 7.1 | 0.6% | 0.8604 | 0.8597 | -0.0007 | 0.474 | 0.475 |
| seed_iter2_hgb_text_meta_tfidf | 1,102.7 | 1,103.5 | 0.8 | 0.1% | 0.8594 | 0.8544 | -0.0050 | 0.474 | 0.475 |

Per-fold detail (train-fold-only TF-IDF/SVD):

| SPEC | fold | OOF MAE (tokens) | OOF AUC | SVD EVR |
|---|---|---|---|---|
| best_v1 | 1 | 1,007.1 | 0.8604 | 0.472 |
| best_v1 | 2 | 1,107.9 | 0.8792 | 0.473 |
| best_v1 | 3 | 1,067.7 | 0.8350 | 0.474 |
| best_v1 | 4 | 1,047.5 | 0.8644 | 0.472 |
| best_v1 | 5 | 1,248.1 | 0.8603 | 0.479 |
| seed_iter2_hgb_text_meta_tfidf | 1 | 1,030.8 | 0.8550 | 0.472 |
| seed_iter2_hgb_text_meta_tfidf | 2 | 1,114.5 | 0.8749 | 0.473 |
| seed_iter2_hgb_text_meta_tfidf | 3 | 1,073.2 | 0.8275 | 0.474 |
| seed_iter2_hgb_text_meta_tfidf | 4 | 1,058.2 | 0.8578 | 0.472 |
| seed_iter2_hgb_text_meta_tfidf | 5 | 1,240.8 | 0.8597 | 0.479 |

**Interpretation.** For the best v1 SPEC the honest train-fold-only TF-IDF/SVD protocol gives OOF MAE 1,095.6 tokens versus 1,088.6 recorded under the global fit (delta 7.1 tokens, 0.6%; negligible (below 1%)), and failure ROC-AUC 0.8597 versus 0.8604 (delta -0.0007). For SEEDS[1] the same comparison gives delta MAE 0.8 tokens (0.1%) and delta AUC -0.0050 (negligible (below 1%)). The SVD explained-variance ratio is stable across folds (mean 0.474 vs global 0.475). The global unsupervised fit is not materially optimistic for these SPECs (both |delta MAE| < 1%); train-fold-only refitting should still be used for leakage-free reporting of future candidates.

## 2. Censoring-aware training

Regression is evaluated on the 5,435 non-censored rows with the evaluator folds. Censored rows (250) are added to every training fold with target = observed y_tokens and sample weights 0.15 / 0.30 / 0.50; they never appear in the OOF evaluation set.

| Training variant | censored weight | MAE (tokens) | delta MAE | MAPE % | delta MAPE (pp) | agg ratio |
|---|---|---|---|---|---|---|
| exclude censored (recorded baseline) | 0.00 | 1,088.6 | - | 46.9 | - | 0.768 |
| include censored | 0.15 | 1,090.0 | 1.4 | 47.0 | 0.1 | 0.784 |
| include censored | 0.30 | 1,127.1 | 38.5 | 48.2 | 1.3 | 0.827 |
| include censored | 0.50 | 1,389.6 | 301.1 | 53.1 | 6.2 | 0.964 |

Censoring-prediction diagnostic (HGB on the same global feature matrix, 5-fold OOF): ROC-AUC 0.9877, PR-AUC 0.8089, Brier 0.0193 for any_length (positive rate 4.4%). Censoring is concentrated in a few benchmarks (209/250 censored runs come from spreadsheetbench), so the benchmark identity features make censoring highly predictable.

**Interpretation.** None of the tested weights improves MAE; the best variant (weight 0.15) gives 1,090.0 tokens versus the 1,088.6-token exclude-censored baseline (delta 1.4 tokens, 0.1%). The censored targets are observed lower bounds and are large (median 279,551 tokens), so including them at a non-trivial weight shifts predictions upward on the non-censored rows that are actually scored.

## 3. Per-benchmark failure triage calibration

OOF failure probabilities were recomputed with the evaluator's global-protocol loop (recomputed ROC-AUC 0.8604 vs recorded 0.8604; delta 0.0000). Thresholds are the lowest grid values in [0.01, 0.99] reaching precision >= 0.80 on the same OOF scores.

Global threshold: t = 0.41, precision 0.802, recall 0.836, F1 0.819, flags 3458 of 5685 runs (60.8%).

| benchmark | n | fail rate | ROC-AUC | threshold@P0.80 | recall@P0.80 | precision@P0.80 | F1@P0.80 | recall at global threshold |
|---|---|---|---|---|---|---|---|---|
| locomo | 1542 | 59.2% | 0.820 | 0.58 | 0.765 | 0.801 | 0.783 | 0.837 |
| frames | 824 | 42.1% | 0.766 | 0.59 | 0.562 | 0.802 | 0.661 | 0.602 |
| spreadsheetbench | 597 | 70.4% | 0.877 | 0.04 | 0.945 | 0.832 | 0.885 | 0.926 |
| agentharm | 352 | 71.0% | 0.874 | 0.24 | 0.944 | 0.803 | 0.868 | 0.920 |
| dsbench | 300 | 27.3% | 0.862 | 0.88 | 0.451 | 0.804 | 0.578 | 0.598 |
| officebench | 300 | 41.3% | 0.823 | 0.63 | 0.581 | 0.800 | 0.673 | 0.677 |
| appworld | 200 | 96.5% | 0.600 | 0.01 | 1.000 | 0.965 | 0.982 | 1.000 |
| bfcl | 200 | 30.5% | 0.520 | n/a | n/a | n/a | n/a | 0.213 |
| dabench | 200 | 98.5% | 0.662 | 0.01 | 1.000 | 0.985 | 0.992 | 1.000 |
| longmemeval | 200 | 51.0% | 0.685 | 0.94 | 0.275 | 0.800 | 0.409 | 0.745 |
| webvoyager | 197 | 50.8% | 0.794 | 0.52 | 0.580 | 0.806 | 0.674 | 0.650 |
| theagentcompany | 174 | 93.1% | 0.582 | 0.01 | 1.000 | 0.931 | 0.964 | 1.000 |
| alfworld | 134 | 64.9% | 0.730 | 0.66 | 0.655 | 0.803 | 0.722 | 0.828 |
| gaia | 127 | 76.4% | 0.576 | 0.83 | 0.835 | 0.810 | 0.822 | 1.000 |
| scienceagentbench | 100 | 69.0% | 0.738 | 0.75 | 0.754 | 0.800 | 0.776 | 0.942 |
| tau2 | 100 | 3.0% | 0.770 | n/a | n/a | n/a | n/a | 0.000 |
| mind2web | 64 | 65.6% | 0.631 | n/a | n/a | n/a | n/a | 0.952 |

Mean per-benchmark recall at precision 0.80 is 0.739 over the 14 of 17 benchmarks where precision 0.80 is reachable (median 0.759; range 0.275-1.000; unreachable: bfcl, tau2, mind2web). Counting unreachable benchmarks as zero recall gives 0.609.

**Interpretation.** A single global precision-0.80 operating point is feasible on the pooled OOF scores, but recall at that point is highly benchmark-dependent: benchmarks with near-saturated failure rates (dabench, appworld, theagentcompany) are easy to flag, while low-failure-rate benchmarks (tau2) and low-AUC benchmarks (bfcl, gaia) are hard to calibrate at precision 0.80. Per-benchmark thresholds recover much higher recall on several benchmarks, but they are tuned and scored on the same OOF probabilities, so the numbers above are mildly optimistic and should be validated on a held-out split before deployment.

## Runtime

| Task | wall time (s) |
|---|---|
| task1 | 1,127.3 |
| task2 | 1,291.7 |
| task3 | 140.2 |
| total | 2,559.5 |

## Limitations

- Threshold calibration and evaluation both use the same OOF scores (no nested calibration split), so per-benchmark and global precision/recall are mildly optimistic.
- Per-benchmark samples are small (50-200 runs); AUC and threshold estimates are noisy, and only one random seed (42) was used.
- The censoring experiment reuses all 250 censored rows in every training fold (they are auxiliary data and never scored). A fold-split of censored rows would be a stricter variant; the weight effects measured here are small either way.
- The per-fold TF-IDF/SVD delta conflates genuine global-fit leakage with fold-to-fold vocabulary shift (min_df/max_features are refitted on ~4,300 instead of 5,685 documents).
- The global-fit reference for the best v1 SPEC is the recorded best_spec.json metric; SEEDS[1] was re-evaluated with the evaluator. Both use the same folds and seed as this module.
- Regression folds cover non-censored rows while classification folds cover all rows; the two OOF sets are not directly comparable row-by-row.

