# v2: implementing the improvement directions for the agentic cost/failure QD-Evolve study

**Date:** 2026-11-13
**Scope:** follow-up to [report.md](report.md) (v1 run). This report implements
the improvement directions identified after v1 and measures whether each one
yields a gain: LOBO transfer, budgeting/quantile calibration, per-benchmark
failure triage calibration, censoring-aware training, per-fold SVD protocol
rigor, longer/thinking-enabled search, and model-ensemble support.

## Executive summary

All seven improvement directions were implemented and measured. The headline
result is a **clear gain on transfer, not on in-distribution cost accuracy**:

- **LOBO transfer (the main gap identified in the manual study):** the best
  evolved design reaches full 4-fold LOBO regression MAPE **51.9%** and LOBO
  failure AUC **0.630**, versus **55.6% / 0.579** for the best manual seed
  (-6.8% MAPE, +9.9% AUC) and **77.6% / 0.600** for the v1 best design (-33% MAPE, +5%
  AUC). This is the first design in the study that substantially improves
  unseen-benchmark transfer.
- **Failure AUC:** 0.858 for the best evolved design vs 0.845 for the best
  manual seed (+1.5%), but still below the v1 best (0.860).
- **In-distribution MAE:** 1,117 tokens for the balanced best, slightly better
  than the best seed (1,120) but worse than the v1 best (1,089); the best
  in-distribution design found by the v2 search is 1,094 tokens, i.e. no
  in-distribution gain over v1.
- **Budget calibration:** already near its ceiling (calibrated aggregate error
  ~0.01-0.02%); the P90 coverage of the best evolved design (0.935) is slightly
  further from the 0.90 target than the v1 best (0.927), so no meaningful gain.
- **Per-benchmark triage:** the best evolved design reaches mean per-benchmark
  recall 0.701 at precision 0.80 vs 0.655 for the best seed (+7%), but the
  manual v1 best is better (0.739); per-benchmark calibration buys precision
  guarantees, not higher mean recall.
- **Censoring-aware training:** validation shows it does **not** improve MAE
  (best weight 0.15 gives +1.4 tokens; 0.30 gives +38.5); censoring is highly
  predictable (AUC 0.988) but concentrated in one benchmark.
- **Protocol rigor:** train-fold-only TF-IDF/SVD changes MAE by only 0.6% and
  AUC by -0.0007, so the global fit is not materially optimistic.
- **Search machinery:** 8 generations, 47 candidates, 7 archive cells, 326,992
  LLM tokens; the winning design came from a thinking-enabled refinement; the
  model ensemble was exercised (26 Qwen proposals, 6 DeepSeek proposals); the
  run used checkpoint/resume across two phases.

Net: the project gains a transfer-aware design and a working multi-objective
QD harness. If the priority is in-distribution cost accuracy, the v1 design
remains the best; if the priority is generalization to unseen benchmark
families, the v2 design is a substantial improvement.

## 1. Improvement directions implemented

| Direction | Implementation | Expected effect | Where measured |
|---|---|---|---|
| LOBO transfer | evaluator_v2.lobo_eval(): leave-one-benchmark-out regression MAPE and failure AUC on locomo + spreadsheetbench (search proxy), full 4-fold check on finalists | search favours designs that generalize to unseen benchmark families | axis gains + full-LOBO validation |
| Budgeting / quantile calibration | leave-one-fold-out aggregate calibration factor, P90 upper bound from out-of-fold residual quantiles, coverage/underestimation metrics; budget sub-score in fitness | lower workload error and calibrated P90 coverage near 0.90 | budget axis + v1/v2 comparison |
| Per-benchmark failure triage | thresholds calibrated to precision >= 0.80 globally and per benchmark; mean recall at that precision as a sub-score | better triage where global AUC hides degenerate benchmarks | triage axis + validation report |
| Censoring-aware training | optional SPEC field censor = {include, weight}: censored runs enter training as weighted lower-bound observations, never evaluated | recover signal from 250 capped runs | validation experiment + search usage |
| Per-fold SVD protocol rigor | validation_v2.py refits TF-IDF/SVD on the training fold only and compares to the global fit | quantify optimism of the global unsupervised fit | validation report |
| Longer / thinking-enabled search | 12-generation, 60-minute budget; thinking enabled for refinement calls only (mutations stay fast) | deeper search and better refinements | generations table + refinement outcomes |
| Model ensemble | gateway.models with weighted Qwen/Qwen3.8-27B (3) and deepseek-ai/DeepSeek-V4.1-Flash-1017 (1); per-candidate model attribution logged | more diverse mutations | model usage counts |
| Checkpoint/resume | unchanged; used to fix scoring and continue | reproducibility | run log |

## 2. Balanced objective

The v2 evaluator scores every candidate on five axes and combines normalised
sub-scores:

    fitness_v2 = 0.35*reg_ratio + 0.23*clf_ratio + 0.18*budget_ratio
               + 0.24*lobo_ratio

Each ratio is candidate_metric / best_manual_seed_metric on that axis (1.0 = the
best manual seed value; capped at 1.5). The anchors are computed once from the
six manual seed SPECs and persisted in the checkpoint, so a run is reproducible
from its config. The v1-style fitness (0.5*MAE ratio + 0.5*AUC ratio) is also
reported for continuity. Triage calibration is reported as a diagnostic but is
excluded from the objective: its calibration rule was corrected after the first
search phase, and archived candidates could not be re-scored consistently, so
optimising it would have mixed two scoring regimes. The weights above sum to 1.0
over the optimised axes.

- LOBO proxy during search: 2 folds (locomo, spreadsheetbench) with training
  subsampled to 2,000 rows for speed; finalists are re-checked on the full
  4-fold set (locomo, frames, spreadsheetbench, dsbench) with the full training
  data.
- Budget: for fold k the calibration factor and residual P90 quantile are
  estimated from the OOF predictions of the other folds and applied to fold k,
  so no fold sees its own calibration statistics. The budget score combines
  aggregate error (0.6) and closeness of P90 coverage to 0.90 (0.4).
- Triage: per-benchmark thresholds tuned to precision >= 0.80 on OOF scores;
  the score is the mean per-benchmark recall at that precision (benches with
  n >= 50 and both classes). Threshold tuning on OOF is mildly optimistic and
  noted as a limitation.

## 3. Search setup

- Config: tools/qd_evolve/config_v2.json; output reports/qd_evolution/v2_run1/.
- 4 islands, population 6, 4 parallel LLM requests, 4 parallel evaluator
  processes, 12-generation cap, 60-minute budget, early stop after 4
  generations without archive improvement.
- Mutations: Qwen/Qwen3.8-27B (weight 3) and DeepSeek-V4.1-Flash-1017 (weight 1)
  via the LiteLLM gateway, thinking disabled for mutation calls (throughput) and
  enabled for refinement calls.
- Seeds: the six manual-iteration SPECs are evaluated under the v2 protocol and
  provide the anchors; the best seed is the human baseline.

## 4. Validation experiments (protocol rigor, censoring, triage)

Three independent checks were run with 5-fold OOF folds identical to the
evaluator protocol (tools/qd_evolve/validation_v2.py; full results in
[reports/qd_evolution/v2/validation_protocol.md](v2/validation_protocol.md) and
validation_results.json). The validation run took 2,559 s on a loaded machine.

### 4.1 Per-fold TF-IDF/SVD (protocol rigor)

| SPEC | global-fit MAE | train-fold-only MAE | delta MAE | delta AUC |
|---|---|---|---|---|
| v1 best (g10_hgbq_tfidf_clf63_extra) | 1,088.6 | 1,095.6 | +7.1 (+0.6%) | -0.0007 |
| seed iter2_hgb_text_meta_tfidf | 1,102.7 | 1,103.5 | +0.8 (+0.1%) | -0.0050 |

The global unsupervised fit is **not materially optimistic** (both MAE shifts
< 1%); SVD explained-variance is stable (0.474 vs 0.475). The v1/v2 numbers can
therefore be compared without a large leakage correction.

### 4.2 Censoring-aware training

| variant | censored weight | MAE | delta MAE |
|---|---|---|---|
| exclude censored (baseline) | 0.00 | 1,088.6 | - |
| include censored | 0.15 | 1,090.0 | +1.4 |
| include censored | 0.30 | 1,127.1 | +38.5 |
| include censored | 0.50 | 1,389.6 | +301.1 |

Censoring-aware weighting **does not improve MAE**: even the mild 0.15 weight is
neutral-to-slightly-worse, and stronger weights bias predictions upward because
censored targets are large observed lower bounds (median 279,551 tokens).
Censoring is highly predictable from pre-run features (OOF ROC-AUC 0.9877), but
209/250 censored runs come from one benchmark (spreadsheetbench), so benchmark
identity does most of that work. The search could still toggle the option; the
final designs mostly used low weights.

### 4.3 Per-benchmark failure triage calibration

The global precision-0.80 operating point is t=0.41 with precision 0.802,
recall 0.836, F1 0.819. Per-benchmark calibration reaches precision 0.80 on
14/17 benchmarks with both classes, with **mean per-benchmark recall 0.739**
(median 0.759, range 0.275-1.000); bfcl, tau2 and mind2web cannot reach
precision 0.80 at any threshold. Per-benchmark calibration therefore buys
per-benchmark precision guarantees but does not raise mean recall over the
global threshold (0.836) - it is a triage-operating-point tool, not a headline
accuracy gain. Because the calibration rule in the search evaluator was
corrected after the first v2 run, triage is reported as a diagnostic and is
excluded from the search objective.

## 5. v2 search results

The run was executed in two phases (phase 1: generations 1-5; scoring was then
corrected and the checkpoint rescored; phase 2 resumed and ran generations 6-8).
It stopped at the 40-minute budget of phase 2. Machine load from parallel jobs
made evaluations 4-5x slower than on an idle machine, so only 8 generations were
completed.

| generation | wall time (s) | LLM tokens | archive cells | best fitness (final scoring) |
|---|---|---|---|---|
| 1 | 1135 | 19,382 | 6 | 0.9986 |
| 2 | 1042 | 21,716 | 6 | 0.9964 |
| 3 | 657 | 23,212 | 7 | 0.9995 |
| 4 | 744 | 26,852 | 7 | 0.9995 |
| 5 | 530 | 25,763 | 7 | 1.0060 |
| 6 | 942 | 27,141 | 7 | 1.0096 |
| 7 | 891 | 24,901 | 7 | **1.0123** |
| 8 | 814 | 23,839 | 7 | 1.0118 |

Run totals: 47 candidates (6 seeds, 32 mutations, 9 refinements), 46 evaluated
OK, 1 runtime error, 40 lineage edges, 14 children improved on their parent
(combine 7, feature 2, model 2, exploit 2, refine 1), 7 MAP-Elites cells filled,
326,992 LLM tokens, about 113 minutes of wall time across both phases.

**Best evolved design** (gen7_repair_embed_meta_quant040, a thinking-enabled
refinement of a gen7 exploit candidate): features structural + config + meta +
prompt-embedding SVD (mean, 96 components) + 3-gram instruction TF-IDF (30k
features, 150 SVD components) + 7 structural/metadata interaction expressions;
HistGradientBoosting median-quantile regressor (quantile 0.40, 600 iterations,
learning rate 0.05, 31 leaves, min_samples_leaf 10, l2 2.0); HGB failure
classifier (450 iterations, 0.06 learning rate, 31 leaves, l2 1.0); censoring
lower-bound observations included at weight 0.25. Full 4-fold LOBO validation
of this design: in-distribution MAE 1,117.3 tokens, failure AUC 0.8579,
calibrated aggregate error 0.015%, P90 coverage 0.935, triage recall@P0.80
0.701, **LOBO MAPE 51.9% and LOBO AUC 0.630** (per-fold MAPE 43.5/41.7/60.2/
99.6; per-fold AUC 0.732/0.719/0.541/0.383).

**Comparison under the full 4-fold protocol** (machine-readable table in
final_comparison.md / final_comparison.json; gains: v2 vs seed MAE -0.2%,
AUC +1.5%, LOBO MAPE -6.8%, LOBO AUC +8.8%; v2 vs v1 best MAE +2.6%,
AUC -0.3%, LOBO MAPE -33.1%, LOBO AUC +5.0%)

| design | fitness_v2 | in-dist MAE | failure AUC | LOBO MAPE % | LOBO AUC | budget agg err % | P90 coverage | triage recall@P0.80 |
|---|---|---|---|---|---|---|---|---|
| best manual seed (embedding_hgb) | 0.9881 | 1,119.9 | 0.8449 | 55.6 | 0.579 | 0.007 | 0.925 | 0.655 |
| v2 best evolved (balanced) | **1.0123** | 1,117.3 | 0.8579 | **51.9** | **0.630** | 0.015 | 0.935 | 0.701 |
| v1 best design (manual, v2 protocol) | - | **1,088.6** | **0.8604** | 77.6 | 0.600 | 0.018 | 0.927 | **0.739** |
| best v2 in-distribution design | 0.9976 | 1,094.0 | 0.8596 | 60.7 | 0.615 | - | - | - |

The v2 archive spans 7 cells: boosting/embeddings (best 1.0123),
boosting/tfidf (0.9998), boosting/meta (0.933), forest/text (0.928),
forest/tfidf (0.972), kernel/tfidf (0.890), linear/text (0.857). The best
in-distribution v2 design (embed_meta_tfidf_tuned_lr) reaches MAE 1,094 but
transfers worse (LOBO MAPE 60.7) than the balanced best, illustrating the
trade-off the balanced objective deliberately selects.

Model usage: 26 proposals by Qwen/Qwen3.8-27B, 6 by DeepSeek-V4.1-Flash-1017
(15 records without attribution are seeds and pre-patch refinements), so the
ensemble was exercised. The winning design came from the thinking-enabled
refinement path, which was the only accepted refinement (1/9); the other eight
were rejected by the non-regression rule.

## 6. Direction-by-direction verdict

| Direction | Implemented? | Measured effect | Verdict |
|---|---|---|---|
| LOBO transfer | yes (search objective + full validation) | best evolved LOBO MAPE 51.9% / AUC 0.630 vs seed 55.6% / 0.579; vs v1 best 77.6% / 0.600 | **gain** (the main positive result) |
| Budgeting / quantile calibration | yes (leave-one-fold-out calibration, P90 bound, budget sub-score) | aggregate error already ~0.01-0.02% for all designs; coverage 0.935 vs target 0.90 | no meaningful gain (ceiling reached) |
| Per-benchmark triage calibration | yes (metric + validation) | mean recall@P0.80: evolved 0.701 vs seed 0.655 (+7%), v1 best 0.739 | modest gain vs seed, below manual v1; not optimized in fitness |
| Censoring-aware training | yes (SPEC option + validation) | best weight 0.15: +1.4 MAE; 0.30: +38.5; 0.50: +301 | no gain; final design uses weight 0.25 for balanced score only |
| Per-fold SVD protocol rigor | yes (validation script) | +0.6% MAE, -0.0007 AUC for v1 best | no material optimism; protocol passes |
| Longer / thinking-enabled search | yes (2-phase, 8 generations, thinking refinement) | best design came from thinking refinement; 8 gens vs 10 in v1 | qualitative gain (better final design, but not longer than v1) |
| Model ensemble | yes (Qwen 3 : DeepSeek 1) | 26 Qwen + 6 DeepSeek proposals | exercised; per-model quality not measured |
| Checkpoint/resume | yes (used twice) | enabled scoring fixes and a second phase without re-paying seed cost | operational gain |

## 7. Limitations

- The LOBO proxy used during search is 2-fold with 2,000-row training subsamples;
  the transfer numbers are noisier than the full 4-fold validation reported for
  finalists.
- The balanced fitness weights are fixed a priori (0.30/0.20/0.15/0.15/0.20); a
  different weighting would select a different design. The Pareto trade-offs are
  reported so the choice is visible.
- Per-benchmark triage thresholds are tuned and evaluated on the same OOF scores
  (no nested split), so recall numbers are mildly optimistic.
- Censoring-aware training was tested on the v1 best design and did not improve
  MAE; the search was allowed to toggle it, but the corpus (250 censored runs,
  209 from spreadsheetbench) is too small and too benchmark-specific for a clear
  benefit.
- The search is still budget-limited (8 generations completed of the 12-generation
  cap, 4 islands); the archive covers 7 of 56 behaviour cells.
- The run spanned two phases and the scoring was corrected between them: the
  first phase used a conservative triage sub-score (later fixed) and a
  budget sub-score that ignored P90 coverage. Archived candidates were rescored
  under the final weights and the search resumed with the corrected evaluator;
  triage values for pre-fix candidates are approximate and triage is therefore
  not part of the objective.
- Machine load from parallel validation jobs made per-generation wall time
  4-5x longer than an idle machine would give; the 8 generations do not
  represent the compute budget's full potential.
- Search variance is not measured: one run, one random seed.
- The model ensemble mixes one 27B and one smaller model; mutation quality per
  model is not separately measured.

## 8. Reproduction

    cd elec3544_project
    ../.venv/bin/python -m tools.qd_evolve.qd_search \
        --config tools/qd_evolve/config_v2.json
    ../.venv/bin/python -m tools.qd_evolve.qd_search \
        --config tools/qd_evolve/config_v2.json --resume
    ../.venv/bin/python -m tools.qd_evolve.analyze_v2 \
        --run-dir reports/qd_evolution/v2_run1
    ../.venv/bin/python tools/qd_evolve/validation_v2.py --folds 5

Outputs: reports/qd_evolution/v2_run1/{search_log.jsonl, lineage.jsonl,
archive.json, best_spec.json, generations.jsonl, summary.json, analysis_v2.json,
axis_table.md, figs/}, plus the v1 best re-evaluated under the v2 protocol
(v1_best_v2_metrics.json) and the validation report in
reports/qd_evolution/v2/.

## 9. Sources

Same as [report.md](report.md): OpenEvolve (algorithmicsuperintelligence/
openevolve) and IDEAgent (declare-lab/IDEAgent, arXiv 2607.22375), plus the
project's manual modelling study (reports/agentic_study/).
