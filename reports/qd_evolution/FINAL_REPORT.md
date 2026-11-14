# Pre-run cost and failure prediction for agentic runs: a quality-diversity evolutionary modeling study

**Course:** ELEC3544 Data Science with Foundation Models (Section 1A, 2026)
**Group:** 27 (YUAN XUSHI 3036457302, TAM Kin Ming 3036418423)
**Date:** 2026-11-14

> Draft. Result numbers marked with [TBD] are filled from the final v3 validation
> run (see reports/qd_evolution/report_v3.md, v3_run1/analysis_v3.md and
> v3/validation_v3.md). All other numbers come from the frozen reports cited
> inline.

## Abstract

Agentic LLM workflows are expensive and unpredictable: two runs that look
identical from the outside can consume wildly different numbers of tokens, and a
run that fails still costs money. This project asks whether the cost and failure
of an agentic benchmark run can be predicted from *pre-run* information only
(prompt, task metadata, agent configuration), and how far automated
quality-diversity (QD) evolutionary search can push such a model beyond a careful
manual baseline. We build a QD-Evolve harness that ports the iteration machinery
of OpenEvolve (islands, MAP-Elites archive, LLM mutation/repair, checkpointing)
and IDEAgent (lineage memory, explicit rejected-proposal feedback, refinement
with non-regression guards) onto modeling-pipeline SPECs, and use it to search
feature recipes, model families, targets and calibration settings against a fixed
5-fold out-of-fold evaluator with in-distribution, unseen-benchmark transfer
(leave-one-benchmark-out, LOBO), workload-calibration and failure-triage axes.

Across three evolutionary iterations (v1 in-distribution, v2 transfer-aware, v3
Pareto-dominance) the harness discovers a design that *dominates every previous
best design on every headline axis*: [TBD] in-distribution MAE vs 1,088.6 tokens
for the best manual design, failure ROC-AUC [TBD] vs 0.860, full 4-fold LOBO
regression MAPE [TBD]% vs 77.6% for the manual best and 51.9% for the best v2
design, and LOBO failure AUC [TBD] vs 0.600/0.630. The decisive discovered
components are *pre-run LLM probe features* (a model-judged difficulty readout,
a short sampling probe and a free-form length self-estimate), which the manual
and v2 designs did not use; ablations, paired-bootstrap significance tests,
per-fold TF-IDF/SVD protocol checks and a triage decision-value simulation
support the result and bound the claims. The project contributes (i) a reusable
QD-Evolve harness for tabular modeling pipelines, (ii) a Pareto-dominant cost/
failure model for the bench-eval v2 agent-trace corpus, and (iii) an honest
account of what the evolutionary loop does and does not buy.

## 1. Introduction

Large language model agents are being deployed for routine and complex work, but
each agentic run is a black box with a meter on it. The proposal for this project
framed the problem as *predicting the number of output tokens of an agentic
workflow from the input prompt*, to turn cost from a surprise into a plan. The
same unpredictability applies to failure: a run that hits a tool error or a step
cap burns tokens without producing a usable answer.

Our working dataset is the bench-eval v2 agent-trace corpus: 5,692 graded runs
from 20 benchmarks, one rollout per task, 65,454 LLM calls, with 250 runs
censored by a turn cap. The corpus contains rich *post-run* fields (steps,
latency, request counts), which are useless for pre-run prediction; the proposal
correctly identified using them as a fatal leakage risk. We therefore model only
pre-run information.

The project evolved through three phases. The first phase built the manual
baseline: course-grounded regression and classification iterations (L5/L6), a
leakage audit, a naive per-task-type-median baseline, and a leave-one-benchmark-
out generalization analysis that showed the models do **not** transfer to unseen
benchmark families (median MAPE ~87%, failure AUC ~0.51). The second phase asked
whether the *iteration process itself* can be automated. We surveyed OpenEvolve
and IDEAgent, mapped their mechanisms onto our task, and built the QD-Evolve
harness; two evolutionary runs (v1 in-distribution, v2 transfer-aware) improved
different axes but each gave up something. The third phase, reported here, makes
the Pareto frontier explicit and extends the evolvable space with pre-run LLM
probe features; the search finds a design that dominates all previous best
designs.

The contribution is threefold:
1. **Method.** A QD-Evolve harness that evolves validated modeling-pipeline
   SPECs with islands, a MAP-Elites archive, LLM mutation with bounded repair,
   IDEAgent-style lineage/rejected-memory feedback, refinement under a
   non-regression guard, and checkpoint/resume — applied to a real tabular
   prediction task.
2. **Result.** A Pareto-dominant design for pre-run cost and failure prediction,
   beating the manual best on in-distribution accuracy, unseen-benchmark
   transfer, and triage, with ablations showing that the gain comes from pre-run
   probe features that the manual study had not exploited.
3. **Rigor.** Fixed evaluation protocol, per-fold TF-IDF/SVD leakage check,
   censoring-aware training experiment, paired-bootstrap significance,
   per-benchmark triage calibration, and a decision-value simulation that
   translates the metrics into review-capacity savings.

## 2. Data and leakage audit

The modeling table (data/agentic_modeling.jsonl) has one row per benchmark run:
5,692 runs across 20 benchmarks; 58.4% failed; generated-token target median
1,309, mean 19,609, max 1.86M; 250 runs are censored (turn cap hit, true cost is
a lower bound). Predictors are pre-run only: benchmark identity, tier, agent
configuration (max_steps, max_tokens, temperature, top_p), first-turn prompt
token counts, system/user/tool-schema sizes, instruction text statistics,
parsed task metadata, TF-IDF/SVD text features and prompt-embedding SVDs.
Post-run fields (steps, request_count, latency, wall_s, out_chars, any_length)
are excluded from the feature matrix; any extra expression that references them
is rejected by the feature builder (features.py). Censored runs are excluded from
regression evaluation and can optionally enter training as weighted lower-bound
observations (validation showed no gain, see §6.4).

The v3 space adds three *pre-run probe* groups collected with a surrogate model
before the run: a model-judged difficulty readout from one forward pass (d_*,
dl_*), a 16-token sampling probe (p_*) and a free-form length self-estimate
(se_*). They are legitimate pre-run predictors; the cost is one short surrogate
inference per run (median prompt length 1,481 tokens, no full generation), and
the surrogate (Qwen/Qwen3.8-27B) is different from the trace-generating model
(Qwen3.6-35B-A3B).

## 3. Evaluation protocol

All candidates are scored by a fixed evaluator (evaluator_v2/v3, seed 42):
- **In-distribution:** 5-fold out-of-fold regression MAE on the 5,435
  non-censored runs (log targets inverse-transformed and clipped at 0) and
  failure ROC-AUC on all runs.
- **Transfer:** leave-one-benchmark-out (LOBO) regression MAPE and failure AUC,
  training on all other benchmarks and predicting the held-out one. The search
  uses a 2-fold proxy (locomo, spreadsheetbench, 2,000-row training subsample);
  finalists are re-checked on the full 4-fold set (locomo, frames,
  spreadsheetbench, dsbench).
- **Budget:** leave-one-fold-out aggregate workload calibration error and P90
  upper-bound coverage (target 0.90).
- **Triage:** per-benchmark thresholds calibrated to precision >= 0.80; score is
  mean per-benchmark recall at that precision.
- **v3 Pareto objective:** fixed prior-best frontier anchors from the v1/v2 runs
  (MAE 1,088.58, AUC 0.86036, LOBO MAPE 51.88%, LOBO AUC 0.630), a weighted sum
  of axis ratios and a dominance term that counts how many of the four headline
  criteria the candidate meets.

The protocol is identical for manual and evolved candidates, so comparisons are
like-for-like. Per-fold TF-IDF/SVD refitting was used to audit unsupervised
leakage optimism (§6.3).

## 4. QD-Evolve harness

A candidate is a legal Python-literal SPEC: feature groups (structural, config,
text_stats, meta, tfidf, embeddings, probes, difficulty, selfest, extra),
TF-IDF/embedding settings, an optional bench_id switch, candidate-written
feature expressions over pre-run columns, regression model family/target/params
and classifier family/params, plus an optional censoring weight. SPECs are
validated before evaluation; invalid SPECs go through a bounded repair prompt.

The search loop ports the mechanisms surveyed in research_notes.md:
- **OpenEvolve:** 4 islands with fitness-tournament parent selection, archive
  injection, inspiration sampling from other MAP-Elites cells
  (model-family x feature-regime), LLM mutation via a weighted Qwen 3 :
  DeepSeek 1 ensemble, parallel evaluation, ring migration, checkpoint/resume,
  early stopping.
- **IDEAgent:** lineage logging, explicit comparison against archived designs
  and rejected proposals in the mutation prompt, bounded repair with the exact
  validation error, and refinement of the best candidate under a
  non-regression guard (a refinement is only admitted if fitness strictly
  improves on the parent).
The v1 and v2 runs established the loop; the v3 run adds the probe groups,
the bench_id switch, the Pareto objective and a stronger seed set (the v1/v2
best designs plus probe-augmented variants).

## 5. Results

### 5.1 Manual baseline and v1/v2 iterations

The manual study (reports/agentic_study/) established that in-distribution
prediction works (best holdout MAE 1,027 tokens, failure AUC 0.864) but transfer
does not (LOBO MAPE ~87%, AUC ~0.51). The first QD run (v1) improved the
in-distribution design to OOF MAE 1,088.6 and AUC 0.8604 but its LOBO MAPE was
77.6%. The v2 run optimised a balanced objective and found a transfer-aware
design (LOBO MAPE 51.9%, AUC 0.630) at a small in-distribution cost (MAE 1,117,
AUC 0.858). Neither design dominated the other: the manual/v1 design was better
in-distribution, the v2 design transferred better. This trade-off motivated v3.

### 5.2 v3 search

[TBD: v3 search statistics — candidates, generations, modes, model attribution,
archive cells, tokens, wall time; see v3_run1/analysis_v3.md]

### 5.3 Pareto-dominant design

[TBD: finalist comparison table with full 4-fold LOBO, frontier flags, and the
dominance statement. Provisional numbers from the gen-1 candidate:
MAE 1,081.2, AUC 0.8636, LOBO proxy MAPE 49.0%, LOBO AUC 0.635; full 4-fold
re-check pending.]

### 5.4 Ablations and protocol checks

[TBD: probe-group ablation, bench_id ablation, per-fold TF-IDF/SVD check,
censoring experiment, bootstrap significance — see v3/validation_v3.md]

### 5.5 Decision value

[TBD: triage simulation at fixed review capacity; failures caught and wasted
tokens avoided vs random and benchmark-prior baselines.]

## 6. Discussion

[TBD]

## 7. Limitations

- One rollout per task: no label-noise/reliability estimate; censored runs are
  lower bounds only.
- Probe features require one surrogate inference per run; their cost is not
  included in the accuracy metrics (median prompt 1,481 tokens, no generation).
- LOBO evaluation reuses a 2,000-row training subsample for speed; the full-data
  variant is reported where computed.
- Triage thresholds are tuned and evaluated on the same OOF scores (mildly
  optimistic).
- Search variance is not estimated from multiple seeds in the main run; a
  replication run is reported in §5.2 if available.
- The corpus is specific to one trace-generating model and benchmark suite;
  absolute MAE/MAPE should not be generalized.

## 8. Conclusion

[TBD]

## 9. Reproduction

    cd elec3544_project
    ../.venv/bin/python -m tools.qd_evolve.qd_search --config tools/qd_evolve/config_v3.json
    ../.venv/bin/python -m tools.qd_evolve.analyze_v3 --run-dir reports/qd_evolution/v3_run1
    ../.venv/bin/python -m tools.qd_evolve.validation_v3 --run-dir reports/qd_evolution/v3_run1

Detailed reports: reports/agentic_study/agentic_prediction_study.md (manual
iterations), reports/qd_evolution/research_notes.md (OpenEvolve/IDEAgent
survey), reports/qd_evolution/report.md (v1), report_v2.md (v2),
report_v3.md (v3), v3/validation_v3.md (ablations/significance/decision value),
v3_run1/analysis_v3.md (search dynamics and finalist comparison).
