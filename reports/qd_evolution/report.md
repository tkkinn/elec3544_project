# Applying OpenEvolve / IDEAgent quality-diversity iteration to the agentic cost/failure study

**Date:** 2026-11-13
**Scope:** ELEC3544 agentic prediction study (bench-eval v2 agent-trace corpus,
5,692 graded runs). The task: predict, from pre-run information only, the total
generated tokens of an agentic benchmark run (cost) and whether it will fail.

This report documents (i) the iteration methods of the two requested systems,
OpenEvolve and IDEAgent, and (ii) a working implementation of their combined
quality-diversity (QD) search loop applied to this project, run with
Qwen/Qwen3.8-27B through the local LiteLLM gateway at four parallel requests.
The implementation, seeds, prompts, search logs and figures are committed with
this report so the run can be audited and resumed.

## Executive summary

- The research survey is in [research_notes.md](research_notes.md); both systems
  are QD search loops with the same skeleton: generate a candidate, score it with
  an automated evaluator, feed diagnostics back, repair/refine, keep a diverse
  archive, track lineages, and parallelise the sampling.
- We ported that skeleton to the modelling task as tools/qd_evolve: a fixed
  5-fold OOF evaluator (regression MAE + failure ROC-AUC, fitness =
  0.5*(1265.49/MAE) + 0.5*(AUC/0.8636)), six manual-iteration seed SPECs, four
  islands, a 7x8 MAP-Elites archive over (model family x feature regime),
  bounded repair, non-regression refinement, lineage logging, checkpoint/resume
  and four parallel LLM/evaluator workers.
- **Result:** starting from six manual-iteration seed SPECs (best fitness
  1.0757, OOF MAE 1,095 tokens, failure ROC-AUC 0.859), the loop logged 57
  candidate designs over 10 generations and filled 9 MAP-Elites cells. The best
  evolved SPEC reaches fitness 1.0794, OOF MAE 1,089 tokens and ROC-AUC 0.860: a
  measured improvement over the best manual seed under the identical protocol
  (MAE -0.55%, fitness +0.0037). The archive also contains higher-AUC Pareto
  alternatives (ROC-AUC 0.861 at MAE 1,110). 18.75% of evaluated mutation /
  refinement children improved their parent; 1 of 11 refinements was accepted
  under the non-regression rule; every mutated SPEC parsed and validated on the
  first attempt (0 repair calls needed).
- The loop is a search over modelling *designs*, not a new statistical claim:
  every candidate is evaluated by the same fixed protocol, so gains are
  directly comparable to the manual iterations.

## 1. The two iteration methods

The full survey, with file-level citations, is in
[research_notes.md](research_notes.md). Condensed:

**OpenEvolve** (open-source AlphaEvolve implementation) iterates:
seed program -> parent/inspiration sampling from an island + MAP-Elites database
-> LLM mutation (diff or rewrite, EVOLVE-BLOCK enforcement) -> cascade evaluation
-> artifact feedback (stderr/traceback/metrics injected into the next prompt) ->
admission/replacement in the archive -> ring migration between islands ->
checkpoint/resume. Quality is the evaluator score; diversity is enforced by the
archive's behaviour descriptors and novelty checks.

**IDEAgent** (agentic QD search for research ideation) iterates:
free seed -> ideator generation -> multi-agent quality evaluation (soundness
panel, non-obviousness, clarity) -> diversity judgment against accepted ideas,
historical variants and rejected memory -> admission under hard gates -> bounded
repair of near-miss candidates -> same-lineage refinement with a relative
non-regression check -> lineage and budget accounting -> request-level
checkpoint/resume. Quality and diversity are joint objectives (Yield metric);
the verifiable extension replaces rubric judges with executed programs scored by
a sandbox evaluator.

Both are "evaluate -> feedback -> repair/refine -> archive" loops. The key
transferable mechanisms are: an automated scorer as ground truth, structured
diagnostic feedback, lineage/memory of attempts (including rejected ones), a
quality-diversity archive with explicit behaviour descriptors, bounded repair,
non-regression refinement, and parallel sampling with checkpointing.

## 2. How the methods were applied here

The candidate is a modelling-pipeline SPEC (Python/JSON literal): feature groups
(structural, config, text statistics, task metadata, TF-IDF/SVD, prompt-embedding
SVD, candidate-written expressions), regression model + target transform, and
failure classifier + calibration. The evaluator is fixed and leakage-audited:
post-run columns are forbidden, and an extra expression that references one
raises a validation error.

| Mechanism (source) | Implementation in tools/qd_evolve |
|---|---|
| Initial/seed programs (OpenEvolve) | six SPECs in initial_program.py reproducing manual iterations 1-4 plus linear, embedding and kernel baselines |
| Island populations (OpenEvolve) | 4 islands, population size 6, fitness-tournament parent selection with archive injection |
| MAP-Elites archive + behaviour descriptors (OpenEvolve) | 7 model families x 8 feature regimes = 56 cells; best fitness per cell; archive occupancy and empty cells are shown to the mutator |
| Inspiration sampling / double selection (OpenEvolve) | top archive candidate + candidates from other cells + elite from another island, included in every mutation prompt |
| Artifact feedback (OpenEvolve) | evaluator metrics, worst-MAE benchmarks, lowest-AUC benchmarks, MAPE and aggregate error are injected into mutation and refinement prompts |
| LLM mutation ensemble (OpenEvolve) | single served model Qwen/Qwen3.8-27B via LiteLLM; 4 parallel requests per generation; thinking disabled for throughput |
| Bounded repair (IDEAgent) | invalid SPECs are repaired up to 2 times with the validator error; unrepaired candidates are rejected fail-closed and never evaluated |
| Refinement + non-regression (IDEAgent) | the best accepted candidate (or the global best every other generation) is refined; a child is admitted only if its fitness strictly improves on the parent |
| Lineage + sequential memory (IDEAgent) | lineage.jsonl parent/child/inspiration edges; recently rejected candidates and errors are injected into the mutation prompt |
| Diversity objective (IDEAgent Yield analogue) | archive-cell coverage is tracked per generation and reported as a QD metric; mutation prompts list occupied and empty cells |
| Parallel evaluation (OpenEvolve) | 4 evaluator processes; 4 concurrent LLM requests |
| Checkpoint/resume (both) | checkpoint.json after every generation, --resume continues from the last generation; the reported run used it to add a second phase |
| Early stopping | patience 5 generations without archive improvement, 40-minute budget |

Note the fidelity boundary: OpenEvolve mutates arbitrary program code with
diff/EVOLVE-BLOCK edits; here the mutator edits a structured SPEC instead, which
keeps the evaluator contract and the leakage audit intact. This is closest to
IDEAgent's *verifiable* variant, where the quality signal is an executed,
automated scorer rather than an LLM rubric.

## 3. Experimental protocol

- Data: data/agentic_modeling.jsonl, 5,692 graded runs, 20 benchmarks,
  58.4% failure rate. Regression target: y_tokens on the 5,442 non-censored runs
  (any_length == 0). Classification target: failed on all runs.
- Features: pre-run only. Post-run columns (steps, request_count, latency,
  wall_s, any_length, y_tokens, failed, ...) are excluded and cannot be used in
  extra expressions.
- Evaluation: 5-fold out-of-fold CV, seed 42; MAE in tokens after inverse
  transform and clipping at 0; ROC-AUC of OOF failure probabilities. Secondary:
  MAPE, aggregate workload error, PR-AUC, Brier, tuned-threshold F1.
- Fitness: 0.5*(1265.49/MAE) + 0.5*(AUC/0.8636), where 1265.49 is the measured
  per-task-type-median OOF MAE baseline and 0.8636 the best manual classifier.
  Fitness 1.0 = naive cost baseline + best manual classifier.
- Seeds: the six manual-iteration SPECs are evaluated first; their best fitness
  is the "human baseline" for the search.
- Model: Qwen/Qwen3.8-27B through the LiteLLM gateway
  (http://127.0.0.1:4000), 4 parallel requests, thinking disabled for mutation
  calls; temperature 0.75; max_tokens 8192.
- Budget: 40 minutes per phase, 14-generation cap, early stop after 5
  generations without archive improvement. The run was executed in two phases:
  phase 1 stopped at the 40-minute budget after generation 7; phase 2 resumed
  from checkpoint.json (demonstrating resume) and ran generations 8-10 before
  its own 25-minute budget.

## 4. Results

### 4.1 Manual seeds (gen 0)

| Seed SPEC | fitness | OOF MAE (tokens) | failure ROC-AUC | archive cell |
|---|---|---|---|---|
| iter4_rf_nopca | 1.0757 | 1,095 | 0.859 | forest/tfidf |
| iter2_hgb_text_meta_tfidf | 1.0714 | 1,103 | 0.859 | boosting/tfidf |
| embedding_hgb | 1.0542 | 1,120 | 0.845 | boosting/embeddings |
| iter1_rf_structural_text | 0.9926 | 1,148 | 0.763 | forest/text |
| knn_logistic_tfidf | 0.9729 | 1,169 | 0.746 | kernel/tfidf |
| course_ridge_logistic | 0.9387 | 1,227 | 0.730 | linear/text |

For context, the manual modelling study reported a 1,027-token holdout MAE
(iteration 2) and 1,005-token holdout MAE (iteration 4 random forest), with
failure ROC-AUC 0.864. Those were 80/20 holdout numbers; the table above uses
the stricter 5-fold OOF protocol shared by every candidate, so the seed MAEs are
higher by construction.

### 4.2 Evolution

The run used the configuration in tools/qd_evolve/config.json (4 islands, 4
parallel LLM requests, 4 evaluator processes, 14-generation cap, 40-minute
budget). Phase 1 stopped at the budget after generation 7; phase 2 resumed from
the checkpoint and added generations 8-10.

| generation | wall time (s) | evaluated | archive cells | best fitness | LLM tokens |
|---|---|---|---|---|---|
| 1 | 238 | 5 | 7 | 1.0757 | 20,008 |
| 2 | 223 | 4 | 7 | 1.0757 | 20,693 |
| 3 | 317 | 5 | 9 | 1.0757 | 21,764 |
| 4 | 336 | 5 | 9 | 1.0757 | 22,584 |
| 5 | 291 | 5 | 9 | 1.0757 | 21,253 |
| 6 | 574 | 5 | 9 | 1.0788 | 20,802 |
| 7 | 463 | 4 | 9 | 1.0788 | 23,084 |
| 8 (resume) | 617 | 5 | 9 | 1.0788 | 22,859 |
| 9 (resume) | 622 | 5 | 9 | 1.0788 | 23,438 |
| 10 (resume) | 619 | 5 | 9 | **1.0794** | 23,496 |

**Best evolved SPEC** (g10_hgbq_tfidf_clf63_extra, island 3 "combine" mutation
from the iteration-4/boosting lineage): the same structural/config/text/meta/
TF-IDF recipe plus five structural-density expressions, a deeper
HistGradientBoosting median-quantile regressor (max_iter 800, learning_rate
0.03, max_leaf_nodes 63, min_samples_leaf 5) and a wider failure classifier
(max_iter 500, learning_rate 0.05, max_leaf_nodes 63, min_samples_leaf 8,
l2_regularization 1.5). Metrics: fitness 1.0794, OOF MAE 1,088.6 tokens, MAPE
46.9%, aggregate workload error 23.2%, failure ROC-AUC 0.8604, PR-AUC 0.893,
tuned-threshold F1 0.822. The full SPEC is in best_spec.json.

| candidate | gen | mode | fitness | OOF MAE | failure AUC | archive cell |
|---|---|---|---|---|---|---|
| g10_hgbq_tfidf_clf63_extra | 10 | combine | **1.0794** | 1,089 | 0.860 | boosting/tfidf |
| g6_hgbq_tfidf_800 | 6 | model | 1.0788 | 1,089 | 0.859 | boosting/tfidf |
| g5_xgb_tfidf_400 | 5 | combine | 1.0683 | 1,110 | **0.861** | boosting/tfidf |
| embed_hgb_tuned_extra_v2 | 4 | exploit | 1.0674 | 1,112 | 0.861 | boosting/tfidf |
| iter4_rf_nopca (seed) | 0 | seed | 1.0757 | 1,095 | 0.859 | forest/tfidf |
| forest_hgb_quantile_emb | 3 | combine | 1.0728 | 1,097 | 0.857 | forest/embeddings |

The Pareto front over (MAE, AUC) contains the best-fitness candidate and two
higher-AUC alternatives, so the archive is genuinely quality-diverse rather
than a single lineage: see figs/qd_scatter.png and figs/archive_heatmap.png.
Figure files: figs/fitness_trajectory.png, figs/tokens_per_gen.png,
figs/qd_scatter.png, figs/archive_heatmap.png, figs/delta_by_mode.png.

**Archive and lineage statistics**

- 9 of 56 MAP-Elites cells occupied: boosting/tfidf (best 1.0794),
  forest/tfidf (1.0757), boosting/embeddings (1.0662), forest/embeddings
  (1.0728), linear/tfidf (1.0342), boosting/meta (1.0536), forest/text (0.9926),
  kernel/tfidf (0.9729), linear/text (0.9387).
- 49 lineage edges logged; 18.75% of evaluated mutation/refinement children
  improved their parent; the largest single improvement was +0.0782 (a combine
  mutation from the ridge/logistic seed to a linear/tfidf design).
- Improvement by mode: exploit 4, combine 3, model 1, refine 1, feature 0.
- Repair: 0 repair calls were needed - all 40 mutated SPECs parsed and passed
  validation on the first attempt (the schema-constrained prompt plus validator
  worked as intended); 2 evaluations failed at runtime (TF-IDF on env_spec
  produced an empty vocabulary for two feature-mode candidates) and were logged
  fail-closed.
- Refinement: 11 attempts, 1 accepted (1.0691 from a 1.0664 parent); the other
  10 were rejected by the non-regression rule, including the initial refinement
  of the best manual seed (1.0721 < 1.0757). This is the IDEAgent safeguard
  working as designed: refinement cannot degrade the archive.
- Status accounting: 57 candidates logged = 6 seeds + 40 mutations + 11
  refinements; 55 evaluated OK, 2 runtime errors, 0 schema-invalid candidates.

### 4.3 Cost

The two phases consumed 259,777 LLM tokens (prompt + completion, thinking
disabled for mutation calls) and 4,614 s of wall time (2,756 s phase 1 + 1,858 s
phase 2) with 4 parallel requests and 4 parallel evaluator processes: about
4,558 tokens and 81 s of wall time per logged candidate. Evaluation, not
generation, dominates the cost: a mutation call takes about 10-20 s, while a
5-fold OOF evaluation of a heavy candidate (RF/HGB with 100 TF-IDF components)
takes 30-300 s. The heaviest generations (574-622 s) included refinement
evaluations of deep boosting models.

## 5. What the QD loop contributed

1. **The loop improved on the human baseline under the shared protocol.**
   The best evolved SPEC reduces OOF MAE from 1,095 to 1,089 tokens and raises
   failure AUC from 0.859 to 0.860, i.e. fitness 1.0757 -> 1.0794 (+0.0037).
   The gain is small because the manual iteration-4 seed was already strong and
   because the run was budget-limited; the manual study itself needed four
   iterations to move holdout MAE from 1,188 to 1,005. The improvement was found
   only after resuming for three more generations, which is direct evidence for
   the value of checkpoint/resume and of sustained search.

2. **Search operators differ in yield.** Exploit (parameter/feature tweaks on a
   near-best parent) and combine (cross-island recombination) produced most of
   the accepted improvements; model-family switches produced one; feature
   exploration produced none in this run. Once structural + metadata + TF-IDF
   features are present, extra feature groups did not help, while regressor
   capacity/learning-rate tuning did - consistent with the manual study's
   finding that the model, not more text features, was the lever. The final
   best design did add five cheap structural-density expressions, but only as
   part of a combine mutation that also widened the classifier.

3. **Quality-diversity, not just quality.** The archive spans 9 cells across
   boosting, forest, linear and kernel families and text/tfidf/meta/embedding
   feature regimes, and the Pareto front exposes AUC-oriented alternatives
   (0.861 at 1,110 MAE). A pure hill-climber would have stopped at the
   best-fitness lineage and never recorded these trade-offs.

4. **The safety mechanisms matter.** Bounded repair was never needed because
   the SPEC contract is enforced by the prompt and validator; the
   non-regression refinement rule rejected 10 of 11 refinements, including one
   on the best seed, so the archive was never degraded by a bad "improvement".
   Runtime failures were logged and skipped instead of crashing the search, and
   the checkpoint made a second phase possible without re-paying the seed and
   generation cost.

5. **The iteration method is the transferable contribution.** The manual study
   produced 4 designs over its iterations; the QD loop produced 57 evaluated
   designs, 49 lineage edges, 9 archive cells and a Pareto front in about 77
   minutes of wall time with a single 27B model at 4-way parallelism. The same
   harness can be re-run against any evaluator (e.g. LOBO generalization,
   reliability metrics) without changing the search code.

## 6. Limitations and threats to validity

- The evaluator uses globally fitted unsupervised TF-IDF/SVD and embedding/SVD
  bases (label-free) for speed; this is mildly optimistic versus a per-fold fit.
  All seeds and evolved candidates share the same protocol, so comparisons are
  internally consistent but not identical to the manual study's per-fold setup.
- MAP-Elites cells are coarse (model family x feature regime); the archive is a
  diversity device, not evidence that every cell is equally useful. Only 9 of 56
  cells were filled, so the diversity objective is only partially exercised.
- The search is short (10 generations, 4 islands) and the mutation operator is a
  single 27B model with thinking disabled; a larger budget, thinking-enabled
  mutation, or a model ensemble could explore further. The 2 runtime failures
  (empty TF-IDF vocabulary on env_spec) were not repaired automatically.
- Fitness combines MAE and AUC with fixed weights; a different weighting would
  change the selected candidate. The Pareto front is reported so the trade-off
  is visible.
- The corpus has one rollout per task, so no reliability/repeat-run analysis is
  possible here (as in the original study).
- The LLM's SPEC choices are constrained to the provided feature groups and model
  library; the loop searches designs within that vocabulary, not arbitrary code.
- The manual study's headline numbers (holdout MAE 1,005-1,027, AUC 0.864) are
  not directly comparable to the OOF numbers reported here; the seeds were
  re-measured under the shared protocol before evolution started.

## 7. Reproduction

    cd elec3544_project
    ../.venv/bin/python -m tools.qd_evolve.qd_search \
        --config tools/qd_evolve/config.json
    ../.venv/bin/python -m tools.qd_evolve.qd_search \
        --config tools/qd_evolve/config.json --resume \
        --generations 14 --time-budget 1500
    ../.venv/bin/python -m tools.qd_evolve.analyze_qd \
        --run-dir reports/qd_evolution/run1

Outputs: reports/qd_evolution/run1/{search_log.jsonl, lineage.jsonl,
archive.json, best_spec.json, generations.jsonl, summary.json, analysis.json,
checkpoint.json, figs/}. The seed metrics were re-measured under the shared
protocol; the per-task-type-median baseline is 1265.49 tokens. The harness
requires the local LiteLLM gateway (Qwen/Qwen3.8-27B) and the workspace venv
(see tools/qd_evolve/README.md).

## 8. Sources

- OpenEvolve: github.com/algorithmicsuperintelligence/openevolve (README,
  docs/how-it-works.md, docs/configuration.md, openevolve/{config,controller,
  database,evaluator,process_parallel}.py, prompt/sampler.py, llm/ensemble.py).
- IDEAgent: github.com/declare-lab/IDEAgent (README, configs/ideagent.yaml,
  ideagent/{generation_loop,agents,archive,quality_eval,diversity_judge,
  diversity_metrics,request_checkpoint}.py, verifiable/README.md);
  arXiv:2607.22375.
- Project context: reports/agentic_study/agentic_prediction_study.md,
  reports/agentic_study/methodology_and_pca.md, README.md.
