# QD-Evolve: quality-diversity evolutionary search over modeling pipelines

This directory ports the iteration methods of two quality-diversity (QD) search
systems -- OpenEvolve (evolutionary coding agent, open-source AlphaEvolve
implementation) and IDEAgent (agentic QD search for research ideation) -- onto
this repository's agentic cost/failure prediction task.

The survey of both systems and the mechanism-by-mechanism mapping is in
[reports/qd_evolution/research_notes.md](../../reports/qd_evolution/research_notes.md).

## What is evolved

A candidate is a legal Python-literal SPEC describing a complete pre-run
modeling pipeline for data/agentic_modeling.jsonl:

    SPEC = {
      "name": "...", "rationale": "...",
      "features": {"groups": [...], "tfidf": {...}, "embeddings": {...},
                   "scale_num": bool, "extra": ["expr", ...]},
      "reg": {"model": "...", "target": "log1p|sqrt|log10|raw", "params": {...}},
      "clf": {"model": "...", "calibrate": "none|isotonic|aggregate", "params": {...}}
    }

Feature groups: structural, config, text_stats, meta, tfidf, embeddings, extra.
Model families: gradient boosting (HGB quantile/L2/absolute/poisson, sklearn GB,
XGBoost), forests (RF, ExtraTrees), trees, linear (ridge/lasso/elasticnet/linear/
logistic), kernel (KNN/SVR), neural (MLP). Extra expressions are numpy/pandas
strings over the pre-run columns only; post-run columns raise SpecError.

## Evaluation (fixed, leakage-audited)

evaluator.py runs 5-fold out-of-fold CV with seed 42:

  * regression MAE on the 5,442 non-censored runs (log targets are
    inverse-transformed and clipped at 0);
  * failure ROC-AUC on all 5,692 runs;
  * MAPE, aggregate workload error, PR-AUC, Brier and tuned-threshold F1 as
    secondary metrics;
  * fitness = 0.5 * (1265.49 / MAE) + 0.5 * (AUC / 0.8636), where 1265.49 is the
    per-task-type-median OOF MAE baseline and 0.8636 the best manual classifier
    from modelling iterations 2/4.

TF-IDF/SVD and prompt-embedding/SVD bases are fitted once globally (unsupervised,
label-free); this is a deliberate speed/fidelity trade-off documented in the
report.

## Search loop

qd_search.py implements the combined iteration loop:

  1. seed phase: the six SPECs in initial_program.py reproduce manual modelling
     iterations 1-4 and are evaluated and inserted into the archive;
  2. per generation, for each of 4 islands: fitness-tournament parent selection
     with archive injection, inspiration sampling from other MAP-Elites cells,
     and a mode-specific mutation prompt (exploit / feature / model / combine);
  3. LLM mutation with Qwen/Qwen3.8-27B through the local LiteLLM gateway,
     parallel_llm=4 concurrent requests, bounded repair on invalid output;
  4. parallel evaluation of valid candidates (parallel_eval=4 processes) and
     insertion into the islands and the MAP-Elites archive keyed by
     (reg_family, feature_regime);
  5. refinement of the generation's best candidate, ring migration of island
     elites every migration_interval generations, lineage logging, checkpoint
     and resume.

## Files

  features.py       feature groups, leakage rule, feature_regime descriptor
  models.py         model library, parameter whitelists, SPEC validation
  evaluator.py      fixed 5-fold OOF evaluator and fitness
  initial_program.py six seed SPECs (manual iterations 1-4)
  prompts.py        system / mutation / repair / refinement prompts
  llm_client.py     LiteLLM chat client, retries, SPEC parsing
  qd_search.py      islands + MAP-Elites archive + lineage + repair/refine loop
  config.json       gateway and search configuration

## Run

    cd elec3544_project
    ../.venv/bin/python -m tools.qd_evolve.qd_search \
        --config tools/qd_evolve/config.json --resume

Outputs go to reports/qd_evolution/<run>/: search_log.jsonl, lineage.jsonl,
archive.json, best_spec.json, generations.jsonl, summary.json, checkpoint.json.
Use --generations, --time-budget and --output-dir to override the config.

## Design notes / limitations

  * The LLM is a reasoning model; each mutation can take 30-120 s and thousands
    of reasoning tokens. The search log records token usage per candidate.
  * Repairs are bounded (repair_attempts) and fail-closed: an unrepaired SPEC is
    logged as rejected and never evaluated.
  * The evaluator protocol is fixed so fitness is comparable across generations;
    changing it invalidates the archive.
  * MAP-Elites cells are coarse (7 model families x 8 feature regimes); the
    archive is a diversity device, not a claim that all cells are equally good.
  * Evaluation uses global unsupervised SVD bases, which is slightly optimistic
    versus a per-fold fit; all manual and evolved candidates share the protocol.

## v2: balanced multi-objective search (2026-11-13)

The v2 follow-up implements the improvement directions identified after the v1
run and is documented in reports/qd_evolution/report_v2.md. Additional files:

  evaluator_v2.py   LOBO transfer metrics, leave-one-fold-out budget
                    calibration with P90 coverage, per-benchmark triage
                    calibration, censoring-aware training option, and the
                    balanced fitness_v2
  prompts_v2.py     system/mutation/refinement prompts for the balanced axes
  analyze_v2.py     per-axis gains, transfer/budget scatter plots, final table
  validation_v2.py  per-fold TF-IDF/SVD protocol check, censoring experiment,
                    per-benchmark triage calibration report
  config_v2.json    v2 gateway (Qwen 3 : DeepSeek 1 ensemble), 4 parallel LLM
                    requests, thinking-enabled refinement, 12-generation cap

fitness_v2 = 0.35*reg_ratio + 0.23*clf_ratio + 0.18*budget_ratio +
0.24*lobo_ratio, where each ratio is relative to the best manual seed on that
axis (1.0 = best manual value). Triage calibration is reported as a diagnostic
but excluded from the objective (its calibration rule was corrected after the
first search phase).

Run:

    ../.venv/bin/python -m tools.qd_evolve.qd_search --config tools/qd_evolve/config_v2.json
    ../.venv/bin/python -m tools.qd_evolve.analyze_v2 --run-dir reports/qd_evolution/v2_run1
    ../.venv/bin/python tools/qd_evolve/validation_v2.py --folds 5

Result: the balanced search found a design with full 4-fold LOBO MAPE 51.9% /
AUC 0.630 (best manual seed 55.6% / 0.579; v1 best 77.6% / 0.600), i.e. a
substantial transfer gain, at a small in-distribution MAE cost (1,117 vs 1,089
tokens for the v1 best). Budget calibration was already near its ceiling, and
censoring-aware weighting did not improve MAE.
