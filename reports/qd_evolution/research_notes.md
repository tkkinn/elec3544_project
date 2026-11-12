# Research notes: iteration systems in OpenEvolve and IDEAgent

**Purpose.** Document the concrete iteration machinery of two quality-diversity (QD) search systems so their mechanisms can be ported to this repo's ML modeling task (predicting agent token cost and failure from pre-run features in `elec3544_project/data/agentic_modeling.jsonl`).

**Provenance.** Read from primary sources fetched **2026-11-13** from each repo's `main` branch plus the arXiv abstract page. Claims cite the file where I saw them; inferences are marked **[uncertain]**. Names are accurate only for that snapshot.

---

## 1. OpenEvolve (algorithmicsuperintelligence/openevolve)

### 1.1 System shape

Entry point `openevolve-run.py initial_program.py evaluator.py --config config.yaml --iterations N` (also `--target-score`, `--checkpoint`, `--logger-prefix`), plus a Python API (`run_evolution`, `evolve_function`) and a YAML-backed `Config` dataclass. `openevolve.controller.OpenEvolve.__init__` wires `LLMEnsemble(config.llm.models)`, `PromptSampler(config.prompt)`, `ProgramDatabase(config.database)`, `Evaluator(...)` and `ProcessParallelController(...)` (`controller.py` 147–201, 379–388). README: "MAP-Elites + island populations + LLM ensembles + artifact feedback"; `docs/how-it-works.md` names "double selection" (separate performance vs. inspiration programs), adaptive feature dimensions, ring-topology migration, and elite/diverse/exploratory sampling.

### 1.2 The iteration loop

One iteration = **select parent+inspirations → prompt → LLM mutation → apply edit → evaluate → novelty/feature check → admit/reject → checkpoint**. Implemented in `_run_iteration()` (`process_parallel.py` 228–480).

1. **Seed.** `_add_initial_program()` evaluates `initial_program.py` and inserts it before iteration 1; optional per-island seeds via `database.island_initial_programs` (`controller.py` 275–305, 346–356). Missing `combined_score` triggers a warning and numeric-metric averaging.
2. **Sampling.** Controller picks `parent_id`/`inspiration_ids` via `ProgramDatabase.sample_from_island()` (island-safe variant of `sample()`). Parent modes: **exploration** (uniform random in island, `exploration_ratio` 0.2), **exploitation** (archive elites, `exploitation_ratio` 0.7), or **fitness-weighted** (remainder) (`database.py` 622–651, 1497–1741). `_sample_inspirations()` (1781–1923) includes the island's best program, its top `elite_selection_ratio` (0.1) fraction, programs from **nearby MAP-Elites cells** (coords perturbed ±2/dim, 3× remaining slots), then random island programs — explicitly island-isolated ("genetic isolation").
3. **Prompt.** `PromptSampler.build_prompt()` (`prompt/sampler.py` 51–186) assembles system message (per-island override via `prompt.island_system_messages`), parent code, metrics, `improvement_areas` (`_identify_improvement_areas()`), `evolution_history` (top+diverse+inspirations), feature coords, and artifacts. Knobs: `num_top_programs` 3, `num_diverse_programs` 2, `include_artifacts` true, `max_artifact_bytes` 20 KB, `use_template_stochasticity`/`template_variations`, optional meta-prompting.
4. **Mutation.** `LLMEnsemble.generate()` samples a model by weight; `generate_all_with_context()` queries all positive-weight models (`llm/ensemble.py` 56–177); workers reseed the ensemble per iteration. Default is **diff-based**: `<<<<<<< SEARCH … ======= … >>>>>>> REPLACE` (`diff_pattern`), with `full_rewrite_probability` controlling full rewrites.
5. **Edit enforcement.** `parse_evolve_blocks()`/`enforce_evolve_blocks()` (`utils/code_utils.py` 31–133) parse `EVOLVE-BLOCK-START`/`EVOLVE-BLOCK-END` (any comment syntax) and **revert everything outside the blocks**; marker-count changes raise `ValueError`. Note: `config.py` defaults `enforce_evolve_blocks` to **false** while `docs/configuration.md` shows true — a doc/code mismatch.
6. **Evaluation.** `Evaluator.evaluate_program()` runs `evaluate(path)` or the cascade `_cascade_evaluate()` (467–663): `evaluate_stage1/2/3` gated by `cascade_thresholds` (default `[0.5,0.75,0.9]`), each with `timeout` 300 s and `max_retries` 3. Failures/timeouts become artifacts (`stderr`, `traceback`, `failure_stage`), not crashes. Optional LLM judging blends 70 % evaluator score + 30 % judge mean.
7. **Artifacts.** Evaluators may return `EvaluationResult(metrics, artifacts)`; stored per program (`store_artifacts`) and injected into that program's next prompt as "Previous Execution Feedback" (e.g. `stderr`, `profiling_data`, `llm_feedback`, `build_warnings`). This is the artifact side-channel.
8. **Admission.** `_add()` (`database.py` 373–557): compute MAP-Elites coords, novelty-check first (`_is_novel()`: embedding similarity vs `similarity_threshold` 0.99, optional `_llm_judge_novelty()`), occupy a free cell or replace its occupant if `_is_better()`; children inherit parent island; orphans removed; `_enforce_population_limit()` caps population.
9. **Archive/islands.** `_update_archive()` (1328–1404) keeps `archive_size` 100 elites, evicting lowest fitness; best tracked separately (`best_program_id`). Islands: `num_islands` 5, `migration_interval` 50, `migration_rate` 0.1; `migrate_programs()` (2093–2174) copies top-fraction programs to **ring-adjacent** islands (i±1), marks `migrant: True` (never re-migrated), skips duplicate code. `PopulationStrategy` hooks (`admit`/`replace_cell`/`archive`/`evict`/`migration_due`/`migrate`) and an `island_selector` override policy.
10. **Checkpoint/resume.** `checkpoint_interval` 100, `checkpoint_on_improvement`; `_save_checkpoint()` writes DB + best program + `best_program_info.json`; `--checkpoint` resumes at `last_iteration+1` (`controller.py` 502–566). `evolution_trace` logs iterations (incl. failures) to JSONL.
11. **Parallelism.** `ProcessParallelController` = `ProcessPoolExecutor` with `max_workers = evaluator.parallel_evaluations` (default 1), per-worker evaluator/LLM init, per-iteration DB snapshots (artifact caps via `database.max_snapshot_artifacts`), `max_tasks_per_child`. Zero-candidate runs raise `EvolutionFailedError`.
12. **Reproducibility.** `random_seed` 42; component seeds derived by hashing (`md5(seed+"llm")`) (`controller.py` 77–106); early stopping via `early_stopping_patience`/`convergence_threshold`/`early_stopping_metric`.

### 1.3 Knobs (selected defaults)

| Area | Keys |
|---|---|
| Loop/state | `max_iterations` 10000, `random_seed` 42, `checkpoint_interval` 100, `target_score` |
| Models | `llm.models[].{name,weight,api_base,api_key,temperature,max_tokens,timeout,retries,random_seed,reasoning_effort}`, `llm.evaluator_models` |
| Mutation | `diff_based_evolution` true, `full_rewrite_probability` 0.0, `enforce_evolve_blocks` false, `max_code_length` 10000 |
| Prompt | `num_top_programs` 3, `num_diverse_programs` 2, `include_artifacts` true, `max_artifact_bytes` 20 KB |
| QD archive | `population_size` 1000, `archive_size` 100, `num_islands` 5, `feature_dimensions` ["complexity","diversity"], `feature_bins` 10, `exploration_ratio` 0.2, `exploitation_ratio` 0.7, `elite_selection_ratio` 0.1, `similarity_threshold` 0.99 |
| Evaluation | `cascade_evaluation` true, `cascade_thresholds` [0.5,0.75,0.9], `timeout` 300, `max_retries` 3, `parallel_evaluations` 1, `evaluator_args` |

---

## 2. IDEAgent (declare-lab/IDEAgent, arXiv 2607.22375)

### 2.1 Framing

The abstract (v2, submitted 2026-07-24, revised 2026-10-20) argues existing systems optimize quality *or* diversity, producing near-duplicates or trivial/unsound/unclear ideas. IDEAgent frames ideation as **QD search**: a multi-agent framework tracking idea evolution through **lineages**, quality driven by multi-objective feedback for repair/refinement, diversity via lightweight sequential memory plus explicit comparison against completed ideas, historical variants and rejected proposals. **Yield** = largest mutually diverse set meeting quality thresholds; reported 3.89× best baseline on Yield(τ=7) over 32 topics/8 CS domains, Yield ≥ 2 on 8× as many topics; extended to AlphaResearch and ALE-Bench. **[uncertain]** numbers from abstract/README, not an independent re-run or the full PDF.

### 2.2 Roles and loop

`configs/ideagent.yaml` defines five roles: **ideator** (`gpt-5.6-sol`, thinking high), **critic** (`gemini-3.1-pro-preview`), **quality** (rubrics + soundness panel, `gemini-3.1-pro-preview`), **steno** (signature extraction, `gemini-2.5-flash`), **judge** (novelty + rejected-memory consolidation, `gemini-3.5-flash`). `ideagent/agents.py` implements `IdeatorAgent.open()/respond()`, `CriticAgent.focused_review()/challenge()`, `QualityAgent.evaluate()`; `_BaseAgent` handles sliding windows, per-topic prompt-cache keys and logging. Model IDs are the canonical config at this snapshot **[uncertain]** w.r.t. the paper's open-ended runs.

`GenerationLoop.run_topic()` (`generation_loop.py` 1082) implements policy **"immediate_lineage_v1"** — no action probabilities, no global step budget beyond `max_budget`:

1. **Free seed** (`max_budget` 10): fresh directive from `_fresh_directive()` conditioned on prior outcome/verdict/archive; `lineage_id = idea_id`.
2. **Generation**: `IdeatorAgent.open(background, prior_cores_block, critic_opening_challenge)`; for repair/refine the *full parent text plus focused critic challenge* is the opening challenge.
3. **Evaluation** (`_evaluate()` 656): steno signature (`extract_signature`, `signature_char_cap` 256), rubric scores (non-obviousness, mechanism clarity, feasibility) via `QualityAgent`, and a **soundness panel** of `soundness_n` 5 independent 0–9 judgments (`evaluate_soundness_multi`) converted to 0–100 (`mean*100/9`); fatal/disputed from `soundness_fatal_threshold` 3 and `soundness_fatal_min_votes` 3. Partial panels/parse failures set `eval_ok=False` (fail-closed).
4. **Diversity judgment**: `_judge()` → `judge_diversity()` (`diversity_judge.py`), one batched call comparing the candidate signature against **accepted ideas**, **historical qualified mechanisms** and a **rejected memory summary**; returns `diversity_score` 0–100, `duplicate_ids`, `historical_duplicate_ids`, `matches_rejected_family`.
5. **Admission**: `Archive.consider()` (`archive.py` 466–584) → `ACCEPTED`/`REPLACED`/`QUALIFIED_RETIRED`/`KEEP_ACCEPTED`/`REJECT_DUPLICATE`/`REPAIR_QUEUED`/`REPAIR_RETAINED`/`REJECT_UNSOUND`/`REJECT_EVAL_FAIL`. Acceptance requires **all hard gates**: soundness ≥ `soundness_floor` 60 with no fatal consensus, non-obviousness ≥ `nb_min` 60, clarity ≥ `clarity_min` 60, `diversity_score` ≥ `diversity_D` 60 with no duplicate; feasibility is recorded but **never** a gate. Passers are ranked by weighted Q (early 0.70 NB/0.20 soundness/0.10 clarity; late 0.40/0.40/0.20), accepted, replace the weakest accepted, or are "qualified retired" at `accepted_capacity` 10.
6. **Repair**: candidates within `repair_margin` 20 of failing gates with diversity ≥ `repair_diversity_D` 45 are queued with a generated `defect_text` and priority (novelty 0.50, gate-closeness 0.35, remaining 0.15; closeness weights soundness 0.55/NB 0.15/clarity 0.30). `repair_capacity` 1, `repair_attempt_limit` 1; the chain completes **immediately** before the next free seed. Repair = `CriticAgent.focused_review()` (parent idea, defect, feedback notes, soundness rationales, accepted signatures) then `IdeatorAgent.respond()`; failed repairs retain the parent until budget ends.
7. **Refinement**: accepted candidates below soft aspirations (`press_nb_target` 90, `press_soundness_target` 80, `press_clarity_target` 80; feasibility press off) are polished same-lineage (`accepted_refinement_limit` 2; priority novelty 0.60/headroom 0.25/remaining 0.15). Replacement requires a **position-balanced relative-NB non-regression check** (`_relative_nb_comparison`: parent-first and child-first judgments, `relative_nb_max_retries` 2; child must be not-worse in both orientations) plus `outranks(parent)`.
8. **Budget coupling**: repair and polish share `auxiliary_attempt_limit` 2 per free-seed lineage → hard ceiling 10×(1+2)=30 ideator drafts; auxiliary drafts don't consume the free-seed budget. Every step logs to `candidates_<topic>.jsonl`, `archive_snapshots_<topic>.jsonl`, `analysis_<topic>.json` with archive-before/after, memory-before, scheduler decision and parent priority.

### 2.3 Memory, diversity, Yield

- **Lightweight sequential memory**: bounded compact signatures plus `accepted_signatures()`, `historical_signatures()`, `rejected_summary()`, `generation_memory_summary()`; rejected memory consolidated every `consolidate_every` 12 pending (cap 20) by the judge; `history_field_char_cap` 120. A sequential-memory baseline (`baselines/simple/sequential_memory.py`) is the ablation.
- **Pairwise scale** (`diversity_metrics.py`): semantic_duplicate 0, cosmetic_rewrite 1, minor_variant 2, meaningful_variant 3, sibling_direction 4, partially_distinct 5, distinct_direction 6, clearly_distinct 7, highly_distinct 8, orthogonal 9. Aggregation is deterministic code.
- **Yield**: `maximum_distinct_subset()` is an **exact maximum-clique** branch-and-bound solve over the graph "pairwise diversity ≥ threshold" (docstring: N=10 makes exact solving tractable; greedy was dropped because it undercounted). Yield(τ) = largest set mutually diverse (pairwise ≥ 7) **and** sound ≥ 7, clear ≥ 6, non-obvious ≥ τ.

### 2.4 Parallel requests and request-level checkpoint/resume

- **Concurrency**: `quality_eval.py` uses `ThreadPoolExecutor` (`max_workers` default 10) plus an asyncio/semaphore variant; `eval_ideas.py` exposes `--max-workers` and `--start-idx/--end-idx`; runs shard by topic slice (`init_topic_idx`/`end_topic_idx`, suffixed outputs like `final_idea_cores_from5.jsonl`). Within a topic, generation is sequential (immediate-lineage policy); "parallel" means parallel *requests* (panel/judge/eval batches, topic shards), not parallel branches.
- **Checkpoint**: `run_ideagent.py --checkpoint-dir DIR [--resume]` uses `request_checkpoint.py` (`RequestJournal`, `prepare_checkpoint`, `checkpointed`, `replaying`): every API response persists to `requests.sqlite`; `--resume` skips finished topics, rebuilds the unfinished topic from saved responses, re-sends only unfinished requests. A run identity hash covers role models and generation settings; a mismatch raises `ResumeError` naming the change.

### 2.5 Verifiable extension

`verifiable/` reuses the same search via a runtime overlay (`program_qd/overlay.py` adapts the `ideagent` package without modifying it); pipeline `prepare → ideation → freeze → final runs → report` (`program_qd/pipeline.py`). Each idea is a proposal + complete program; programs run sandboxed (`worker.py`: 1 CPU thread, 4 GiB; 60 s on AlphaResearch, contest limit on ALE-Bench). Quality = measured: 0 failed, 20 valid-no-progress, else 20+80×mean progress to reference (uncapped); acceptance requires beating the baseline on every instance; soundness becomes "program implements the method". A separate **bug-fix** loop allows 10 single-turn ideator calls with only code+traceback (≤20 changed lines per call, 40 total), separate from repair/refinement. Diversity uses a three-judge jury (Gemma 4 31B, MiniMax-M2.7, GLM-4.5-Air), both orders, 2-of-3, programs removed and method hidden. vLLM models: Qwen3.8-27B-FP8 ideator, Qwen3.6-35B-A3B-FP8 evaluator.

---

## 3. Shared principles

| Principle | OpenEvolve | IDEAgent | Relevance |
|---|---|---|---|
| QD archive + behavior descriptors | per-island MAP-Elites (`feature_dimensions`/`feature_bins`), novelty filters (embedding 0.99 / LLM judge) | accepted/repair/historical/rejected stores with signatures; diversity vs all pools; Yield = max clique | diversity is a *search* device, not the objective |
| Evaluate→feedback→repair/refine | artifacts (`stderr`, traceback, profiling) injected into next prompt; cascade; LLM feedback | defect text, critic challenge, soundness rationales, rubric notes; repair queue; same-lineage polish with non-regression | feedback payload must be short, structured, actionable |
| Lineage/memory | `parent_id`, `generation`, `changes_description`, checkpoint DB, trace | `lineage_id`, `revision`, attempt counters, version pool, representative logs | auditability, budget accounting, resume |
| Parallel sampling | process pool + DB snapshots + island selector | thread/async pools for evaluator/judge; topic sharding; request journal | separate candidate parallelism (islands) from request parallelism |
| Automated scoring, fail-closed | `combined_score` required; cascade thresholds; `EvolutionFailedError` | soundness gate, `eval_ok=False` on partial parses, fatal consensus, capacity caps | prevents reward hacking and silent degradation |
| Checkpoint/resume | `--checkpoint` + DB save/load | `requests.sqlite` journal + replay + identity check | long searches must survive interruption |

---

## 4. Mapping to this repo's ML modeling task

**Verified task context.** `agentic_modeling.jsonl`: 5,692 runs, 20 benchmarks, 45 fields/row; pre-run predictors (`bench`, `tier`, `max_steps`, `first_prompt_tokens`, `n_tool_defs`, `tool_schema_chars`, `system_chars`, `user_chars`, `request_messages_chars`, `temperature`, `top_p`, `max_tokens`, `thinking`, `t_*` text stats, `env_spec*`, `task_meta`); post-run targets (`y_tokens`, `failed`, `any_length`, `steps`, `latency`); summary failed_rate 0.584, y_mean 19,609, y_median 1,309. `tools/qd_evolve/` provides the applied harness: `evaluator.py` (5-fold OOF regression MAE on 5,442 non-censored runs + failure ROC-AUC on 5,692; `fitness = 0.5*(1265.49/MAE) + 0.5*(AUC/0.8636)`; `BASELINE_MAE=1265.49` (re-measured per-task-type-median OOF baseline), `BEST_MANUAL_AUC=0.8636`, `N_FOLDS=5`), `features.py` (leakage rule: pre-run columns only, post-run references raise `SpecError`; groups structural/config/text_stats/meta/tfidf/embeddings/extra; `feature_regime(spec)`), `models.py` (`REG_MODELS`, `CLF_MODELS`, transforms, calibrations, `validate_model_spec`), `initial_program.py` (six seeds: iter1 RF, iter2 HGB, iter4 RF-no-PCA, ridge/logistic, embedding-HGB, KNN), `qd_search.py` (islands + MAP-Elites archive + lineage + bounded repair + non-regression refinement + checkpoint/resume), `prompts.py`, `llm_client.py` and `analyze_qd.py`. The evaluator returns a `behavior` block: `reg_family`, `clf_family`, `feature_regime`, `n_features`, `feature_groups`.

| Mechanism | Source pattern | Concrete plan here |
|---|---|---|
| Candidate | code + `EVOLVE-BLOCK` + diff edits | JSON **SPEC** (`features`/`reg`/`clf`) validated by `validate_spec`/`validate_model_spec`; mutate feature groups, TF-IDF/SVD sizes, model family, hyper-parameters, target transform, calibration. Prefer JSON-schema mutation over code diffs |
| Evaluator | `evaluate()` + cascade stages + `EvaluationResult` artifacts | Reuse `evaluate_spec()`: stage 1 schema+2-fold quick screen, stage 2 full 5-fold OOF, stage 3 stability diagnostics; `combined_score=fitness`; artifacts = `regression_diagnostics`, `classification_diagnostics`, `warnings.dropped_params` |
| Mutation | weighted LLM ensemble + top/diverse/inspiration prompt | single **Qwen/Qwen3.8-27B** via LiteLLM (`api_base=http://127.0.0.1:4000`); prompt = current SPEC + metrics/diagnostics + 3 best + 2 diverse-regime SPECs + 1–2 failed SPECs with exact validation error |
| Parent selection | 0.2/0.7/0.1 exploration/exploitation/weighted, island-isolated | same ratios per island; **4 islands** aligned to 4 workers |
| MAP-Elites descriptors | `feature_dimensions`/`feature_bins` on raw evaluator values | key = (`reg_family`, `feature_regime`) + (`clf_family`, `n_features` bin), e.g. 6×5 cells/island — the "model-family × feature-regime" plan |
| Archive | `archive_size` 100, best tracked, novelty filter | per-cell best fitness + global top-10 MAE and top-10 AUC (Pareto); dedupe by SPEC hash |
| Islands/migration | ring migration 50/0.1 | 4 islands, migration ~15 iters, best-of-island to i±1, skip duplicates; island-specific prompt bias (trees vs. linear/embedding) |
| Repair | defect text + critic + ideator respond; caps | one focused repair prompt with exact `SpecError`/invalid param, offending SPEC and valid schema; 1–2 attempts; retain parent on failure |
| Refinement | same-lineage polish + non-regression; cap 2 | local edits only (hyper-parameters, feature toggles) with **non-regression guard** on MAE/AUC; cap 2/lineage |
| Lineage log | `parent_id`/`lineage_id`/`revision`/attempts/snapshots | JSONL: `candidate_id`, `lineage_id`, `parent_id`, `operator`, `revision`, `spec`, `metrics`, `behavior`, `validation_errors`, `archive_before/after`, `wall_s`; checkpoint DB |
| Parallelism | `parallel_evaluations` process pool + snapshots | 4 CPU-bound sklearn workers (`ProcessPoolExecutor`); LLM calls in parent or one client per worker; confirm gateway handles 4 concurrent workers |
| Checkpoint | `--checkpoint`, `checkpoint_interval` | save archive DB + lineage log + RNG state every ~25 iters under `reports/qd_evolution/run1/`; resume from `last_iteration` |
| Diversity metric | Yield max-clique | optional reporting: largest set of pairwise-distinct SPECs above a fitness floor. Honest caveat: our objective is predictive quality; diversity is instrumental, not the deliverable |
| Fail-closed | soundness gate, cascade thresholds | reject post-run-column leakage, non-finite MAE, AUC outside [0.5,1], runtime over cap; never let a failed eval become a low score in the archive |

**Copy vs. adapt.** Copy the loop skeleton, diagnostic artifact channel, island isolation (children inherit island; ring-only migration), fail-closed gates and lineage fields. Adapt: replace EVOLVE-BLOCK/diff machinery with JSON-schema validation; replace LLM-judge diversity with deterministic descriptor distance.

---

## 5. Uncertainties

- **Snapshot drift**: all code claims are for `main` as fetched 2026-11-13; no commit SHA pinned for OpenEvolve (tree fetch truncated at 100 KB; files read directly).
- OpenEvolve doc/code mismatch: `enforce_evolve_blocks` documented true, defaults false.
- **IDEAgent model IDs** are the repo's canonical config; the paper's exact open-ended-run models are **[uncertain]** (verifiable README names Qwen3.8-27B/Qwen3.6-35B-A3B for that extension only).
- **Yield numbers** (3.89×; 1.09 vs 0.28 NOVA) from abstract/README, not independently reproduced.
- **"Parallel request handling"** in IDEAgent = parallel requests, not parallel lineages; immediate-lineage is sequential per topic.
- **Descriptor bins** (6×5) are a proposal; check `feature_regime` cardinality empirically before fixing bins.

---

## 6. Sources (fetched 2026-11-13)

OpenEvolve: `github.com/algorithmicsuperintelligence/openevolve` README; `raw.githubusercontent.com/algorithmicsuperintelligence/openevolve/main/{README.md, docs/how-it-works.md, docs/configuration.md, openevolve/config.py, openevolve/controller.py, openevolve/database.py, openevolve/evaluator.py, openevolve/prompt/sampler.py, openevolve/process_parallel.py, openevolve/utils/code_utils.py, openevolve/llm/ensemble.py}`; `api.github.com/repos/algorithmicsuperintelligence/openevolve/contents/openevolve?ref=main`.

IDEAgent: `github.com/declare-lab/IDEAgent` README; `raw.githubusercontent.com/declare-lab/IDEAgent/main/{README.md, configs/ideagent.yaml, ideagent/generation_loop.py, ideagent/agents.py, ideagent/archive.py, ideagent/quality_eval.py, ideagent/diversity_judge.py, ideagent/diversity_metrics.py, ideagent/request_checkpoint.py, ideagent/signature.py, ideagent/sequential_memory_baseline.py, scripts/run_ideagent.py, verifiable/README.md}`; `api.github.com/repos/declare-lab/IDEAgent/git/trees/main?recursive=1`; `arxiv.org/abs/2607.22375` (abstract, v2).

Repo-internal: `elec3544_project/data/agentic_modeling.jsonl` + `agentic_modeling_summary.json`; `elec3544_project/tools/qd_evolve/{evaluator,features,models,initial_program,qd_search,prompts,llm_client,analyze_qd}.py`; `elec3544_project/README.md`.