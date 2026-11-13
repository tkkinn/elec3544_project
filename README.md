# Goose × Qwen3-1.7B Output-Length Study

This repository studies how well an agent's generated token count can be
predicted from its prompt and request configuration. This README focuses on the
all-thinking experiment in [`runs/thinking_on_20261106/`](runs/thinking_on_20261106/).
It is a separate experiment from the mixed `thinking=on/off` dataset and results
in the repository root.

## Agent-trace corpus (2026-11-10)

The repository root now runs the same v1-v9 models on the **bench-eval v2
agent-trace corpus** (multi-turn tool-using agent runs stored in the
`bencheval_v2` Postgres database), not on the goose corpus. **No new traces are
generated**: `tools/collect_agent_trace.py` converts the already-stored runs
into the repo's `data/prompts.jsonl` + `results/merged.jsonl` schema.

> **Large data file:** the regenerated `results/merged.jsonl` is ~162 MB,
> above GitHub's 100 MB file limit, so it is stored compressed as
> [`results/merged.jsonl.gz`](results/merged.jsonl.gz). Restore the plain
> file locally before running the analysis tools:
> `gunzip -k results/merged.jsonl.gz`.

- Corpus: 5,692 graded runs across 20 benchmarks and 65,454 agent LLM calls;
  `thinking=on` for every run. v1's cleaning funnel drops the 250 runs whose
  trace contains a capped turn, leaving 5,442 rows.
- The original goose data/results/logs/reports are archived in
  `archive_goose_20261104/` (also recoverable from git history).
- Input-size features are taken from the FIRST turn only (pre-generation); the
  target is generated tokens summed over ALL turns (thinking included), which
  matches the repo's target definition.
- Extra probes (`self-estimate`, `difficulty`, `embeddings`) were collected
  against the local LiteLLM gateway (`Qwen/Qwen3.8-27B`,
  `nvidia/nemotron-3.5-embed-1b`); the trace-generating model
  (Qwen3.6-35B-A3B) was served remotely and is not needed.
- v7's probe features are derived directly from each run's first stored turn
  (`tools/collect_probe_from_trace.py`), so they need no model calls.
- v9 is **not applicable**: the corpus has exactly one rollout per task, so no
  repeated runs exist for reliability / ProD-M analysis.

Commands (run with the workspace venv,
`/Users/remote/workspace/chat_analysis/.venv/bin/python`):

```bash
python tools/collect_agent_trace.py      # DB -> data/prompts.jsonl + results/merged.jsonl
python tools/collect_probe_from_trace.py # DB -> data/probe_features.jsonl
python tools/collect_features.py --modes selfest --base-url http://127.0.0.1:4000 --model Qwen/Qwen3.8-27B --api-key "$LITELLM_API_KEY"
python tools/collect_difficulty.py --base-url http://127.0.0.1:4000 --model Qwen/Qwen3.8-27B --api-key "$LITELLM_API_KEY" --samples 2 --strip-tools
python tools/collect_embeddings_api.py --base-url http://127.0.0.1:4000 --model nvidia/nemotron-3.5-embed-1b --api-key "$LITELLM_API_KEY"
for v in "" _v2 _v3 _v4 _v5 _v6 _v7 _v8; do python "tools/model_length${v}.py"; done
python tools/summarize_agent_trace.py   # -> reports/agent_trace_model_comparison.md
```

Results are written to `reports/agent_trace_model_comparison.md`.

Caveats: the LiteLLM gateway does not expose prompt-token logprobs, so v3/v8
`lp_*` features are neutralized; and because no de-censoring re-runs exist,
capped runs are dropped by the cleaning funnel instead of being corrected.

## Summary

- **Model and client:** Qwen3-1.7B served by vLLM and called through Goose CLI.
- **Experiment:** 5,400 generated tasks, run with `thinking=on` and up to 20
  agent turns per task.
- **Target:** Per-task generated tokens, calculated as cumulative
  `total_tokens - prompt_tokens`; thinking tokens are included.
- **Truncation:** 50.6% of initial runs reached their configured `max_tokens`.
  Truncated samples were rerun with a larger limit; 2.6% remained censored.
- **Output lengths after truncation correction:** mean 1,192 tokens, median 695,
  and 90th percentile 2,481.
- **Best pre-generation model in this experiment:** v6, with a five-fold OOF
  MAE of 493.3 tokens, compared with 502.5 tokens for the v2 baseline.
- **Generation-time estimate:** An offline prefix experiment reduced MAE to
  approximately 431–461 tokens using character prefixes of 64–2,048 characters.
  This uses generated text and is not a pre-generation prediction method.

See the detailed reports in
[`runs/thinking_on_20261106/reports/`](runs/thinking_on_20261106/reports/),
especially [`summary.md`](runs/thinking_on_20261106/reports/summary.md),
[`model_report_v6.md`](runs/thinking_on_20261106/reports/model_report_v6.md),
and the
[`prefix-estimation report`](runs/thinking_on_20261106/reports/prefix_estimate/report.md).

## Later Project Experiments (v7–v9)

The project continued beyond the all-thinking run described above. Versions
v7–v9 are documented under the repository-root `reports/` directory and use a
different, mixed `thinking=on/off` dataset. Their metrics should not be
compared directly with the all-thinking v1–v6 results above.

| Version | Main change | Result |
|---|---|---|
| v7 | Modeled turn outcomes and added short sampling probes replayed with the original request settings | Sampling probes improved the v2 baseline MAE from 243.9 to 238.0 tokens |
| v8 | Added model-judged difficulty and a five-bucket answer-length estimate | The best probe-plus-self-estimate variant reached an MAE of 223.9 tokens |
| v9 | Repeated 800 prompts three times to measure output-label variability and test repeated-run training targets | Training on the repeated-run median improved MAE on the repeated subset from 214.6 to 199.6 tokens; this is a subset result, not a directly comparable full-dataset score |

See [`reports/model_report_v7.md`](reports/model_report_v7.md),
[`reports/model_report_v8.md`](reports/model_report_v8.md), and
[`reports/model_report_v9_repeat2.md`](reports/model_report_v9_repeat2.md) for
the detailed results.

## Quality-Diversity Iteration Study (2026-11-13)

A separate study applies the iteration methods of two quality-diversity search
systems — [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve)
(open-source AlphaEvolve) and
[IDEAgent](https://github.com/declare-lab/IDEAgent) — to the agentic cost/failure
modelling task. The survey of both systems is in
[`reports/qd_evolution/research_notes.md`](reports/qd_evolution/research_notes.md)
and the applied study is in
[`reports/qd_evolution/report.md`](reports/qd_evolution/report.md).

The harness in [`tools/qd_evolve/`](tools/qd_evolve/) evolves modelling-pipeline
SPECs (feature groups, TF-IDF/embedding settings, candidate feature expressions,
model families and hyper-parameters) against a fixed 5-fold OOF evaluator
(regression MAE + failure ROC-AUC), using four islands, a MAP-Elites archive over
(model family × feature regime), bounded repair, refinement, lineage logging and
checkpoint/resume. Mutations are generated by Qwen/Qwen3.8-27B through the local
LiteLLM gateway with four parallel requests.

A v2 follow-up — [`reports/qd_evolution/report_v2.md`](reports/qd_evolution/report_v2.md)
— implements the improvement directions identified after the first run:
leave-one-benchmark-out (LOBO) transfer as a search objective, workload
calibration with P90 coverage, per-benchmark failure-triage calibration,
censoring-aware training, per-fold TF-IDF/SVD protocol checks, thinking-enabled
refinement, a Qwen/DeepSeek model ensemble, and a longer two-phase search. It
finds a substantial transfer gain (full 4-fold LOBO MAPE 51.9% / AUC 0.630 vs
77.6% / 0.600 for the v1 best design) at a small in-distribution MAE cost
(1,117 vs 1,089 tokens), while budget calibration was already near its ceiling
and censoring-aware weighting did not improve MAE. The six seed SPECs reproduce the
manual modelling iterations 1–4, so the evolutionary run starts from the human
baseline. Reproduce with:

```bash
cd elec3544_project
../.venv/bin/python -m tools.qd_evolve.qd_search --config tools/qd_evolve/config.json
../.venv/bin/python -m tools.qd_evolve.analyze_qd --run-dir reports/qd_evolution/run1
```

## Experiment Design

The prompt dataset contains 5,400 synthetic tasks across 13 task types, several
input domains and languages, five input-length buckets, instruction styles,
output constraints, and few-shot settings. Request-level settings include
temperature, `top_p`, `max_tokens`, system-prompt style, tool availability, and
Goose mode. In this experiment, `thinking` is fixed to `on`.

The generated-token target is the total number of completion tokens across an
agent task, including reasoning tokens and any subsequent agent turns, minus
the corresponding input tokens. Results therefore describe this Goose–Qwen
setup and should not be interpreted as a general property of all language
models or prompting systems.

## Model Progress

The model reports use five-fold out-of-fold (OOF) evaluation. The following
results are from the all-thinking experiment and are not directly comparable to
the mixed-thinking results elsewhere in the repository.

| Version | Main change | OOF MAE |
|---|---|---:|
| v1 | Structured prompt/request features; random-forest baseline | 529.1 tokens |
| v2 | Log-space median (q=0.5) quantile regression and calibrated prediction intervals | 502.5 tokens |
| v3 | Added prompt-token log-probability statistics and the model's free-form length estimate | 498.6 tokens |
| v4 | Tested last-layer hidden-state embeddings; they did not improve on v2 | No improvement |
| v5 | Compared MLP, mixture-density, KNN, and SVR models; the v2 HistGBM remained best | 502.5 tokens for HistGBM |
| v6 | Added a gate for short versus long outputs, with separate regressors for confident cases | 493.3 tokens |

The v6 gate predicts whether an output is shorter than 100 tokens. Its OOF AUC
for this classification was 0.884. Compared with v2, v6 improved MAE by about
9.2 tokens and improved the within-two-times rate from 71.5% to 74.1%. These
results apply only to this all-thinking run; they do not measure the causal
effect of switching thinking on or off.

## Generation-Time Prefix Experiment

The prefix experiment asks whether an estimate can be improved after some
response text has already been generated. It extracts features from response
prefixes at several character/token checkpoints and predicts the final
generated-token count. At a 1,024-character checkpoint, the character-based
prefix model achieved an MAE of about 430 tokens on the subset reaching that
checkpoint, compared with about 511 tokens for the matched v2 baseline. The
token-based prefix model achieved about 428 tokens.

This is an offline replay result, not a pre-generation estimate or a validated
online early-stopping system. Prefix checkpoints have different sample
coverage, and production use would require tokenizer-based streaming
measurements and validation under deployment conditions.

## Repository Layout

- [`tools/`](tools/): data generation, Goose execution, logging, feature
  collection, modeling, and report-generation scripts.
- [`runs/thinking_on_20261106/data/`](runs/thinking_on_20261106/data/):
  prompts, results, and feature data for the all-thinking experiment.
- [`runs/thinking_on_20261106/reports/`](runs/thinking_on_20261106/reports/):
  descriptive analyses, model comparisons, truncation analysis, and prefix
  estimates.
- [`reports/`](reports/): reports and experiments for other datasets,
  including mixed-thinking runs. Their metrics should not be conflated with
  the all-thinking run.

## Reproducing the All-Thinking Run

Commands below assume the repository root as the working directory and that
the local Python environment, Goose CLI, vLLM server, and model are available.

### 1. Start Qwen3-1.7B with vLLM

```bash
.venv/bin/vllm serve Qwen/Qwen3-1.7B \
  --served-model-name Qwen3-1.7B \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.5 \
  --port 8000
```

### 2. Generate prompts and run Goose

```bash
python3 tools/gen_data.py \
  --n 5400 \
  --thinking on \
  --out runs/thinking_on_20261106/data/prompts.jsonl

.venv/bin/python tools/start_proxies.py --workers 16 --base-port 9101

.venv/bin/python tools/run_goose.py \
  --workers 16 \
  --prompts runs/thinking_on_20261106/data/prompts.jsonl \
  --out runs/thinking_on_20261106/results/merged.jsonl \
  --proxy-base-port 9101 \
  --max-turns 20
```

### 3. Correct for truncation and analyze

The experiment's data and reports are stored under `runs/thinking_on_20261106/`.
Use the corresponding report-generation and modeling scripts in `tools/`;
some scripts use paths configured for the repository-root dataset, so check
their input/output arguments or constants before rerunning them for this run.

## Limitations

- The all-thinking experiment has no `thinking=off` comparison group.
- Output length is highly variable; task-level features cannot determine the
  exact number of tokens for an individual run.
- `max_tokens` creates right-censoring. Analyses must use the corrected data or
  account for censoring explicitly.
- Prefix-based estimates use information from an ongoing generation and are
  therefore not directly comparable to pre-generation estimates.
- Results are specific to the tested Qwen3-1.7B, Goose configuration, prompts,
  and agent-turn limit.
