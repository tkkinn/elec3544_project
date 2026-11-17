# Goose × Qwen3-1.7B Output-Length Study

This repository studies how well an agent's generated token count can be
predicted from its prompt and request configuration. The retained experiment is
the all-thinking run in [`runs/thinking_on_20261106/`](runs/thinking_on_20261106/).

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
results are from the all-thinking experiment.

| Version | Main change | OOF MAE |
|---|---|---:|
| v1 | Structured prompt/request features; random-forest baseline | 529.1 tokens |
| v2 | Log-space median (q=0.5) quantile regression and calibrated prediction intervals | 502.5 tokens |
| v3 | Added prompt-token log-probability statistics and the model's free-form length estimate | 498.6 tokens |
| v4 | Tested last-layer hidden-state embeddings; they did not improve on v2 | No improvement |
| v5 | Compared MLP, mixture-density, KNN, and SVR models; the v2 HistGBM remained best | 502.5 tokens for HistGBM |
| v6 | Added a gate for short versus long outputs, with separate regressors for confident cases | 493.3 tokens |
| v9 | Adds calibrated probabilities for four output-length bands and evaluates low-token overestimation by band | See the v9 report |

The v6 gate predicts whether an output is shorter than 100 tokens. Its OOF AUC
for this classification was 0.884. Compared with v2, v6 improved MAE by about
9.2 tokens and improved the within-two-times rate from 71.5% to 74.1%. These
results apply only to this all-thinking run; they do not measure the causal
effect of switching thinking on or off.

The v9 experiment further splits outputs into 2–32, 33–128, 129–512, and
over-512-token bands. It compares calibrated band probabilities and
confidence-gated, within-band median regressors against v2 and v6, with
out-of-fold error summaries for the two shortest bands. Reproduce it from the
experiment directory:

```bash
cd runs/thinking_on_20261106
../../.venv/bin/python ../../tools/model_length_v9.py
```

The generated report and OOF tables are written to `reports/model_report_v9.md`
and `reports/model_v9/`. The confidence threshold is reported as a sensitivity
analysis rather than selected using the outer test-fold labels. This experiment
did not improve overall MAE over v6; a low-band gate reduced error on the
2–32-token subgroup at the cost of overall error and is exploratory, not a
replacement for the global model.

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

An optional follow-up injects a self-assessment instruction into the first
model request that Goose sends for each task. The model emits difficulty and
answer-length buckets at the start of its real response; the proxy records and
parses that response without sending a separate assessment request. This
changes the Goose–model interaction, and the assessment tokens count toward
that run's output length. To run it, start a proxy fleet configured for a new
log directory, then run Goose with a separate results file:

```bash
cd runs/thinking_on_20261106
../../.venv/bin/python ../../tools/start_proxies.py \
  --workers 16 --base-port 9301 --log-dir logs_inline
```

In another terminal:

```bash
cd runs/thinking_on_20261106
../../.venv/bin/python ../../tools/run_goose.py \
  --workers 16 --prompts data/prompts.jsonl \
  --out results/inline_merged.jsonl \
  --proxy-base-port 9301 --proxy-log-dir logs_inline \
  --max-turns 20 --inline-self-assessment
../../.venv/bin/python ../../tools/estimate_from_prefix.py \
  --results results/inline_merged.jsonl \
  --logs logs_inline
```

For truncation correction, rerun the same workflow with
`data/prompts_uncapped.jsonl`, `results/inline_uncapped.jsonl`, a separate
proxy fleet/log directory, and pass those paths using `--uncapped-results`
and `--uncapped-logs`. The OOF comparison then uses labels from the same
self-assessment-enabled Goose runs.

## Repository Layout

- [`tools/`](tools/): data generation, Goose execution, logging, feature
  collection, modeling, and report-generation scripts.
- [`runs/thinking_on_20261106/data/`](runs/thinking_on_20261106/data/):
  prompts, results, and feature data for the all-thinking experiment.
- [`runs/thinking_on_20261106/results/`](runs/thinking_on_20261106/results/):
  generated outputs for the all-thinking experiment.
- [`runs/thinking_on_20261106/logs/`](runs/thinking_on_20261106/logs/):
  execution logs for the all-thinking experiment.
- [`runs/thinking_on_20261106/reports/`](runs/thinking_on_20261106/reports/):
  descriptive analyses, model comparisons, truncation analysis, and prefix
  estimates.

## Running the Prompt Corpus with the MiMo API

The original Qwen results above are retained as a historical baseline. To run
the same 5,400-prompt corpus against Xiaomi MiMo, the orchestration script now
uses the OpenAI-compatible MiMo API instead of downloading and serving a local
Qwen model. New data and reports are written to
[`runs/mimo_v2_6_flash/`](runs/mimo_v2_6_flash/) so the original experiment is
not overwritten.

1. Copy `.env.example` to `.env` and set `MIMO_API_KEY` to your MiMo API key.
   The `.env` file is git-ignored. The default endpoint is
   `https://api.xiaomimimo.com/v1` and the default model is
   `mimo-v2.6-flash`; both can be changed in `.env` if your account uses
   another endpoint or model.
2. Run a small test first, then the full corpus:

   ```bash
   cp .env.example .env
   # Edit .env and paste your API key.
   LIMIT=3 bash run_all.sh all
   bash run_all.sh all
   ```

   The full run makes paid API requests and may take a long time. `WORKERS`
   controls concurrency, `MAX_TURNS` controls Goose turns per task (default 1,
   matching the orchestration default), and `RUN_DIR` selects another output
   directory. The prompt corpus defaults to the existing 5,400-row dataset;
   override it with `PROMPTS=/path/to/prompts.jsonl`.
3. To regenerate reports after a completed run, use `bash run_all.sh analyze`.

The gateway translates the experiment's token limit to MiMo's
`max_completion_tokens` parameter and sends the dataset's thinking setting as
MiMo's `thinking.type`. MiMo documents that temperature and top-p are forced
to its recommended defaults when deep thinking is enabled, so those dataset
values do not affect those requests. See Xiaomi's
[OpenAI-compatible API](https://mimo.mi.com/static/docs/api/chat/openai-api-post.md),
[model list](https://mimo.mi.com/static/docs/quick-start/summary/model.md), and
[deep-thinking guide](https://mimo.mi.com/static/docs/quick-start/usage-guide/text-generation/deep-thinking.md).

### Retraining the length estimators on MiMo results

The existing estimator scripts can be run from the MiMo experiment directory so
their reports stay separate from the historical Qwen results:

```bash
cd runs/mimo_v2_6_flash
../../.venv/bin/python ../../tools/model_length.py
../../.venv/bin/python ../../tools/model_length_v2.py
../../.venv/bin/python ../../tools/model_length_v5.py
../../.venv/bin/python ../../tools/model_length_v6.py
```

The MiMo run was collected with several uncapped rerun batches
(`results/uncapped*.jsonl`), so the cleaning funnel replaces capped observations
with their de-censored lengths and drops only the 28 runs that stayed censored.
Models that need additional model-specific features are not comparable until
those features are collected for MiMo. See
[`retraining_summary.md`](runs/mimo_v2_6_flash/reports/retraining_summary.md)
for the retrained model comparison and exclusions.

## Combining Corpora: Qwen3-1.7B, MiMo, and Qwen3.6-35B-A3B

The Qwen3.6-35B-A3B bench-eval corpus lives on `origin/main`, not on this
branch. It is imported into a normal run directory so every existing tool works
on it unchanged:

```bash
python tools/import_main_35b.py --with-features   # writes runs/qwen36_35b_main/
python tools/three_model_comparison.py            # writes reports/three_model_comparison.md
```

The import records the source commit in
[`runs/qwen36_35b_main/PROVENANCE.md`](runs/qwen36_35b_main/PROVENANCE.md) and
is idempotent: existing files are kept unless `--force` is passed.

[`reports/three_model_comparison.md`](reports/three_model_comparison.md)
recomputes all three rows from their own prompts/results with one shared code
path (the v2 cleaning rules and the v2 HistGBM quantile model, five-fold OOF,
seed 42), so the table cannot drift away from the data.

Only the Qwen3-1.7B and MiMo rows share prompt IDs (5,239 paired prompts). The
35B row is a different task family with its own target scale, so it supports
*method-level* comparison only: compare `logMAE`, `within2x`, `Spearman` and
`median_ape`, never raw MAE.

### Measuring the noise floor

`tools/measure_noise_floor.py` replays a recorded request K times with the same
sampling parameters to separate irreducible sampling variance from modelling
error, and reports ICC(1) plus a leave-one-out floor that can be compared with
the model's OOF error:

```bash
python tools/measure_noise_floor.py --n 60 --reps 3 --model-mae 885.4
python tools/measure_noise_floor.py --skip-run        # analyse only
```

## Reproducing the All-Thinking Run

The following commands reproduce the historical Qwen run. They assume the
repository root as the working directory and that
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

The experiment's data, results, logs, and reports are stored under
`runs/thinking_on_20261106/`. Use the corresponding report-generation and
modeling scripts in `tools/`; check their input/output arguments or constants
before rerunning them for this run.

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
