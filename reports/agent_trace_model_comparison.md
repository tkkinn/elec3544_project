# Agent-trace corpus: model-version results

Every version of the repo's output-length models (v1-v9) was run on the
**bench-eval v2 agent-trace corpus** (Postgres `bencheval_v2`), not on the
original goose traces. No new traces were generated:
`tools/collect_agent_trace.py` converts the already-stored runs into the
repo's `data/prompts.jsonl` + `results/merged.jsonl` schema.

## Corpus

- runs collected: **5692**
- agent LLM calls aggregated: **65454**
- thinking setting: 5692 on / 0 off
- runs with any capped turn: 250; last turn capped: 12
- benchmarks: locomo (1542), frames (824), spreadsheetbench (597), agentharm (352), dsbench (300), officebench (300), webvoyager (201), appworld (200), bfcl (200), dabench (200), longmemeval (200), theagentcompany (175), alfworld (134), gaia (127), scienceagentbench (102), tau2 (100), mind2web (64), corebench (45), spreadsheetbench2 (25), smoke (4)

Cleaning funnel (v1 semantics):

| step                      |    n |   dropped |
|:--------------------------|-----:|----------:|
| raw merged runs           | 5692 |         0 |
| dedupe run_id             | 5692 |         0 |
| drop still censored @8192 | 5442 |       250 |
| drop y < 2 tokens         | 5442 |         0 |

## Per-version results (best variant per version)

| version | best variant | MAE | MedAE | logMAE | within 2x | R2_log | Spearman |
|---|---|---|---|---|---|---|---|
| v1 | RandomForest (no PCA) | 1180.8 | 476.8 | - | - | 0.551 | 0.725 |
| v2 | v2: HGB / q50 (extra feats) | 1172.8 | 433.7 | 0.502 | 0.751 | 0.574 | 0.742 |
| v3 | v2 + self-estimate | 1140.2 | 407.9 | 0.477 | 0.772 | 0.613 | 0.770 |
| v4 | v2 + RF-abs blend | 1156.5 | 443.1 | 0.499 | 0.752 | 0.580 | 0.742 |
| v5 | SVR-RBF | 1208.3 | 430.9 | 0.509 | 0.740 | 0.569 | 0.742 |
| v6 | v6 gated two-part | 1175.0 | 439.6 | 0.503 | 0.748 | 0.574 | 0.741 |
| v7 | v7 outcome gate +probe | 1135.9 | 393.9 | 0.457 | 0.784 | 0.638 | 0.784 |
| v8 | probe+diff+len | 1100.9 | 365.1 | 0.437 | 0.802 | 0.672 | 0.808 |

v9 (repeated-run reliability / ProD-M) is **not applicable**: the agent-trace corpus has exactly one rollout per task (5,695 tasks, 5,695 runs), so there are no repeated runs to estimate label noise or a median-of-repeats target. The v9 scripts are left in place for when a repeat corpus exists.

v8 difficulty coverage: 5442 / 5442 usable runs (100%); rows without features fall back to NaN, which the tree models handle, so v8's difficulty ablations are based on that subset.

## Caveats

- All runs used `thinking=on` (campaign setting), so the thinking split is a constant and cannot be estimated.
- Runs are multi-turn agent loops: input-size features are taken from the FIRST turn (pre-generation); the target is generated tokens summed over ALL turns (thinking included), matching the repo's definition.
- Extra feature probes (self-estimate, difficulty, embeddings) were collected against `Qwen/Qwen3.8-27B` / `nvidia/nemotron-3.5-embed-1b` through the local LiteLLM gateway, not the trace-generating model (Qwen3.6-35B-A3B was served remotely). v7's probe features are derived directly from each run's first stored turn.
- The gateway does not expose prompt-token logprobs, so v3/v8 `lp_*` features are neutralized; those ablations degrade to the base feature set.
- No de-censoring re-runs exist: the 250 runs with any capped turn are dropped by the v1 funnel instead of being corrected.
- v7's turn-outcome classifier is degenerate here (every final turn is `answer_plain`); its probe columns are what move the metric.
