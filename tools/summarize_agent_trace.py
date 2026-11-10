#!/usr/bin/env python3
"""Summarize every model_length version's result on the agent-trace corpus.

Reads the per-version CSV outputs written under reports/ by
tools/model_length*.py and emits reports/agent_trace_model_comparison.md.
The corpus itself is produced by tools/collect_agent_trace.py from the
bench-eval v2 Postgres database (no new traces are generated).

Usage:
    .venv/bin/python tools/summarize_agent_trace.py
"""
from __future__ import annotations

import glob
import json
import os

import pandas as pd

OUT = "reports/agent_trace_model_comparison.md"

# version -> (report csv candidates, label)
VERSIONS = {
    "v1": (["reports/model/cv_metrics.csv"], "v1: Ridge/RF/HGB on design+text feats"),
    "v2": (["reports/model_v2/ablation.csv"], "v2: quantile HGB + structural feats"),
    "v3": (["reports/model_v3/ablation.csv"], "v3: + logprob/self-estimate probes"),
    "v4": (["reports/model_v4/ablation.csv"], "v4: + prompt embeddings"),
    "v5": (["reports/model_v5/model_comparison.csv"], "v5: neural nets / KNN"),
    "v6": (["reports/model_v6/metrics.csv"], "v6: short/long gate"),
    "v7": (["reports/model_v7/metrics.csv"], "v7: turn-outcome model + probes"),
    "v8": (["reports/model_v8/metrics.csv", "reports/model_v8/ablation.csv"],
           "v8: model-judged difficulty + length buckets"),
}
COLS = ["MAE", "MedAE", "logMAE", "within_2x", "R2_log", "Spearman"]


def best_row(paths, must_contain=None, exclude=None):
    for p in paths:
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        if "MAE" not in df.columns or df.empty:
            continue
        name_col = next((c for c in ("variant", "model", "features") if c in df.columns), None)
        if name_col is None:
            continue
        names = df[name_col].astype(str)
        if must_contain:
            df = df[names.str.contains(must_contain, case=False, regex=True)]
        if exclude:
            df = df[~df[name_col].astype(str).str.contains(exclude, case=False, regex=True)]
        if df.empty:
            continue
        df = df.sort_values("MAE")
        row = df.iloc[0]
        out = {"name": str(row[name_col])}
        for c in COLS:
            if c in df.columns:
                try:
                    out[c] = float(row[c])
                except (TypeError, ValueError):
                    out[c] = None
        return out
    return None


def fmt(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}"


def main():
    lines = ["# Agent-trace corpus: model-version results", "",
             "Every version of the repo's output-length models (v1-v9) was run on the",
             "**bench-eval v2 agent-trace corpus** (Postgres `bencheval_v2`), not on the",
             "original goose traces. No new traces were generated:",
             "`tools/collect_agent_trace.py` converts the already-stored runs into the",
             "repo's `data/prompts.jsonl` + `results/merged.jsonl` schema.", ""]

    # dataset summary
    if os.path.exists("data/agent_trace_summary.json"):
        s = json.load(open("data/agent_trace_summary.json"))
        counts = s.get("counts", {})
        benches = {k[len("bench_"):]: v for k, v in counts.items() if k.startswith("bench_")}
        lines += ["## Corpus", "",
                  f"- runs collected: **{s.get('n_runs')}**",
                  f"- agent LLM calls aggregated: **{s.get('n_agent_calls')}**",
                  f"- thinking setting: {counts.get('thinking_on', 0)} on / {counts.get('thinking_off', 0)} off",
                  f"- runs with any capped turn: {counts.get('any_length', 0)}; last turn capped: {counts.get('last_length', 0)}",
                  f"- benchmarks: {', '.join(f'{k} ({v})' for k, v in sorted(benches.items(), key=lambda kv: -kv[1]))}", ""]
    if os.path.exists("reports/model/cleaning_funnel.csv"):
        f = pd.read_csv("reports/model/cleaning_funnel.csv")
        lines += ["Cleaning funnel (v1 semantics):", "",
                  f.to_markdown(index=False), ""]

    lines += ["## Per-version results (best variant per version)", "",
              "| version | best variant | MAE | MedAE | logMAE | within 2x | R2_log | Spearman |",
              "|---|---|---|---|---|---|---|---|"]
    # version-specific row selection: prefer that version's own variant over the
    # shared v2 baseline rows that every ablation CSV also contains.
    SELECT = {
        "v5": dict(exclude=r"v2|baseline"),
        "v6": dict(must_contain=r"v6"),
        "v7": dict(must_contain=r"v7"),
        # v8's own contribution is the difficulty/len family (the "probe" row is
        # v7's variant, already reported under v7).
        "v8": dict(must_contain=r"diff|len|rating|free"),
    }
    rows = {}
    for ver, (paths, label) in VERSIONS.items():
        r = best_row(paths, **SELECT.get(ver, {}))
        rows[ver] = r
        if r is None:
            lines.append(f"| {ver} | (no result) | - | - | - | - | - | - |")
        else:
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                ver, r["name"], fmt(r.get("MAE"), 1), fmt(r.get("MedAE"), 1),
                fmt(r.get("logMAE"), 3), fmt(r.get("within_2x"), 3),
                fmt(r.get("R2_log"), 3), fmt(r.get("Spearman"), 3)))
    lines.append("")
    lines.append("v9 (repeated-run reliability / ProD-M) is **not applicable**: the "
                 "agent-trace corpus has exactly one rollout per task (5,695 tasks, "
                 "5,695 runs), so there are no repeated runs to estimate label noise "
                 "or a median-of-repeats target. The v9 scripts are left in place for "
                 "when a repeat corpus exists.")
    lines.append("")

    # difficulty coverage for v8
    try:
        import json as _json
        n_diff = sum(1 for l in open("data/difficulty_features.jsonl", encoding="utf-8")
                     if l.strip() and '"d_ev"' in l)
    except FileNotFoundError:
        n_diff = 0
    if n_diff:
        lines += [f"v8 difficulty coverage: {n_diff} / 5442 usable runs "
                  f"({n_diff / 5442:.0%}); rows without features fall back to NaN, "
                  f"which the tree models handle, so v8's difficulty ablations are "
                  f"based on that subset.", ""]

    lines += ["## Caveats", "",
              "- All runs used `thinking=on` (campaign setting), so the thinking "
              "split is a constant and cannot be estimated.",
              "- Runs are multi-turn agent loops: input-size features are taken from "
              "the FIRST turn (pre-generation); the target is generated tokens summed "
              "over ALL turns (thinking included), matching the repo's definition.",
              "- Extra feature probes (self-estimate, difficulty, embeddings) were "
              "collected against `Qwen/Qwen3.8-27B` / `nvidia/nemotron-3.5-embed-1b` "
              "through the local LiteLLM gateway, not the trace-generating model "
              "(Qwen3.6-35B-A3B was served remotely). v7's probe features are derived "
              "directly from each run's first stored turn.",
              "- The gateway does not expose prompt-token logprobs, so v3/v8 `lp_*` "
              "features are neutralized; those ablations degrade to the base feature set.",
              "- No de-censoring re-runs exist: the 250 runs with any capped turn are "
              "dropped by the v1 funnel instead of being corrected.",
              "- v7's turn-outcome classifier is degenerate here (every final turn is "
              "`answer_plain`); its probe columns are what move the metric.", ""]

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("->", OUT)


if __name__ == "__main__":
    main()
