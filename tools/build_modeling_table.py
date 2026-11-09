#!/usr/bin/env python3
"""Build the modeling table for the agentic prediction study.

Joins the already-collected corpus (data/prompts.jsonl + results/merged.jsonl,
produced by tools/collect_agent_trace.py from bench-eval v2) with the run
verdicts and task metadata from the Postgres database, and adds prompt-text
features. Everything used as a predictor is available BEFORE the run starts
(the proposal's no-leakage rule); post-run fields (steps, calls, duration) are
kept for analysis only.

Output: data/agentic_modeling.jsonl, one row per run:
  run_id, bench, tier, instruction, prompt text features, env_spec/max_steps/
  verifier/meta, request settings (temperature, top_p, max_tokens, thinking),
  pre-run request shape (system_chars, user_chars, n_tool_defs,
  tool_schema_chars, first prompt_tokens), target y_tokens (summed generated
  tokens), and the verdict (passed, score_max, failed).
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
import pandas as pd
import psycopg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataio  # noqa: E402

DB = os.environ.get("BENCH_DB_URL",
                    "postgresql://bench:bencheval@127.0.0.1:15433/bencheval_v2")

VERDICT_SQL = """
SELECT r.id::text AS run_id, b.name AS bench, b.tier,
       t.instruction, t.env_spec, t.verifier, t.max_steps, t.meta AS task_meta,
       (SELECT bool_or(g.passed) FROM grades g WHERE g.run_id = r.id) AS passed,
       (SELECT max(g.score) FROM grades g WHERE g.run_id = r.id) AS score_max
FROM runs r
JOIN tasks t ON t.id = r.task_id
JOIN benchmarks b ON b.id = t.benchmark_id
WHERE r.status = 'graded'
"""


def text_feats(s: str) -> dict:
    words = re.findall(r"[A-Za-z']+", s)
    lines = s.split("\n")
    return {
        "in_chars": len(s),
        "in_words": len(words),
        "in_lines": len(lines),
        "in_digits": sum(c.isdigit() for c in s),
        "in_questions": s.count("?") + s.count("？"),
        "in_code_fences": s.count("```"),
        "in_code_lines": sum(c.count("\n") for c in re.findall(r"```(.*?)```", s, re.S)),
        "in_bullets": len(re.findall(r"(?:^|\n)\s*[-*]\s", s)),
        "in_commas": s.count(",") + s.count("，"),
        "in_colons": s.count(":") + s.count("："),
        "in_upper": sum(c.isupper() for c in s),
        "zh_ratio": (sum(1 for c in s if "\u4e00" <= c <= "\u9fff") / max(1, len(s))),
        "unique_word_ratio": (len(set(w.lower() for w in words)) / max(1, len(words))),
        "mean_line_len": float(np.mean([len(l) for l in lines])) if lines else 0.0,
        "has_numbered_list": int(bool(re.search(r"(^|\n)\s*\d+[\.\)]", s))),
    }


def main():
    conn = psycopg.connect(DB, autocommit=True, connect_timeout=15)
    rows = conn.execute(VERDICT_SQL).fetchall()
    print("verdict rows:", len(rows), flush=True)
    verdict = pd.DataFrame(rows, columns=[
        "run_id", "bench", "tier", "instruction", "env_spec", "verifier",
        "max_steps", "task_meta", "passed", "score_max"])
    verdict["run_id"] = verdict["run_id"].astype(str)

    d = dataio.load()
    print("corpus rows:", len(d), flush=True)
    df = d.merge(verdict, on="run_id", how="inner", suffixes=("", "_v"))
    print("joined rows:", len(df), flush=True)

    feats = pd.DataFrame([text_feats(str(p)) for p in df["prompt"]]).add_prefix("t_")
    df = pd.concat([df.reset_index(drop=True), feats], axis=1)

    # pre-run fields only for modeling
    df["env_spec_chars"] = df["env_spec"].astype(str).str.len()
    df["env_spec_keys"] = df["env_spec"].astype(str).apply(
        lambda s: len(re.findall(r'"[A-Za-z_]+"\s*:', s)))
    df["max_steps"] = pd.to_numeric(df["max_steps"], errors="coerce").fillna(0)
    df["passed_flag"] = df["passed"].map({True: 1, False: 0})
    df["failed"] = 1 - df["passed_flag"]
    df["y_tokens"] = pd.to_numeric(df["out_len"], errors="coerce")
    df["first_prompt_tokens"] = pd.to_numeric(df.get("prompt_tokens"), errors="coerce")
    df["n_tool_defs"] = pd.to_numeric(df.get("n_tool_defs"), errors="coerce")
    df["tool_schema_chars"] = pd.to_numeric(df.get("tool_schema_chars"), errors="coerce")
    df["system_chars"] = pd.to_numeric(df.get("system_chars"), errors="coerce")
    df["user_chars"] = pd.to_numeric(df.get("user_chars"), errors="coerce")
    df["temperature"] = pd.to_numeric(df.get("temperature"), errors="coerce")
    df["top_p"] = pd.to_numeric(df.get("top_p"), errors="coerce")
    df["max_tokens"] = pd.to_numeric(df.get("max_tokens"), errors="coerce")
    df["thinking"] = df["thinking"].astype(str)
    df["any_length"] = (df["finish_reason"] == "length").astype(int)
    df["out_chars"] = df["response_text"].astype(str).str.len()

    keep = ["run_id", "bench", "tier", "instruction", "env_spec", "env_spec_chars",
            "env_spec_keys", "verifier", "max_steps", "task_meta",
            "temperature", "top_p", "max_tokens", "thinking",
            "first_prompt_tokens", "n_tool_defs", "tool_schema_chars",
            "system_chars", "user_chars", "request_messages_chars",
            "request_count", "steps",
            "any_length", "latency", "wall_s", "y_tokens", "out_chars",
            "passed_flag", "failed", "score_max"] + list(feats.columns)
    out = df[keep].copy()
    out.to_json("data/agentic_modeling.jsonl", orient="records", lines=True,
                force_ascii=False)
    print("wrote data/agentic_modeling.jsonl rows:", len(out), flush=True)

    summary = {
        "n": int(len(out)),
        "failed_rate": float(out.failed.mean()),
        "y_mean": float(out.y_tokens.mean()),
        "y_median": float(out.y_tokens.median()),
        "y_p90": float(out.y_tokens.quantile(0.9)),
        "y_max": float(out.y_tokens.max()),
        "bench_pass_rate": {k: round(float(v), 3) for k, v in
                            out.groupby("bench")["passed_flag"].mean().items()},
        "missing": {c: int(out[c].isna().sum()) for c in out.columns},
    }
    json.dump(summary, open("data/agentic_modeling_summary.json", "w"), indent=2)
    print(json.dumps({k: summary[k] for k in ("n", "failed_rate", "y_mean",
                                              "y_median", "y_p90")}, indent=1))
    print("bench pass rates:", summary["bench_pass_rate"])


if __name__ == "__main__":
    sys.exit(main())
