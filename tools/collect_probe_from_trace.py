#!/usr/bin/env python3
"""Derive v7's sampled-probe features from the stored agent trace itself.

The original tools/collect_probe_features.py replayed each request for 16
tokens and classified the sampled prefix into tool / skip / think / direct.
The bench-eval traces already contain that decision in the FIRST agent turn, so
no replay (and no new generation) is needed:

    tool   the first turn emitted structured tool_calls
    think  the first turn carried a non-empty reasoning trace
    skip   the first turn answered with no reasoning (empty thinking block)
    direct the first turn answered with neither reasoning nor a tool call

Features written (same schema as collect_probe_features.py):
    p_tool_rate, p_skip_rate, p_think_rate, p_direct_rate,
    p_tokens_to_close, p_n_ok, p_stub

Reads: bench-eval v2 Postgres. Writes: data/probe_features.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import psycopg

DEFAULT_DB = "postgresql://bench:bencheval@127.0.0.1:15433/bencheval_v2"

SQL = """
SELECT DISTINCT ON (c.run_id)
       c.run_id::text, c.tool_calls, c.reasoning_text, c.output_text, c.usage
FROM llm_calls c
JOIN runs r ON r.id = c.run_id
WHERE c.kind = 'agent' AND r.status = 'graded'
ORDER BY c.run_id, c.step_idx, c.id
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.environ.get("BENCH_DB_URL", DEFAULT_DB))
    ap.add_argument("--out", default="data/probe_features.jsonl")
    args = ap.parse_args()

    conn = psycopg.connect(args.db, autocommit=True, connect_timeout=15)
    rows = conn.execute(SQL).fetchall()
    print("%d first turns" % len(rows), flush=True)

    stats = {"tool": 0, "think": 0, "skip": 0, "direct": 0}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for rid, tool_calls, reasoning, output, usage in rows:
            has_tool = bool(tool_calls)
            u = usage if isinstance(usage, dict) else {}
            details = u.get("completion_tokens_details") or {}
            reasoning_tokens = float(details.get("reasoning_tokens") or 0)
            has_reason = bool((reasoning or "").strip()) or reasoning_tokens > 0
            if has_tool:
                kind = "tool"
            elif has_reason:
                kind = "think"
            elif (output or "").strip():
                kind = "skip"
            else:
                kind = "direct"
            stats[kind] += 1
            stub = (output or "").strip()[:48].replace("\n", "\\n")
            row = {
                "run_id": rid,
                "p_tool_rate": 1.0 if kind == "tool" else 0.0,
                "p_skip_rate": 1.0 if kind == "skip" else 0.0,
                "p_think_rate": 1.0 if kind == "think" else 0.0,
                "p_direct_rate": 1.0 if kind == "direct" else 0.0,
                "p_tokens_to_close": reasoning_tokens,
                "p_n_ok": 1,
                "p_stub": stub,
            }
            f.write(json.dumps(row) + "\n")
    print("branch mix:", stats, flush=True)
    print("->", args.out, flush=True)


if __name__ == "__main__":
    sys.exit(main())
