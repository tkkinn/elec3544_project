#!/usr/bin/env python3
"""Collect the bench-eval v2 agent-trace corpus into this repo's data format.

This REPLACES the goose-based collection (tools/run_goose.py + tools/logproxy.py)
as the source of `data/prompts.jsonl` + `results/merged.jsonl`: instead of
generating new traces, it reads the traces that already exist in the bench-eval
v2 Postgres database (runs + llm_calls + tasks) and converts them into the two
JSONL files that dataio.load() and the model_length v1-v9 scripts consume.

Writes (repo-relative):
  data/prompts.jsonl            design matrix, one row per run
  results/merged.jsonl          per-run results (token usage, finish reason, ...)
  data/prompts_uncapped.jsonl   empty: no 8192-cap re-runs exist for these traces
  results/uncapped.jsonl        empty: de-censoring is therefore a no-op
  logs/proxy_agent_trace.jsonl  run_id -> exact first-turn chat payload, same
                                schema as logs/proxy_*.jsonl so that
                                collect_probe_features.load_requests() works
  data/agent_trace_summary.json corpus statistics for the report

Schema mapping / deviations from run_goose.py (documented on purpose):
  * Every run here is MULTI-TURN. Input-size features (prompt_tokens,
    system_chars, user_chars, n_messages, n_tool_defs, tool_schema_chars) are
    taken from the FIRST turn only, so they are genuine pre-generation features.
    run_goose.py summed them over all requests because goose runs are usually
    single-turn; summing here would repeat the same history once per turn.
  * Generated tokens (completion_tokens / tokens_ex_input) are summed over ALL
    agent turns - that is the prediction target ("total generated tokens,
    thinking included"), identical to the repo's definition.
  * total_tokens is set to prompt_tokens + tokens_ex_input so that
    dataio.tokens_excluding_input() reproduces the target exactly.
  * task_type = benchmark name; domain/language/instruction_style/constraint/
    system_style/tools/goose_mode/fewshot_k are documented constants (the
    bench-eval harness fixes them); thinking/temperature/top_p/max_tokens/
    presence_penalty are read from the captured request itself.
  * finish_reason = 'length' if ANY turn hit the cap (run_goose.py semantics).
  * There are no de-censoring re-runs, so censored runs are dropped by the v1
    cleaning funnel instead of being corrected.

Usage:
    .venv/bin/python tools/collect_agent_trace.py --db postgresql://bench:bencheval@127.0.0.1:15433/bencheval_v2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter

import psycopg

DEFAULT_DB = "postgresql://bench:bencheval@127.0.0.1:15433/bencheval_v2"

RUNS_SQL = """
SELECT r.id::text AS run_id, r.status, r.started_at, r.finished_at, r.steps,
       r.model, r.harness,
       b.name AS bench, t.external_id, t.instruction
FROM runs r
JOIN tasks t ON t.id = r.task_id
JOIN benchmarks b ON b.id = t.benchmark_id
WHERE r.status = 'graded'
ORDER BY b.name, t.external_id
"""

CALLS_SQL = """
SELECT c.run_id::text AS run_id, c.step_idx, c.finish_reason, c.truncated,
       c.latency_ms, c.usage, c.output_text, c.request_body, c.created_at
FROM llm_calls c
JOIN runs r ON r.id = c.run_id
WHERE c.kind = 'agent' AND r.status = 'graded'
ORDER BY c.run_id, c.step_idx, c.id
"""


def _num(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _bucket(n_chars):
    if n_chars < 300:
        return "short"
    if n_chars < 1500:
        return "medium"
    return "long"


def _epoch(dt):
    return dt.timestamp() if dt is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.environ.get("BENCH_DB_URL", DEFAULT_DB))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    conn = psycopg.connect(args.db, autocommit=False, connect_timeout=15)
    print("[1/3] reading graded runs + task instructions ...", flush=True)
    runs = conn.execute(RUNS_SQL).fetchall()
    if args.limit:
        runs = runs[: args.limit]
    run_info = {}
    for (rid, status, started, finished, steps, model, harness,
         bench, external_id, instruction) in runs:
        run_info[rid] = {
            "status": status, "started": started, "finished": finished,
            "steps": steps, "model": model, "harness": harness,
            "bench": bench, "external_id": external_id,
            "instruction": instruction or "",
        }
    print("      %d graded runs" % len(run_info), flush=True)

    print("[2/3] streaming agent llm_calls and aggregating per run ...", flush=True)
    agg = {}
    first_requests = {}
    n_calls = 0
    cur = conn.cursor(name="calls_cur")
    cur.itersize = 2000
    cur.execute(CALLS_SQL)
    for (rid, step_idx, finish, truncated, latency_ms, usage,
         output_text, request_body, created_at) in cur:
        n_calls += 1
        info = run_info.get(rid)
        if info is None:
            continue
        a = agg.get(rid)
        if a is None:
            a = agg[rid] = {
                "calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                "total_tokens": 0, "reasoning_tokens": 0,
                "any_length": False, "first": None, "last": None,
                "sys_chars": 0, "usr_chars": 0, "n_messages": 0,
                "n_tool_defs": 0, "tool_schema_chars": 0,
            }
        a["calls"] += 1
        u = usage if isinstance(usage, dict) else {}
        pt = _num(u.get("prompt_tokens"))
        ct = _num(u.get("completion_tokens"))
        tt = _num(u.get("total_tokens"))
        a["prompt_tokens"] += pt
        a["completion_tokens"] += ct
        a["total_tokens"] += tt if tt else (pt + ct)
        details = u.get("completion_tokens_details") or {}
        a["reasoning_tokens"] += _num(details.get("reasoning_tokens"))
        if finish == "length":
            a["any_length"] = True
        req = None
        try:
            req = json.loads(request_body) if request_body else None
        except (TypeError, ValueError):
            req = None
        if req:
            msgs = req.get("messages") or []
            sysc = sum(len(m.get("content") or "") for m in msgs
                       if m.get("role") == "system")
            usrc = sum(len(m.get("content") or "") for m in msgs
                       if m.get("role") != "system")
            tools = req.get("tools") or []
            rec = {
                "sys_chars": sysc, "usr_chars": usrc, "n_messages": len(msgs),
                "n_tool_defs": len(tools),
                "tool_schema_chars": len(json.dumps(tools)),
            }
            if a["first"] is None:
                a["first"] = dict(rec)
                a["first"]["req"] = req
                a["first_prompt_tokens"] = pt
                first_requests[rid] = req
            a["last"] = {
                "finish_reason": finish, "latency_ms": latency_ms,
                "output_text": output_text or "",
                "request": req, "created_at": created_at,
            }
        # keep the very first request even if it had no parsable body
        if rid not in first_requests and req is not None:
            first_requests[rid] = req
    cur.close()
    conn.commit()
    print("      %d agent calls across %d runs" % (n_calls, len(agg)), flush=True)

    print("[3/3] writing design/results/proxy-log/summary ...", flush=True)
    os.makedirs("data", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    stats = Counter()
    n_written = 0
    with open("data/prompts.jsonl", "w", encoding="utf-8") as fd,             open("results/merged.jsonl", "w", encoding="utf-8") as fr,             open("logs/proxy_agent_trace.jsonl", "w", encoding="utf-8") as fp:
        for rid, info in run_info.items():
            a = agg.get(rid)
            if not a or a["calls"] == 0 or a["first"] is None or a["last"] is None:
                stats["skipped_no_calls_or_no_body"] += 1
                continue
            first = a["first"]
            freqs = first.get("req") or {}
            ctk = freqs.get("chat_template_kwargs") or {}
            thinking = "on" if ctk.get("enable_thinking") else "off"
            instr = info["instruction"]
            design = {
                "id": rid,
                "task_type": info["bench"],
                "domain": "bench_eval",
                "language": "mixed",
                "length_bucket": _bucket(len(instr)),
                "input_len_target": 0,
                "instruction_style": "imperative",
                "constraint": "none",
                "fewshot_k": 0,
                "thinking": thinking,
                "temperature": freqs.get("temperature", 0.2),
                "top_p": freqs.get("top_p", 1.0),
                "max_tokens": freqs.get("max_tokens", 8192),
                "presence_penalty": freqs.get("presence_penalty", 0.0),
                "system_style": "custom_long",
                "tools": "on",
                "goose_mode": "builtin",
                "prompt": instr,
            }
            last = a["last"]
            # first-turn prompt tokens were tracked separately during streaming
            first_pt = a.get("first_prompt_tokens")
            tokens_ex_input = a["completion_tokens"]
            prompt_tokens = first_pt if first_pt is not None else a["prompt_tokens"]
            result = {
                "run_id": rid,
                "ok": True,
                "error": None,
                "wall_s": round((info["finished"] - info["started"]).total_seconds(), 2)
                if info["started"] and info["finished"] else None,
                "latency": round((last.get("latency_ms") or 0) / 1000.0, 3),
                "request_count": a["calls"],
                "prompt_tokens": prompt_tokens,
                "completion_tokens": a["completion_tokens"],
                "total_tokens": prompt_tokens + tokens_ex_input,
                "tokens_ex_input": tokens_ex_input,
                "finish_reason": "length" if a["any_length"]
                else last.get("finish_reason"),
                "n_messages": first["n_messages"],
                "n_tool_defs": first["n_tool_defs"],
                "tool_schema_chars": first["tool_schema_chars"],
                "request_messages_chars": first["sys_chars"] + first["usr_chars"],
                "system_chars": first["sys_chars"],
                "user_chars": first["usr_chars"],
                "response_text": last.get("output_text", ""),
                "request_params": {k: (last["request"] or {}).get(k) for k in
                                   ("temperature", "top_p", "max_tokens",
                                    "presence_penalty", "stream",
                                    "chat_template_kwargs", "extra_body")},
                "rendered_messages": (last["request"] or {}).get("messages", []),
                "t_request": _epoch(last.get("created_at")),
                # extra trace columns (not used as model features)
                "steps": info["steps"], "bench": info["bench"],
                "external_id": info["external_id"], "model": info["model"],
                "harness": info["harness"],
                "all_prompt_tokens": a["prompt_tokens"],
                "reasoning_tokens": a["reasoning_tokens"],
            }
            fd.write(json.dumps(design, ensure_ascii=False) + "\n")
            fr.write(json.dumps(result, ensure_ascii=False) + "\n")
            fp.write(json.dumps({"run_id": rid, "request": first_requests.get(rid)},
                                ensure_ascii=False) + "\n")
            n_written += 1
            stats["bench_" + info["bench"]] += 1
            stats["thinking_" + thinking] += 1
            if a["any_length"]:
                stats["any_length"] += 1
            if last.get("finish_reason") == "length":
                stats["last_length"] += 1

    open("data/prompts_uncapped.jsonl", "w").close()
    open("results/uncapped.jsonl", "w").close()

    summary = {
        "source": "bench-eval v2 postgres (runs/tasks/llm_calls), status='graded'",
        "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_runs": n_written,
        "n_agent_calls": n_calls,
        "counts": dict(stats),
        "deviations": [
            "input-size features taken from the first turn (pre-generation);",
            "generated tokens summed over all turns (target);",
            "no de-censoring re-runs (uncapped files empty);",
            "thinking/temperature/top_p/max_tokens read from captured requests;",
            "finish_reason='length' if any turn hit the cap.",
        ],
    }
    with open("data/agent_trace_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary["counts"], indent=2))
    print("wrote %d runs in %.1fs" % (n_written, time.time() - t0), flush=True)


if __name__ == "__main__":
    sys.exit(main())
