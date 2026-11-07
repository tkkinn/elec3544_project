#!/usr/bin/env python3
"""Collect cheap *sampled probe* features: replay the exact request, generate
only the first 16 tokens, and record which branch the model takes.

Why
---
v6 treated the bimodality as an invisible "did it think?" switch and gated on
P(y<100) with AUC 0.929.  Diagnostics (v7) showed the residual is not text
information but a *branch decision* made during generation:

  * 75.7% of the "short" (y<100) runs are actually ``<tool_call>`` turns: the
    harness runs with ``--max-turns 1`` and stops right after the first tool
    call, so the recorded length is ~24 tokens.
  * The rest of the short runs emit ``<think>\\n</think>`` (empty thinking
    block) and then answer directly -- those answers are 500-1300 tokens long.

A single prefill token carries no signal (the first token is ``<think>`` with
p ~ 1.0), but 16 tokens of *sampled* generation is enough to see whether the
turn becomes a tool call, a skipped thinking block, or a real thinking trace.
That is 16 tokens instead of ~500, i.e. a legitimate, ~30x cheaper predictor.

Features per run (rates over ``--samples`` probes):

    p_tool_rate   fraction of probes whose first 16 tokens contain <tool_call>
    p_skip_rate   fraction containing </think> (empty thinking block)
    p_think_rate  1 - p_tool_rate - p_skip_rate (a real thinking trace started)
    p_stop_rate   fraction that hit the 16-token limit without deciding
    p_tokens_to_think_close   mean token index of the first </think>

Usage:
    .venv/bin/python tools/collect_probe_features.py --limit 64      # smoke
    .venv/bin/python tools/collect_probe_features.py                  # full run
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_length as M  # noqa: E402

LOCK = threading.Lock()


def load_requests(pattern="logs/proxy_*.jsonl") -> dict[str, dict]:
    """run_id -> the exact chat payload the proxy forwarded to vLLM."""
    out: dict[str, dict] = {}
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out.setdefault(rec["run_id"], rec["request"])
    return out


def probe(session, base_url, payload, max_tokens, seed, timeout=180):
    body = {k: v for k, v in payload.items()
            if k not in ("stream", "stream_options", "extra_body")}
    body["max_tokens"] = max_tokens
    if seed:
        body["seed"] = seed
    r = session.post(f"{base_url}/v1/chat/completions", json=body, timeout=timeout)
    r.raise_for_status()
    txt = r.json()["choices"][0]["message"].get("content") or ""
    return txt


def classify(prefix: str) -> dict:
    """Which branch did the first ~16 tokens commit to?

    ``tool``   the turn ends in a tool call (harness stops after 1 turn)
    ``skip``   the model opens the thinking block and closes it immediately
    ``think``  a real thinking trace is under way
    """
    head = prefix.lstrip()
    closed = "</think>" in prefix
    opened = head.startswith("<think>")
    inner = ""
    if opened and closed:
        inner = head[len("<think>"):head.find("</think>")].strip()
    # an empty thinking block = the model skipped its trace and answered directly
    is_skip = int(opened and closed and len(inner) == 0)
    is_think = int(opened and not is_skip)          # trace in progress
    is_tool = int("<tool_call>" in prefix and not opened)
    is_direct = int(not opened and not is_tool)     # answered without thinking
    return {
        "is_tool": is_tool,
        "is_skip": is_skip,
        "is_think": is_think,
        "is_direct": is_direct,
        "n_to_close": len(inner.split()) if closed else -1,
        "stub": prefix[:48].replace("\n", "\\n"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/probe_features.jsonl")
    ap.add_argument("--logs", default="logs/proxy_*.jsonl")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    df, _ = M.build_dataset()
    run_ids = df["run_id"].tolist()
    reqs = load_requests(args.logs)
    run_ids = [r for r in run_ids if r in reqs]
    if args.limit:
        run_ids = run_ids[: args.limit]

    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["run_id"])
                except (json.JSONDecodeError, KeyError):
                    pass
    todo = [r for r in run_ids if r not in done]
    print(f"{len(run_ids)} runs, {len(done)} cached, {len(todo)} to probe")

    jobs = [(rid, k) for rid in todo for k in range(args.samples)]
    results: dict[str, list[dict]] = {}
    session = requests.Session()

    def one(job):
        rid, k = job
        try:
            txt = probe(session, args.base_url, reqs[rid], args.max_tokens,
                        1000 + k)
            return rid, classify(txt)
        except Exception as exc:                     # noqa: BLE001
            return rid, {"error": str(exc)[:80]}

    with open(args.out, "a", encoding="utf-8") as fout, \
            ThreadPoolExecutor(args.workers) as ex:
        for i, (rid, res) in enumerate(ex.map(one, jobs), 1):
            results.setdefault(rid, []).append(res)
            if len(results[rid]) == args.samples:
                good = [r for r in results[rid] if "error" not in r]
                if good:
                    row = {
                        "run_id": rid,
                        "p_tool_rate": sum(r["is_tool"] for r in good) / len(good),
                        "p_skip_rate": sum(r["is_skip"] for r in good) / len(good),
                        "p_think_rate": sum(r["is_think"] for r in good) / len(good),
                        "p_direct_rate": sum(r["is_direct"] for r in good) / len(good),
                        "p_tokens_to_close": float(sum(
                            max(r["n_to_close"], 0) for r in good) / len(good)),
                        "p_n_ok": len(good),
                        "p_stub": good[0]["stub"],
                    }
                else:
                    row = {"run_id": rid, "p_tool_rate": float("nan"),
                           "p_skip_rate": float("nan"), "p_think_rate": float("nan"),
                           "p_direct_rate": float("nan"),
                           "p_tokens_to_close": float("nan"), "p_n_ok": 0,
                           "p_stub": ""}
                with LOCK:
                    fout.write(json.dumps(row) + "\n")
                    fout.flush()
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)} probes", flush=True)
    print("->", args.out)


if __name__ == "__main__":
    main()
