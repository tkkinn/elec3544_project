#!/usr/bin/env python3
"""Collect *pre-generation* features from the local vLLM server.

Why
---
The v1/v2 models plateaued at MAE ~244 tokens: `reports/reliability.md`
(ICC = 0.908) shows the residual is not sampling noise, so the design columns
simply do not contain enough information about *how hard* a request is.

This script harvests two model-intrinsic signals that are available **before**
any answer is generated, i.e. they are legitimate predictor features:

1. ``logprob``  — teacher-forced log-probability of every prompt token
   (``/v1/completions`` with ``echo=true, max_tokens=0``).  Aggregated into
   perplexity / surprise statistics = a task-difficulty proxy that does not
   depend on lexical overlap (which is why TF-IDF failed in v2).
2. ``selfest``  — the model's own estimate of how many tokens the answer will
   take (one short deterministic generation).  A "meta", but pre-hoc, signal.

Output: ``data/prompt_features.jsonl`` — resumable, one JSON row per prompt id.

Usage:
    .venv/bin/python tools/collect_features.py --limit 64          # smoke test
    .venv/bin/python tools/collect_features.py                     # full run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests

LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
def logprob_features(session, base_url, model, text, timeout=180):
    # Some OpenAI-compatible gateways (e.g. the LiteLLM proxy used for the
    # agent-trace corpus) reject max_tokens=0; echo=True still returns the
    # prompt's token logprobs with max_tokens=1, so use 1 as a portable value.
    payload = {
        "model": model, "prompt": text, "max_tokens": 1, "echo": True,
        "logprobs": 1, "temperature": 0.0, "seed": 0,
    }
    r = session.post(f"{base_url}/v1/completions", json=payload, timeout=timeout)
    r.raise_for_status()
    d = r.json()
    ch = d["choices"][0]
    lps = [v for v in ch["logprobs"]["token_logprobs"] if v is not None]
    if not lps:
        raise ValueError("empty token_logprobs")
    a = np.asarray(lps, dtype=float)
    k = max(1, int(0.1 * len(a)))
    worst = np.sort(a)[:k]
    return {
        "lp_n": int(len(a)),
        "lp_mean": float(a.mean()),
        "lp_median": float(np.median(a)),
        "lp_p10": float(np.quantile(a, 0.1)),
        "lp_min": float(a.min()),
        "lp_std": float(a.std()),
        "lp_frac_lt1": float((a < -1).mean()),
        "lp_frac_lt3": float((a < -3).mean()),
        "lp_worst10_mean": float(worst.mean()),
        "lp_ppl": float(np.exp(-a.mean())),
        "lp_sum": float(a.sum()),
    }


INT_RE = re.compile(r"-?\d+")


def selfest_features(session, base_url, model, text, timeout=180):
    payload = {
        "model": model,
        "messages": [
            {"role": "system",
             "content": "You estimate answer length for a language model. "
                        "Reply with a single integer and nothing else."},
            {"role": "user",
             "content": f"{text}\n\n---\nHow many tokens will a complete, "
                        f"careful answer to the request above take? "
                        f"Reply with just the number."},
        ],
        "max_tokens": 16, "temperature": 0.0, "seed": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = session.post(f"{base_url}/v1/chat/completions", json=payload,
                     timeout=timeout)
    r.raise_for_status()
    d = r.json()
    raw = (d["choices"][0]["message"].get("content") or "").strip()
    m = INT_RE.search(raw.replace(",", ""))
    est = float(m.group()) if m else np.nan
    if est is not None and not np.isnan(est):
        est = float(np.clip(est, 1, 32768))
    return {"se_raw": raw[:64], "se_tokens": est,
            "se_ok": int(not np.isnan(est))}


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="data/prompts.jsonl")
    ap.add_argument("--out", default="data/prompt_features.jsonl")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen3-1.7B")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--modes", default="logprob,selfest")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--api-key", default=os.environ.get("LITELLM_API_KEY", ""))
    args = ap.parse_args()

    prompts = [json.loads(l) for l in open(args.prompts, encoding="utf-8")]
    if args.limit:
        prompts = prompts[:args.limit]

    done = set()
    if os.path.exists(args.out):
        for l in open(args.out, encoding="utf-8"):
            try:
                done.add(json.loads(l)["id"])
            except Exception:
                pass
    todo = [p for p in prompts if p["id"] not in done]
    print(f"{len(prompts)} prompts, {len(done)} already done, {len(todo)} to go",
          flush=True)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0 = time.time()
    n_ok = n_err = 0
    lock = threading.Lock()

    local = threading.local()

    def sess():
        if not hasattr(local, "s"):
            local.s = requests.Session()
            local.s.headers.update({"Content-Type": "application/json"})
            if args.api_key:
                local.s.headers["Authorization"] = "Bearer " + args.api_key
        return local.s

    def work(p):
        row = {"id": p["id"]}
        for mode in modes:
            try:
                if mode == "logprob":
                    row.update(logprob_features(sess(), args.base_url,
                                                args.model, p["prompt"]))
                elif mode == "selfest":
                    row.update(selfest_features(sess(), args.base_url,
                                                args.model, p["prompt"]))
            except Exception as e:  # noqa: BLE001
                row[f"{mode}_error"] = repr(e)[:160]
        return row

    with open(args.out, "a", encoding="utf-8") as f, \
            ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, p): p for p in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            err = any(k.endswith("_error") for k in row)
            with LOCK:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                n_err += int(err)
                n_ok += int(not err)
            if i % 50 == 0 or i == len(todo):
                el = time.time() - t0
                rate = i / el
                eta = (len(todo) - i) / rate if rate else 0
                print(f"  {i}/{len(todo)}  {rate:.1f}/s  elapsed {el:.0f}s  "
                      f"eta {eta:.0f}s  errors {n_err}", flush=True)

    print(f"done: {n_ok} ok / {n_err} with errors in {time.time() - t0:.0f}s")
    print(f"-> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
