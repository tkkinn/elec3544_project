#!/usr/bin/env python3
"""Collect prompt embeddings for v4 via an OpenAI-compatible /v1/embeddings API.

The original tools/collect_embeddings.py loads Qwen3-1.7B with transformers on
CUDA and stores its final hidden layer. For the agent-trace corpus no GPU is
available locally, so this variant calls an embedding model through the same
LiteLLM gateway used for the other feature probes and stores the vectors in the
identical data/prompt_emb.npz format (ids / mean / last), so v4 runs unchanged.

Usage:
    .venv/bin/python tools/collect_embeddings_api.py \
        --base-url http://127.0.0.1:4000 --model nvidia/nemotron-3.5-embed-1b
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests

LOCK = threading.Lock()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="data/prompts.jsonl")
    ap.add_argument("--out", default="data/prompt_emb.npz")
    ap.add_argument("--base-url", default="http://127.0.0.1:4000")
    ap.add_argument("--api-key", default=os.environ.get("LITELLM_API_KEY", ""))
    ap.add_argument("--model", default="nvidia/nemotron-3.5-embed-1b")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.prompts, encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = "Bearer " + args.api_key
    local = threading.local()

    def sess():
        if not hasattr(local, "s"):
            local.s = requests.Session()
            local.s.headers.update(headers)
        return local.s

    def one(row):
        try:
            r = sess().post(args.base_url.rstrip("/") + "/v1/embeddings",
                            json={"model": args.model, "input": [row["prompt"]]},
                            timeout=120)
            r.raise_for_status()
            vec = np.asarray(r.json()["data"][0]["embedding"], dtype=np.float32)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            return row["id"], vec
        except Exception as exc:  # noqa: BLE001
            return row["id"], None

    ids, vecs = [], []
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(one, r) for r in rows]
        for i, fut in enumerate(as_completed(futs), 1):
            rid, vec = fut.result()
            if vec is None:
                continue
            ids.append(rid)
            vecs.append(vec)
            if i % 200 == 0 or i == len(rows):
                print("  %d/%d  %.0fs" % (i, len(rows), time.time() - t0), flush=True)
    M = np.stack(vecs).astype(np.float16)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, ids=np.array(ids), mean=M, last=M)
    print("saved %s mean/last %s -> %s in %.0fs"
          % (args.model, M.shape, args.out, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
