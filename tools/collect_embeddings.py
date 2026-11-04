#!/usr/bin/env python3
"""Collect hidden-state embeddings of each prompt from Qwen3-1.7B.

Rationale
---------
v3 showed that lexical (TF-IDF) and statistical (perplexity, self-estimate)
signals carry essentially no information about output length.  What is left is
the model's *own internal representation* of the prompt, which is where task
type, reasoning difficulty and the amount of material to process are actually
encoded.

This script loads the same checkpoint with transformers (a second, small copy
next to the running vLLM server), runs one forward pass per prompt and stores

  * `mean` — attention-masked mean of the final hidden layer
  * `last` — final hidden layer at the last real token

Both are L2-normalised and stored as float16 in `data/prompt_emb.npz`.

Usage:
    .venv/bin/python tools/collect_embeddings.py --limit 32    # smoke test
    .venv/bin/python tools/collect_embeddings.py --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="data/prompts.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--out", default="data/prompt_emb.npz")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.prompts, encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]
    ids = [r["id"] for r in rows]
    texts = [r["prompt"] for r in rows]

    print(f"loading {args.model} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(
        args.model, torch_dtype=torch.float16,
        trust_remote_code=True).eval().to(args.device)

    mean_vecs, last_vecs = [], []
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(texts), args.batch):
            batch = texts[i:i + args.batch]
            enc = tok(batch, return_tensors="pt", padding=True,
                      truncation=True, max_length=args.max_len).to(args.device)
            out = model(**enc)
            h = out.last_hidden_state.float()           # (B, T, H)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
            idx = enc["attention_mask"].sum(1) - 1     # last real token
            last = h[torch.arange(h.size(0)), idx]
            mean_vecs.append(torch.nn.functional.normalize(mean, dim=-1).half().cpu())
            last_vecs.append(torch.nn.functional.normalize(last, dim=-1).half().cpu())
            if (i // args.batch) % 20 == 0:
                done = i + len(batch)
                el = time.time() - t0
                print(f"  {done}/{len(texts)}  {done / el:.1f}/s  "
                      f"elapsed {el:.0f}s", flush=True)

    M = torch.cat(mean_vecs).numpy()
    L = torch.cat(last_vecs).numpy()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, ids=np.array(ids), mean=M, last=L)
    print(f"saved {M.shape} mean / {L.shape} last -> {args.out} "
          f"in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
