#!/usr/bin/env python3
"""Materialise the Qwen3.6-35B-A3B corpus from a git ref into its own run dir.

Why
---
`tools/evaluate_main_35b.py` evaluates the v2 predictor against the 35B corpus
that only exists on `origin/main`, by shelling out to `git show` into a
temporary directory. That makes the corpus impossible to inspect, impossible to
feed to `model_length*.py`, and impossible to include in any three-model
comparison.

This script copies that corpus into the normal run layout

    runs/<dest>/data/prompts.jsonl
    runs/<dest>/results/merged.jsonl
    runs/<dest>/data/{probe,difficulty,prompt}_features.jsonl   (optional)
    runs/<dest>/data/prompt_emb.npz                             (optional)
    runs/<dest>/PROVENANCE.md

so every existing tool works on it unchanged:

    cd runs/qwen36_35b_main
    python ../../tools/model_length.py
    python ../../tools/model_length_v2.py

Nothing is overwritten unless `--force` is given, and the git SHA is recorded so
the derived numbers stay traceable.

Usage
-----
    python tools/import_main_35b.py --dry-run
    python tools/import_main_35b.py --with-features
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import subprocess
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REQUIRED = [
    ("data/prompts.jsonl", "data/prompts.jsonl", "text"),
    ("results/merged.jsonl.gz", "results/merged.jsonl", "gunzip"),
]
OPTIONAL = [
    ("data/probe_features.jsonl", "data/probe_features.jsonl", "text"),
    ("data/difficulty_features.jsonl", "data/difficulty_features.jsonl", "text"),
    ("data/prompt_features.jsonl", "data/prompt_features.jsonl", "text"),
    ("data/prompt_emb.npz", "data/prompt_emb.npz", "binary"),
]


def git_bytes(ref: str, path: str) -> bytes | None:
    proc = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT,
                          capture_output=True)
    if proc.returncode != 0:
        return None
    return proc.stdout


def git_sha(ref: str) -> str:
    return subprocess.run(["git", "rev-parse", ref], cwd=ROOT, check=True,
                          capture_output=True, text=True).stdout.strip()


def summarise(dest: str) -> dict:
    prompts = [json.loads(l) for l in
               open(os.path.join(dest, "data", "prompts.jsonl"), encoding="utf-8")]
    rows = [json.loads(l) for l in
            open(os.path.join(dest, "results", "merged.jsonl"), encoding="utf-8")]
    ok = [r for r in rows if r.get("ok")]
    lens = [r.get("tokens_ex_input") for r in ok
            if r.get("tokens_ex_input") is not None]
    censored = [r for r in ok if r.get("finish_reason") == "length"]
    return {
        "prompts": len(prompts),
        "result_rows": len(rows),
        "ok_rows": len(ok),
        "censored_rows": len(censored),
        "censored_share": round(len(censored) / max(len(ok), 1), 4),
        "target_mean": round(float(pd.Series(lens).mean()), 1),
        "target_median": round(float(pd.Series(lens).median()), 1),
        "task_types": int(pd.Series([p.get("task_type") for p in prompts]).nunique()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="origin/main")
    ap.add_argument("--dest", default="runs/qwen36_35b_main")
    ap.add_argument("--with-features", action="store_true",
                    help="also copy probe/difficulty/prompt features + embeddings")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    dest = os.path.join(ROOT, args.dest)
    sha = git_sha(args.ref)
    print(f"[ref] {args.ref} -> {sha}")

    plan = list(REQUIRED) + (OPTIONAL if args.with_features else [])
    missing = [src for src, _, _ in plan
               if git_bytes(args.ref, src) is None]
    # probe_feature files are optional even with --with-features
    required_missing = [src for src, _, _ in REQUIRED
                        if git_bytes(args.ref, src) is None]
    if required_missing:
        raise SystemExit(f"missing on {args.ref}: {required_missing}")
    for src in missing:
        print(f"[skip] {src} not present on {args.ref}")

    for src, rel_dst, mode in plan:
        if src in missing:
            continue
        target = os.path.join(dest, rel_dst)
        if os.path.exists(target) and not args.force:
            print(f"[keep] {rel_dst} already present")
            continue
        print(f"[copy] {src} -> {os.path.join(args.dest, rel_dst)}"
              + ("  (dry-run)" if args.dry_run else ""))
        if args.dry_run:
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        blob = git_bytes(args.ref, src)
        if mode == "gunzip":
            with gzip.GzipFile(fileobj=io.BytesIO(blob)) as fh, \
                    open(target, "wb") as out:
                out.write(fh.read())
        else:
            with open(target, "wb") as out:
                out.write(blob)

    if args.dry_run:
        return

    stats = summarise(dest)
    provenance = f"""# Qwen3.6-35B-A3B corpus (imported)

- Source ref: `{args.ref}`
- Source commit: `{sha}`
- Imported by: `tools/import_main_35b.py`
- Dataset: bench-eval v2 agent traces generated by **Qwen3.6-35B-A3B**

## What is different from the other run directories

This is **not** the same prompt set as `runs/thinking_on_20261106` (Qwen3-1.7B)
or `runs/mimo_v2_6_flash` (MiMo-v2.6-Flash). The prompts are agent-trace tasks,
the target sums generated tokens over multi-turn runs, and there is no
prompt-level pairing with the other two corpora. Only *method-level* comparison
is valid here; do not read a three-model table as a paired experiment.

## Corpus statistics

| field | value |
|---|---:|
| prompts | {stats['prompts']} |
| result rows | {stats['result_rows']} |
| ok rows | {stats['ok_rows']} |
| runs stopped by the token cap | {stats['censored_rows']} ({stats['censored_share']:.1%}) |
| target mean (tokens) | {stats['target_mean']} |
| target median (tokens) | {stats['target_median']} |
| task types | {stats['task_types']} |

`results/uncapped.jsonl` is absent on the source branch, so the standard
cleaning funnel drops runs that hit their cap instead of de-censoring them.

## Reproduce

```bash
cd {args.dest}
python ../../tools/model_length.py
python ../../tools/model_length_v2.py
```
"""
    with open(os.path.join(dest, "PROVENANCE.md"), "w", encoding="utf-8") as fh:
        fh.write(provenance)
    with open(os.path.join(dest, "corpus_stats.json"), "w", encoding="utf-8") as fh:
        json.dump({"source_ref": args.ref, "source_sha": sha, **stats}, fh,
                  indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"[done] {args.dest} ready")


if __name__ == "__main__":
    main()
