#!/usr/bin/env python3
"""Build the de-censoring prompt set: keep only runs that hit `max_tokens`,
raise their cap to 8192 (everything else unchanged) so the "true" length of the
censored samples becomes observable.

Run: python3 tools/make_uncapped.py [--cap 8192]
"""
from __future__ import annotations

import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="data/prompts.jsonl")
    ap.add_argument("--results", default="results/merged.jsonl")
    ap.add_argument("--out", default="data/prompts_uncapped.jsonl")
    ap.add_argument("--cap", type=int, default=8192)
    a = ap.parse_args()

    design = {json.loads(l)["id"]: json.loads(l) for l in open(a.design, encoding="utf-8")}
    latest = {}
    with open(a.results, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            run_id = row.get("run_id")
            if run_id is not None:
                latest[run_id] = row
    cens = [run_id for run_id, row in latest.items()
            if row.get("finish_reason") == "length"]

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for rid in cens:
            if rid not in design:
                continue
            item = dict(design[rid])
            item["max_tokens"] = a.cap
            item["original_max_tokens"] = design[rid]["max_tokens"]
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            n += 1
    print(f"censored={len(cens)}  written={n} -> {a.out} (cap={a.cap})")


if __name__ == "__main__":
    main()
