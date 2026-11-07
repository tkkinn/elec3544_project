#!/usr/bin/env python3
"""Build `data/prompts_repeat2.jsonl`: N base prompts x K independent runs.

Why
---
`reports/model_report_v9.md` showed that label noise only costs ~9 token of the
current MAE, and that ProD-M (training on the median of several runs) looks like
it is worth ~20 token -- but the existing repeat data covers only 120 prompts,
so the paired CI [-11.9, +52.1] straddles zero. This script builds a larger,
independent repeat set with the *exact* same schema as
`data/prompts_repeat.jsonl`, so it can be fed straight to `tools/run_goose.py`.

Design choices
--------------
* **Population**: prompts that survived the v2 cleaning funnel (so every sampled
  prompt has a usable single-run label and all model features).
* **Independence**: the 120 prompts already repeated in `prompts_repeat.jsonl`
  are excluded by default (`--include-existing` keeps them, which would give
  6 observations for those and make the two experiments non-independent).
* **Composition**: proportional to the design (no oversampling of `thinking`),
  because the quantity we want to estimate is the *overall* ProD-M effect.
  `--on-share` lets you oversample `thinking=on`, where the noise actually lives.
* **Schema**: `id = "<base>_rep<k>"`, plus `repeat_of` and `rep`, exactly like
  `prompts_repeat.jsonl`; every design field is copied verbatim so the sampled
  settings match the original run.

Also prints an approximate power calculation using the per-prompt paired
differences observed in v9.

Usage:
    .venv/bin/python tools/make_repeat2.py --n 800 --reps 3
    .venv/bin/python tools/make_repeat2.py --n 400 --reps 3 --on-share 0.7
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_length as M      # noqa: E402

RNG = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="data/prompts.jsonl")
    ap.add_argument("--out", default="data/prompts_repeat2.jsonl")
    ap.add_argument("--existing", default="data/prompts_repeat.jsonl")
    ap.add_argument("--n", type=int, default=800, help="number of base prompts")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--on-share", type=float, default=None,
                    help="target share of thinking=on (default: keep design mix)")
    ap.add_argument("--include-existing", action="store_true")
    ap.add_argument("--seed", type=int, default=RNG)
    args = ap.parse_args()

    design = pd.DataFrame([json.loads(l) for l in
                           open(args.design, encoding="utf-8")])
    df, _ = M.build_dataset()
    usable = set(df["id"])

    pool = design[design["id"].isin(usable)].copy()
    print(f"design {len(design)} rows, usable after v2 cleaning {len(usable)}")

    excluded = 0
    if not args.include_existing and os.path.exists(args.existing):
        old = pd.DataFrame([json.loads(l) for l in
                            open(args.existing, encoding="utf-8")])
        old_ids = set(old["repeat_of"]) if "repeat_of" in old else set()
        excluded = int(pool["id"].isin(old_ids).sum())
        pool = pool[~pool["id"].isin(old_ids)]
        print(f"excluded {excluded} prompts already repeated in {args.existing}")

    if args.n > len(pool):
        raise SystemExit(f"--n {args.n} > available pool {len(pool)}")

    rng = np.random.default_rng(args.seed)
    if args.on_share is not None:
        share = float(np.clip(args.on_share, 0.05, 0.95))
        want_on = int(round(args.n * share))
        on = pool[pool["thinking"] == "on"]
        off = pool[pool["thinking"] == "off"]
        want_on = min(want_on, len(on))
        want_off = min(args.n - want_on, len(off))
        pick = pd.concat([
            on.sample(want_on, random_state=args.seed),
            off.sample(want_off, random_state=args.seed + 1),
        ])
        print(f"stratified: thinking=on {want_on}, off {want_off}")
    else:
        pick = pool.sample(args.n, random_state=args.seed)

    pick = pick.sort_values("id").reset_index(drop=True)

    rows = []
    for _, r in pick.iterrows():
        base = r.to_dict()
        for k in range(1, args.reps + 1):
            row = dict(base)
            row["id"] = f"{base['id']}_rep{k}"
            row["repeat_of"] = base["id"]
            row["rep"] = k
            rows.append(row)
    out = pd.DataFrame(rows)

    with open(args.out, "w", encoding="utf-8") as f:
        for r in out.to_dict("records"):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n-> {args.out}: {len(pick)} prompts x {args.reps} = {len(out)} runs")
    print("composition:")
    for col in ("thinking", "temperature", "task_type", "max_tokens"):
        share = out.drop_duplicates("repeat_of")[col].value_counts(normalize=True)
        print(f"  {col}: " + ", ".join(f"{k}={v:.2f}" for k, v in share.items()))

    # ---- approximate power from the v9 per-prompt paired differences -------
    per = "reports/model_v9/per_prompt_targets.csv"
    p = "reports/model_v9/label_noise.csv"
    sd = None
    if os.path.exists(per):
        t = pd.read_csv(per)
        if {"single", "median3"}.issubset(t.columns):
            sd = float((t["single"] - t["median3"]).std())
            print(f"\npaired-diff SD of the ProD-M retrain (v9, n={len(t)}): "
                  f"{sd:.1f} token")
    if sd is None and os.path.exists(p):
        t = pd.read_csv(p)
        sd = float((t["ae_single"] - t["ae_star"]).std())
        print(f"\napprox. paired-diff SD (v9 frozen-model, n={len(t)}): {sd:.1f} token")

    if sd is None:
        print("\n(run tools/prod_target_test.py first for a power estimate)")
    else:
        for effect in (10, 15, 20, 30):
            n80 = (2.80 * sd / effect) ** 2
            n90 = (3.24 * sd / effect) ** 2
            print(f"  to detect a {effect:>2} token gain: n ~ {n80:5.0f} prompts "
                  f"(80% power) / {n90:5.0f} (90%)")
        print(f"  this file: {len(pick)} prompts -> "
              f"min detectable effect ~{2.80 * sd / np.sqrt(len(pick)):.1f} token "
              f"(80% power)")


if __name__ == "__main__":
    sys.exit(main())
