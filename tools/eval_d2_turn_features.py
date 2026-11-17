#!/usr/bin/env python3
"""What v7-style signals can be recovered from D2's *stored* turns?

v7's probe is a **separate** 16-token generation made before the answer, and
v8 additionally needs an elicited difficulty rating and length bucket. Neither
was ever collected for D2, so neither can be reconstructed faithfully: the
recorded run is the answer itself, not a probe of it.

What *is* stored for every D2 run is the first turn's text and its
`finish_reason`. This script asks the only question those fields can answer:
do the opening of the answer and the tool-call flag carry length signal?

If they do not, then a D2 v7/v8 row would be a null result regardless of how
much API budget were spent, which is a stronger statement than leaving the cell
empty. Reported quantities are generation-time, not pre-execution.

Usage
    python tools/run_in_run_dir.py --dir runs/mimo_v2_6_flash \
        --script tools/eval_d2_turn_features.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import model_length as M
import model_length_v2 as V
from measure_noise_floor import resolve_jsonl

RNG = 42
OUT = os.path.join("reports", "d2_turn_features.csv")


def opening_features(text: str) -> dict:
    head = (text or "")[:64]
    words = head.split()
    return {
        "t_tool": float("<tool_call" in (text or "")[:200]),
        "t_chars_to_nl": float(head.find("\n")) if "\n" in head else 64.0,
        "t_first_line_len": float(len(head.split("\n")[0])),
        "t_words64": float(len(words)),
        "t_digits64": float(sum(c.isdigit() for c in head)),
        "t_cjk64": float(sum("\u4e00" <= c <= "\u9fff" for c in head)) / 64.0,
        "t_bullets64": float(head.count("- ") + head.count("* ") + head.count("•")),
        "t_code64": float("```" in (text or "")[:200]),
        "t_upper64": float(sum(c.isupper() for c in head)),
        "t_punct64": float(sum(c in ",.;:" for c in head)),
    }


def main() -> None:
    latest = {}
    with open(os.path.join("results", "merged.jsonl"), encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "run_id" in row:
                latest[row["run_id"]] = row

    df, _ = M.build_dataset(design_path=resolve_jsonl("data/prompts.jsonl"))
    extra = pd.DataFrame([V.extra_feats(p) for p in df["prompt"]]).astype(float)
    df = pd.concat([df.reset_index(drop=True), extra], axis=1)

    feats = []
    for run_id in df["run_id"]:
        row = latest.get(run_id) or {}
        f = opening_features(row.get("response_text") or "")
        f["t_finish_tool"] = float(row.get("finish_reason") == "tool_calls")
        f["run_id"] = run_id
        feats.append(f)
    turn = pd.DataFrame(feats)
    df = df.merge(turn, on="run_id", how="left")

    y = df["y"].to_numpy(dtype=float)
    ylog = np.log1p(y)
    base = M.CAT_COLS + V.NUM_V2
    turn_cols = ["t_tool", "t_chars_to_nl", "t_first_line_len", "t_words64",
                 "t_digits64", "t_cjk64", "t_bullets64", "t_code64",
                 "t_upper64", "t_punct64", "t_finish_tool"]
    variants = {"base": base, "base+turn-opening": base + turn_cols}

    folds = list(KFold(5, shuffle=True, random_state=RNG).split(df))
    preds, rows = {}, []
    for name, cols in variants.items():
        num_cols = [c for c in cols if c not in M.CAT_COLS]
        pred = np.zeros(len(df))
        for tr, te in folds:
            pre = V.build_pre(num_cols, False).fit(df.iloc[tr][cols])
            model = V.hgb_quantile(0.5).fit(pre.transform(df.iloc[tr][cols]), ylog[tr])
            pred[te] = np.expm1(model.predict(pre.transform(df.iloc[te][cols])))
        preds[name] = np.clip(pred, 0, None)
        rows.append({"variant": name,
                     **{k: round(float(v), 4) for k, v in
                        V.point_metrics(y, preds[name]).items()}})

    d = np.abs(y - preds["base"]) - np.abs(y - preds["base+turn-opening"])
    idx = np.random.default_rng(0).integers(0, len(d), size=(5000, len(d)))
    boot = d[idx].mean(axis=1)
    table = pd.DataFrame(rows)
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False))
    print(f"\nturn-opening gain {d.mean():+.2f} tokens "
          f"[{np.quantile(boot, 0.025):+.2f}, {np.quantile(boot, 0.975):+.2f}]"
          f"  significant={bool(np.quantile(boot, 0.025) > 0)}")

    print("\ncorrelation with log length (D2, n=%d):" % len(df))
    ly = pd.Series(ylog, index=df.index)
    for c in turn_cols:
        r = np.corrcoef(df[c].fillna(0), ly)[0, 1]
        print(f"  {c:16s} {r:+.3f}")
    print(f"  tool-call runs: {int(df['t_finish_tool'].sum())} "
          f"({df['t_finish_tool'].mean():.2%})")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
