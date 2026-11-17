#!/usr/bin/env python3
"""Full metric row for the v8 predictor (`probe + difficulty + graded length`).

`model_length_v8.py` reports MAE / MedAE / logMAE / within-2x / R2-log /
Spearman but not the median absolute percentage error that the headline table
of the report uses. This tool recomputes the v8 out-of-fold predictions with
exactly the same frame, columns, model and 5-fold split as that script, and
prints the full nine-cell row so the headline table can quote a v8 line
without inventing a number.

One corpus per process, because the imported modules resolve `data/` and
`reports/` relative to the working directory at import time.

`--dump` additionally writes the row-level out-of-fold predictions
(`reports/<corpus>_v8_oof.csv`), so every aggregate in the headline table can
be recomputed from the file it is quoted for.

Usage
    python tools/v8_headline_metrics.py runs/thinking_on_20261106
    python tools/v8_headline_metrics.py runs/qwen36_35b_main
    python tools/v8_headline_metrics.py runs/thinking_on_20261106 --dump
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
STORE = os.path.join(ROOT, "reports", "v8_headline_metrics.json")
ID_COLS = ["run_id", "id", "prompt_id", "task_id", "thinking", "outcome"]


def dump_rows(df: pd.DataFrame, y: np.ndarray, pred: np.ndarray,
              run_dir: str) -> str:
    """Write one row per scored run: identifier, truth, prediction, error."""
    out = pd.DataFrame({"row": np.arange(len(df))})
    for c in ID_COLS:
        if c in df.columns:
            out[c] = df[c].values
    out["y_true"] = y
    out["y_pred"] = np.round(pred, 4)
    out["err"] = np.round(pred - y, 4)
    out["abs_err"] = np.round(np.abs(pred - y), 4)
    out["ape"] = np.round(np.abs(pred / np.clip(y, 1, None) - 1), 6)
    out["within_2x"] = ((pred / np.clip(y, 1, None) > 0.5)
                        & (pred / np.clip(y, 1, None) < 2)).astype(int)
    slug = os.path.basename(run_dir.rstrip("/\\"))
    path = os.path.join(ROOT, "reports", f"{slug}_v8_oof.csv")
    out.to_csv(path, index=False)
    return path


def main() -> None:
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    dump = "--dump" in sys.argv
    if not argv:
        raise SystemExit(__doc__)
    run_dir = argv[0]
    abs_run = run_dir if os.path.isabs(run_dir) else os.path.join(ROOT, run_dir)
    os.chdir(abs_run)
    sys.path.insert(0, TOOLS)

    import model_length as M            # noqa: E402
    import model_length_v2 as V         # noqa: E402
    import model_length_v7 as W7        # noqa: E402
    import model_length_v8 as V8        # noqa: E402

    df = V8.build_frame()
    cols = M.CAT_COLS + V.NUM_V2 + W7.PROBE_COLS + V8.DIFF_COLS + V8.LEN_COLS
    y = df["y"].values
    pred = np.clip(np.expm1(V8.oof_single(df, cols)), 0, None)

    m = V.point_metrics(y, pred)
    m["median_ape"] = float(np.median(np.abs(pred / np.clip(y, 1, None) - 1)))
    row = {"run_dir": run_dir, "n": int(len(df)), "y_median": float(np.median(y)),
           **{k: float(v) for k, v in m.items()}}

    print(json.dumps(row, indent=2))
    store = {}
    if os.path.exists(STORE):
        with open(STORE, encoding="utf-8") as fh:
            store = json.load(fh)
    store[run_dir] = row
    with open(STORE, "w", encoding="utf-8") as fh:
        json.dump(store, fh, indent=2)
    print("->", STORE)

    if dump:
        path = dump_rows(df, y, pred, abs_run)
        print("->", path, f"({len(df)} rows)")


if __name__ == "__main__":
    main()
