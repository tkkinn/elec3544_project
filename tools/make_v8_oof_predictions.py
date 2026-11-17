#!/usr/bin/env python3
"""Save out-of-fold v8 predictions for the training-loop figure.

The model is the same one used by `tools/model_length_v8.py`:
base 48 + probe 5 + difficulty 15 + graded length 10, fitted as a
HistGradientBoostingRegressor with pinball loss at q = 0.5 on log1p(y).

Output: reports/figs_features/v8_oof_predictions.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "thinking_on_20261106"
OUT = ROOT / "reports" / "figs_features" / "v8_oof_predictions.csv"

os.chdir(RUN)
sys.path.insert(0, str(ROOT / "tools"))

import model_length as M          # noqa: E402
import model_length_v2 as V       # noqa: E402
import model_length_v7 as W7      # noqa: E402
import model_length_v8 as V8      # noqa: E402


def main() -> None:
    df = V8.build_frame()
    cols = M.CAT_COLS + V.NUM_V2 + W7.PROBE_COLS + V8.DIFF_COLS + V8.LEN_COLS
    z_hat = V8.oof_single(df, cols)
    pred = np.clip(np.expm1(z_hat), 0, None)
    out = pd.DataFrame({"y": df["y"].to_numpy(), "pred": pred})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"{len(out)} rows -> {OUT}")


if __name__ == "__main__":
    main()
