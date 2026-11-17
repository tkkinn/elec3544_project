#!/usr/bin/env python3
"""Is the probe gain on D1 real, or an artefact of having more columns?

`model_length_v8.py` ships a shuffle-null control, but it permutes only the
difficulty and length columns and leaves the probe intact — that tests whether
diff/len contribute, not whether the probe does. This script closes that gap:
it permutes the probe columns across rows (destroying any association with the
target while keeping the same column count and marginal distributions) and
re-scores the identical model.

If the gain is real, the shuffled model must fall back to the base level
(~502.5 MAE). If it stays near the observed 474.7, the improvement comes from
capacity rather than information and cannot be reported as a probe effect.

Usage
    python tools/run_in_run_dir.py --dir runs/thinking_on_20261106 \
        --script tools/check_probe_null.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import model_length as M
import model_length_v2 as V
import model_length_v7 as W7
import model_length_v8 as W8

RNG = 42
OUT = os.path.join("reports", "model_v8", "probe_null.csv")


def toks(z):
    """log-space prediction -> tokens (same transform as the v8 script)."""
    return np.clip(np.expm1(z), 0, None)


def main() -> None:
    df = W8.build_frame()
    y = df["y"].to_numpy(dtype=float)

    base = M.CAT_COLS + V.NUM_V2
    probe = base + W7.PROBE_COLS

    pred_base = toks(W8.oof_single(df, base))
    pred_probe = toks(W8.oof_single(df, probe))

    rng = np.random.default_rng(RNG)
    perm = df.copy()
    perm[W7.PROBE_COLS] = df[W7.PROBE_COLS].to_numpy()[rng.permutation(len(df))]
    pred_null = toks(W8.oof_single(perm, probe))

    def mae(p):
        return float(np.abs(y - p).mean())

    def paired(a, b, n=5000):
        d = np.abs(y - a) - np.abs(y - b)      # positive = b is better
        idx = np.random.default_rng(0).integers(0, len(d), size=(n, len(d)))
        boot = d[idx].mean(axis=1)
        return d.mean(), np.quantile(boot, 0.025), np.quantile(boot, 0.975)

    rows = []
    for name, pred in (("base", pred_base), ("probe", pred_probe),
                       ("probe shuffled", pred_null)):
        rows.append({"variant": name, "MAE": round(mae(pred), 2),
                     **{k: round(float(v), 4) for k, v in
                        V.point_metrics(y, pred).items() if k != "MAE"}})
    for label, a, b in (("probe vs base", pred_base, pred_probe),
                        ("shuffled probe vs base", pred_base, pred_null),
                        ("probe vs shuffled probe", pred_null, pred_probe)):
        gain, lo, hi = paired(a, b)
        rows.append({"variant": label, "MAE": round(gain, 2),
                     "gain_lo": round(lo, 2), "gain_hi": round(hi, 2),
                     "significant": bool(lo > 0)})

    table = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False))
    print(f"\n-> {OUT}")

    verdict = ("PROBE GAIN IS REAL: the shuffled probe falls back to the base "
               "level" if mae(pred_null) > 0.98 * mae(pred_base) else
               "PROBE GAIN IS SUSPECT: the shuffled probe is nearly as good as "
               "the real one")
    print(verdict)


if __name__ == "__main__":
    main()
