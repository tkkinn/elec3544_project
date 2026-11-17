#!/usr/bin/env python3
"""Paired hypothesis test: is v8 better than v1 on corpus D1?

D1 = runs/thinking_on_20261106 (Qwen3-1.7B, all-thinking).

Design
------
Both pipelines are scored on exactly the same cleaned rows and the same
five-fold out-of-fold split (``KFold(5, shuffle=True, random_state=42)``),
so each run i contributes one paired difference

    d_i = |y_i - yhat_v1_i| - |y_i - yhat_v8_i|      (>0 => v8 wins run i)

and the hypotheses are stated on the *mean paired difference*:

    H0: E[d] <= 0   (v8 is not better than v1)
    H1: E[d] >  0   (v8 is better than v1),  one-sided, alpha = 0.05

Note that mean(d) is exactly MAE_v1 - MAE_v8, so the test is a paired test
of the MAE gap rather than a comparison of two independent samples.

Reported evidence
-----------------
* one-sided paired t-test on d (primary; n is large enough by CLT)
* one-sided Wilcoxon signed-rank test (distribution-free robustness)
* paired bootstrap 95% CI for the MAE gap and its one-sided p-value
* Cohen's d_z and win/loss/tie rates
* the same battery on the log-scale absolute error (scale-free)
* per-fold deltas, to show the gain is not carried by one split

Caveat printed by the script: v8 was chosen from a family of variants scored on
this same corpus, so the p-value is optimistic for a *confirmatory* claim.
A pre-registered rerun on a fresh corpus (D2/D3) is the clean confirmation.

Usage
-----
    python tools/compare_v1_v8_hypothesis.py
    python tools/compare_v1_v8_hypothesis.py --run-dir runs/thinking_on_20261106
    python tools/compare_v1_v8_hypothesis.py --boot 20000 --alpha 0.05
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")
RNG = 42


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/thinking_on_20261106",
                    help="corpus directory (D1)")
    ap.add_argument("--boot", type=int, default=10_000,
                    help="bootstrap resamples")
    ap.add_argument("--alpha", type=float, default=0.05)
    return ap.parse_args()


def v1_oof(model_length, df: pd.DataFrame) -> np.ndarray:
    """Reproduce the v1 winner: RandomForest, squared error on log1p(y)."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline

    X = df[model_length.CAT_COLS + model_length.NUM_COLS]
    y = df["y"].to_numpy(dtype=float)
    pipe = Pipeline([
        ("pre", model_length.make_preprocessor()),
        ("rf", RandomForestRegressor(n_estimators=400, min_samples_leaf=1,
                                     max_features=0.4, n_jobs=-1,
                                     random_state=RNG)),
    ])
    pred = np.zeros(len(df))
    for tr, te in KFold(5, shuffle=True, random_state=RNG).split(X):
        pipe.fit(X.iloc[tr], np.log1p(y[tr]))
        pred[te] = np.clip(np.expm1(pipe.predict(X.iloc[te])), 0, None)
    return pred


def v8_oof(v8, df: pd.DataFrame) -> np.ndarray:
    """v8 winner: probe + difficulty + graded length, HGB-pinball q=0.5."""
    base = v8.M.CAT_COLS + v8.V.NUM_V2
    cols = base + v8.W7.PROBE_COLS + v8.DIFF_COLS + v8.LEN_COLS
    return np.clip(np.expm1(v8.oof_single(df, cols)), 0, None)


def paired_battery(a: np.ndarray, b: np.ndarray, rng, boot: int) -> dict:
    """One-sided H1: mean(a) > mean(b), where a and b are per-run errors."""
    d = a - b
    n = len(d)
    t = ttest_rel(a, b, alternative="greater")
    w = wilcoxon(d, alternative="greater", zero_method="wilcox", method="auto")
    idx = rng.integers(0, n, size=(boot, n))
    boot_mean = d[idx].mean(axis=1)
    lo, hi = np.quantile(boot_mean, [0.025, 0.975])
    p_boot = (1.0 + float((boot_mean <= 0).sum())) / (boot + 1.0)
    sd = d.std(ddof=1)
    return {
        "n": int(n),
        "mean_error_a": float(a.mean()),
        "mean_error_b": float(b.mean()),
        "gap": float(d.mean()),
        "gap_ci_lo": float(lo),
        "gap_ci_hi": float(hi),
        "p_boot_one_sided": p_boot,
        "t_stat": float(t.statistic),
        "p_t_one_sided": float(t.pvalue),
        "wilcoxon_stat": float(w.statistic),
        "p_wilcoxon_one_sided": float(w.pvalue),
        "dz": float(d.mean() / sd) if sd > 0 else float("nan"),
        "win_rate": float((d > 0).mean()),
        "tie_rate": float((d == 0).mean()),
        "loss_rate": float((d < 0).mean()),
    }


def main() -> None:
    args = parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    run_dir = os.path.abspath(args.run_dir)
    run_label = os.path.relpath(run_dir)
    os.chdir(run_dir)                     # the model modules use relative paths
    sys.path.insert(0, script_dir)

    import model_length as M
    import model_length_v8 as V8

    v1_df, _ = M.build_dataset()
    v8_df = V8.build_frame()
    if len(v1_df) != len(v8_df) or not (
            v1_df["run_id"].to_numpy() == v8_df["run_id"].to_numpy()).all():
        raise SystemExit("v1 and v8 frames are not row-aligned; cannot pair")

    y = v1_df["y"].to_numpy(dtype=float)
    p1 = v1_oof(M, v1_df)
    p8 = v8_oof(V8, v8_df)
    if not np.isfinite(p1).all() or not np.isfinite(p8).all():
        raise SystemExit("non-finite OOF predictions")

    ae1, ae8 = np.abs(y - p1), np.abs(y - p8)
    le1 = np.abs(np.log1p(p1) - np.log1p(y))
    le8 = np.abs(np.log1p(p8) - np.log1p(y))
    rng = np.random.default_rng(RNG)

    token = paired_battery(ae1, ae8, rng, args.boot)
    log = paired_battery(le1, le8, rng, args.boot)

    folds = np.zeros(len(y), dtype=int)
    for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=RNG)
                                .split(y)):
        folds[te] = f
    per_fold = []
    for f in range(5):
        m = folds == f
        d = ae1[m] - ae8[m]
        row = {"fold": f + 1, "n": int(m.sum()),
               "MAE_v1": float(ae1[m].mean()),
               "MAE_v8": float(ae8[m].mean()),
               "gap": float(d.mean())}
        row["p_t_one_sided"] = float(
            ttest_rel(ae1[m], ae8[m], alternative="greater").pvalue)
        per_fold.append(row)
    fold_df = pd.DataFrame(per_fold)

    out = {"run_dir": run_label,
           "n_rows": int(len(y)),
           "alpha": args.alpha,
           "primary_metric": "per-run absolute error in tokens",
           "decision": ("reject H0: v8 better than v1"
                        if token["p_t_one_sided"] < args.alpha
                        and token["gap"] > 0 else "fail to reject H0"),
           "token_scale": token,
           "log_scale": log,
           "per_fold": per_fold,
           "median_y": float(np.median(y))}

    dst = os.path.join(run_dir, "reports", "model_compare")
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, "v1_vs_v8_stats.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    pair = pd.DataFrame({
        "run_id": v1_df["run_id"], "y": y,
        "pred_v1": p1, "pred_v8": p8,
        "ae_v1": ae1, "ae_v8": ae8, "d_ae": ae1 - ae8,
        "d_logae": le1 - le8, "fold": folds + 1,
    })
    pair.to_csv(os.path.join(dst, "v1_vs_v8_paired_errors.csv"), index=False)
    fold_df.round(4).to_csv(os.path.join(dst, "v1_vs_v8_per_fold.csv"),
                            index=False)

    print(f"\nD1: {len(y)} paired runs\n")
    print(f"{'':<16}{'MAE v1':>10}{'MAE v8':>10}{'gap':>9}"
          f"{'95% CI':>18}{'p (t)':>12}{'p (W)':>12}")
    for name, r in (("tokens", token), ("log", log)):
        ci = f"[{r['gap_ci_lo']:.4g}, {r['gap_ci_hi']:.4g}]"
        print(f"{name:<16}{r['mean_error_a']:>10.3f}"
              f"{r['mean_error_b']:>10.3f}{r['gap']:>9.3f}{ci:>18}"
              f"{r['p_t_one_sided']:>12.3g}"
              f"{r['p_wilcoxon_one_sided']:>12.3g}")
    print(f"\nCohen's dz (tokens) {token['dz']:.3f} | "
          f"win/tie/loss {token['win_rate']:.1%}/"
          f"{token['tie_rate']:.1%}/{token['loss_rate']:.1%}")
    print(f"bootstrap p (tokens) {token['p_boot_one_sided']:.4g}, "
          f"CI [{token['gap_ci_lo']:.1f}, {token['gap_ci_hi']:.1f}]")
    print("\nper fold\n" + fold_df.round(3).to_string(index=False))
    print(f"\nH0: E[d] <= 0 ; H1: E[d] > 0 (one-sided, alpha={args.alpha})")
    print(f"decision: {out['decision']}")
    print(f"artifacts -> {dst}")
    print("\nNOTE: v8 was selected among variants scored on this corpus; "
          "treat the p-value as descriptive, not confirmatory.")


if __name__ == "__main__":
    main()
