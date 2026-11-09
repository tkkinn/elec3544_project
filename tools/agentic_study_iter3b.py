#!/usr/bin/env python3
"""Iteration 3b: the two analyses that were skipped after the crash —
  (1) LOBO failure prediction WITHOUT benchmark identity (does text/meta
      transfer across unseen benchmarks better than bench+config?),
  (2) failure rate by predicted token length (does the cost model also
      rank failure risk?).
Outputs: reports/agentic_study/iteration3/*.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agentic_study_iter2 as I2  # noqa: E402
import agentic_study_iter3 as I3  # noqa: E402

OUT = "reports/agentic_study/iteration3"
RNG = 42


def main():
    df = I2.load()
    y = df["failed"].values.astype(int)
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=0.2, random_state=RNG, stratify=y)

    # ---- (1) LOBO failure prediction without bench ----
    rows = []
    for b in sorted(df["bench"].unique()):
        m = df["bench"].values == b
        if m.sum() < 20:
            continue
        tr2, te2 = np.where(~m)[0], np.where(m)[0]
        if len(set(y[te2])) < 2:
            continue
        dtr, dte, cat, num = I3.build(df, tr2, te2)
        pipe = Pipeline([("pre", I2.preprocessor(False, cat, num)),
                         ("m", HistGradientBoostingClassifier(
                             max_iter=250, learning_rate=0.06,
                             max_leaf_nodes=31, random_state=RNG))])
        pipe.fit(dtr[cat + num], y[tr2])
        p = pipe.predict_proba(dte[cat + num])[:, 1]
        rows.append({"bench": b, "n": int(m.sum()),
                     "roc_auc": float(roc_auc_score(y[te2], p)),
                     "pr_auc": float(average_precision_score(y[te2], p)),
                     "accuracy": float(accuracy_score(y[te2], (p >= 0.5).astype(int))),
                     "fail_rate": float(y[te2].mean())})
        print("  LOBO no-bench clf:", b, "AUC %.3f" % rows[-1]["roc_auc"], flush=True)
    lb = pd.DataFrame(rows).sort_values("roc_auc")
    lb.round(4).to_csv(os.path.join(OUT, "classification_lobo_no_bench.csv"), index=False)
    print("LOBO no-bench classification: median AUC %.3f (min %.3f, max %.3f)"
          % (lb["roc_auc"].median(), lb["roc_auc"].min(), lb["roc_auc"].max()), flush=True)

    # ---- (2) failure rate by predicted token length ----
    dtr, dte, cat, num = I3.build(df, tr, te)
    reg = Pipeline([("pre", I2.preprocessor(False, cat, num)),
                    ("m", HistGradientBoostingRegressor(
                        loss="quantile", quantile=0.5, max_iter=400,
                        learning_rate=0.06, max_leaf_nodes=31,
                        l2_regularization=1.0, random_state=RNG))])
    reg.fit(dtr[cat + num], np.log1p(dtr["y_tokens"]))
    hold = df.iloc[te].copy()
    hold["pred_tokens"] = np.clip(np.expm1(reg.predict(dte[cat + num])), 0, None)
    hold["failed"] = y[te]
    hold["pred_q"] = pd.qcut(hold["pred_tokens"], 5, duplicates="drop")
    risk = hold.groupby("pred_q", observed=True).agg(
        n=("failed", "size"), fail_rate=("failed", "mean"),
        mean_pred=("pred_tokens", "mean"), median_pred=("pred_tokens", "median"))
    risk.round(3).to_csv(os.path.join(OUT, "failure_by_predicted_length.csv"))
    print(risk.round(3).to_string())
    # rank correlation between predicted length and failure
    from scipy.stats import spearmanr
    rho, p = spearmanr(hold["pred_tokens"], hold["failed"])
    print("spearman(pred_tokens, failed) = %.3f (p=%.2g)" % (rho, p))
    with open(os.path.join(OUT, "failure_vs_length_corr.txt"), "w") as f:
        f.write("spearman(pred_tokens, failed)=%.4f p=%.3g\n" % (rho, p))


if __name__ == "__main__":
    sys.exit(main())
