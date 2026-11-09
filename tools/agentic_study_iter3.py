#!/usr/bin/env python3
"""Agentic prediction study — ITERATION 3: generalization without benchmark
identity + error analysis.

Iteration 2 showed strong in-distribution results but near-chance failure AUC
on unseen benchmarks (LOBO median 0.512) and large regression errors on unseen
benchmarks (median MAPE 87%). Iteration 3 tests the hypothesis that the model
is relying on benchmark identity by re-running the same protocol WITHOUT the
benchmark feature (text/meta/config only), and adds the error analysis the
course asks for (residual diagnostics, per-group errors, calibration).

Course grounding: L5 (residual plots, train/test, RMSE/R^2), L6 (ROC/AUC,
precision/recall, calibration, imbalance), L4 (EDA / error analysis).

Outputs: reports/agentic_study/iteration3/*.csv + figs.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (KFold, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agentic_study_iter2 as I2  # noqa: E402

RNG = 42
OUT = "reports/agentic_study/iteration3"
FIGS = os.path.join(OUT, "figs")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

CAT_NB = ["tier_cat", "max_tokens_cat"] + I2.META_CAT          # no bench
NUM_NB = I2.CONFIG_NUM + I2.TEXT_NUM + I2.META_NUM             # + tfidf added later


def build(df, tr, te):
    dtr, dte, z = I2.add_text_svd(df, tr, te, n_comp=80)
    return dtr, dte, CAT_NB, NUM_NB + z


def reg_metrics(y, p):
    return I2.reg_metrics(y, p)


def clf_metrics(y, p, thr=0.5):
    return I2.clf_metrics(y, p, thr)


def main():
    df = I2.load()
    print("n =", len(df), flush=True)

    # ---------------- regression without benchmark identity ----------------
    d = df[df["any_length"] == 0].copy()
    y = d["y_tokens"].values
    ylog = np.log1p(y)
    idx = np.arange(len(d))
    tr, te = train_test_split(idx, test_size=0.2, random_state=RNG)
    dtr, dte, cat, num = build(d, tr, te)
    pipe = Pipeline([("pre", I2.preprocessor(False, cat, num)),
                     ("m", HistGradientBoostingRegressor(
                         loss="quantile", quantile=0.5, max_iter=400,
                         learning_rate=0.06, max_leaf_nodes=31,
                         l2_regularization=1.0, random_state=RNG))])
    pipe.fit(dtr[cat + num], ylog[tr])
    p_te = np.clip(np.expm1(pipe.predict(dte[cat + num])), 0, None)
    rows = [{"model": "HGB text/meta/config (NO bench)",
             **reg_metrics(y[te], p_te)}]
    # error analysis on the holdout: per-benchmark errors + residual by predicted bucket
    hold = d.iloc[te].copy()
    hold["pred"] = p_te
    hold["ae"] = np.abs(hold["pred"] - hold["y_tokens"])
    hold["ape"] = hold["ae"] / hold["y_tokens"].clip(lower=1) * 100
    per_b = hold.groupby("bench").agg(
        n=("ae", "size"), MAE=("ae", "mean"), MAPE=("ape", "median")).sort_values("MAE")
    per_b.round(2).to_csv(os.path.join(OUT, "regression_error_by_benchmark.csv"))
    hold["pred_bucket"] = pd.qcut(hold["pred"], 5, duplicates="drop")
    bias = hold.groupby("pred_bucket", observed=True).agg(
        n=("ae", "size"), mean_pred=("pred", "mean"),
        mean_actual=("y_tokens", "mean"), MAE=("ae", "mean"),
        bias_ratio=("pred", lambda s: 1.0))
    bias["bias_ratio"] = (hold.groupby("pred_bucket", observed=True)["pred"].mean()
                          / hold.groupby("pred_bucket", observed=True)["y_tokens"].mean())
    bias.round(2).to_csv(os.path.join(OUT, "regression_bias_by_pred_bucket.csv"))
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.scatter(np.log1p(hold["y_tokens"]), np.log1p(hold["pred"]), s=5, alpha=0.4,
               color="#2b6cb0")
    lim = [0, max(np.log1p(hold["y_tokens"]).max(), np.log1p(hold["pred"]).max()) * 1.02]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set_xlabel("log1p(actual)"); ax.set_ylabel("log1p(predicted)")
    ax.set_title("No-benchmark model: predicted vs actual")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "regression_no_bench.png"))
    plt.close(fig)
    print("  in-dist no-bench regression:", rows[0], flush=True)

    # LOBO regression without bench
    lobo = []
    for b in sorted(d["bench"].unique()):
        m = d["bench"].values == b
        if m.sum() < 20:
            continue
        tr2, te2 = np.where(~m)[0], np.where(m)[0]
        dtr2, dte2, cat2, num2 = build(d, tr2, te2)
        pipe = Pipeline([("pre", I2.preprocessor(False, cat2, num2)),
                         ("m", HistGradientBoostingRegressor(
                             loss="quantile", quantile=0.5, max_iter=250,
                             learning_rate=0.06, max_leaf_nodes=31,
                             l2_regularization=1.0, random_state=RNG))])
        pipe.fit(dtr2[cat2 + num2], ylog[tr2])
        p = np.clip(np.expm1(pipe.predict(dte2[cat2 + num2])), 0, None)
        lobo.append({"bench": b, "n": int(m.sum()), **reg_metrics(y[te2], p)})
        print("  LOBO no-bench reg:", b, flush=True)
    lb = pd.DataFrame(lobo).sort_values("MAPE_pct")
    lb.round(3).to_csv(os.path.join(OUT, "regression_lobo_no_bench.csv"), index=False)
    print("LOBO no-bench regression: median MAE %.1f, median MAPE %.1f%%"
          % (lb["MAE"].median(), lb["MAPE_pct"].median()), flush=True)

    # ---------------- classification without benchmark identity ----------------
    d2 = df.copy()
    y2 = d2["failed"].values.astype(int)
    idx2 = np.arange(len(d2))
    tr2, te2 = train_test_split(idx2, test_size=0.2, random_state=RNG, stratify=y2)
    dtr2, dte2, cat2, num2 = build(d2, tr2, te2)
    pipe2 = Pipeline([("pre", I2.preprocessor(False, cat2, num2)),
                      ("m", HistGradientBoostingClassifier(
                          max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                          random_state=RNG))])
    pipe2.fit(dtr2[cat2 + num2], y2[tr2])
    p2 = pipe2.predict_proba(dte2[cat2 + num2])[:, 1]
    crows = [{"model": "HGB text/meta/config (NO bench)",
              **clf_metrics(y2[te2], p2)}]
    print("  in-dist no-bench classification:", crows[0], flush=True)
    pd.DataFrame(crows).round(4).to_csv(
        os.path.join(OUT, "classification_no_bench.csv"), index=False)

    # failure vs predicted length: does a longer predicted run mean higher risk?
    d3 = d2.iloc[te2].copy()
    d3["pred_tokens"] = np.expm1(pipe.predict(
        pd.concat([d3.reset_index(drop=True),
                   pd.DataFrame(
                       TruncatedSVD(n_components=80, random_state=RNG).fit_transform(
                           TfidfVectorizer(ngram_range=(1, 2), min_df=3,
                                           max_features=20000,
                                           sublinear_tf=True).fit_transform(
                               d2.iloc[tr2]["instruction"].astype(str))),
                       columns=["z%02d" % i for i in range(80)])], axis=1)
        [I2.BASE_CAT + I2.CONFIG_NUM + I2.TEXT_NUM + I2.META_NUM + ["z%02d" % i for i in range(80)]]))
    d3["pred_q"] = pd.qcut(d3["pred_tokens"], 5, duplicates="drop")
    risk = d3.groupby("pred_q", observed=True).agg(
        n=("failed", "size"), fail_rate=("failed", "mean"),
        mean_pred=("pred_tokens", "mean"))
    risk.round(3).to_csv(os.path.join(OUT, "failure_by_predicted_length.csv"))
    print(risk.round(3).to_string())

    # LOBO classification without bench
    lobo2 = []
    for b in sorted(d2["bench"].unique()):
        m = d2["bench"].values == b
        if m.sum() < 20:
            continue
        tr3, te3 = np.where(~m)[0], np.where(m)[0]
        if len(set(y2[te3])) < 2:
            continue
        dtr3, dte3, cat3, num3 = build(d2, tr3, te3)
        pipe3 = Pipeline([("pre", I2.preprocessor(False, cat3, num3)),
                          ("m", HistGradientBoostingClassifier(
                              max_iter=250, learning_rate=0.06,
                              max_leaf_nodes=31, random_state=RNG))])
        pipe3.fit(dtr3[cat3 + num3], y2[tr3])
        p = pipe3.predict_proba(dte3[cat3 + num3])[:, 1]
        lobo2.append({"bench": b, "n": int(m.sum()),
                      "roc_auc": float(roc_auc_score(y2[te3], p)),
                      "pr_auc": float(average_precision_score(y2[te3], p)),
                      "accuracy": float(accuracy_score(y2[te3], (p >= 0.5).astype(int))),
                      "fail_rate": float(y2[te3].mean())})
        print("  LOBO no-bench clf:", b, "AUC %.3f" % lobo2[-1]["roc_auc"], flush=True)
    lb2 = pd.DataFrame(lobo2).sort_values("roc_auc")
    lb2.round(4).to_csv(os.path.join(OUT, "classification_lobo_no_bench.csv"), index=False)
    print("LOBO no-bench classification: median AUC %.3f (min %.3f, max %.3f)"
          % (lb2["roc_auc"].median(), lb2["roc_auc"].min(), lb2["roc_auc"].max()), flush=True)
    print("-> outputs in", OUT, flush=True)


if __name__ == "__main__":
    sys.exit(main())
