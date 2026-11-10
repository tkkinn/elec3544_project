#!/usr/bin/env python3
"""Generate explanatory statistical diagrams for the agentic prediction study.

Charts:
  01 corpus overview: failure rate by benchmark + distribution of run lengths
  02 cost model: predicted vs actual + bias by predicted-cost bucket
  03 failure model: ROC curves (full, structural-only, benchmark prior, constant)
  04 calibration curve for the failure model
  05 generalization: in-distribution vs leave-one-benchmark-out AUC
  06 risk coupling: failure rate by predicted-cost quintile

Outputs: reports/agentic_study/figs_explain/*.png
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

from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_curve, auc as auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agentic_study_iter2 as I2  # noqa: E402

OUT = "reports/agentic_study/figs_explain"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 12, "axes.labelsize": 10,
    "legend.fontsize": 8.5,
})
C_MAIN, C_ALT, C_BAD, C_GOOD = "#2b6cb0", "#c05621", "#c53030", "#2f855a"
RNG = 42


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("->", path)


def main():
    df = I2.load()
    y = df["failed"].values.astype(int)

    # ---------- 01 corpus overview ----------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    per = df.groupby("bench").agg(n=("failed", "size"),
                                  fail=("failed", "mean")).sort_values("fail")
    colors = [C_BAD if v > 0.5 else C_GOOD for v in per["fail"]]
    ax.barh(per.index, per["fail"] * 100, color=colors, alpha=0.85)
    for i, (b, r) in enumerate(per.iterrows()):
        ax.text(r["fail"] * 100 + 1, i, f"n={int(r['n'])}", va="center", fontsize=7)
    ax.set_xlabel("failure rate (%)")
    ax.set_title("Failure rate by benchmark (58% overall)")
    ax.set_xlim(0, 108)
    ax.tick_params(axis="y", labelsize=7.5)

    ax = axes[1]
    vals = np.log10(df["y_tokens"].clip(lower=1).values)
    ax.hist(vals, bins=80, color=C_MAIN, alpha=0.8)
    med = np.log10(df["y_tokens"].median())
    p90 = np.log10(df["y_tokens"].quantile(0.9))
    ax.axvline(med, color=C_GOOD, lw=1.5, ls="--", label="median 1,310 tokens")
    ax.axvline(p90, color=C_BAD, lw=1.5, ls="--", label="90th pct 6,893 tokens")
    ax.set_xlabel("log10(total generated tokens)")
    ax.set_ylabel("runs")
    ax.set_title("Run-length distribution (heavy tail, max ~1.9M)")
    ax.legend()
    save(fig, "01_corpus_overview.png")

    # ---------- classification model + ROC ----------
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=0.2, random_state=RNG, stratify=y)
    dtr, dte, z = I2.add_text_svd(df, tr, te)
    cat, num = I2.BASE_CAT + I2.META_CAT, I2.CONFIG_NUM + I2.TEXT_NUM + I2.META_NUM + z
    full = Pipeline([("pre", I2.preprocessor(False, cat, num)),
                     ("m", HistGradientBoostingClassifier(
                         max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
                         random_state=RNG))])
    full.fit(dtr[cat + num], y[tr])
    p_full = full.predict_proba(dte[cat + num])[:, 1]
    struct = Pipeline([("pre", I2.preprocessor(False, I2.BASE_CAT, I2.CONFIG_NUM)),
                       ("m", HistGradientBoostingClassifier(
                           max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
                           random_state=RNG))])
    struct.fit(dtr[I2.BASE_CAT + I2.CONFIG_NUM], y[tr])
    p_struct = struct.predict_proba(dte[I2.BASE_CAT + I2.CONFIG_NUM])[:, 1]
    prior = df.iloc[tr].groupby("bench")["failed"].mean()
    p_prior = df.iloc[te]["bench"].map(prior).fillna(y[tr].mean()).values
    p_const = np.full(len(te), float(y[tr].mean()))
    yte = y[te]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    for name, p, col, ls in [
        ("text+meta model", p_full, C_MAIN, "-"),
        ("structural only (bench+config)", p_struct, C_ALT, "-"),
        ("benchmark prior", p_prior, C_BAD, "--"),
        ("constant / majority", p_const, "#888888", ":"),
    ]:
        fpr, tpr, _ = roc_curve(yte, p)
        ax.plot(fpr, tpr, color=col, ls=ls, lw=2 if name.startswith("text") else 1.4,
                label=f"{name} (AUC {auc_score(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], color="k", lw=0.8, ls="-", alpha=0.4)
    ax.set_xlabel("false-positive rate (safe runs flagged)")
    ax.set_ylabel("true-positive rate (failures caught)")
    ax.set_title("Failure prediction: ROC curves (holdout)")
    ax.legend(loc="lower right")

    ax = axes[1]
    cal = pd.DataFrame({"p": p_full, "y": yte})
    cal["bin"] = pd.cut(cal["p"], bins=np.linspace(0, 1, 11), include_lowest=True)
    g = cal.groupby("bin", observed=True).agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax.plot(g["pred"], g["obs"], "o-", color=C_MAIN, label="model")
    ax.set_xlabel("predicted failure probability")
    ax.set_ylabel("observed failure rate")
    ax.set_title("Calibration: does 70% mean 70%? (it over-predicts mid-range)")
    ax.legend()
    save(fig, "02_failure_roc_calibration.png")

    # ---------- regression model ----------
    d2 = df[df["any_length"] == 0].copy()
    y2 = d2["y_tokens"].values
    idx2 = np.arange(len(d2))
    tr2, te2 = train_test_split(idx2, test_size=0.2, random_state=RNG)
    dtr2, dte2, z2 = I2.add_text_svd(d2, tr2, te2)
    cat2, num2 = I2.BASE_CAT + I2.META_CAT, I2.CONFIG_NUM + I2.TEXT_NUM + I2.META_NUM + z2
    reg = Pipeline([("pre", I2.preprocessor(False, cat2, num2)),
                    ("m", HistGradientBoostingRegressor(
                        loss="quantile", quantile=0.5, max_iter=500,
                        learning_rate=0.05, max_leaf_nodes=31,
                        l2_regularization=1.0, random_state=RNG))])
    reg.fit(dtr2[cat2 + num2], np.log1p(y2[tr2]))
    pred = np.clip(np.expm1(reg.predict(dte2[cat2 + num2])), 0, None)
    yte2 = y2[te2]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    ax.scatter(np.log10(np.clip(yte2, 1, None)), np.log10(np.clip(pred, 1, None)),
               s=6, alpha=0.4, color=C_MAIN)
    lim = [0, max(np.log10(max(yte2.max(), pred.max())), 1) * 1.02]
    ax.plot(lim, lim, color=C_BAD, lw=1.2, ls="--", label="perfect estimate")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("actual tokens (log10)")
    ax.set_ylabel("predicted tokens (log10)")
    mae = float(np.mean(np.abs(pred - yte2)))
    mape = float(np.median(np.abs(pred - yte2) / np.clip(yte2, 1, None)) * 100)
    ax.set_title(f"Cost estimate: predicted vs actual (MAE {mae:,.0f} tok, medAPE {mape:.0f}%)")
    ax.legend()

    ax = axes[1]
    hold = d2.iloc[te2].copy()
    hold["pred"] = pred
    hold["q"] = pd.qcut(hold["pred"], 5, duplicates="drop")
    g2 = hold.groupby("q", observed=True).agg(
        pred=("pred", "mean"), act=("y_tokens", "mean"))
    xs = np.arange(len(g2))
    ax.bar(xs - 0.2, g2["act"], 0.4, color=C_GOOD, label="actual average")
    ax.bar(xs + 0.2, g2["pred"], 0.4, color=C_BAD, label="predicted average")
    ax.set_xticks(xs)
    ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"])
    ax.set_xlabel("predicted-cost quintile")
    ax.set_ylabel("tokens")
    ax.set_title("Systematic under-prediction, worst for cheap runs")
    ax.legend()
    save(fig, "03_cost_model.png")

    # ---------- generalization ----------
    ind = pd.read_csv("reports/agentic_study/iteration2/classification_per_benchmark.csv")
    lobo = pd.read_csv("reports/agentic_study/iteration2/classification_lobo.csv")
    lobo_nb = pd.read_csv("reports/agentic_study/iteration3/classification_lobo_no_bench.csv")
    ind = ind.rename(columns={"auc": "auc_ind"})
    lobo = lobo.rename(columns={"roc_auc": "auc_lobo"})
    lobo_nb = lobo_nb.rename(columns={"roc_auc": "auc_nb"})
    m = ind.merge(lobo[["bench", "auc_lobo"]], on="bench") \
           .merge(lobo_nb[["bench", "auc_nb"]], on="bench")
    m = m.sort_values("auc_ind")
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    xs = np.arange(len(m))
    ax.bar(xs - 0.27, m["auc_ind"], 0.27, color=C_GOOD, label="seen benchmark (in-distribution)")
    ax.bar(xs, m["auc_lobo"], 0.27, color=C_ALT, label="unseen benchmark (with bench feature)")
    ax.bar(xs + 0.27, m["auc_nb"], 0.27, color=C_BAD, label="unseen benchmark (no bench feature)")
    ax.axhline(0.5, color="k", lw=0.9, ls="--", alpha=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels(m["bench"], rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("failure-prediction AUC")
    ax.set_title("Generalization: strong on known benchmarks, near chance on unseen ones")
    ax.legend(loc="lower left")
    save(fig, "04_generalization.png")

    # ---------- risk coupling ----------
    hold = d2.iloc[te2].copy()
    hold["pred"] = pred
    hold["failed"] = df.iloc[d2.index[te2]]["failed"].values
    hold["q"] = pd.qcut(hold["pred"], 5, duplicates="drop")
    r = hold.groupby("q", observed=True).agg(fail=("failed", "mean"),
                                             n=("failed", "size"),
                                             mean_pred=("pred", "mean"))
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    colors = [C_GOOD if v < 0.6 else C_BAD for v in r["fail"]]
    ax.bar(np.arange(len(r)), r["fail"] * 100, color=colors, alpha=0.85)
    for i, (q, row) in enumerate(r.iterrows()):
        ax.text(i, row["fail"] * 100 + 1, f"{row['fail']*100:.0f}%\nn={int(row['n'])}",
                ha="center", fontsize=8)
    ax.set_xticks(np.arange(len(r)))
    ax.set_xticklabels(["cheapest\n20%", "Q2", "Q3", "Q4", "most expensive\n20%"], fontsize=8.5)
    ax.set_ylabel("failure rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Risk coupling: the most expensive predicted runs fail most often")
    save(fig, "05_risk_by_cost.png")
    print("done")


if __name__ == "__main__":
    main()
