#!/usr/bin/env python3
"""Iteration 4 — course-material dimensionality reduction (PCA) and the
previous repo's v1-style pipeline.

Methodology alignment:
  * L2 (Linear Algebra for Data Science / PCA live demo): standardise the
    feature matrix, fit PCA, inspect explained variance, project to 2-D for
    visual diagnostics.
  * L5 (Regression): PCA(95%) + Linear/Ridge/Lasso/RF/HGB, train/test split,
    MAE/RMSE/R^2/MAPE, residual analysis; the previous repo's v1 used exactly
    PCA(95%) + Ridge/RF/HGB on a log1p target (v2 later dropped PCA).
  * L6 (Classification): PCA + Logistic/RF/HGB, imbalance-aware metrics,
    ROC/AUC, calibration.
  * L3 (Statistics): bootstrap confidence intervals for the headline metrics.

Compares PCA vs no-PCA (same models, same split, same seed) and produces the
PCA diagnostics (scree, 2-D projection coloured by outcome/length).

Outputs: reports/agentic_study/iteration4/*.csv + figs.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LassoCV, LinearRegression, LogisticRegression, RidgeCV
from sklearn.metrics import (accuracy_score, average_precision_score,
                             brier_score_loss, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agentic_study_iter2 as I2  # noqa: E402

RNG = 42
OUT = "reports/agentic_study/iteration4"
FIGS = os.path.join(OUT, "figs")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 10,
                     "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    path = os.path.join(FIGS, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("->", path, flush=True)


def reg_metrics(y, p):
    return I2.reg_metrics(y, p)


def clf_metrics(y, p, thr=0.5):
    return I2.clf_metrics(y, p, thr)


def bootstrap_ci(y, p, fn, n=400, alpha=0.05):
    rng = np.random.default_rng(RNG)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        try:
            vals.append(fn(y[idx], p[idx]))
        except ValueError:
            continue
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)))


def transform(dtr, dte, cat, num, pca_var=0.95):
    pre = I2.preprocessor(False, cat, num)
    Atr = pre.fit_transform(dtr[cat + num])
    Ate = pre.transform(dte[cat + num])
    sc = StandardScaler()
    Atr = sc.fit_transform(Atr)
    Ate = sc.transform(Ate)
    pca = PCA(n_components=pca_var, random_state=RNG)
    Ptr = pca.fit_transform(Atr)
    Pte = pca.transform(Ate)
    return Atr, Ate, Ptr, Pte, pca


def main():
    df = I2.load()
    y_fail = df["failed"].values.astype(int)
    print("n =", len(df), flush=True)

    # ================= PCA diagnostics (L2) =================
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=0.2, random_state=RNG, stratify=y_fail)
    dtr, dte, z = I2.add_text_svd(df, tr, te)
    cat = I2.BASE_CAT + I2.META_CAT
    num = I2.CONFIG_NUM + I2.TEXT_NUM + I2.META_NUM + z

    # diagnostics: fit on all rows (descriptive only, not used for evaluation)
    d_all, _, _ = I2.add_text_svd(df, idx, idx)
    pre = I2.preprocessor(False, cat, num)
    A_all = pre.fit_transform(d_all[cat + num])
    A_all = StandardScaler().fit_transform(A_all)
    pca_full = PCA(n_components=0.95, random_state=RNG).fit(A_all)
    evr = pca_full.explained_variance_ratio_
    cum = np.cumsum(evr)
    pd.DataFrame({"component": np.arange(1, len(evr) + 1),
                  "explained_variance_ratio": evr,
                  "cumulative": cum}).round(5).to_csv(
        os.path.join(OUT, "pca_variance.csv"), index=False)
    print("PCA: %d components explain 95%% variance (of %d features)"
          % (len(evr), A_all.shape[1]), flush=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(np.arange(1, len(cum) + 1), cum, color="#2b6cb0", lw=1.6)
    ax.axhline(0.95, color="#c53030", ls="--", lw=1)
    ax.set_xlabel("number of principal components")
    ax.set_ylabel("cumulative explained variance")
    ax.set_title("PCA scree: %d components reach 95%% of variance" % len(evr))
    save(fig, "01_pca_variance.png")

    # 2-D projection coloured by failure and by length
    p2 = PCA(n_components=2, random_state=RNG).fit(A_all)
    Z = p2.transform(A_all)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    for cls, name, col in [(0, "passed", "#2f855a"), (1, "failed", "#c53030")]:
        m = y_fail == cls
        ax.scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.35, color=col, label=name)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("PCA projection coloured by failure")
    ax.legend(markerscale=3)
    ax = axes[1]
    sc = ax.scatter(Z[:, 0], Z[:, 1], s=5, alpha=0.45,
                    c=np.log10(df["y_tokens"].clip(lower=1)),
                    cmap="viridis")
    fig.colorbar(sc, ax=ax, label="log10 tokens")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("PCA projection coloured by run length")
    save(fig, "02_pca_projection.png")

    # ================= regression: PCA vs no-PCA (L5) =================
    d2 = df[df["any_length"] == 0].copy()
    y2 = d2["y_tokens"].values
    idx2 = np.arange(len(d2))
    tr2, te2 = train_test_split(idx2, test_size=0.2, random_state=RNG)
    dtr2, dte2, z2 = I2.add_text_svd(d2, tr2, te2)
    cat2 = I2.BASE_CAT + I2.META_CAT
    num2 = I2.CONFIG_NUM + I2.TEXT_NUM + I2.META_NUM + z2
    Atr, Ate, Ptr, Pte, pca = transform(dtr2, dte2, cat2, num2)
    print("regression PCA: %d comps, %.3f cumulative"
          % (Ptr.shape[1], pca.explained_variance_ratio_.sum()), flush=True)

    rows = []
    variants = {
        "PCA95 + linear": (LinearRegression(), Ptr, Pte),
        "PCA95 + ridge": (RidgeCV(alphas=np.logspace(-3, 3, 13)), Ptr, Pte),
        "PCA95 + lasso": (LassoCV(alphas=np.logspace(-4, 1, 20), max_iter=20000), Ptr, Pte),
        "PCA95 + RF": (RandomForestRegressor(n_estimators=400, min_samples_leaf=3,
                                             n_jobs=-1, random_state=RNG), Ptr, Pte),
        "PCA95 + HGB": (HistGradientBoostingRegressor(
            loss="quantile", quantile=0.5, max_iter=500, learning_rate=0.05,
            max_leaf_nodes=31, l2_regularization=1.0, random_state=RNG), Ptr, Pte),
        "no-PCA + RF": (RandomForestRegressor(n_estimators=400, min_samples_leaf=3,
                                              n_jobs=-1, random_state=RNG), Atr, Ate),
        "no-PCA + HGB": (HistGradientBoostingRegressor(
            loss="quantile", quantile=0.5, max_iter=500, learning_rate=0.05,
            max_leaf_nodes=31, l2_regularization=1.0, random_state=RNG), Atr, Ate),
    }
    fitted = {}
    for name, (model, A, B) in variants.items():
        model.fit(A, np.log1p(y2[tr2]))
        p = np.clip(np.expm1(model.predict(B)), 0, None)
        m = reg_metrics(y2[te2], p)
        lo, hi = bootstrap_ci(y2[te2], p, lambda a, b: mean_absolute_error(a, np.clip(b, 0, None)))
        rows.append({"model": name, **m, "MAE_ci_lo": lo, "MAE_ci_hi": hi})
        fitted[name] = (model, p)
        print("  reg:", name, "MAE %.1f" % m["MAE"], flush=True)
    res = pd.DataFrame(rows).sort_values("MAE")
    res.round(2).to_csv(os.path.join(OUT, "regression_pca_vs_nopca.csv"), index=False)
    print(res[["model", "MAE", "MAPE_pct", "MedAPE_pct", "R2", "agg_err_pct"]].round(2).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    sub = res.sort_values("MAE")
    colors = ["#2b6cb0" if n.startswith("PCA") else "#c05621" for n in sub["model"]]
    ax.barh(sub["model"], sub["MAE"], color=colors, alpha=0.85)
    for i, (n, r) in enumerate(sub.iterrows()):
        ax.text(r["MAE"] + 8, i, "%.0f" % r["MAE"], va="center", fontsize=8)
    ax.set_xlabel("MAE (tokens, holdout)")
    ax.set_title("Cost prediction: PCA(95%) vs no-PCA (same split)")
    ax.tick_params(axis="y", labelsize=8.5)
    save(fig, "03_regression_pca_vs_nopca.png")

    # ================= classification: PCA vs no-PCA (L6) =================
    idxc = np.arange(len(df))
    trc, tec = train_test_split(idxc, test_size=0.2, random_state=RNG, stratify=y_fail)
    dtrc, dtec, zc = I2.add_text_svd(df, trc, tec)
    catc = I2.BASE_CAT + I2.META_CAT
    numc = I2.CONFIG_NUM + I2.TEXT_NUM + I2.META_NUM + zc
    Atrc, Atec, Ptrc, Ptec, pcac = transform(dtrc, dtec, catc, numc)
    print("classification PCA: %d comps" % Ptrc.shape[1], flush=True)

    crows = []
    cvariants = {
        "PCA95 + logistic": (LogisticRegression(max_iter=4000, class_weight="balanced"), Ptrc, Ptec),
        "PCA95 + RF": (RandomForestClassifier(n_estimators=400, min_samples_leaf=3,
                                              class_weight="balanced_subsample",
                                              n_jobs=-1, random_state=RNG), Ptrc, Ptec),
        "PCA95 + HGB": (HistGradientBoostingClassifier(
            max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
            random_state=RNG), Ptrc, Ptec),
        "no-PCA + HGB": (HistGradientBoostingClassifier(
            max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
            random_state=RNG), Atrc, Atec),
    }
    for name, (model, A, B) in cvariants.items():
        model.fit(A, y_fail[trc])
        p = model.predict_proba(B)[:, 1]
        m = clf_metrics(y_fail[tec], p)
        lo, hi = bootstrap_ci(y_fail[tec], p,
                              lambda a, b: roc_auc_score(a, b) if len(set(a)) > 1 else np.nan)
        crows.append({"model": name, **m, "auc_ci_lo": lo, "auc_ci_hi": hi})
        print("  clf:", name, "AUC %.3f" % m["roc_auc"], flush=True)
    cres = pd.DataFrame(crows).sort_values("roc_auc", ascending=False)
    cres.round(4).to_csv(os.path.join(OUT, "classification_pca_vs_nopca.csv"), index=False)
    print(cres[["model", "roc_auc", "pr_auc", "accuracy", "f1", "auc_ci_lo", "auc_ci_hi"]].round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    sub = cres.sort_values("roc_auc")
    colors = ["#2b6cb0" if n.startswith("PCA") else "#c05621" for n in sub["model"]]
    ax.barh(sub["model"], sub["roc_auc"], color=colors, alpha=0.85)
    ax.axvline(0.5, color="k", ls="--", lw=0.8, alpha=0.6)
    for i, (n, r) in enumerate(sub.iterrows()):
        ax.text(r["roc_auc"] + 0.005, i, "%.3f" % r["roc_auc"], va="center", fontsize=8)
    ax.set_xlim(0.4, 0.95)
    ax.set_xlabel("failure-prediction AUC (holdout)")
    ax.set_title("Failure prediction: PCA(95%) vs no-PCA (same split)")
    ax.tick_params(axis="y", labelsize=8.5)
    save(fig, "04_classification_pca_vs_nopca.png")
    print("done", flush=True)


if __name__ == "__main__":
    main()
