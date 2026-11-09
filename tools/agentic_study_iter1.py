#!/usr/bin/env python3
"""Agentic prediction study — ITERATION 1: EDA, baselines, first models.

Course grounding (ELEC3544, Section 1A 2026):
  L4  data applications & professional data wrangling (EDA, feature audit)
  L5  regression: train/test split, RMSE / R^2, residual plots, Ridge/Lasso,
      overfitting detection (low train error + high test error)
  L6  classification: class imbalance, logistic regression, confusion matrix,
      precision/recall, ROC/AUC, calibration

Targets (proposal: "Predicting ChatGPT's output token length Using Regression"):
  (a) regression: total generated tokens per run (log1p target, metrics on the
      original token scale, aggregate workload error for cost estimation);
  (b) classification: run failure (passed=False), with imbalance-aware metrics.

No-leakage rule: predictors are pre-run only (benchmark identity, task text,
task metadata, agent configuration). Post-run fields (steps, request_count,
latency, wall_s, any_length, out_chars) are excluded from the feature matrix
and used only for explanatory analysis.

Iteration 1 protocol: 80/20 holdout + 5-fold CV on the training portion,
fixed seed; baselines (global median, per-task-type median; majority class,
benchmark-prior) and the course model family.

Outputs: reports/agentic_study/iteration1/*.csv and figures.
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (LassoCV, LinearRegression, LogisticRegression,
                                  RidgeCV)
from sklearn.metrics import (accuracy_score, average_precision_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (KFold, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.inspection import permutation_importance

RNG = 42
OUT = "reports/agentic_study/iteration1"
FIGS = os.path.join(OUT, "figs")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 130, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 9})


# --------------------------------------------------------------------------- #
def load() -> pd.DataFrame:
    df = pd.read_json("data/agentic_modeling.jsonl", lines=True)
    df = df[df["failed"].notna()].copy()
    df["failed"] = df["failed"].astype(int)
    df["tier_cat"] = df["tier"].astype(str)
    df["max_tokens_cat"] = df["max_tokens"].astype(str)
    df["log_prompt_tokens"] = np.log1p(df["first_prompt_tokens"].clip(lower=0))
    df["chars_per_token"] = df["user_chars"] / df["first_prompt_tokens"].clip(lower=1)
    df["system_ratio"] = df["system_chars"] / (df["system_chars"] + df["user_chars"]).clip(lower=1)
    df["log_y"] = np.log1p(df["y_tokens"].clip(lower=0))
    df["meta_keys"] = df["task_meta"].astype(str).apply(
        lambda s: len(re.findall(r'"[A-Za-z_]+"\s*:', s)))
    return df


CAT = ["bench", "tier_cat", "max_tokens_cat"]
NUM = ["max_steps", "env_spec_chars", "env_spec_keys", "meta_keys",
       "first_prompt_tokens", "system_chars", "user_chars",
       "tool_schema_chars", "request_messages_chars", "log_prompt_tokens",
       "chars_per_token", "system_ratio",
       "t_in_chars", "t_in_words", "t_in_lines", "t_in_digits",
       "t_in_questions", "t_in_code_fences", "t_in_code_lines",
       "t_in_bullets", "t_in_commas", "t_in_colons", "t_in_upper",
       "t_zh_ratio", "t_unique_word_ratio", "t_mean_line_len",
       "t_has_numbered_list"]


def preprocessor(scale: bool):
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                              min_frequency=10), CAT),
        ("num", Pipeline(num_steps), NUM),
    ], remainder="drop", verbose_feature_names_out=False)


def reg_metrics(y, p):
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 0, None)
    nz = y > 0
    mape = float(np.mean(np.abs(p[nz] - y[nz]) / y[nz]) * 100)
    medape = float(np.median(np.abs(p[nz] - y[nz]) / y[nz]) * 100)
    return {
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": float(r2_score(y, p)),
        "MAPE_pct": mape,
        "MedAPE_pct": medape,
        "agg_ratio": float(p.sum() / max(1e-9, y.sum())),
        "agg_err_pct": float(abs(p.sum() - y.sum()) / max(1e-9, y.sum()) * 100),
    }


def clf_metrics(y, p, thr=0.5):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if len(set(y)) > 1 else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def best_f1_threshold(y, p):
    best, thr = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 91):
        f = f1_score(y, (p >= t).astype(int), zero_division=0)
        if f > best:
            best, thr = f, float(t)
    return thr, best


# --------------------------------------------------------------------------- #
def eda(df):
    rows = []
    rows.append({"item": "n_runs", "value": len(df)})
    rows.append({"item": "failed_rate", "value": float(df.failed.mean())})
    rows.append({"item": "y_median", "value": float(df.y_tokens.median())})
    rows.append({"item": "y_mean", "value": float(df.y_tokens.mean())})
    rows.append({"item": "y_p90", "value": float(df.y_tokens.quantile(0.9))})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "eda_overview.csv"), index=False)

    per = df.groupby("bench").agg(
        n=("failed", "size"), pass_rate=("failed", lambda s: 1 - s.mean()),
        y_median=("y_tokens", "median"), y_mean=("y_tokens", "mean"),
        censored=("any_length", "mean"),
        max_tokens=("max_tokens", "median"), max_steps=("max_steps", "median"),
        in_chars=("t_in_chars", "median")).sort_values("n", ascending=False)
    per.round(3).to_csv(os.path.join(OUT, "eda_by_benchmark.csv"))

    # censoring vs config
    ct = pd.crosstab(df["max_tokens_cat"], df["any_length"])
    ct.to_csv(os.path.join(OUT, "eda_censoring_by_config.csv"))

    # correlations with the two targets (Spearman)
    corr = []
    for c in NUM:
        s = pd.to_numeric(df[c], errors="coerce")
        corr.append({"feature": c,
                     "spearman_y_log": float(s.corr(df["log_y"], method="spearman")),
                     "spearman_failed": float(s.corr(df["failed"], method="spearman"))})
    pd.DataFrame(corr).sort_values("spearman_y_log", key=abs, ascending=False)        .round(3).to_csv(os.path.join(OUT, "eda_feature_correlations.csv"), index=False)

    # figures: target distribution + pass rate by benchmark
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    ax.hist(df["log_y"], bins=60, color="#2b6cb0", alpha=0.8)
    ax.set_xlabel("log1p(total generated tokens)"); ax.set_ylabel("runs")
    ax.set_title("Target distribution (log scale)")
    ax = axes[1]
    per2 = per.sort_values("pass_rate")
    ax.barh(per2.index, per2["pass_rate"], color="#2f855a", alpha=0.8)
    ax.set_xlabel("pass rate"); ax.set_title("Pass rate by benchmark")
    ax.tick_params(axis="y", labelsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "eda_overview.png")); plt.close(fig)
    return per


# --------------------------------------------------------------------------- #
def regression_study(df):
    d = df[df["any_length"] == 0].copy()          # observed (non-censored) lengths
    y = d["y_tokens"].values
    ylog = np.log1p(y)
    idx = np.arange(len(d))
    tr, te = train_test_split(idx, test_size=0.2, random_state=RNG)
    X = d[CAT + NUM]

    rows = []
    # naive baselines (L5: compare against a trivial model)
    gmed = float(np.median(y[tr]))
    rows.append({"model": "baseline: global median",
                 **reg_metrics(y[te], np.full(len(te), gmed))})
    bench_med = d.iloc[tr].groupby("bench")["y_tokens"].median()
    pred = d.iloc[te]["bench"].map(bench_med).fillna(gmed).values
    rows.append({"model": "baseline: per-task-type median",
                 **reg_metrics(y[te], pred)})

    models = {
        "linear (log target)": Pipeline([("pre", preprocessor(True)),
                                         ("m", LinearRegression())]),
        "ridge (log target)": Pipeline([("pre", preprocessor(True)),
                                        ("m", RidgeCV(alphas=np.logspace(-3, 3, 13)))]),
        "lasso (log target)": Pipeline([("pre", preprocessor(True)),
                                        ("m", LassoCV(alphas=np.logspace(-4, 1, 20),
                                                      max_iter=20000))]),
        "decision tree": Pipeline([("pre", preprocessor(False)),
                                   ("m", DecisionTreeRegressor(max_depth=12,
                                                               min_samples_leaf=10,
                                                               random_state=RNG))]),
        "random forest": Pipeline([("pre", preprocessor(False)),
                                   ("m", RandomForestRegressor(
                                       n_estimators=300, min_samples_leaf=3,
                                       n_jobs=-1, random_state=RNG))]),
        "gradient boosting": Pipeline([("pre", preprocessor(False)),
                                       ("m", HistGradientBoostingRegressor(
                                           loss="quantile", quantile=0.5,
                                           max_iter=400, learning_rate=0.06,
                                           max_leaf_nodes=31,
                                           l2_regularization=1.0,
                                           random_state=RNG))]),
    }
    cv_rows = []
    kf = KFold(5, shuffle=True, random_state=RNG)
    for name, pipe in models.items():
        pipe.fit(X.iloc[tr], ylog[tr])
        p_te = np.expm1(pipe.predict(X.iloc[te]))
        rows.append({"model": name, **reg_metrics(y[te], p_te)})
        # CV on the training portion (L5 protocol)
        oof = cross_val_predict(pipe, X.iloc[tr], ylog[tr], cv=kf)
        cv_rows.append({"model": name, **reg_metrics(y[tr], np.expm1(oof))})
        print("  reg done:", name, flush=True)

    res = pd.DataFrame(rows).sort_values("MAE")
    cv = pd.DataFrame(cv_rows).sort_values("MAE")
    res.round(3).to_csv(os.path.join(OUT, "regression_holdout.csv"), index=False)
    cv.round(3).to_csv(os.path.join(OUT, "regression_cv.csv"), index=False)

    # best model: permutation importance + residual plot (L5 residual analysis)
    best_name = res.iloc[0]["model"]
    if best_name in models:
        pipe = models[best_name]
        imp = permutation_importance(pipe, X.iloc[te], ylog[te], n_repeats=5,
                                     random_state=RNG,
                                     scoring="neg_mean_absolute_error")
        top = pd.DataFrame({"feature": X.columns,
                            "importance": imp.importances_mean}) \
            .sort_values("importance", ascending=False).head(15)
        top.round(4).to_csv(os.path.join(OUT, "regression_importance.csv"), index=False)
        p = np.clip(np.expm1(pipe.predict(X.iloc[te])), 0, None)
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.scatter(np.log1p(y[te]), np.log1p(p), s=5, alpha=0.4, color="#2b6cb0")
        lim = [0, max(np.log1p(y[te]).max(), np.log1p(p).max()) * 1.02]
        ax.plot(lim, lim, "r--", lw=1)
        ax.set_xlabel("log1p(actual)"); ax.set_ylabel("log1p(predicted)")
        ax.set_title("Regression: predicted vs actual (holdout)")
        fig.tight_layout(); fig.savefig(os.path.join(FIGS, "regression_pred_vs_actual.png"))
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        resid = np.log1p(y[te]) - np.log1p(p)
        ax.scatter(np.log1p(p), resid, s=5, alpha=0.4, color="#c53030")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel("log1p(predicted)"); ax.set_ylabel("residual (log)")
        ax.set_title("Residual plot (holdout)")
        fig.tight_layout(); fig.savefig(os.path.join(FIGS, "regression_residuals.png"))
        plt.close(fig)
    print(res.round(2).to_string(index=False))
    return res


# --------------------------------------------------------------------------- #
def classification_study(df):
    d = df.copy()
    y = d["failed"].values.astype(int)
    idx = np.arange(len(d))
    tr, te = train_test_split(idx, test_size=0.2, random_state=RNG, stratify=y)
    X = d[CAT + NUM]

    rows = []
    # baselines: majority class and benchmark prior (L6: 73.5% churn example)
    rows.append({"model": "baseline: majority class",
                 **clf_metrics(y[te], np.full(len(te), float(y[tr].mean())))})
    prior = d.iloc[tr].groupby("bench")["failed"].mean()
    p_prior = d.iloc[te]["bench"].map(prior).fillna(float(y[tr].mean())).values
    rows.append({"model": "baseline: benchmark-prior probability",
                 **clf_metrics(y[te], p_prior)})

    models = {
        "logistic regression": Pipeline([("pre", preprocessor(True)),
                                         ("m", LogisticRegression(
                                             max_iter=4000, class_weight="balanced"))]),
        "decision tree": Pipeline([("pre", preprocessor(False)),
                                   ("m", DecisionTreeClassifier(
                                       max_depth=10, min_samples_leaf=10,
                                       class_weight="balanced", random_state=RNG))]),
        "random forest": Pipeline([("pre", preprocessor(False)),
                                   ("m", RandomForestClassifier(
                                       n_estimators=300, min_samples_leaf=3,
                                       class_weight="balanced", n_jobs=-1,
                                       random_state=RNG))]),
        "gradient boosting": Pipeline([("pre", preprocessor(False)),
                                       ("m", HistGradientBoostingClassifier(
                                           max_iter=400, learning_rate=0.06,
                                           max_leaf_nodes=31,
                                           random_state=RNG))]),
    }
    kf = StratifiedKFold(5, shuffle=True, random_state=RNG)
    cv_rows = []
    fitted = {}
    for name, pipe in models.items():
        pipe.fit(X.iloc[tr], y[tr])
        fitted[name] = pipe
        p_te = pipe.predict_proba(X.iloc[te])[:, 1]
        rows.append({"model": name, **clf_metrics(y[te], p_te)})
        oof = cross_val_predict(pipe, X.iloc[tr], y[tr], cv=kf,
                                method="predict_proba")[:, 1]
        thr, f1 = best_f1_threshold(y[tr], oof)
        cv_rows.append({"model": name, **clf_metrics(y[tr], oof, thr),
                        "cv_best_f1_thr": thr})
        print("  clf done:", name, flush=True)

    res = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    cv = pd.DataFrame(cv_rows).sort_values("roc_auc", ascending=False)
    res.round(4).to_csv(os.path.join(OUT, "classification_holdout.csv"), index=False)
    cv.round(4).to_csv(os.path.join(OUT, "classification_cv.csv"), index=False)

    # best model: threshold on train CV, calibration, per-benchmark AUC
    best_name = res.iloc[0]["model"]
    if best_name in models:
        pipe = fitted[best_name]
        oof = cross_val_predict(pipe, X.iloc[tr], y[tr], cv=kf,
                                method="predict_proba")[:, 1]
        thr, _ = best_f1_threshold(y[tr], oof)
        p_te = pipe.predict_proba(X.iloc[te])[:, 1]
        tuned = {"model": best_name + " @ tuned thr", **clf_metrics(y[te], p_te, thr)}
        pd.DataFrame([tuned]).round(4).to_csv(
            os.path.join(OUT, "classification_tuned_threshold.csv"), index=False)

        # calibration (L6: check predicted probabilities vs observed frequencies)
        cal = pd.DataFrame({"p": p_te, "y": y[te]})
        cal["bin"] = pd.cut(cal["p"], bins=np.linspace(0, 1, 11), include_lowest=True)
        calib = cal.groupby("bin", observed=True).agg(
            n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
        calib.round(4).to_csv(os.path.join(OUT, "classification_calibration.csv"))
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        ax.plot([0, 1], [0, 1], "r--", lw=1, label="perfect")
        ax.plot(calib["predicted"], calib["observed"], "o-", label="model")
        ax.set_xlabel("predicted failure probability")
        ax.set_ylabel("observed failure rate")
        ax.set_title("Calibration (holdout)")
        ax.legend()
        fig.tight_layout(); fig.savefig(os.path.join(FIGS, "classification_calibration.png"))
        plt.close(fig)

        # per-benchmark discrimination on the holdout (large benchmarks only)
        hold = d.iloc[te].copy()
        hold["p"] = p_te
        hold["y"] = y[te]
        pb = []
        for b, g in hold.groupby("bench"):
            if g["y"].nunique() < 2 or len(g) < 20:
                continue
            pb.append({"bench": b, "n": len(g),
                       "auc": float(roc_auc_score(g["y"], g["p"])),
                       "pass_rate": float(1 - g["y"].mean())})
        pd.DataFrame(pb).sort_values("auc").round(3).to_csv(
            os.path.join(OUT, "classification_per_benchmark.csv"), index=False)
    print(res.round(3).to_string(index=False))
    return res


# --------------------------------------------------------------------------- #
def main():
    df = load()
    print("n =", len(df), " failed rate = %.3f" % df.failed.mean(), flush=True)
    print("== EDA ==", flush=True)
    eda(df)
    print("== regression (non-censored) ==", flush=True)
    regression_study(df)
    print("== classification (failure) ==", flush=True)
    classification_study(df)
    print("-> outputs in", OUT, flush=True)


if __name__ == "__main__":
    sys.exit(main())
