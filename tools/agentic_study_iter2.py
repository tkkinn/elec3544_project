#!/usr/bin/env python3
"""Agentic prediction study — ITERATION 2 (revised).

Fixes from the first attempt:
  * tasks.meta is a dict in the modeling table -> parse both dict and JSON string
  * isolate structural (benchmark+config) from text/meta signal, so we can test
    whether prompt text adds information beyond the benchmark prior
  * aggregate-calibration variant for the cost (workload) estimate
  * LOBO (leave-one-benchmark-out) generalization for both targets
  * probability calibration + CV-tuned threshold for failure prediction

Course grounding: L4 (wrangling/EDA), L5 (train/test, RMSE/R^2, residual
analysis), L6 (imbalance, precision/recall, ROC/AUC, calibration).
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
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (KFold, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RNG = 42
OUT = "reports/agentic_study/iteration2"
FIGS = os.path.join(OUT, "figs")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

CONFIG_NUM = ["max_steps", "first_prompt_tokens", "system_chars", "user_chars",
              "tool_schema_chars", "request_messages_chars", "log_prompt_tokens",
              "chars_per_token", "system_ratio"]
TEXT_NUM = ["t_in_chars", "t_in_words", "t_in_lines", "t_in_digits",
            "t_in_questions", "t_in_code_fences", "t_in_code_lines",
            "t_in_bullets", "t_in_commas", "t_in_colons", "t_in_upper",
            "t_zh_ratio", "t_unique_word_ratio", "t_mean_line_len",
            "t_has_numbered_list", "x_must", "x_exactly", "x_numbers",
            "x_imperatives", "x_parens"]
META_NUM = ["meta_n_keys", "meta_n_links", "meta_n_eval", "meta_answer_len",
            "meta_level", "meta_difficulty", "meta_num_apis", "meta_num_apps"]
META_CAT = ["meta_kind", "meta_category", "meta_question_type", "meta_op",
            "meta_domain", "meta_field", "meta_format"]
BASE_CAT = ["bench", "tier_cat", "max_tokens_cat"]


def meta_feats(s):
    if isinstance(s, dict):
        d = s
    else:
        try:
            d = json.loads(s) if isinstance(s, str) and s.strip() else {}
        except Exception:
            d = {}
    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return np.nan
    return {
        "meta_n_keys": len(d),
        "meta_n_links": len(d.get("links") or []),
        "meta_n_eval": len(d.get("evaluation") or []),
        "meta_answer_len": len(str(d.get("answer", ""))),
        "meta_level": num(d.get("level")),
        "meta_difficulty": num(d.get("difficulty")),
        "meta_num_apis": num(d.get("num_apis")),
        "meta_num_apps": num(d.get("num_apps")),
        "meta_kind": str(d.get("kind", "none")),
        "meta_category": str(d.get("category", "none")),
        "meta_question_type": str(d.get("question_type", "none")),
        "meta_op": str(d.get("op", "none")),
        "meta_domain": str(d.get("domain", "none")),
        "meta_field": str(d.get("field", "none")),
        "meta_format": str(d.get("format", "none")),
    }


def complexity_feats(s):
    low = s.lower()
    return {
        "x_must": low.count("must") + low.count("should") + low.count("need"),
        "x_exactly": low.count("exactly") + low.count("only"),
        "x_numbers": len(re.findall(r"\d+", s)),
        "x_imperatives": len(re.findall(
            r"(?:^|\.|\n)\s*(?:write|create|read|open|list|find|compute|"
            r"calculate|return|report|answer|summari[sz]e|extract|convert)\b",
            low)),
        "x_parens": s.count("(") + s.count("["),
    }


def load():
    df = pd.read_json("data/agentic_modeling.jsonl", lines=True)
    df = df[df["failed"].notna()].copy()
    df["failed"] = df["failed"].astype(int)
    df["tier_cat"] = df["tier"].astype(str)
    df["max_tokens_cat"] = df["max_tokens"].astype(str)
    df["log_prompt_tokens"] = np.log1p(df["first_prompt_tokens"].clip(lower=0))
    df["chars_per_token"] = df["user_chars"] / df["first_prompt_tokens"].clip(lower=1)
    df["system_ratio"] = df["system_chars"] / (df["system_chars"] + df["user_chars"]).clip(lower=1)
    df["log_y"] = np.log1p(df["y_tokens"].clip(lower=0))
    mf = pd.DataFrame([meta_feats(s) for s in df["task_meta"]])
    cf = pd.DataFrame([complexity_feats(str(s)) for s in df["instruction"]])
    df = pd.concat([df.reset_index(drop=True), mf, cf], axis=1)
    return df


def preprocessor(scale, cat, num):
    steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                              min_frequency=10), cat),
        ("num", Pipeline(steps), num),
    ], remainder="drop", verbose_feature_names_out=False)


def add_text_svd(df, tr, te, n_comp=100):
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000,
                         sublinear_tf=True)
    A = tf.fit_transform(df.iloc[tr]["instruction"].astype(str))
    B = tf.transform(df.iloc[te]["instruction"].astype(str))
    svd = TruncatedSVD(n_components=n_comp, random_state=RNG)
    Za, Zb = svd.fit_transform(A), svd.transform(B)
    z = ["tfidf_%03d" % i for i in range(n_comp)]
    dtr = pd.concat([df.iloc[tr].reset_index(drop=True),
                     pd.DataFrame(Za, columns=z)], axis=1)
    dte = pd.concat([df.iloc[te].reset_index(drop=True),
                     pd.DataFrame(Zb, columns=z)], axis=1)
    return dtr, dte, z


def reg_metrics(y, p):
    y = np.asarray(y, float); p = np.clip(np.asarray(p, float), 0, None)
    nz = y > 0
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p)),
            "MAPE_pct": float(np.mean(np.abs(p[nz] - y[nz]) / y[nz]) * 100),
            "MedAPE_pct": float(np.median(np.abs(p[nz] - y[nz]) / y[nz]) * 100),
            "agg_ratio": float(p.sum() / max(1e-9, y.sum())),
            "agg_err_pct": float(abs(p.sum() - y.sum()) / max(1e-9, y.sum()) * 100)}


def clf_metrics(y, p, thr=0.5):
    y = np.asarray(y, int); p = np.asarray(p, float)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
            "pr_auc": float(average_precision_score(y, p)) if len(set(y)) > 1 else float("nan"),
            "brier": float(brier_score_loss(y, p)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def best_f1_threshold(y, p):
    best, thr = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 91):
        f = f1_score(y, (p >= t).astype(int), zero_division=0)
        if f > best:
            best, thr = f, float(t)
    return thr, best


def regression(df):
    d = df[df["any_length"] == 0].copy()
    y = d["y_tokens"].values; ylog = np.log1p(y)
    idx = np.arange(len(d))
    tr, te = train_test_split(idx, test_size=0.2, random_state=RNG)
    dtr, dte, z = add_text_svd(d, tr, te)

    sets = {
        "structural (bench+config)": (BASE_CAT, CONFIG_NUM),
        "structural + text/meta": (BASE_CAT + META_CAT, CONFIG_NUM + TEXT_NUM + META_NUM + z),
    }
    rows = []
    gmed = float(np.median(y[tr]))
    bench_med = d.iloc[tr].groupby("bench")["y_tokens"].median()
    rows.append({"model": "baseline: per-task-type median",
                 **reg_metrics(y[te], d.iloc[te]["bench"].map(bench_med).fillna(gmed).values)})
    kf = KFold(5, shuffle=True, random_state=RNG)
    for sname, (cat, num) in sets.items():
        pipe = Pipeline([("pre", preprocessor(False, cat, num)),
                         ("m", HistGradientBoostingRegressor(
                             loss="quantile", quantile=0.5, max_iter=500,
                             learning_rate=0.05, max_leaf_nodes=31,
                             l2_regularization=1.0, random_state=RNG))])
        Xtr, Xte = dtr[cat + num], dte[cat + num]
        pipe.fit(Xtr, ylog[tr])
        p_raw = np.clip(np.expm1(pipe.predict(Xte)), 0, None)
        rows.append({"model": "HGB " + sname, **reg_metrics(y[te], p_raw)})
        oof = np.expm1(cross_val_predict(pipe, Xtr, ylog[tr], cv=kf))
        factor = float(y[tr].sum() / max(1e-9, oof.sum()))
        rows.append({"model": "HGB " + sname + " + aggregate calib",
                     **reg_metrics(y[te], p_raw * factor)})
        print("  reg:", sname, "factor %.3f" % factor, flush=True)

    res = pd.DataFrame(rows).sort_values("MAE")
    res.round(3).to_csv(os.path.join(OUT, "regression_iter2.csv"), index=False)
    print(res.round(2).to_string(index=False))

    # LOBO regression: structural + text/meta
    cat, num = sets["structural + text/meta"]
    lobo = []
    for b in sorted(d["bench"].unique()):
        m = d["bench"].values == b
        if m.sum() < 20:
            continue
        tr2, te2 = np.where(~m)[0], np.where(m)[0]
        dtr2, dte2, _ = add_text_svd(d, tr2, te2)
        pipe = Pipeline([("pre", preprocessor(False, cat, num)),
                         ("m", HistGradientBoostingRegressor(
                             loss="quantile", quantile=0.5, max_iter=300,
                             learning_rate=0.06, max_leaf_nodes=31,
                             l2_regularization=1.0, random_state=RNG))])
        pipe.fit(dtr2[cat + num], ylog[tr2])
        p = np.clip(np.expm1(pipe.predict(dte2[cat + num])), 0, None)
        lobo.append({"bench": b, "n": int(m.sum()), **reg_metrics(y[te2], p)})
        print("  LOBO reg:", b, flush=True)
    lb = pd.DataFrame(lobo).sort_values("MAPE_pct")
    lb.round(3).to_csv(os.path.join(OUT, "regression_lobo.csv"), index=False)
    print("LOBO regression: median MAE %.1f, median MAPE %.1f%%"
          % (lb["MAE"].median(), lb["MAPE_pct"].median()), flush=True)
    return res


def classification(df):
    d = df.copy()
    y = d["failed"].values.astype(int)
    idx = np.arange(len(d))
    tr, te = train_test_split(idx, test_size=0.2, random_state=RNG, stratify=y)
    dtr, dte, z = add_text_svd(d, tr, te)

    sets = {
        "structural (bench+config)": (BASE_CAT, CONFIG_NUM),
        "structural + text/meta": (BASE_CAT + META_CAT, CONFIG_NUM + TEXT_NUM + META_NUM + z),
    }
    rows = []
    prior = d.iloc[tr].groupby("bench")["failed"].mean()
    rows.append({"model": "baseline: benchmark-prior probability",
                 **clf_metrics(y[te], d.iloc[te]["bench"].map(prior)
                               .fillna(float(y[tr].mean())).values)})
    kf = StratifiedKFold(5, shuffle=True, random_state=RNG)
    for sname, (cat, num) in sets.items():
        pipe = Pipeline([("pre", preprocessor(False, cat, num)),
                         ("m", HistGradientBoostingClassifier(
                             max_iter=500, learning_rate=0.05,
                             max_leaf_nodes=31, random_state=RNG))])
        Xtr, Xte = dtr[cat + num], dte[cat + num]
        pipe.fit(Xtr, y[tr])
        p_te = pipe.predict_proba(Xte)[:, 1]
        rows.append({"model": "HGB " + sname, **clf_metrics(y[te], p_te)})
        oof = cross_val_predict(pipe, Xtr, y[tr], cv=kf,
                                method="predict_proba")[:, 1]
        thr, _ = best_f1_threshold(y[tr], oof)
        rows.append({"model": "HGB " + sname + " @ CV-thr",
                     **clf_metrics(y[te], p_te, thr)})
        iso = IsotonicRegression(out_of_bounds="clip").fit(oof, y[tr])
        rows.append({"model": "HGB " + sname + " + isotonic",
                     **clf_metrics(y[te], iso.predict(p_te), thr)})
        print("  clf:", sname, "thr %.2f" % thr, flush=True)

    res = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    res.round(4).to_csv(os.path.join(OUT, "classification_iter2.csv"), index=False)
    print(res.round(3).to_string(index=False))

    # calibration figure for the best non-calibrated full model
    cat, num = sets["structural + text/meta"]
    pipe = Pipeline([("pre", preprocessor(False, cat, num)),
                     ("m", HistGradientBoostingClassifier(
                         max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
                         random_state=RNG))])
    pipe.fit(dtr[cat + num], y[tr])
    p_te = pipe.predict_proba(dte[cat + num])[:, 1]
    cal = pd.DataFrame({"p": p_te, "y": y[te]})
    cal["bin"] = pd.cut(cal["p"], bins=np.linspace(0, 1, 11), include_lowest=True)
    calib = cal.groupby("bin", observed=True).agg(
        n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
    calib.round(4).to_csv(os.path.join(OUT, "classification_calibration.csv"))
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot([0, 1], [0, 1], "r--", lw=1, label="perfect")
    ax.plot(calib["predicted"], calib["observed"], "o-", label="model")
    ax.set_xlabel("predicted failure probability"); ax.set_ylabel("observed failure rate")
    ax.set_title("Calibration (holdout)"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "classification_calibration.png"))
    plt.close(fig)

    # per-benchmark AUC on holdout (large benchmarks with both classes)
    hold = d.iloc[te].copy(); hold["p"] = p_te; hold["y"] = y[te]
    pb = []
    for b, g in hold.groupby("bench"):
        if g["y"].nunique() < 2 or len(g) < 20:
            continue
        pb.append({"bench": b, "n": len(g),
                   "auc": float(roc_auc_score(g["y"], g["p"])),
                   "fail_rate": float(g["y"].mean())})
    pd.DataFrame(pb).sort_values("auc").round(3).to_csv(
        os.path.join(OUT, "classification_per_benchmark.csv"), index=False)

    # LOBO classification
    lobo = []
    for b in sorted(d["bench"].unique()):
        m = d["bench"].values == b
        if m.sum() < 20:
            continue
        tr2, te2 = np.where(~m)[0], np.where(m)[0]
        if len(set(y[te2])) < 2:
            continue
        dtr2, dte2, _ = add_text_svd(d, tr2, te2)
        pipe = Pipeline([("pre", preprocessor(False, cat, num)),
                         ("m", HistGradientBoostingClassifier(
                             max_iter=300, learning_rate=0.06,
                             max_leaf_nodes=31, random_state=RNG))])
        pipe.fit(dtr2[cat + num], y[tr2])
        p = pipe.predict_proba(dte2[cat + num])[:, 1]
        lobo.append({"bench": b, "n": int(m.sum()),
                     "roc_auc": float(roc_auc_score(y[te2], p)),
                     "pr_auc": float(average_precision_score(y[te2], p)),
                     "accuracy": float(accuracy_score(y[te2], (p >= 0.5).astype(int))),
                     "fail_rate": float(y[te2].mean())})
        print("  LOBO clf:", b, "AUC %.3f" % lobo[-1]["roc_auc"], flush=True)
    lb = pd.DataFrame(lobo).sort_values("roc_auc")
    lb.round(4).to_csv(os.path.join(OUT, "classification_lobo.csv"), index=False)
    print("LOBO classification: median AUC %.3f (min %.3f, max %.3f)"
          % (lb["roc_auc"].median(), lb["roc_auc"].min(), lb["roc_auc"].max()), flush=True)
    return res


def main():
    df = load()
    print("n =", len(df), flush=True)
    print("== iteration 2 regression ==", flush=True)
    regression(df)
    print("== iteration 2 classification ==", flush=True)
    classification(df)
    print("-> outputs in", OUT, flush=True)


if __name__ == "__main__":
    sys.exit(main())
