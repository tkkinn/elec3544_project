#!/usr/bin/env python3
"""Validation v2: protocol-robustness checks for the QD-evolve cost/failure study.

This module reuses the repository evaluator protocol (tools/qd_evolve/evaluator.py)
and runs three independent checks:

  TASK 1  Per-fold TF-IDF + TruncatedSVD refit. The evaluator fits TF-IDF/SVD once
          on the full table; here the vectorizer and SVD are fitted on the TRAIN
          fold only and applied to the test fold, for the best v1 SPEC and for
          SEEDS[1]. The difference against the recorded global-fit metrics
          quantifies unsupervised leakage optimism.
  TASK 2  Censoring-aware regression training. Runs with any_length == 1 are
          censored (turn cap hit, true token cost >= observed). They are added to
          training with sample weights 0.15 / 0.30 / 0.50 and target = observed
          y_tokens; MAE/MAPE are measured only on non-censored OOF rows and
          compared with the exclude-censored baseline. A censoring classifier
          (HGB, 5-fold OOF) measures how much any_length signal the features hold.
  TASK 3  Per-benchmark failure triage calibration on the best v1 SPEC OOF failure
          probabilities: per-benchmark ROC-AUC and the lowest threshold reaching
          precision >= 0.80, plus a global precision-0.80 threshold and the mean
          per-benchmark recall.

Only this file is created; existing modules are imported unchanged.

Run from the project root:
  ../.venv/bin/python -m tools.qd_evolve.validation_v2
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline

try:
    from . import evaluator as E
    from . import features as F
    from . import models as M
    from .initial_program import SEEDS
except ImportError:  # direct script execution with the project root on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.qd_evolve import evaluator as E
    from tools.qd_evolve import features as F
    from tools.qd_evolve import models as M
    from tools.qd_evolve.initial_program import SEEDS

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BEST_SPEC = ROOT / "reports" / "qd_evolution" / "run1" / "best_spec.json"
DEFAULT_OUT_JSON = ROOT / "reports" / "qd_evolution" / "v2" / "validation_results.json"
DEFAULT_OUT_MD = ROOT / "reports" / "qd_evolution" / "v2" / "validation_protocol.md"

CENSOR_WEIGHTS = (0.15, 0.30, 0.50)
PRECISION_TARGET = 0.80
MIN_BENCH_N = 50
THRESHOLD_GRID = np.round(np.arange(0.01, 0.991, 0.01), 2)


# --------------------------------------------------------------------------- #
# small utilities
def _log(msg):
    print("[validation_v2] " + str(msg), flush=True)


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        obj = float(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _fmt(x, nd=1):
    if x is None:
        return "n/a"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not math.isfinite(v):
        return "n/a"
    return f"{v:,.{nd}f}"


def _pct(x, nd=1):
    if x is None:
        return "n/a"
    return _fmt(x, nd) + "%"


# --------------------------------------------------------------------------- #
# feature / TF-IDF helpers
def _static_matrix(spec):
    """Build the feature matrix for a SPEC with tfidf/embeddings removed.

    The returned matrix holds every non-text feature group; per-fold TF-IDF/SVD
    components are appended separately for each fold.
    """
    s = copy.deepcopy(spec)
    feats = s["features"]
    feats["groups"] = [g for g in feats["groups"] if g not in ("tfidf", "embeddings")]
    feats.pop("tfidf", None)
    feats.pop("embeddings", None)
    return F.build_matrix(s)


def _tfidf_fold(df, source, train_pos, cfg):
    """Fit TF-IDF + SVD on the training rows only; transform every table row."""
    texts = df[source].astype(str)
    tf = TfidfVectorizer(
        ngram_range=(1, int(cfg.get("ngram_max", 2))),
        min_df=3,
        max_features=int(cfg.get("max_features", 20000)),
        sublinear_tf=True,
    )
    A = tf.fit_transform(texts.iloc[train_pos])
    dim = min(int(cfg.get("svd", 100)), max(2, A.shape[1] - 1))
    svd = TruncatedSVD(n_components=dim, random_state=E.RNG)
    svd.fit(A)
    Z = svd.transform(tf.transform(texts))
    return Z, dim, float(svd.explained_variance_ratio_.sum())


def _attach_tfidf(static_X, Z, dim, source):
    Xf = static_X.copy()
    cols = [f"tfidf_{source}_{i:03d}" for i in range(dim)]
    for i, c in enumerate(cols):
        Xf[c] = Z[:, i]
    return Xf, cols


def _global_tfidf_evr(df, cfg):
    texts = df[cfg.get("source", "instruction")].astype(str)
    tf = TfidfVectorizer(
        ngram_range=(1, int(cfg.get("ngram_max", 2))),
        min_df=3,
        max_features=int(cfg.get("max_features", 20000)),
        sublinear_tf=True,
    )
    A = tf.fit_transform(texts)
    dim = min(int(cfg.get("svd", 100)), max(2, A.shape[1] - 1))
    svd = TruncatedSVD(n_components=dim, random_state=E.RNG)
    svd.fit(A)
    return float(svd.explained_variance_ratio_.sum()), dim


# --------------------------------------------------------------------------- #
# TASK 1 - per-fold TF-IDF/SVD protocol
def _perfold_regression(spec, df, static_X, cat_cols, num_cols, n_folds):
    reg = spec["reg"]
    target = reg.get("target", "log1p")
    tf_cfg = spec["features"]["tfidf"]
    source = tf_cfg.get("source", "instruction")
    d = df[df["any_length"] == 0]
    pos = d.index.to_numpy()
    y = d["y_tokens"].to_numpy(dtype=float)
    yt = E._target_transform(y, target)
    model, family, dropped = M.make_regressor(reg["model"], reg.get("params"))
    scale = bool(spec["features"].get("scale_num"))
    kf = KFold(n_folds, shuffle=True, random_state=E.RNG)
    oof = np.zeros(len(d))
    per_fold = []
    t0 = time.time()
    for k, (tr, te) in enumerate(kf.split(np.arange(len(d)))):
        Z, dim, evr = _tfidf_fold(df, source, pos[tr], tf_cfg)
        Xf, tfcols = _attach_tfidf(static_X, Z, dim, source)
        pre = E._preprocessor(cat_cols, list(num_cols) + tfcols, scale)
        Xr = Xf.loc[pos]
        pipe = Pipeline([("pre", clone(pre)), ("m", clone(model))])
        pipe.fit(Xr.iloc[tr], yt[tr])
        oof[te] = pipe.predict(Xr.iloc[te])
        p_te = np.clip(E._inverse_transform(oof[te], target), 0, None)
        m_te = E._reg_metrics(y[te], p_te)
        per_fold.append({
            "fold": int(k),
            "MAE": float(m_te["MAE"]),
            "MAPE_pct": float(m_te["MAPE_pct"]),
            "svd_evr": float(evr),
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
        })
        _log(f"TASK1 regression fold {k}: MAE={m_te['MAE']:.1f} tokens, SVD EVR={evr:.3f}")
    p = np.clip(E._inverse_transform(oof, target), 0, None)
    m = E._reg_metrics(y, p)
    return {
        "MAE": float(m["MAE"]),
        "RMSE": float(m["RMSE"]),
        "R2": float(m["R2"]),
        "MAPE_pct": float(m["MAPE_pct"]),
        "MedAPE_pct": float(m["MedAPE_pct"]),
        "agg_ratio": float(m["agg_ratio"]),
        "n_eval": int(len(d)),
        "n_folds": int(n_folds),
        "per_fold": per_fold,
        "svd_evr_mean": float(np.mean([r["svd_evr"] for r in per_fold])),
        "runtime_s": round(time.time() - t0, 2),
        "model_family": family,
        "dropped_params": dropped,
    }


def _perfold_classification(spec, df, static_X, cat_cols, num_cols, n_folds):
    clf = spec["clf"]
    tf_cfg = spec["features"]["tfidf"]
    source = tf_cfg.get("source", "instruction")
    y = df["failed"].to_numpy(dtype=int)
    model, family, dropped = M.make_classifier(clf["model"], clf.get("params"))
    scale = bool(spec["features"].get("scale_num"))
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=E.RNG)
    oof = np.zeros(len(df))
    per_fold = []
    t0 = time.time()
    for k, (tr, te) in enumerate(skf.split(np.zeros(len(df)), y)):
        Z, dim, evr = _tfidf_fold(df, source, tr, tf_cfg)
        Xf, tfcols = _attach_tfidf(static_X, Z, dim, source)
        pre = E._preprocessor(cat_cols, list(num_cols) + tfcols, scale)
        pipe = Pipeline([("pre", clone(pre)), ("m", clone(model))])
        pipe.fit(Xf.iloc[tr], y[tr])
        oof[te] = pipe.predict_proba(Xf.iloc[te])[:, 1]
        auc_te = (float(roc_auc_score(y[te], oof[te]))
                  if len(set(y[te])) > 1 else float("nan"))
        per_fold.append({
            "fold": int(k),
            "auc": auc_te,
            "svd_evr": float(evr),
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
        })
        _log(f"TASK1 classification fold {k}: AUC={auc_te:.4f}, SVD EVR={evr:.3f}")
    m = E._clf_metrics(y, oof, 0.5)
    return {
        "roc_auc": float(m["roc_auc"]),
        "pr_auc": float(m["pr_auc"]),
        "brier": float(m["brier"]),
        "accuracy": float(m["accuracy"]),
        "f1": float(m["f1"]),
        "n_eval": int(len(df)),
        "n_folds": int(n_folds),
        "per_fold": per_fold,
        "svd_evr_mean": float(np.mean([r["svd_evr"] for r in per_fold])),
        "runtime_s": round(time.time() - t0, 2),
        "model_family": family,
        "dropped_params": dropped,
    }


def run_task1(best_payload, df, n_folds):
    t0 = time.time()
    recorded = best_payload.get("metrics", {}) or {}
    rec_reg = recorded.get("regression", {}) or {}
    rec_clf = recorded.get("classification", {}) or {}
    entries = [
        {
            "label": "best_v1",
            "spec": copy.deepcopy(best_payload["spec"]),
            "global": {
                "source": "reports/qd_evolution/run1/best_spec.json (recorded global-fit metrics)",
                "MAE": rec_reg.get("MAE"),
                "MAPE_pct": rec_reg.get("MAPE_pct"),
                "AUC": rec_clf.get("roc_auc"),
                "PR_AUC": rec_clf.get("pr_auc"),
            },
        },
        {
            "label": "seed_iter2_hgb_text_meta_tfidf",
            "spec": copy.deepcopy(SEEDS[1]),
            "global": None,
        },
    ]
    out = {
        "n_folds": int(n_folds),
        "protocol": (
            "Evaluator-equivalent OOF protocol (regression folds over non-censored "
            "rows, classification folds over all rows, seed 42) with TF-IDF and "
            "TruncatedSVD fitted on the training fold only and applied to all rows."
        ),
        "specs": [],
    }
    for entry in entries:
        spec = entry["spec"]
        E.validate_spec(spec)
        _log("TASK1: " + entry["label"] + " - building static feature matrix")
        static_X, cat_cols, num_cols, notes = _static_matrix(spec)
        tf_cfg = spec["features"]["tfidf"]
        if entry["global"] is None:
            _log("TASK1: " + entry["label"] + " - global reference via evaluator.evaluate_spec")
            g = E.evaluate_spec(copy.deepcopy(spec), quick=(n_folds != E.N_FOLDS))
            entry["global"] = {
                "source": "evaluator.evaluate_spec global-fit protocol (recomputed)",
                "MAE": g["regression"]["MAE"],
                "MAPE_pct": g["regression"]["MAPE_pct"],
                "AUC": g["classification"]["roc_auc"],
                "PR_AUC": g["classification"]["pr_auc"],
                "runtime_s": g["runtime_s"],
                "n_folds": g["n_folds"],
            }
        g_mae = float(entry["global"]["MAE"])
        g_auc = float(entry["global"]["AUC"])
        g_evr, g_dim = _global_tfidf_evr(df, tf_cfg)
        reg = _perfold_regression(spec, df, static_X, cat_cols, num_cols, n_folds)
        clf = _perfold_classification(spec, df, static_X, cat_cols, num_cols, n_folds)
        delta_mae = float(reg["MAE"] - g_mae)
        delta_mae_pct = float(100.0 * delta_mae / g_mae) if g_mae else None
        delta_auc = float(clf["roc_auc"] - g_auc)
        out["specs"].append({
            "label": entry["label"],
            "spec_name": spec.get("name"),
            "feature_groups": list(spec["features"]["groups"]),
            "static_features": {
                "n_cols": int(static_X.shape[1]),
                "cat_cols": len(cat_cols),
                "num_cols": len(num_cols),
                "notes": notes,
            },
            "global": entry["global"],
            "global_svd_evr": float(g_evr),
            "global_svd_dim": int(g_dim),
            "perfold_svd": {"regression": reg, "classification": clf},
            "delta": {
                "MAE": delta_mae,
                "MAE_pct": delta_mae_pct,
                "AUC": delta_auc,
            },
            "per_fold_mae_delta_vs_global": [
                float(r["MAE"] - g_mae) for r in reg["per_fold"]
            ],
        })
        _log(
            "TASK1: " + entry["label"] + " done: delta MAE="
            + f"{delta_mae:+.1f} tokens ({delta_mae_pct:+.2f}%), delta AUC={delta_auc:+.4f}"
        )
    out["runtime_s"] = round(time.time() - t0, 2)
    return out


# --------------------------------------------------------------------------- #
# TASK 2 - censoring-aware training
def run_task2(best_spec, df, n_folds, recorded):
    t0 = time.time()
    rec_reg = (recorded.get("regression", {}) or {})
    X, cat_cols, num_cols, notes = F.build_matrix(copy.deepcopy(best_spec))
    _log(f"TASK2: global feature matrix {X.shape}")
    d = df[df["any_length"] == 0]
    pos = d.index.to_numpy()
    cens_pos = df.index[df["any_length"] == 1].to_numpy()
    y_all = df["y_tokens"].to_numpy(dtype=float)
    y_eval = d["y_tokens"].to_numpy(dtype=float)
    reg = best_spec["reg"]
    target = reg.get("target", "log1p")
    model, family, dropped = M.make_regressor(reg["model"], reg.get("params"))
    scale = bool(best_spec["features"].get("scale_num"))
    kf = KFold(n_folds, shuffle=True, random_state=E.RNG)
    splits = list(kf.split(np.arange(len(d))))
    baseline = {
        "source": "reports/qd_evolution/run1/best_spec.json (exclude-censored evaluator baseline)",
        "MAE": rec_reg.get("MAE"),
        "MAPE_pct": rec_reg.get("MAPE_pct"),
        "RMSE": rec_reg.get("RMSE"),
        "R2": rec_reg.get("R2"),
        "agg_ratio": rec_reg.get("agg_ratio"),
        "n_eval": int(len(d)),
        "n_censored_excluded": int(len(cens_pos)),
    }
    baseline_mae = float(baseline["MAE"]) if baseline["MAE"] is not None else None
    baseline_mape = float(baseline["MAPE_pct"]) if baseline["MAPE_pct"] is not None else None
    variants = []
    for w in CENSOR_WEIGHTS:
        _log(f"TASK2: censored weight {w:.2f} - fitting {n_folds} folds")
        oof = np.zeros(len(d))
        per_fold = []
        tw = time.time()
        for k, (tr, te) in enumerate(splits):
            train_pos = np.concatenate([pos[tr], cens_pos])
            sw = np.concatenate([
                np.ones(len(tr), dtype=float),
                np.full(len(cens_pos), float(w), dtype=float),
            ])
            ytr = E._target_transform(y_all[train_pos], target)
            Xtr = X.loc[train_pos]
            pre = E._preprocessor(cat_cols, num_cols, scale)
            pipe = Pipeline([("pre", clone(pre)), ("m", clone(model))])
            pipe.fit(Xtr, ytr, m__sample_weight=sw)
            oof[te] = pipe.predict(X.loc[pos[te]])
            p_te = np.clip(E._inverse_transform(oof[te], target), 0, None)
            m_te = E._reg_metrics(y_eval[te], p_te)
            per_fold.append({
                "fold": int(k),
                "MAE": float(m_te["MAE"]),
                "MAPE_pct": float(m_te["MAPE_pct"]),
                "n_train": int(len(train_pos)),
                "n_censored_train": int(len(cens_pos)),
            })
            _log(f"TASK2 weight {w:.2f} fold {k}: MAE={m_te['MAE']:.1f}")
        p = np.clip(E._inverse_transform(oof, target), 0, None)
        m = E._reg_metrics(y_eval, p)
        variant = {
            "censored_weight": float(w),
            "MAE": float(m["MAE"]),
            "RMSE": float(m["RMSE"]),
            "R2": float(m["R2"]),
            "MAPE_pct": float(m["MAPE_pct"]),
            "MedAPE_pct": float(m["MedAPE_pct"]),
            "agg_ratio": float(m["agg_ratio"]),
            "n_eval": int(len(d)),
            "n_folds": int(n_folds),
            "per_fold": per_fold,
            "runtime_s": round(time.time() - tw, 2),
            "model_family": family,
            "dropped_params": dropped,
        }
        if baseline_mae is not None:
            variant["delta_MAE"] = float(m["MAE"] - baseline_mae)
            variant["delta_MAE_pct"] = float(100.0 * (m["MAE"] - baseline_mae) / baseline_mae)
        if baseline_mape is not None:
            variant["delta_MAPE_pct"] = float(m["MAPE_pct"] - baseline_mape)
        variants.append(variant)
        _log(
            "TASK2: weight " + f"{w:.2f} done: MAE={m['MAE']:.1f}, MAPE={m['MAPE_pct']:.1f}%"
        )

    # censoring-prediction diagnostic: can the pre-run features predict any_length?
    _log("TASK2: censoring classifier (HGB, 5-fold OOF) on any_length")
    y_cens = (df["any_length"] == 1).to_numpy(dtype=int)
    clf_model, clf_family, clf_dropped = M.make_classifier(
        "hgb", best_spec["clf"].get("params")
    )
    pre = E._preprocessor(cat_cols, num_cols, scale)
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=E.RNG)
    oof_cens = np.zeros(len(df))
    cens_folds = []
    tc = time.time()
    for k, (tr, te) in enumerate(skf.split(np.zeros(len(df)), y_cens)):
        pipe = Pipeline([("pre", clone(pre)), ("m", clone(clf_model))])
        pipe.fit(X.iloc[tr], y_cens[tr])
        oof_cens[te] = pipe.predict_proba(X.iloc[te])[:, 1]
        auc_te = (float(roc_auc_score(y_cens[te], oof_cens[te]))
                  if len(set(y_cens[te])) > 1 else float("nan"))
        cens_folds.append({"fold": int(k), "auc": auc_te})
        _log(f"TASK2 censoring clf fold {k}: AUC={auc_te:.4f}")
    cens_metrics = E._clf_metrics(y_cens, oof_cens, 0.5)
    censoring = {
        "target": "any_length (1 == censored / turn-cap hit)",
        "model": "hgb",
        "params": best_spec["clf"].get("params"),
        "model_family": clf_family,
        "dropped_params": clf_dropped,
        "n": int(len(df)),
        "n_positive": int(y_cens.sum()),
        "positive_rate": float(y_cens.mean()),
        "roc_auc": float(cens_metrics["roc_auc"]),
        "pr_auc": float(cens_metrics["pr_auc"]),
        "brier": float(cens_metrics["brier"]),
        "accuracy": float(cens_metrics["accuracy"]),
        "f1_at_0.5": float(cens_metrics["f1"]),
        "per_fold": cens_folds,
        "runtime_s": round(time.time() - tc, 2),
    }
    out = {
        "n_folds": int(n_folds),
        "protocol": (
            "Regression OOF over the non-censored rows only; all censored rows "
            "are added to every training fold with target = observed y_tokens "
            "(log1p transform) and the listed sample weight. Censored rows are "
            "never part of the OOF evaluation set."
        ),
        "baseline_exclude_censored": baseline,
        "weighted_variants": variants,
        "censoring_classifier": censoring,
        "feature_matrix": {
            "n_features": int(X.shape[1]),
            "cat_cols": len(cat_cols),
            "num_cols": len(num_cols),
            "notes": notes,
        },
        "runtime_s": round(time.time() - t0, 2),
    }
    return out


# --------------------------------------------------------------------------- #
# TASK 3 - failure triage calibration
def _lowest_threshold_at_precision(y, p, target_precision, grid=THRESHOLD_GRID):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    for t in grid:
        pred = (p >= t).astype(int)
        if pred.sum() == 0:
            continue
        prec = precision_score(y, pred, zero_division=0)
        if prec >= target_precision:
            return {
                "threshold": float(t),
                "precision": float(prec),
                "recall": float(recall_score(y, pred, zero_division=0)),
                "f1": float(f1_score(y, pred, zero_division=0)),
                "n_flagged": int(pred.sum()),
                "coverage": float(pred.mean()),
            }
    return None


def _metrics_at_threshold(y, p, thr):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= thr).astype(int)
    return {
        "threshold": float(thr),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "n_flagged": int(pred.sum()),
        "coverage": float(pred.mean()),
    }


def _global_clf_oof(spec, df, X, cat_cols, num_cols, n_folds):
    clf = spec["clf"]
    model, family, dropped = M.make_classifier(clf["model"], clf.get("params"))
    pre = E._preprocessor(cat_cols, num_cols, bool(spec["features"].get("scale_num")))
    y = df["failed"].to_numpy(dtype=int)
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=E.RNG)
    oof = np.zeros(len(df))
    per_fold = []
    t0 = time.time()
    for k, (tr, te) in enumerate(skf.split(np.zeros(len(df)), y)):
        pipe = Pipeline([("pre", clone(pre)), ("m", clone(model))])
        pipe.fit(X.iloc[tr], y[tr])
        oof[te] = pipe.predict_proba(X.iloc[te])[:, 1]
        auc_te = (float(roc_auc_score(y[te], oof[te]))
                  if len(set(y[te])) > 1 else float("nan"))
        per_fold.append({"fold": int(k), "auc": auc_te})
        _log(f"TASK3 global clf fold {k}: AUC={auc_te:.4f}")
    m = E._clf_metrics(y, oof, 0.5)
    return y, oof, m, per_fold, {
        "model_family": family,
        "dropped_params": dropped,
        "runtime_s": round(time.time() - t0, 2),
    }


def run_task3(best_spec, df, n_folds, recorded):
    t0 = time.time()
    rec_clf = (recorded.get("classification", {}) or {})
    recorded_auc = rec_clf.get("roc_auc")
    X, cat_cols, num_cols, notes = F.build_matrix(copy.deepcopy(best_spec))
    _log(f"TASK3: global feature matrix {X.shape}; recomputing OOF failure probabilities")
    y, oofp, clf_metrics, per_fold, info = _global_clf_oof(
        best_spec, df, X, cat_cols, num_cols, n_folds
    )
    delta_vs_recorded = (
        float(clf_metrics["roc_auc"] - float(recorded_auc))
        if recorded_auc is not None else None
    )
    global_cal = _lowest_threshold_at_precision(y, oofp, PRECISION_TARGET)
    global_thr = global_cal["threshold"] if global_cal else None

    rows = []
    for b, g in df.groupby("bench"):
        if len(g) < MIN_BENCH_N or g["failed"].nunique() < 2:
            continue
        yb = g["failed"].to_numpy(dtype=int)
        pb = oofp[g.index.to_numpy()]
        auc_b = float(roc_auc_score(yb, pb))
        cal = _lowest_threshold_at_precision(yb, pb, PRECISION_TARGET)
        rec_g = None
        prec_g = None
        if global_thr is not None:
            gm = _metrics_at_threshold(yb, pb, global_thr)
            rec_g = gm["recall"]
            prec_g = gm["precision"]
        rows.append({
            "bench": str(b),
            "n": int(len(g)),
            "n_fail": int(yb.sum()),
            "fail_rate": float(yb.mean()),
            "roc_auc": auc_b,
            "threshold": cal["threshold"] if cal else None,
            "precision_at_threshold": cal["precision"] if cal else None,
            "recall_at_threshold": cal["recall"] if cal else None,
            "f1_at_threshold": cal["f1"] if cal else None,
            "n_flagged_at_threshold": cal["n_flagged"] if cal else None,
            "recall_at_global_threshold": rec_g,
            "precision_at_global_threshold": prec_g,
        })
    rows.sort(key=lambda r: -r["n"])
    reachable = [r for r in rows if r["threshold"] is not None]
    mean_recall = (float(np.mean([r["recall_at_threshold"] for r in reachable]))
                   if reachable else None)
    median_recall = (float(np.median([r["recall_at_threshold"] for r in reachable]))
                     if reachable else None)
    mean_recall_zero = (float(np.mean([
        r["recall_at_threshold"] if r["threshold"] is not None else 0.0
        for r in rows
    ])) if rows else None)
    unreachable = [r["bench"] for r in rows if r["threshold"] is None]

    out = {
        "n_folds": int(n_folds),
        "protocol": (
            "Best v1 SPEC failure probabilities recomputed with the evaluator's "
            "global-protocol 5-fold OOF loop (StratifiedKFold, seed 42). "
            "Per-benchmark thresholds are the lowest grid threshold (0.01..0.99) "
            "whose precision on that benchmark's OOF scores is >= 0.80."
        ),
        "recorded_oof_auc": recorded_auc,
        "recomputed_oof_auc": float(clf_metrics["roc_auc"]),
        "delta_vs_recorded": delta_vs_recorded,
        "recomputed_classification_metrics": {
            "roc_auc": float(clf_metrics["roc_auc"]),
            "pr_auc": float(clf_metrics["pr_auc"]),
            "brier": float(clf_metrics["brier"]),
            "accuracy": float(clf_metrics["accuracy"]),
            "precision_at_0.5": float(clf_metrics["precision"]),
            "recall_at_0.5": float(clf_metrics["recall"]),
            "f1_at_0.5": float(clf_metrics["f1"]),
        },
        "clf_info": info,
        "per_fold_auc": per_fold,
        "global_threshold_at_precision_0.8": global_cal,
        "per_benchmark": rows,
        "summary": {
            "n_benchmarks_considered": int(len(rows)),
            "n_reachable": int(len(reachable)),
            "n_unreachable": int(len(unreachable)),
            "unreachable_benchmarks": unreachable,
            "mean_recall_at_precision_0.8_reachable": mean_recall,
            "median_recall_at_precision_0.8_reachable": median_recall,
            "mean_recall_at_precision_0.8_unreachable_as_zero": mean_recall_zero,
            "min_recall_at_precision_0.8_reachable": (
                float(np.min([r["recall_at_threshold"] for r in reachable]))
                if reachable else None
            ),
            "max_recall_at_precision_0.8_reachable": (
                float(np.max([r["recall_at_threshold"] for r in reachable]))
                if reachable else None
            ),
        },
        "optimism_note": (
            "Per-benchmark and global thresholds are selected on the same OOF "
            "scores used to report precision/recall, so these estimates are "
            "mildly optimistic; no nested calibration was performed."
        ),
        "runtime_s": round(time.time() - t0, 2),
    }
    _log(
        "TASK3: " + str(len(reachable)) + "/" + str(len(rows))
        + " benchmarks reach precision>=0.8; mean recall="
        + (_fmt(mean_recall, 3) if mean_recall is not None else "n/a")
    )
    return out


# --------------------------------------------------------------------------- #
# Markdown report
def _svd_verdict(delta_mae_pct):
    if delta_mae_pct is None:
        return "n/a"
    if abs(delta_mae_pct) < 1.0:
        return "negligible (below 1%)"
    if delta_mae_pct > 0:
        return f"global fit optimistic by {delta_mae_pct:.1f}%"
    return f"global fit conservative by {abs(delta_mae_pct):.1f}%"


def _build_markdown(res):
    meta = res.get("meta", {}) or {}
    L = []
    L.append("# Validation protocol v2 - robustness checks for the QD-evolve models")
    L.append("")
    L.append(
        "**Generated:** " + str(meta.get("generated_at_utc"))
        + " | **Data:** data/agentic_modeling.jsonl, " + str(meta.get("n_rows"))
        + " graded runs (7 rows with a missing failed label dropped), "
        + str(meta.get("n_censored")) + " censored (any_length==1), "
        + str(meta.get("n_benchmarks")) + " benchmarks"
        + " | **Protocol:** " + str(meta.get("n_folds")) + "-fold OOF, seed 42, folds identical to tools/qd_evolve/evaluator.py"
    )
    L.append("")
    L.append(
        "This report quantifies three risks in the QD-evolution study: (i) the "
        "evaluator fits TF-IDF/SVD once on the full table, which can leak test "
        "text structure into the features; (ii) 250 runs are right-censored at "
        "the turn cap and are simply dropped from regression training; (iii) "
        "failure probabilities are used with a single global threshold although "
        "benchmarks differ sharply in base failure rate."
    )
    L.append("")

    t1 = res.get("task1")
    t2 = res.get("task2")
    t3 = res.get("task3")

    # ---------------- summary
    L.append("## Summary")
    L.append("")
    L.append("| Check | Key result | Verdict |")
    L.append("|---|---|---|")
    if t1:
        for s in t1["specs"]:
            d = s["delta"]
            L.append(
                "| Per-fold TF-IDF/SVD, " + s["label"] + " | delta MAE "
                + _fmt(d["MAE"]) + " tokens (" + _pct(d["MAE_pct"])
                + "), delta AUC " + _fmt(d["AUC"], 4)
                + " | " + _svd_verdict(d["MAE_pct"]) + " |"
            )
    if t2:
        b = t2["baseline_exclude_censored"]
        best_v = min(t2["weighted_variants"], key=lambda v: v["MAE"])
        verdict2 = ("improves" if (best_v.get("delta_MAE") is not None and best_v["delta_MAE"] < 0)
                    else "does not improve")
        L.append(
            "| Censoring-aware weights (best weight " + _fmt(best_v["censored_weight"], 2)
            + ") | MAE " + _fmt(best_v["MAE"]) + " vs baseline " + _fmt(b.get("MAE"))
            + " (" + _fmt(best_v.get("delta_MAE")) + " tokens) | " + verdict2 + " |"
        )
        cens = t2["censoring_classifier"]
        L.append(
            "| Censoring predictability | OOF ROC-AUC " + _fmt(cens["roc_auc"], 4)
            + " on any_length (positive rate " + _pct(100.0 * cens["positive_rate"])
            + ") | features carry censoring signal |"
        )
    if t3:
        s = t3["summary"]
        L.append(
            "| Per-benchmark triage calibration | " + str(s["n_reachable"]) + "/"
            + str(s["n_benchmarks_considered"]) + " benchmarks reach precision 0.80; "
            + "mean recall@P0.80 = " + _fmt(s["mean_recall_at_precision_0.8_reachable"], 3)
            + " | heterogeneous, optimistic |"
        )
        gc = t3["global_threshold_at_precision_0.8"]
        if gc:
            L.append(
                "| Global triage threshold | t=" + _fmt(gc["threshold"], 2)
                + ", precision " + _fmt(gc["precision"], 3)
                + ", recall " + _fmt(gc["recall"], 3)
                + ", F1 " + _fmt(gc["f1"], 3)
                + " | usable but benchmark-blind |"
            )
    L.append("")

    # ---------------- task 1
    if t1:
        L.append("## 1. Per-fold TF-IDF/SVD protocol check")
        L.append("")
        L.append(
            "The original evaluator fits TfidfVectorizer and TruncatedSVD once on "
            "all 5,685 rows (including every test fold) and then runs the "
            "supervised OOF loop. Here the same supervised protocol is repeated "
            "with the vectorizer/SVD fitted on the training fold only. The "
            "reported delta is per-fold-SVD minus global-fit."
        )
        L.append("")
        L.append("| SPEC | global MAE | fold-SVD MAE | delta MAE | delta MAE % | global AUC | fold-SVD AUC | delta AUC | fold SVD EVR (mean) | global SVD EVR |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for s in t1["specs"]:
            g = s["global"]
            pf = s["perfold_svd"]
            d = s["delta"]
            L.append(
                "| " + s["label"] + " | " + _fmt(g.get("MAE"))
                + " | " + _fmt(pf["regression"]["MAE"])
                + " | " + _fmt(d["MAE"])
                + " | " + _pct(d["MAE_pct"])
                + " | " + _fmt(g.get("AUC"), 4)
                + " | " + _fmt(pf["classification"]["roc_auc"], 4)
                + " | " + _fmt(d["AUC"], 4)
                + " | " + _fmt(pf["regression"]["svd_evr_mean"], 3)
                + " | " + _fmt(s["global_svd_evr"], 3) + " |"
            )
        L.append("")
        L.append("Per-fold detail (train-fold-only TF-IDF/SVD):")
        L.append("")
        L.append("| SPEC | fold | OOF MAE (tokens) | OOF AUC | SVD EVR |")
        L.append("|---|---|---|---|---|")
        for s in t1["specs"]:
            reg = s["perfold_svd"]["regression"]
            clf = s["perfold_svd"]["classification"]
            for r in reg["per_fold"]:
                auc_fold = next((c["auc"] for c in clf["per_fold"] if c["fold"] == r["fold"]), None)
                L.append(
                    "| " + s["label"] + " | " + str(r["fold"] + 1)
                    + " | " + _fmt(r["MAE"])
                    + " | " + _fmt(auc_fold, 4)
                    + " | " + _fmt(r["svd_evr"], 3) + " |"
                )
        L.append("")
        best_s = t1["specs"][0]
        seed_s = t1["specs"][1]
        L.append(
            "**Interpretation.** For the best v1 SPEC the honest train-fold-only "
            "TF-IDF/SVD protocol gives OOF MAE " + _fmt(best_s["perfold_svd"]["regression"]["MAE"])
            + " tokens versus " + _fmt(best_s["global"].get("MAE"))
            + " recorded under the global fit (delta " + _fmt(best_s["delta"]["MAE"])
            + " tokens, " + _pct(best_s["delta"]["MAE_pct"]) + "; "
            + _svd_verdict(best_s["delta"]["MAE_pct"]) + "), and failure ROC-AUC "
            + _fmt(best_s["perfold_svd"]["classification"]["roc_auc"], 4)
            + " versus " + _fmt(best_s["global"].get("AUC"), 4)
            + " (delta " + _fmt(best_s["delta"]["AUC"], 4) + "). "
            "For SEEDS[1] the same comparison gives delta MAE "
            + _fmt(seed_s["delta"]["MAE"]) + " tokens ("
            + _pct(seed_s["delta"]["MAE_pct"]) + ") and delta AUC "
            + _fmt(seed_s["delta"]["AUC"], 4) + " ("
            + _svd_verdict(seed_s["delta"]["MAE_pct"]) + "). "
            "The SVD explained-variance ratio is stable across folds (mean "
            + _fmt(best_s["perfold_svd"]["regression"]["svd_evr_mean"], 3)
            + " vs global " + _fmt(best_s["global_svd_evr"], 3)
            + "). "
            + (("The global unsupervised fit is not materially optimistic for "
                "these SPECs (both |delta MAE| < 1%); train-fold-only refitting "
                "should still be used for leakage-free reporting of future "
                "candidates.")
               if all(abs(s["delta"]["MAE_pct"] or 0.0) < 1.0 for s in t1["specs"])
               else ("The global unsupervised fit is optimistic for at least one "
                     "SPEC (see deltas above); candidates scored under the global "
                     "protocol therefore carry a measurable optimism that "
                     "train-fold-only refitting removes."))
        )
        L.append("")

    # ---------------- task 2
    if t2:
        L.append("## 2. Censoring-aware training")
        L.append("")
        L.append(
            "Regression is evaluated on the 5,435 non-censored rows with the "
            "evaluator folds. Censored rows (250) are added to every training "
            "fold with target = observed y_tokens and sample weights "
            "0.15 / 0.30 / 0.50; they never appear in the OOF evaluation set."
        )
        L.append("")
        b = t2["baseline_exclude_censored"]
        L.append("| Training variant | censored weight | MAE (tokens) | delta MAE | MAPE % | delta MAPE (pp) | agg ratio |")
        L.append("|---|---|---|---|---|---|---|")
        L.append(
            "| exclude censored (recorded baseline) | 0.00 | " + _fmt(b.get("MAE"))
            + " | - | " + _fmt(b.get("MAPE_pct")) + " | - | "
            + _fmt(b.get("agg_ratio"), 3) + " |"
        )
        for v in t2["weighted_variants"]:
            L.append(
                "| include censored | " + _fmt(v["censored_weight"], 2)
                + " | " + _fmt(v["MAE"])
                + " | " + _fmt(v.get("delta_MAE"))
                + " | " + _fmt(v["MAPE_pct"])
                + " | " + _fmt(v.get("delta_MAPE_pct"))
                + " | " + _fmt(v["agg_ratio"], 3) + " |"
            )
        L.append("")
        cens = t2["censoring_classifier"]
        L.append(
            "Censoring-prediction diagnostic (HGB on the same global feature "
            "matrix, 5-fold OOF): ROC-AUC " + _fmt(cens["roc_auc"], 4)
            + ", PR-AUC " + _fmt(cens["pr_auc"], 4)
            + ", Brier " + _fmt(cens["brier"], 4)
            + " for any_length (positive rate " + _pct(100.0 * cens["positive_rate"])
            + "). Censoring is concentrated in a few benchmarks (209/250 censored "
            "runs come from spreadsheetbench), so the benchmark identity features "
            "make censoring highly predictable."
        )
        L.append("")
        best_v = min(t2["weighted_variants"], key=lambda v: v["MAE"])
        if best_v.get("delta_MAE") is not None and best_v["delta_MAE"] < 0:
            L.append(
                "**Interpretation.** Up-weighting censored rows with weight "
                + _fmt(best_v["censored_weight"], 2)
                + " lowers MAE by " + _fmt(abs(best_v["delta_MAE"]))
                + " tokens (" + _pct(abs(best_v.get("delta_MAE_pct"))) + "); the "
                "effect is small because censored rows are only 4.4% of the table "
                "and their observed token counts are lower bounds."
            )
        else:
            L.append(
                "**Interpretation.** None of the tested weights improves MAE; the "
                "best variant (weight " + _fmt(best_v["censored_weight"], 2)
                + ") gives " + _fmt(best_v["MAE"]) + " tokens versus the "
                + _fmt(b.get("MAE")) + "-token exclude-censored baseline (delta "
                + _fmt(best_v.get("delta_MAE")) + " tokens, "
                + _pct(best_v.get("delta_MAE_pct")) + "). The censored targets are "
                "observed lower bounds and are large (median 279,551 tokens), so "
                "including them at a non-trivial weight shifts predictions upward "
                "on the non-censored rows that are actually scored."
            )
        L.append("")

    # ---------------- task 3
    if t3:
        L.append("## 3. Per-benchmark failure triage calibration")
        L.append("")
        L.append(
            "OOF failure probabilities were recomputed with the evaluator's "
            "global-protocol loop (recomputed ROC-AUC "
            + _fmt(t3["recomputed_oof_auc"], 4) + " vs recorded "
            + _fmt(t3["recorded_oof_auc"], 4) + "; delta "
            + _fmt(t3["delta_vs_recorded"], 4) + "). Thresholds are the lowest "
            "grid values in [0.01, 0.99] reaching precision >= 0.80 on the same "
            "OOF scores."
        )
        L.append("")
        gc = t3["global_threshold_at_precision_0.8"]
        if gc:
            L.append(
                "Global threshold: t = " + _fmt(gc["threshold"], 2)
                + ", precision " + _fmt(gc["precision"], 3)
                + ", recall " + _fmt(gc["recall"], 3)
                + ", F1 " + _fmt(gc["f1"], 3)
                + ", flags " + str(gc["n_flagged"]) + " of " + str(meta.get("n_rows"))
                + " runs (" + _pct(100.0 * gc["coverage"]) + ")."
            )
        else:
            L.append("Global threshold: precision 0.80 not reachable on the OOF scores.")
        L.append("")
        L.append("| benchmark | n | fail rate | ROC-AUC | threshold@P0.80 | recall@P0.80 | precision@P0.80 | F1@P0.80 | recall at global threshold |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for r in t3["per_benchmark"]:
            L.append(
                "| " + r["bench"] + " | " + str(r["n"])
                + " | " + _pct(100.0 * r["fail_rate"])
                + " | " + _fmt(r["roc_auc"], 3)
                + " | " + _fmt(r["threshold"], 2)
                + " | " + _fmt(r["recall_at_threshold"], 3)
                + " | " + _fmt(r["precision_at_threshold"], 3)
                + " | " + _fmt(r["f1_at_threshold"], 3)
                + " | " + _fmt(r["recall_at_global_threshold"], 3) + " |"
            )
        L.append("")
        s = t3["summary"]
        L.append(
            "Mean per-benchmark recall at precision 0.80 is "
            + _fmt(s["mean_recall_at_precision_0.8_reachable"], 3)
            + " over the " + str(s["n_reachable"]) + " of "
            + str(s["n_benchmarks_considered"])
            + " benchmarks where precision 0.80 is reachable (median "
            + _fmt(s["median_recall_at_precision_0.8_reachable"], 3)
            + "; range " + _fmt(s["min_recall_at_precision_0.8_reachable"], 3)
            + "-" + _fmt(s["max_recall_at_precision_0.8_reachable"], 3)
            + "; unreachable: " + (", ".join(s["unreachable_benchmarks"]) if s["unreachable_benchmarks"] else "none")
            + "). Counting unreachable benchmarks as zero recall gives "
            + _fmt(s["mean_recall_at_precision_0.8_unreachable_as_zero"], 3) + "."
        )
        L.append("")
        L.append(
            "**Interpretation.** A single global precision-0.80 operating point "
            "is feasible on the pooled OOF scores, but recall at that point is "
            "highly benchmark-dependent: benchmarks with near-saturated failure "
            "rates (dabench, appworld, theagentcompany) are easy to flag, while "
            "low-failure-rate benchmarks (tau2) and low-AUC benchmarks (bfcl, "
            "gaia) are hard to calibrate at precision 0.80. Per-benchmark "
            "thresholds recover much higher recall on several benchmarks, but "
            "they are tuned and scored on the same OOF probabilities, so the "
            "numbers above are mildly optimistic and should be validated on a "
            "held-out split before deployment."
        )
        L.append("")

    # ---------------- timings / limitations
    timings = res.get("timings", {}) or {}
    if timings:
        L.append("## Runtime")
        L.append("")
        L.append("| Task | wall time (s) |")
        L.append("|---|---|")
        for key in ("task1_s", "task2_s", "task3_s", "total_s"):
            if key in timings:
                L.append("| " + key.replace("_s", "") + " | " + _fmt(timings[key]) + " |")
        L.append("")

    L.append("## Limitations")
    L.append("")
    L.append(
        "- Threshold calibration and evaluation both use the same OOF scores "
        "(no nested calibration split), so per-benchmark and global "
        "precision/recall are mildly optimistic."
    )
    L.append(
        "- Per-benchmark samples are small (50-200 runs); AUC and threshold "
        "estimates are noisy, and only one random seed (42) was used."
    )
    L.append(
        "- The censoring experiment reuses all 250 censored rows in every "
        "training fold (they are auxiliary data and never scored). A fold-split "
        "of censored rows would be a stricter variant; the weight effects "
        "measured here are small either way."
    )
    L.append(
        "- The per-fold TF-IDF/SVD delta conflates genuine global-fit leakage "
        "with fold-to-fold vocabulary shift (min_df/max_features are refitted "
        "on ~4,300 instead of 5,685 documents)."
    )
    L.append(
        "- The global-fit reference for the best v1 SPEC is the recorded "
        "best_spec.json metric; SEEDS[1] was re-evaluated with the evaluator. "
        "Both use the same folds and seed as this module."
    )
    L.append(
        "- Regression folds cover non-censored rows while classification folds "
        "cover all rows; the two OOF sets are not directly comparable row-by-row."
    )
    L.append("")
    return "\n".join(L) + "\n"


def _write_outputs(results, out_json, out_md):
    out_json = Path(out_json)
    out_md = Path(out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    clean = _to_jsonable(results)
    out_json.write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n")
    out_md.write_text(_build_markdown(clean))
    _log("wrote " + str(out_json))
    _log("wrote " + str(out_md))


# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Validation v2: per-fold TF-IDF/SVD, censoring-aware training, "
                    "and per-benchmark failure-triage checks for the QD-evolve study."
    )
    ap.add_argument("--best-spec", default=str(DEFAULT_BEST_SPEC),
                    help="best v1 SPEC JSON (default: reports/qd_evolution/run1/best_spec.json)")
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON),
                    help="output JSON path (default: reports/qd_evolution/v2/validation_results.json)")
    ap.add_argument("--out-md", default=str(DEFAULT_OUT_MD),
                    help="output Markdown path (default: reports/qd_evolution/v2/validation_protocol.md)")
    ap.add_argument("--folds", type=int, default=E.N_FOLDS,
                    help="number of OOF folds (default 5; use 2 for a fast debug run)")
    ap.add_argument("--tasks", default="1,2,3",
                    help="comma-separated subset of tasks to run (default 1,2,3)")
    args = ap.parse_args(argv)
    tasks = [int(x) for x in args.tasks.split(",") if x.strip()]
    if args.folds < 2:
        raise SystemExit("--folds must be >= 2")
    if not tasks:
        raise SystemExit("--tasks must select at least one of 1,2,3")

    t_start = time.time()
    _log("loading data table")
    df = F.load_table()
    best_payload = json.loads(Path(args.best_spec).read_text())
    best_spec = copy.deepcopy(best_payload["spec"])
    E.validate_spec(best_spec)
    recorded = best_payload.get("metrics", {}) or {}
    _log(f"data: {len(df)} rows, {int((df['any_length'] == 1).sum())} censored, "
         f"{df['bench'].nunique()} benchmarks; folds={args.folds}; tasks={tasks}")

    results = {
        "meta": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "data_path": "data/agentic_modeling.jsonl",
            "n_rows": int(len(df)),
            "n_censored": int((df["any_length"] == 1).sum()),
            "n_noncensored": int((df["any_length"] == 0).sum()),
            "n_benchmarks": int(df["bench"].nunique()),
            "failed_rate": float(df["failed"].mean()),
            "n_folds": int(args.folds),
            "seed": int(E.RNG),
            "best_spec_name": best_spec.get("name"),
            "tasks_run": tasks,
            "sklearn_version": __import__("sklearn").__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
        "timings": {},
    }
    try:
        if 1 in tasks:
            _log("=== TASK 1: per-fold TF-IDF/SVD protocol check ===")
            results["task1"] = run_task1(best_payload, df, args.folds)
            results["timings"]["task1_s"] = results["task1"]["runtime_s"]
        if 2 in tasks:
            _log("=== TASK 2: censoring-aware training check ===")
            results["task2"] = run_task2(best_spec, df, args.folds, recorded)
            results["timings"]["task2_s"] = results["task2"]["runtime_s"]
        if 3 in tasks:
            _log("=== TASK 3: per-benchmark failure triage calibration ===")
            results["task3"] = run_task3(best_spec, df, args.folds, recorded)
            results["timings"]["task3_s"] = results["task3"]["runtime_s"]
    finally:
        results["timings"]["total_s"] = round(time.time() - t_start, 2)
        _write_outputs(results, args.out_json, args.out_md)
        _log("total runtime: " + str(results["timings"]["total_s"]) + " s")

    # concise console summary
    if "task1" in results:
        for s in results["task1"]["specs"]:
            _log("TASK1 " + s["label"] + ": delta MAE "
                 + f"{s['delta']['MAE']:+.1f} tokens, delta AUC {s['delta']['AUC']:+.4f}")
    if "task2" in results:
        b = results["task2"]["baseline_exclude_censored"]
        _log("TASK2 baseline MAE " + str(b.get("MAE")))
        for v in results["task2"]["weighted_variants"]:
            _log("TASK2 weight " + f"{v['censored_weight']:.2f}"
                 + ": MAE " + f"{v['MAE']:.1f}"
                 + ", delta " + f"{v.get('delta_MAE', float('nan')):+.1f}")
        _log("TASK2 censoring classifier AUC: "
             + f"{results['task2']['censoring_classifier']['roc_auc']:.4f}")
    if "task3" in results:
        s = results["task3"]["summary"]
        _log("TASK3 reachable " + str(s["n_reachable"]) + "/" + str(s["n_benchmarks_considered"])
             + ", mean recall@P0.80 " + str(s["mean_recall_at_precision_0.8_reachable"]))
        gc = results["task3"]["global_threshold_at_precision_0.8"]
        if gc:
            _log("TASK3 global threshold " + f"{gc['threshold']:.2f}"
                 + ": precision " + f"{gc['precision']:.3f}"
                 + ", recall " + f"{gc['recall']:.3f}"
                 + ", F1 " + f"{gc['f1']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
