#!/usr/bin/env python3
"""v2 evaluator: balanced multi-objective scoring for the QD-Evolve study.

Adds the improvement directions identified after the v1 run:
  * leave-one-benchmark-out (LOBO) transfer metrics (regression MAPE and failure
    AUC on held-out benchmarks) - the main generalization gap in the manual study;
  * budgeting metrics: out-of-fold aggregate workload calibration (leave-one-fold-
    out factor), a P90 upper bound from out-of-fold residual quantiles, and upper-
    bound coverage / underestimation rates;
  * per-benchmark failure triage calibration: per-benchmark AUC and thresholds
    tuned to reach precision >= 0.80, plus the resulting recall;
  * censoring-aware training option (censor.include / censor.weight): censored
    runs (any_length == 1) enter training with target = observed tokens and a
    sample weight, but are never used for evaluation;
  * a balanced fitness_v2 that combines normalized sub-scores for in-distribution
    MAE, failure AUC, workload calibration, triage recall and LOBO transfer.

score_v2() turns raw metrics into fitness_v2 given seed-derived anchors; anchors
are computed once from the manual seeds so every sub-score is a ratio to the best
manual design on that axis (1.0 = best manual value). Anchors are passed to the
search controller, not embedded here, so a run is reproducible from its config.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (f1_score, mean_absolute_error, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from . import evaluator as E
from . import features as F
from . import models as M

RNG = 42
N_FOLDS = 5
# Search uses a fast 2-fold LOBO proxy; finalists can be re-checked with the
# full 4-fold set via lobo_eval(..., folds=LOBO_FOLDS_FULL).
LOBO_FOLDS = ["locomo", "spreadsheetbench"]
LOBO_FOLDS_FULL = ["locomo", "frames", "spreadsheetbench", "dsbench"]
TRIAGE_MIN_N = 50
PRECISION_TARGET = 0.80
COVERAGE_TARGET = 0.90
LOBO_MAX_TRAIN = 2000  # subsample for speed during search; full-data check on finalists

# Triage calibration is reported as a diagnostic but excluded from the search
# objective (its calibration rule was corrected after the first v2 run and could
# not be recomputed consistently for archived candidates); the weights below sum
# to 1.0 over the optimised axes.
V2_WEIGHTS = {"reg": 0.35, "clf": 0.23, "budget": 0.18, "lobo": 0.24}
SUBSCORE_CAP = 1.5


# --------------------------------------------------------------------------- #
def _make_pipeline(spec, cat_cols, num_cols, kind):
    scale = bool(spec["features"].get("scale_num"))
    pre = E._preprocessor(cat_cols, num_cols, scale)
    if kind == "reg":
        model, family, dropped = M.make_regressor(
            spec["reg"]["model"], spec["reg"].get("params"))
    else:
        model, family, dropped = M.make_classifier(
            spec["clf"]["model"], spec["clf"].get("params"))
    return Pipeline([("pre", pre), ("m", model)]), family, dropped


def _fit_maybe_weighted(pipe, X, y, sample_weight):
    if sample_weight is None:
        pipe.fit(X, y)
        return
    try:
        pipe.fit(X, y, m__sample_weight=sample_weight)
    except TypeError:
        # model does not support sample weights (KNN/MLP/SVR): fit unweighted
        pipe.fit(X, y)


def _regression_oof_v2(df, X, cat_cols, num_cols, spec):
    """OOF regression on non-censored runs, optionally training with censored
    rows as weighted lower-bound observations. Returns metrics, diagnostics,
    OOF predictions/labels/fold ids."""
    ev = df[df["any_length"] == 0]
    Xev = X.loc[ev.index]
    y = ev["y_tokens"].values.astype(float)
    target = spec["reg"].get("target", "log1p")
    yt = E._target_transform(y, target)
    cens = spec.get("censor") or {}
    include_cens = bool(cens.get("include", False))
    cens_weight = float(cens.get("weight", 0.3))
    cen = df[df["any_length"] == 1]
    oof = np.zeros(len(ev))
    fold_ids = np.zeros(len(ev), dtype=int)
    kf = KFold(N_FOLDS, shuffle=True, random_state=RNG)
    for k, (tr, te) in enumerate(kf.split(np.arange(len(ev)))):
        Xtr = X.loc[ev.index[tr]]
        ytr = yt[tr]
        w = None
        if include_cens and len(cen) > 0:
            Xtr = pd.concat([Xtr, X.loc[cen.index]])
            ytr = np.concatenate(
                [ytr, E._target_transform(cen["y_tokens"].values.astype(float), target)])
            w = np.concatenate([np.ones(len(tr)), np.full(len(cen), cens_weight)])
        pipe, family, dropped = _make_pipeline(spec, cat_cols, num_cols, "reg")
        _fit_maybe_weighted(pipe, Xtr, ytr, w)
        oof[te] = pipe.predict(Xev.iloc[te])
        fold_ids[te] = k
    p = np.clip(E._inverse_transform(oof, target), 0, None)
    m = E._reg_metrics(y, p)
    diag = []
    tmp = pd.DataFrame({"bench": ev["bench"].values, "y": y, "p": p})
    for b, g in tmp.groupby("bench"):
        if len(g) < 15:
            continue
        diag.append({"bench": str(b), "n": int(len(g)),
                     "MAE": float(mean_absolute_error(g["y"], g["p"])),
                     "MAPE_pct": float(np.mean(np.abs(g["p"] - g["y"]) /
                                               np.maximum(g["y"], 1e-9)) * 100)})
    diag.sort(key=lambda r: r["MAE"], reverse=True)
    info = {"family": family, "dropped_params": dropped,
            "censor_include": include_cens, "censor_weight": cens_weight,
            "n_train": int(len(ev)), "n_censored_train": int(len(cen)) if include_cens else 0}
    return m, diag[:5], p, y, fold_ids, info


def _classification_oof_v2(df, X, cat_cols, num_cols, spec):
    y = df["failed"].values.astype(int)
    pipe, family, dropped = _make_pipeline(spec, cat_cols, num_cols, "clf")
    oof = np.zeros(len(df))
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=RNG)
    for tr, te in skf.split(X, y):
        p = clone(pipe)
        p.fit(X.iloc[tr], y[tr])
        oof[te] = p.predict_proba(X.iloc[te])[:, 1]
    m = E._clf_metrics(y, oof, 0.5)
    thr, f1 = E._best_f1_threshold(y, oof)
    m["f1_tuned"] = float(f1)
    m["thr_tuned"] = float(thr)
    diag = []
    tmp = pd.DataFrame({"bench": df["bench"].values, "y": y, "p": oof})
    for b, g in tmp.groupby("bench"):
        if len(g) < TRIAGE_MIN_N or g["y"].nunique() < 2:
            continue
        diag.append({"bench": str(b), "n": int(len(g)),
                     "auc": float(roc_auc_score(g["y"], g["p"])),
                     "fail_rate": float(g["y"].mean())})
    diag.sort(key=lambda r: r["auc"])
    info = {"family": family, "dropped_params": dropped, "n_train": int(len(df))}
    return m, diag[:5], oof, y, df["bench"].values, info


# --------------------------------------------------------------------------- #
def budget_metrics(y, p, fold_ids):
    """Leave-one-fold-out aggregate calibration and P90 upper bound.

    For fold k the calibration factor and residual quantile are estimated from
    the OOF predictions of the OTHER folds, then applied to fold k, so no fold
    sees its own calibration statistics.
    """
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    folds = sorted(set(int(k) for k in fold_ids))
    p_cal = np.zeros_like(p)
    p90 = np.zeros_like(p)
    for k in folds:
        mask = fold_ids != k
        factor = float(y[mask].sum() / max(1e-9, p[mask].sum()))
        resid = y[mask] - p[mask]
        q90 = float(np.quantile(resid, COVERAGE_TARGET))
        idx = fold_ids == k
        p_cal[idx] = p[idx] * factor
        p90[idx] = p[idx] * factor + max(q90, 0.0)
    agg_err = float(abs(p_cal.sum() - y.sum()) / max(1e-9, y.sum()) * 100)
    coverage = float(np.mean(y <= p90))
    under = float(np.mean(y > p90))
    score = (0.6 * max(0.0, 1.0 - agg_err / 100.0)
             + 0.4 * max(0.0, 1.0 - abs(coverage - COVERAGE_TARGET) / COVERAGE_TARGET))
    factors = [float(y[fold_ids != k].sum() / max(1e-9, p[fold_ids != k].sum()))
               for k in folds]
    return {
        "agg_err_calibrated_pct": agg_err,
        "upper_bound_coverage": coverage,
        "upper_bound_under_rate": under,
        "budget_score": float(score),
        "calib_factor_mean": float(np.mean(factors)),
    }


def triage_metrics(y, p, bench):
    """Failure triage calibrated for precision >= 0.80, globally and per benchmark."""
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    grid = np.linspace(0.02, 0.98, 97)

    def best_at_precision(yy, pp):
        best = None
        for t in grid:
            pred = (pp >= t).astype(int)
            prec = precision_score(yy, pred, zero_division=0)
            rec = recall_score(yy, pred, zero_division=0)
            if prec >= PRECISION_TARGET:
                cand = {"threshold": float(t), "precision": float(prec),
                        "recall": float(rec), "f1": float(f1_score(yy, pred, zero_division=0)),
                        "reached_target": True}
                if (best is None or cand["recall"] > best["recall"]
                        or (cand["recall"] == best["recall"]
                            and cand["threshold"] < best["threshold"])):
                    best = cand
        if best is None:
            # fallback: default threshold, flagged as not reaching the target
            best = {"threshold": 0.5,
                    "precision": float(precision_score(yy, (pp >= 0.5).astype(int), zero_division=0)),
                    "recall": float(recall_score(yy, (pp >= 0.5).astype(int), zero_division=0)),
                    "f1": float(f1_score(yy, (pp >= 0.5).astype(int), zero_division=0)),
                    "reached_target": False}
        return best

    glob = best_at_precision(y, p)
    per_bench = []
    recalls = []
    for b in sorted(set(str(x) for x in bench)):
        mask = np.array([str(x) == b for x in bench])
        yy, pp = y[mask], p[mask]
        if len(yy) < TRIAGE_MIN_N or len(set(yy)) < 2:
            continue
        auc = float(roc_auc_score(yy, pp))
        tuned = best_at_precision(yy, pp)
        per_bench.append({"bench": b, "n": int(len(yy)),
                          "fail_rate": float(yy.mean()), "auc": auc,
                          "threshold_prec80": tuned["threshold"],
                          "precision_at_thr": tuned["precision"],
                          "recall_at_prec80": tuned["recall"],
                          "reached_target": tuned["reached_target"]})
        if tuned["reached_target"]:
            recalls.append(tuned["recall"])
    return {
        "global": glob,
        "per_benchmark": per_bench,
        "mean_recall_at_prec80": float(np.mean(recalls)) if recalls else float("nan"),
        "n_benches_reaching_target": len(recalls),
        "triage_score": float(np.mean(recalls)) if recalls else 0.0,
    }


def lobo_eval(spec, df=None, folds=None):
    """Leave-one-benchmark-out transfer: regression MAPE and failure AUC when the
    held-out benchmark is never seen in training."""
    df = df if df is not None else F.load_table()
    X, cat_cols, num_cols, _ = F.build_matrix(spec)
    target = spec["reg"].get("target", "log1p")
    fold_benches = folds if folds is not None else LOBO_FOLDS
    out_folds = []
    for bench in fold_benches:
        te_mask = (df["bench"] == bench).values
        tr_mask = ~te_mask
        row = {"bench": bench, "n_test": int(te_mask.sum())}
        tr = df[tr_mask & (df["any_length"] == 0)]
        te = df[te_mask & (df["any_length"] == 0)]
        if len(tr) > 100 and len(te) >= 10:
            if len(tr) > LOBO_MAX_TRAIN:
                tr = tr.sample(n=LOBO_MAX_TRAIN, random_state=RNG)
            pipe, family, dropped = _make_pipeline(spec, cat_cols, num_cols, "reg")
            ytr = E._target_transform(tr["y_tokens"].values.astype(float), target)
            pipe.fit(X.loc[tr.index], ytr)
            pred = np.clip(E._inverse_transform(pipe.predict(X.loc[te.index]), target), 0, None)
            yte = te["y_tokens"].values.astype(float)
            row["reg_MAE"] = float(mean_absolute_error(yte, pred))
            row["reg_MAPE_pct"] = float(np.mean(np.abs(pred - yte) /
                                               np.maximum(yte, 1e-9)) * 100)
            row["reg_family"] = family
        trc = df[tr_mask]
        tec = df[te_mask]
        if len(tec) >= 20 and tec["failed"].nunique() > 1:
            if len(trc) > LOBO_MAX_TRAIN:
                frac = LOBO_MAX_TRAIN / float(len(trc))
                parts = []
                for _cls, g in trc.groupby("failed"):
                    n = max(1, int(round(g.shape[0] * frac)))
                    parts.append(g.sample(n=min(n, len(g)), random_state=RNG))
                trc = pd.concat(parts)
            pipec, family_c, dropped_c = _make_pipeline(spec, cat_cols, num_cols, "clf")
            pipec.fit(X.loc[trc.index], trc["failed"].values.astype(int))
            pp = pipec.predict_proba(X.loc[tec.index])[:, 1]
            row["clf_AUC"] = float(roc_auc_score(tec["failed"].values.astype(int), pp))
            row["clf_family"] = family_c
        out_folds.append(row)
    mapes = [f["reg_MAPE_pct"] for f in out_folds if "reg_MAPE_pct" in f]
    aucs = [f["clf_AUC"] for f in out_folds if "clf_AUC" in f]
    return {
        "folds": out_folds,
        "median_lobo_mape_pct": float(np.median(mapes)) if mapes else float("nan"),
        "median_lobo_auc": float(np.median(aucs)) if aucs else float("nan"),
        "mean_lobo_mape_pct": float(np.mean(mapes)) if mapes else float("nan"),
        "mean_lobo_auc": float(np.mean(aucs)) if aucs else float("nan"),
    }


# --------------------------------------------------------------------------- #
def evaluate_spec_v2(spec, with_lobo=True):
    """Full v2 evaluation. Returns raw metrics (no fitness; call score_v2)."""
    t0 = time.time()
    E.validate_spec(spec)
    X, cat_cols, num_cols, notes = F.build_matrix(spec)
    df = F.load_table()
    reg, reg_diag, p_reg, y_reg, fold_ids, reg_info = _regression_oof_v2(
        df, X, cat_cols, num_cols, spec)
    clf, clf_diag, p_clf, y_clf, bench, clf_info = _classification_oof_v2(
        df, X, cat_cols, num_cols, spec)
    budget = budget_metrics(y_reg, p_reg, fold_ids)
    triage = triage_metrics(y_clf, p_clf, bench)
    lobo = lobo_eval(spec, df) if with_lobo else None
    mae = float(reg["MAE"])
    auc = float(clf["roc_auc"])
    if not np.isfinite(mae) or mae <= 0:
        raise F.SpecError(f"regression MAE is not positive finite ({mae})")
    if not np.isfinite(auc) or not 0.5 <= auc <= 1.0:
        raise F.SpecError(f"failure ROC-AUC outside [0.5, 1.0] ({auc})")
    raw = {
        "mae": mae,
        "auc": auc,
        "agg_err_calibrated_pct": budget["agg_err_calibrated_pct"],
        "budget_score": budget["budget_score"],
        "budget_coverage": budget["upper_bound_coverage"],
        "triage_recall": triage["mean_recall_at_prec80"],
        "lobo_mape_pct": lobo["median_lobo_mape_pct"] if lobo else float("nan"),
        "lobo_auc": lobo["median_lobo_auc"] if lobo else float("nan"),
    }
    return {
        "spec_name": spec.get("name"),
        "regression": reg,
        "classification": clf,
        "budget": budget,
        "triage": triage,
        "lobo": lobo,
        "regression_diagnostics": reg_diag,
        "classification_diagnostics": clf_diag,
        "behavior": {
            "reg_family": reg_info["family"],
            "clf_family": clf_info["family"],
            "feature_regime": F.feature_regime(spec),
            "n_features": int(X.shape[1]),
            "feature_groups": list(spec["features"]["groups"]),
            "notes": notes,
            "censor_include": reg_info["censor_include"],
            "censor_weight": reg_info["censor_weight"],
        },
        "warnings": {"reg_dropped_params": reg_info["dropped_params"],
                     "clf_dropped_params": clf_info["dropped_params"]},
        "raw": raw,
        "runtime_s": round(time.time() - t0, 2),
        "n_folds": N_FOLDS,
    }


def compute_anchors(seed_metrics):
    """Best manual-seed value on each sub-score axis (used to normalise)."""
    def best(key, fn):
        vals = [m["raw"][key] for m in seed_metrics
                if m.get("raw") and np.isfinite(m["raw"][key])]
        return fn(vals) if vals else None
    return {
        "mae": best("mae", min),
        "auc": best("auc", max),
        "agg_err_calibrated_pct": best("agg_err_calibrated_pct", min),
        "budget_score": best("budget_score", max),
        "triage_recall": best("triage_recall", max),
        "lobo_mape_pct": best("lobo_mape_pct", min),
        "lobo_auc": best("lobo_auc", max),
    }


def _finite(v):
    try:
        return v is not None and np.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def score_v2(metrics, anchors):
    """Balanced fitness: weighted ratios to the best manual seed on each axis."""
    raw = metrics["raw"]
    out = {"sub_scores": {}, "fitness_v2": None, "fitness_v1_style": None}
    if anchors is None:
        return out
    rel = {}
    if _finite(anchors.get("mae")) and _finite(raw.get("mae")):
        rel["reg"] = anchors["mae"] / raw["mae"]
    if _finite(anchors.get("auc")) and _finite(raw.get("auc")):
        rel["clf"] = raw["auc"] / anchors["auc"]
    if _finite(anchors.get("budget_score")) and _finite(raw.get("budget_score")) and anchors["budget_score"] > 0:
        rel["budget"] = raw["budget_score"] / anchors["budget_score"]
    if _finite(anchors.get("triage_recall")) and _finite(raw.get("triage_recall")):
        rel["triage"] = raw["triage_recall"] / anchors["triage_recall"]
    lobo_terms = []
    if _finite(anchors.get("lobo_mape_pct")) and _finite(raw.get("lobo_mape_pct")):
        lobo_terms.append(anchors["lobo_mape_pct"] / raw["lobo_mape_pct"])
    if _finite(anchors.get("lobo_auc")) and _finite(raw.get("lobo_auc")):
        lobo_terms.append(raw["lobo_auc"] / anchors["lobo_auc"])
    if lobo_terms:
        rel["lobo"] = float(np.mean(lobo_terms))
    for k in rel:
        rel[k] = float(np.clip(rel[k], 0.0, SUBSCORE_CAP))
    out["sub_scores"] = rel
    total = 0.0
    weight_sum = 0.0
    for k, w in V2_WEIGHTS.items():
        if k in rel:
            total += w * rel[k]
            weight_sum += w
    if weight_sum > 0:
        out["fitness_v2"] = float(total / weight_sum)
    reg_rel = anchors["mae"] / raw["mae"] if _finite(anchors.get("mae")) and _finite(raw.get("mae")) else None
    clf_rel = raw["auc"] / anchors["auc"] if _finite(anchors.get("auc")) and _finite(raw.get("auc")) else None
    if reg_rel is not None and clf_rel is not None:
        out["fitness_v1_style"] = float(0.5 * reg_rel + 0.5 * clf_rel)
    return out


def evaluate_and_score(spec, anchors, with_lobo=True):
    metrics = evaluate_spec_v2(spec, with_lobo=with_lobo)
    scored = score_v2(metrics, anchors)
    metrics["fitness_v2"] = scored["fitness_v2"]
    metrics["fitness_v1_style"] = scored["fitness_v1_style"]
    metrics["sub_scores"] = scored["sub_scores"]
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--anchors", default=None, help="JSON anchors file")
    ap.add_argument("--no-lobo", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    spec = json.loads(open(args.spec).read())
    anchors = json.loads(open(args.anchors).read()) if args.anchors else None
    res = evaluate_and_score(spec, anchors, with_lobo=not args.no_lobo)
    out = json.dumps(res, indent=2, default=str)
    if args.out:
        open(args.out, "w").write(out + "\n")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
