#!/usr/bin/env python3
"""Evaluator for QD-Evolve modeling candidates.

A candidate SPEC describes a full pre-run modeling pipeline:
  features  -> which pre-run feature groups / TF-IDF / embedding components /
               candidate-written expressions to use
  reg       -> regression model, hyper-parameters, target transform
  clf       -> failure-classification model, hyper-parameters, calibration

The evaluator runs a fixed 5-fold out-of-fold protocol and returns the metrics
that drive the quality-diversity search:
  * regression MAE (tokens) on the 5,442 non-censored runs,
  * failure ROC-AUC on all 5,692 runs,
  * aggregate-workload error, MAPE, PR-AUC, Brier, tuned-threshold F1,
  * fitness = 0.5 * (1265.49 / MAE) + 0.5 * (AUC / 0.8636),
    i.e. 1.0 == the naive per-task-type-median cost baseline on the regression
    half and the best manual (iteration-2/4) classifier on the failure half.

CLI:
  python evaluator.py --spec spec.json [--out metrics.json] [--quick]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             brier_score_loss, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import features as F
from . import models as M

RNG = 42
N_FOLDS = 5
# Anchors measured under THIS evaluator protocol (see baselines.md):
#   per-task-type median OOF MAE = 1265.49 tokens
#   best manual failure classifier OOF ROC-AUC = 0.8636 (iteration 2/4 HGB)
BASELINE_MAE = 1265.49
BEST_MANUAL_AUC = 0.8636

warnings.filterwarnings("ignore")


def validate_spec(spec):
    """Full structural validation; raises SpecError/ModelError with a message
    that can be fed straight to the repair loop."""
    if not isinstance(spec, dict):
        raise F.SpecError("SPEC must be a Python dict")
    allowed = {"name", "rationale", "features", "reg", "clf", "notes", "censor"}
    unknown = [k for k in spec if k not in allowed]
    if unknown:
        raise F.SpecError(f"unknown top-level keys {unknown}; allowed {sorted(allowed)}")
    name = spec.get("name", "candidate")
    if not isinstance(name, str) or not name.strip():
        raise F.SpecError("name must be a non-empty string")
    if len(name) > 80:
        raise F.SpecError("name must be <= 80 characters")
    if "features" not in spec:
        raise F.SpecError("SPEC is missing the 'features' object")
    F.validate_features(spec["features"])
    M.validate_model_spec(spec)
    censor = spec.get("censor")
    if censor is not None:
        if not isinstance(censor, dict):
            raise F.SpecError("censor must be an object")
        unknown = [k for k in censor if k not in ("include", "weight")]
        if unknown:
            raise F.SpecError(f"unknown censor keys {unknown}; allowed include, weight")
        if not isinstance(censor.get("include", False), bool):
            raise F.SpecError("censor.include must be a boolean")
        w = float(censor.get("weight", 0.3))
        if not 0.05 <= w <= 1.0:
            raise F.SpecError("censor.weight must be in [0.05, 1.0]")
    return spec


def _target_transform(y, target):
    y = np.asarray(y, float)
    if target == "log1p":
        return np.log1p(np.clip(y, 0, None))
    if target == "sqrt":
        return np.sqrt(np.clip(y, 0, None))
    if target == "log10":
        return np.log10(np.clip(y, 0, None) + 1.0)
    if target == "raw":
        return y
    raise F.SpecError(f"unknown target transform {target!r}")


def _inverse_transform(p, target):
    p = np.asarray(p, float)
    if target == "log1p":
        return np.expm1(np.clip(p, -20, 20))
    if target == "sqrt":
        return np.square(np.clip(p, 0, 1e6))
    if target == "log10":
        return np.power(10.0, np.clip(p, -6, 6)) - 1.0
    if target == "raw":
        return p
    raise F.SpecError(f"unknown target transform {target!r}")


def _preprocessor(cat_cols, num_cols, scale):
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                              min_frequency=10), cat_cols),
        ("num", Pipeline(num_steps), num_cols),
    ], remainder="drop", verbose_feature_names_out=False)


def _reg_metrics(y, p):
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 0, None)
    nz = y > 0
    mape = float(np.mean(np.abs(p[nz] - y[nz]) / np.maximum(y[nz], 1e-9)) * 100)
    medape = float(np.median(np.abs(p[nz] - y[nz]) / np.maximum(y[nz], 1e-9)) * 100)
    return {
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": float(r2_score(y, p)),
        "MAPE_pct": mape,
        "MedAPE_pct": medape,
        "agg_ratio": float(p.sum() / max(1e-9, y.sum())),
        "agg_err_pct": float(abs(p.sum() - y.sum()) / max(1e-9, y.sum()) * 100),
    }


def _clf_metrics(y, p, thr=0.5):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    pred = (p >= thr).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if len(set(y)) > 1 else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "thr": float(thr),
    }


def _best_f1_threshold(y, p):
    best, thr = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 91):
        f = f1_score(y, (p >= t).astype(int), zero_division=0)
        if f > best:
            best, thr = f, float(t)
    return thr, best


def _regression_oof(df, X, cat_cols, num_cols, spec, n_folds):
    d = df[df["any_length"] == 0]
    Xr = X.loc[d.index]
    y = d["y_tokens"].values.astype(float)
    reg = spec["reg"]
    target = reg.get("target", "log1p")
    model, family, dropped = M.make_regressor(reg["model"], reg.get("params"))
    pre = _preprocessor(cat_cols, num_cols, bool(spec["features"].get("scale_num")))
    yt = _target_transform(y, target)
    oof = np.zeros(len(d))
    fold_ids = np.zeros(len(d), dtype=int)
    kf = KFold(n_folds, shuffle=True, random_state=RNG)
    for k, (tr, te) in enumerate(kf.split(Xr)):
        pipe = Pipeline([("pre", clone(pre)), ("m", clone(model))])
        pipe.fit(Xr.iloc[tr], yt[tr])
        oof[te] = pipe.predict(Xr.iloc[te])
        fold_ids[te] = k
    p = np.clip(_inverse_transform(oof, target), 0, None)
    m = _reg_metrics(y, p)
    # aggregate workload calibration: global factor fitted on the OOF preds
    # (documented as a workload-level adjustment; MAE uses raw predictions)
    factor = float(y.sum() / max(1e-9, p.sum()))
    mc = _reg_metrics(y, p * factor)
    m["agg_calib_factor"] = factor
    m["agg_calib_MAE"] = mc["MAE"]
    m["agg_calib_err_pct"] = mc["agg_err_pct"]
    # diagnostics: worst benchmarks by MAE
    diag = []
    tmp = pd.DataFrame({"bench": d["bench"].values, "y": y, "p": p})
    for b, g in tmp.groupby("bench"):
        if len(g) < 15:
            continue
        diag.append({"bench": str(b), "n": int(len(g)),
                     "MAE": float(mean_absolute_error(g["y"], g["p"])),
                     "MAPE_pct": float(np.mean(np.abs(g["p"] - g["y"]) /
                                               np.maximum(g["y"], 1e-9)) * 100)})
    diag.sort(key=lambda r: r["MAE"], reverse=True)
    return m, diag[:5], {"family": family, "dropped_params": dropped,
                         "n_train": int(len(d))}


def _classification_oof(df, X, cat_cols, num_cols, spec, n_folds):
    y = df["failed"].values.astype(int)
    clf = spec["clf"]
    model, family, dropped = M.make_classifier(clf["model"], clf.get("params"))
    pre = _preprocessor(cat_cols, num_cols, bool(spec["features"].get("scale_num")))
    oof = np.zeros(len(df))
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=RNG)
    for tr, te in skf.split(X, y):
        pipe = Pipeline([("pre", clone(pre)), ("m", clone(model))])
        pipe.fit(X.iloc[tr], y[tr])
        oof[te] = pipe.predict_proba(X.iloc[te])[:, 1]
    m = _clf_metrics(y, oof, 0.5)
    thr, f1 = _best_f1_threshold(y, oof)
    m["f1_tuned"] = float(f1)
    m["thr_tuned"] = float(thr)
    calib = clf.get("calibrate", "none")
    if calib == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip")
        p_cal = iso.fit_transform(oof, y)
        mc = _clf_metrics(y, p_cal, thr)
        m["brier_calibrated"] = mc["brier"]
        m["f1_tuned_calibrated"] = float(f1_score(y, (p_cal >= thr).astype(int),
                                                  zero_division=0))
    diag = []
    tmp = pd.DataFrame({"bench": df["bench"].values, "y": y, "p": oof})
    for b, g in tmp.groupby("bench"):
        if len(g) < 50 or g["y"].nunique() < 2:
            continue
        diag.append({"bench": str(b), "n": int(len(g)),
                     "auc": float(roc_auc_score(g["y"], g["p"])),
                     "fail_rate": float(g["y"].mean())})
    diag.sort(key=lambda r: r["auc"])
    return m, diag[:5], {"family": family, "dropped_params": dropped,
                         "n_train": int(len(df))}


def evaluate_spec(spec, quick=False):
    """Evaluate one candidate SPEC. Returns a JSON-safe metrics dict."""
    t0 = time.time()
    validate_spec(spec)
    X, cat_cols, num_cols, notes = F.build_matrix(spec)
    df = F.load_table()
    n_folds = 2 if quick else N_FOLDS
    reg, reg_diag, reg_info = _regression_oof(df, X, cat_cols, num_cols, spec, n_folds)
    clf, clf_diag, clf_info = _classification_oof(df, X, cat_cols, num_cols, spec, n_folds)
    mae = float(reg["MAE"])
    auc = float(clf["roc_auc"])
    if not np.isfinite(mae) or mae <= 0:
        raise F.SpecError(f"regression MAE is not a positive finite number ({mae})")
    if not np.isfinite(auc) or not 0.5 <= auc <= 1.0:
        raise F.SpecError(f"failure ROC-AUC is not in [0.5, 1.0] ({auc})")
    reg_rel = BASELINE_MAE / max(mae, 1e-9)
    clf_rel = auc / BEST_MANUAL_AUC
    fitness = 0.5 * reg_rel + 0.5 * clf_rel
    return {
        "spec_name": spec.get("name"),
        "fitness": float(fitness),
        "reg_rel": float(reg_rel),
        "clf_rel": float(clf_rel),
        "regression": reg,
        "classification": clf,
        "regression_diagnostics": reg_diag,
        "classification_diagnostics": clf_diag,
        "behavior": {
            "reg_family": reg_info["family"],
            "clf_family": clf_info["family"],
            "feature_regime": F.feature_regime(spec),
            "n_features": int(X.shape[1]),
            "feature_groups": list(spec["features"]["groups"]),
            "notes": notes,
        },
        "warnings": {
            "reg_dropped_params": reg_info["dropped_params"],
            "clf_dropped_params": clf_info["dropped_params"],
        },
        "runtime_s": round(time.time() - t0, 2),
        "n_folds": n_folds,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="candidate SPEC JSON file")
    ap.add_argument("--out", default=None, help="write metrics JSON here")
    ap.add_argument("--quick", action="store_true", help="2 folds (debug only)")
    args = ap.parse_args(argv)
    with open(args.spec) as fh:
        spec = json.load(fh)
    try:
        res = evaluate_spec(spec, quick=args.quick)
    except (F.SpecError, M.ModelError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    out = json.dumps(res, indent=2)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(out + "\n")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
