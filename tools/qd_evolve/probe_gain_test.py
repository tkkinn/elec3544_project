#!/usr/bin/env python3
"""Quick ablation: do pre-run LLM probe features (difficulty / sampled-probe /
self-estimate) improve the v1-best manual design?

Not part of the harness; used to decide whether to add these feature groups to
the evolvable search space (v3). Reuses the evaluator helpers and the v1-best
SPEC from reports/qd_evolution/run1/best_spec.json.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from . import evaluator as E
from . import features as F
from . import models as M

RNG = 42
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

PROBE_COLS = ["p_tool_rate", "p_think_rate", "p_tokens_to_close", "p_n_ok"]
DIFF_COLS = ["d_p1", "d_p2", "d_p3", "d_p4", "d_p5", "d_ev", "d_entropy",
             "d_top", "d_margin", "d_mass", "d_n_found",
             "dl_p1", "dl_p2", "dl_p3", "dl_p4", "dl_p5", "dl_ev",
             "dl_entropy", "dl_top", "dl_margin", "dl_mass", "dl_n_found",
             "dl_ev_log", "dl_ev_tok", "d_free_mean", "d_free_std",
             "d_free_agree", "d_free_parse"]
SELF_COLS = ["se_tokens"]


def load_extra(df):
    probe = pd.read_json(f"{ROOT}/data/probe_features.jsonl", lines=True)
    diff = pd.read_json(f"{ROOT}/data/difficulty_features.jsonl", lines=True)
    selfest = pd.read_json(f"{ROOT}/data/prompt_features.jsonl", lines=True)
    for c in PROBE_COLS:
        if c not in probe:
            probe[c] = np.nan
    for c in DIFF_COLS:
        if c not in diff:
            diff[c] = np.nan
    for c in SELF_COLS:
        if c not in selfest:
            selfest[c] = np.nan
    pm = dict(zip(probe["run_id"], probe[PROBE_COLS].itertuples(index=False)))
    dm = dict(zip(diff["run_id"], diff[DIFF_COLS].itertuples(index=False)))
    sm = dict(zip(selfest["id"], selfest[SELF_COLS].itertuples(index=False)))
    n = len(df)
    out = {}
    for c in PROBE_COLS:
        out[c] = np.full(n, np.nan)
    for c in DIFF_COLS:
        out[c] = np.full(n, np.nan)
    for c in SELF_COLS:
        out[c] = np.full(n, np.nan)
    for i, rid in enumerate(df["run_id"].values):
        if rid in pm:
            for j, c in enumerate(PROBE_COLS):
                out[c][i] = float(pm[rid][j])
        if rid in dm:
            for j, c in enumerate(DIFF_COLS):
                out[c][i] = float(dm[rid][j])
    for i, rid in enumerate(df["run_id"].values):
        if rid in sm:
            out[SELF_COLS[0]][i] = float(sm[rid][0])
    X = pd.DataFrame(out, index=df.index)
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)
    X["se_log"] = np.log1p(X["se_tokens"].clip(lower=0))
    X["p_tokens_log"] = np.log1p(X["p_tokens_to_close"].clip(lower=0))
    return X


def run_variant(spec, df, extra, X_base, cat_cols, num_cols, extra_cols, with_lobo=True):
    t0 = time.time()
    X = X_base.copy()
    nums = list(num_cols)
    for c in extra_cols:
        X[c] = extra[c].values
        nums.append(c)
    ev = df[df["any_length"] == 0]
    y = ev["y_tokens"].values.astype(float)
    yt = E._target_transform(y, "log1p")
    oof = np.zeros(len(ev))
    kf = KFold(5, shuffle=True, random_state=RNG)
    for tr, te in kf.split(np.arange(len(ev))):
        pipe, fam, dropped = _pipe(spec, cat_cols, nums, "reg")
        pipe.fit(X.loc[ev.index[tr]], yt[tr])
        oof[te] = pipe.predict(X.loc[ev.index[te]])
    p = np.clip(E._inverse_transform(oof, "log1p"), 0, None)
    mae = float(mean_absolute_error(y, p))
    mapE = float(np.mean(np.abs(p - y) / np.maximum(y, 1e-9)) * 100)
    # classification
    yc = df["failed"].values.astype(int)
    oofc = np.zeros(len(df))
    skf = StratifiedKFold(5, shuffle=True, random_state=RNG)
    for tr, te in skf.split(X, yc):
        pipec, famc, droppedc = _pipe(spec, cat_cols, nums, "clf")
        pipec.fit(X.iloc[tr], yc[tr])
        oofc[te] = pipec.predict_proba(X.iloc[te])[:, 1]
    auc = float(roc_auc_score(yc, oofc))
    lobo = None
    if with_lobo:
        lobo = {}
        for bench in ["locomo", "spreadsheetbench"]:
            te_mask = (df["bench"] == bench).values
            tr = df[~te_mask & (df["any_length"] == 0)]
            te = df[te_mask & (df["any_length"] == 0)]
            if len(tr) > 2000:
                tr = tr.sample(n=2000, random_state=RNG)
            pipe, _, _ = _pipe(spec, cat_cols, nums, "reg")
            pipe.fit(X.loc[tr.index], E._target_transform(tr["y_tokens"].values.astype(float), "log1p"))
            pred = np.clip(E._inverse_transform(pipe.predict(X.loc[te.index]), "log1p"), 0, None)
            yte = te["y_tokens"].values.astype(float)
            lobo[bench + "_mape"] = float(np.mean(np.abs(pred - yte) / np.maximum(yte, 1e-9)) * 100)
            trc = df[~te_mask]
            tec = df[te_mask]
            if len(trc) > 2000:
                frac = 2000.0 / len(trc)
                parts = []
                for _cls, g in trc.groupby("failed"):
                    parts.append(g.sample(n=max(1, int(round(len(g) * frac))), random_state=RNG))
                trc = pd.concat(parts)
            pipec, _, _ = _pipe(spec, cat_cols, nums, "clf")
            pipec.fit(X.loc[trc.index], trc["failed"].values.astype(int))
            pp = pipec.predict_proba(X.loc[tec.index])[:, 1]
            lobo[bench + "_auc"] = float(roc_auc_score(tec["failed"].values.astype(int), pp))
    return {"mae": mae, "mape": mapE, "auc": auc, "lobo": lobo,
            "runtime_s": round(time.time() - t0, 1), "n_extra": len(extra_cols)}


def _pipe(spec, cat_cols, num_cols, kind):
    scale = bool(spec["features"].get("scale_num"))
    pre = E._preprocessor(cat_cols, num_cols, scale)
    if kind == "reg":
        model, family, dropped = M.make_regressor(
            spec["reg"]["model"], spec["reg"].get("params"))
    else:
        model, family, dropped = M.make_classifier(
            spec["clf"]["model"], spec["clf"].get("params"))
    return Pipeline([("pre", pre), ("m", model)]), family, dropped


def main():
    spec = json.load(open(f"{ROOT}/reports/qd_evolution/run1/best_spec.json"))["spec"]
    df = F.load_table()
    X_base, cat_cols, num_cols, notes = F.build_matrix(spec)
    extra = load_extra(df)
    variants = {
        "base_v1best": [],
        "base+probe": ["p_tool_rate", "p_think_rate", "p_tokens_log", "p_n_ok"],
        "base+selfest": ["se_tokens", "se_log"],
        "base+diff": DIFF_COLS,
        "base+diff+selfest": DIFF_COLS + ["se_tokens", "se_log"],
        "base+all": DIFF_COLS + ["se_tokens", "se_log", "p_tool_rate",
                                 "p_think_rate", "p_tokens_log", "p_n_ok"],
    }
    out = {}
    for name, cols in variants.items():
        print(f"=== {name} ({len(cols)} extra cols) ===", flush=True)
        r = run_variant(spec, df, extra, X_base, cat_cols, num_cols, cols)
        print(json.dumps(r, indent=1), flush=True)
        out[name] = r
    json.dump(out, open(f"{ROOT}/reports/qd_evolution/v2/probe_gain_test.json", "w"), indent=2)
    print("wrote reports/qd_evolution/v2/probe_gain_test.json")


if __name__ == "__main__":
    sys.exit(main())
