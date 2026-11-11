#!/usr/bin/env python3
"""Dataset-agnostic GBDT recompute for any experiment root.

Every other `model_length*.py` script hard-codes `data/` + `results/` relative
to the current working directory and writes into `reports/`.  That is exactly
what we want here: point it at a *different* run root and the same GBDT
pipeline is applied to that dataset, e.g.

    cd runs/thinking_on_20261106
    ../../.venv/bin/python ../../tools/gbdt_recompute.py

Feature families are picked up automatically if their cache is present under
`<root>/data/` (all of them are produced by replaying the *same root's* logs):

    probe_features.jsonl       v7 sampled 16-token probe   (p_*)
    difficulty_features.jsonl  v8 self-judged difficulty   (d_*, dl_*)
    prompt_features.jsonl      v3 prompt logprob control   (lp_*)

Model (identical to v2/v6/v8 so numbers stay comparable): one
HistGradientBoostingRegressor with quantile loss (q=0.5) on log1p(y), 5-fold
shuffled KFold, seed 42.  A v6-style P(y<100) gate is trained on the same folds.

Outputs
-------
    reports/model_gbdt/metrics.csv          OOF metrics per feature set
    reports/model_gbdt/ablation.csv         paired bootstrap vs `base`
    reports/model_gbdt/gate.csv             base / v6 gate / soft mixture
    reports/model_gbdt/by_group.csv         MAE by thinking / task / outcome
    reports/model_gbdt/importance.csv       permutation importance (top-k)
    reports/model_gbdt/calibration.csv      decile calibration of P50
    reports/model_gbdt/interval.csv         P10-P90 coverage
    reports/figs_model_gbdt/*.png
    reports/gbdt_report.md
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold
from sklearn.inspection import permutation_importance

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_length as M                        # noqa: E402
import model_length_v2 as V                     # noqa: E402
import model_length_v7 as W7                    # noqa: E402
from model_length_v6 import q50, paired_boot, SHORT  # noqa: E402

warnings.filterwarnings("ignore")

RNG = 42
OUT = "reports"
DST = os.path.join(OUT, "model_gbdt")
FIGS = os.path.join(OUT, "figs_model_gbdt")
PROBE_FILE = "data/probe_features.jsonl"
DIFF_FILE = "data/difficulty_features.jsonl"
FEAT_FILE = "data/prompt_features.jsonl"
os.makedirs(DST, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

PROBE_COLS = W7.PROBE_COLS
RATE_COLS = ["d_ev", "d_entropy", "d_margin", "d_top", "d_mass", "d_n_found",
             "d_p1", "d_p2", "d_p3", "d_p4", "d_p5"]
FREE_COLS = ["d_free_mean", "d_free_std", "d_free_agree", "d_free_parse"]
DIFF_COLS = RATE_COLS + FREE_COLS
LEN_COLS = ["dl_ev", "dl_ev_log", "dl_ev_tok", "dl_mass", "dl_top",
            "dl_p1", "dl_p2", "dl_p3", "dl_p4", "dl_p5"]
LP_COLS = ["lp_mean", "lp_p10", "lp_min", "lp_std", "lp_frac_lt1",
           "lp_frac_lt3", "lp_worst10_mean", "lp_ppl", "se_tokens"]

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})
C_MAIN, C_ACC, C_OK, C_MUTED = "#2b6cb0", "#c53030", "#2f855a", "#a0aec0"
C_DIFF = "#6b46c1"


def save(fig, name):
    path = os.path.join(FIGS, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  fig ->", path)


def _coverage(df, cols):
    cols = [c for c in cols if c in df]
    if not cols:
        return 0.0
    return float(df[cols].notna().all(axis=1).mean())


# --------------------------------------------------------------------------- #
def build_frame() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Base v2/v7 frame + whatever extra feature families this root has."""
    df, funnel = M.build_dataset()
    ex = pd.DataFrame([V.extra_feats(p) for p in df["prompt"]]).astype(float)
    df = pd.concat([df.reset_index(drop=True), ex], axis=1)
    df["outcome"] = [W7.outcome_label(t) for t in df["response_text"]]

    for path, cols in ((PROBE_FILE, PROBE_COLS), (DIFF_FILE, DIFF_COLS + LEN_COLS)):
        if os.path.exists(path):
            extra = pd.read_json(path, lines=True)
            keep = [c for c in ["run_id"] + cols if c in extra]
            df = df.merge(extra[keep].drop_duplicates("run_id"),
                          on="run_id", how="left")
    if os.path.exists(FEAT_FILE):
        lp = pd.read_json(FEAT_FILE, lines=True)
        keep = ["id"] + [c for c in LP_COLS if c in lp]
        df = df.merge(lp[keep].drop_duplicates("id"), on="id", how="left")
    for c in PROBE_COLS + DIFF_COLS + LEN_COLS + LP_COLS:
        if c not in df:
            df[c] = np.nan
    return df, funnel


def oof(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """OOF predictions in token space (5-fold, HGB pinball q=0.5 on log1p y)."""
    ylog = np.log1p(df["y"].values)
    num = [c for c in cols if c not in M.CAT_COLS]
    X = df[cols].copy()
    pred = np.zeros(len(df))
    for tr, te in KFold(5, shuffle=True, random_state=RNG).split(X):
        pre = V.build_pre(num, False).fit(X.iloc[tr])
        pred[te] = q50().fit(pre.transform(X.iloc[tr]), ylog[tr]).predict(
            pre.transform(X.iloc[te]))
    return np.clip(np.expm1(pred), 0, None)


class TokReg:
    """pre-transform + log1p model, predicting in token space (for importances)."""

    def __init__(self, pre, mdl):
        self.pre, self.mdl = pre, mdl

    def fit(self, X, y=None):           # already fitted; sklearn needs the hook
        return self

    def predict(self, X):
        return np.clip(np.expm1(self.mdl.predict(self.pre.transform(X))), 0, None)


def hits(y, q):
    ratio = q / np.clip(y, 1, None)
    return ((ratio > 0.5) & (ratio < 2)).astype(float)


# --------------------------------------------------------------------------- #
def main():
    df, funnel = build_frame()
    y = df["y"].values
    ylog = np.log1p(y)
    toks = lambda z: np.clip(np.expm1(z), 0, None)   # noqa: E731

    print(funnel.to_string(index=False))
    funnel.to_csv(os.path.join(DST, "cleaning_funnel.csv"), index=False)

    base = M.CAT_COLS + V.NUM_V2
    cov = {"probe": _coverage(df, PROBE_COLS),
           "diff": _coverage(df, DIFF_COLS),
           "len": _coverage(df, LEN_COLS),
           "lp": _coverage(df, LP_COLS)}
    print(f"\n{len(df)} rows | y median {np.median(y):.0f} mean {y.mean():.0f} "
          f"| thinking {df.thinking.value_counts().to_dict()} | coverage {cov}")

    sets = {"base": base}
    if cov["probe"] > 0.5:
        sets["+probe"] = base + PROBE_COLS
    if cov["diff"] > 0.5 and cov["len"] > 0.5:
        sets["+diff+len"] = base + DIFF_COLS + LEN_COLS
        if cov["probe"] > 0.5:
            sets["full"] = base + PROBE_COLS + DIFF_COLS + LEN_COLS
    if cov["lp"] > 0.5:
        sets["+lp (control)"] = base + LP_COLS

    preds = {name: oof(df, cols) for name, cols in sets.items()}
    print("  OOF done")

    # ---------------- headline table ----------------
    res = pd.DataFrame([{"features": n, **V.point_metrics(y, q)}
                        for n, q in preds.items()]).set_index("features")
    res.round(4).to_csv(os.path.join(DST, "metrics.csv"))
    print("\n" + res.round(2).to_string())

    # keep every OOF vector: other experiments can be compared without refitting
    pd.DataFrame({"run_id": df["run_id"], "y": y,
                  **{f"pred_{k}": v for k, v in preds.items()}}
                 ).to_csv(os.path.join(DST, "oof_predictions.csv"), index=False)

    # ---------------- paired bootstrap vs base ----------------
    rows = []
    for name, q in preds.items():
        if name == "base":
            continue
        ae_a, ae_b = np.abs(y - preds["base"]), np.abs(y - q)
        d, lo, hi = paired_boot(ae_a, ae_b)
        hb, hl, hh = paired_boot(hits(y, preds["base"]), hits(y, q))
        la, lb = np.abs(np.log1p(preds["base"]) - ylog), np.abs(np.log1p(q) - ylog)
        dl, dlo, dhi = paired_boot(la, lb)
        rows.append({
            "features": name, "MAE_base": ae_a.mean(), "MAE": ae_b.mean(),
            "gain": d, "lo": lo, "hi": hi,
            "significant": "yes" if (hi < 0 or lo > 0) else "no",
            "dlogMAE": dl, "log_lo": dlo, "log_hi": dhi,
            "d_within_2x_pp": -hb * 100, "w2x_lo_pp": -hh * 100,
            "w2x_hi_pp": -hl * 100,
            "w2x_significant": "yes" if (hh < 0 or hl > 0) else "no",
        })
    # cross-check: does the extra family still pay off *on top of* probe?
    # (only superset pairs -- `gain > 0` must mean "the bigger set is better")
    for a, b in (("+probe", "full"),):
        if a in preds and b in preds:
            ae_a, ae_b = np.abs(y - preds[a]), np.abs(y - preds[b])
            d, lo, hi = paired_boot(ae_a, ae_b)
            hb, hl, hh = paired_boot(hits(y, preds[a]), hits(y, preds[b]))
            rows.append({
                "features": f"{b} vs {a}", "MAE_base": ae_a.mean(),
                "MAE": ae_b.mean(), "gain": d, "lo": lo, "hi": hi,
                "significant": "yes" if (hi < 0 or lo > 0) else "no",
                "dlogMAE": float(np.abs(np.log1p(preds[b]) - ylog).mean()
                                 - np.abs(np.log1p(preds[a]) - ylog).mean()),
                "log_lo": np.nan, "log_hi": np.nan,
                "d_within_2x_pp": -hb * 100, "w2x_lo_pp": -hh * 100,
                "w2x_hi_pp": -hl * 100,
                "w2x_significant": "yes" if (hh < 0 or hl > 0) else "no",
            })
    abl = pd.DataFrame(rows).set_index("features")
    abl.round(3).to_csv(os.path.join(DST, "ablation.csv"))
    print("\n" + abl.round(2).to_string())

    best = res["MAE"].idxmin()
    print(f"\nbest feature set: {best}")

    # ---------------- v6 gate on the same folds ----------------
    route_sets = {n: sets[n] for n in sets if n in ("base", best)}
    y2, _, _, oofd, _, p6 = W7.run_cv(df, route_sets)
    g = []
    for name in route_sets:
        for key, label in [("base", "single q50"), ("v6", "v6 gate (P(y<100))"),
                           ("v7", "v7 outcome gate"), ("soft", "v7 soft mix")]:
            g.append({"features": name, "rule": label,
                      **V.point_metrics(y2, toks(oofd[name][key]))})
    gate = pd.DataFrame(g).set_index(["features", "rule"])
    gate.round(4).to_csv(os.path.join(DST, "gate.csv"))
    print("\n" + gate.round(2).to_string())
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(y2 < SHORT, p6[best] if best in p6
                                  else p6["base"]))
    except Exception:                                # noqa: BLE001
        auc = float("nan")

    # ---------------- per-group errors ----------------
    rows = []
    for col in ("thinking", "task_type", "outcome"):
        if col not in df or df[col].nunique() < 2:
            continue
        for lvl, idx in df.groupby(col).groups.items():
            m = df.index.isin(idx)
            rows.append({
                "group": col, "level": str(lvl), "n": int(m.sum()),
                "median_y": float(np.median(y[m])),
                "MAE": float(np.abs(y[m] - preds[best][m]).mean()),
                "MAE_base": float(np.abs(y[m] - preds["base"][m]).mean()),
                "bias_pct": float((preds[best][m].mean() / y[m].mean() - 1) * 100),
                "within_2x": float(hits(y[m], preds[best][m]).mean()),
            })
    byg = pd.DataFrame(rows)
    byg.round(3).to_csv(os.path.join(DST, "by_group.csv"), index=False)
    print("\n" + byg.round(1).to_string(index=False))

    # ---------------- permutation importance (best set) ----------------
    imp_rows = []
    Xb = df[sets[best]].copy()
    num = [c for c in sets[best] if c not in M.CAT_COLS]
    for tr, te in KFold(5, shuffle=True, random_state=RNG).split(Xb):
        pre = V.build_pre(num, False).fit(Xb.iloc[tr])
        mdl = q50().fit(pre.transform(Xb.iloc[tr]), ylog[tr])
        r = permutation_importance(TokReg(pre, mdl), Xb.iloc[te], y[te],
                                   scoring="neg_mean_absolute_error",
                                   n_repeats=2, random_state=RNG, n_jobs=1)
        imp_rows.append(pd.Series(r.importances_mean, index=Xb.columns))
    imp = (pd.concat(imp_rows, axis=1).mean(axis=1).sort_values(ascending=False)
             .rename("dMAE_when_permuted").reset_index()
             .rename(columns={"index": "feature"}))
    imp.round(2).to_csv(os.path.join(DST, "importance.csv"), index=False)
    print("\ntop-12 permutation importance (delta token MAE):")
    print(imp.head(12).round(1).to_string(index=False))

    # ---------------- calibration + interval ----------------
    ok = y > 0
    dec = pd.qcut(preds[best][ok], 10, labels=False, duplicates="drop")
    cal = (pd.DataFrame({"dec": dec, "y": y[ok], "p": preds[best][ok]})
             .groupby("dec").agg(n=("y", "size"), pred=("p", "median"),
                                 actual_median=("y", "median"),
                                 actual_mean=("y", "mean")).reset_index())
    cal["ratio"] = cal.pred / cal.actual_median
    cal.round(2).to_csv(os.path.join(DST, "calibration.csv"), index=False)

    qlo = np.zeros(len(df))
    qhi = np.zeros(len(df))
    Xb2 = df[sets[best]].copy()
    for tr, te in KFold(5, shuffle=True, random_state=RNG).split(Xb2):
        pre = V.build_pre(num, False).fit(Xb2.iloc[tr])
        A = pre.transform(Xb2.iloc[tr])
        from model_length_v6 import q50 as _q50
        from sklearn.ensemble import HistGradientBoostingRegressor
        mk = lambda qq: HistGradientBoostingRegressor(          # noqa: E731
            loss="quantile", quantile=qq, max_iter=400, learning_rate=0.06,
            max_leaf_nodes=31, l2_regularization=1.0, random_state=RNG)
        qlo[te] = mk(0.10).fit(A, ylog[tr]).predict(pre.transform(Xb2.iloc[te]))
        qhi[te] = mk(0.90).fit(A, ylog[tr]).predict(pre.transform(Xb2.iloc[te]))
    lo_t, hi_t = toks(qlo), toks(qhi)
    cover = float(np.mean((y >= lo_t) & (y <= hi_t)))
    width = float(np.median(hi_t - lo_t))
    iv = pd.DataFrame([{"interval": "P10-P90", "nominal": 0.80,
                        "coverage": cover, "median_width_tok": width}])
    iv.round(3).to_csv(os.path.join(DST, "interval.csv"), index=False)

    # ---------------- figures ----------------
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    order = list(res.index)
    ax.barh(np.arange(len(order)), res.loc[order, "MAE"],
            color=[C_DIFF if n == best else C_MAIN for n in order], alpha=0.9)
    for i, n in enumerate(order):
        ax.text(res.loc[n, "MAE"] + 2, i,
                f"{res.loc[n,'MAE']:.0f} tok (w2x {res.loc[n,'within_2x']:.0%})",
                va="center", fontsize=8)
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.set_xlabel("OOF MAE (tokens)")
    ax.set_xlim(0, res["MAE"].max() * 1.35)
    ax.set_title("GBDT feature ablation on this dataset")
    save(fig, "01_ablation_mae.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), sharex=True, sharey=True)
    for ax, name in zip(axes, [n for n in ("base", best) if n in preds]):
        hb = ax.hexbin(np.log1p(y), np.log1p(preds[name]), gridsize=42,
                       cmap="Blues", mincnt=1, bins="log")
        lim = [0, np.log1p(max(y.max(), preds[name].max())) * 1.02]
        ax.plot(lim, lim, "r--", lw=1.2)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("log1p(actual)")
        ax.set_title(f"{name} (MAE {np.abs(y - preds[name]).mean():.0f})")
        ax.set_ylabel("log1p(predicted)")
    fig.colorbar(hb, ax=list(axes), label="count (log)")
    save(fig, "02_pred_vs_actual.png")

    tk = byg[byg.group == "task_type"].sort_values("MAE")
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.barh(tk.level, tk.MAE, color=C_MAIN, alpha=0.9)
    for i, (_, r) in enumerate(tk.iterrows()):
        ax.text(r.MAE + 3, i, f"{r.MAE:.0f} (n={r.n})", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("OOF MAE (tokens)")
    ax.set_xlim(0, tk.MAE.max() * 1.3)
    ax.set_title(f"error by task — best set `{best}`")
    save(fig, "03_mae_by_task.png")

    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.barh(top.feature, top.dMAE_when_permuted, color=C_DIFF, alpha=0.9)
    ax.set_xlabel("Δ MAE when the column is permuted (tokens)")
    ax.set_title(f"permutation importance — `{best}`")
    save(fig, "04_importance.png")

    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ax.plot(cal.actual_median, cal.pred, "o-", color=C_MAIN, label="predicted P50")
    lim = [1, max(cal.actual_median.max(), cal.pred.max()) * 1.1]
    ax.plot(lim, lim, "r--", lw=1.1, label="perfect")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("actual median tokens (decile)")
    ax.set_ylabel("predicted median")
    ax.set_title(f"P50 calibration (P10-P90 covers {cover:.1%} of runs, "
                 f"nominal 80%)")
    ax.legend(fontsize=8)
    save(fig, "05_calibration.png")

    # ---------------- report ----------------
    think = df["thinking"].value_counts().to_dict()
    abl_md = abl.copy()
    for c in ("log_lo", "log_hi"):
        abl_md[c] = abl_md[c].map(lambda v: "-" if pd.isna(v) else round(v, 3))
    fam_note = ""
    if "+diff+len" in abl.index:
        r = abl.loc["+diff+len"]
        fam_note = (f"难度/长度自评族（`+diff+len`）单独加相对 `base` 为 "
                    f"{r.gain:+.2f} tok（CI [{r.lo:+.2f}, {r.hi:+.2f}]，"
                    f"{'显著' if r.significant == 'yes' else '不显著'}）；")
    if "full vs +probe" in abl.index:
        r2 = abl.loc["full vs +probe"]
        fam_note += (f"在已有 probe 的基础上再叠加难度/长度自评为 "
                     f"{r2.gain:+.2f} tok（CI [{r2.lo:+.2f}, {r2.hi:+.2f}]，"
                     f"{'显著' if r2.significant == 'yes' else '不显著'}）。")
    L = [
        "# 本数据集上的 GBDT 重算", "",
        "由 `tools/gbdt_recompute.py` 自动生成；数据来自当前目录下的 "
        "`data/prompts*.jsonl` + `results/*.jsonl`。", "",
        "## 1. 数据", "",
        f"- 清洗后 **{len(df)}** 行（漏斗见 `model_gbdt/cleaning_funnel.csv`）",
        f"- thinking 分布：{think}",
        f"- 输出长度：中位数 {np.median(y):.0f} tok，均值 {y.mean():.0f} tok，"
        f"{np.mean(y < SHORT):.1%} 行 < {SHORT:.0f} tok",
        f"- 特征族覆盖率：probe {cov['probe']:.1%}，difficulty {cov['diff']:.1%}，"
        f"graded-len {cov['len']:.1%}，prompt-logprob {cov['lp']:.1%}",
        "",
        "## 2. 模型", "",
        "`HistGradientBoostingRegressor(loss=\"quantile\", quantile=0.5)` 拟合 "
        "`log1p(y)`，5 折乱序 KFold（seed 42），指标在原始 token 尺度上计算。"
        "与其他版本（v2/v6/v8）使用同一套划分，可直接对比。", "",
        "| 特征集 | MAE | MedAE | logMAE | ±2 倍 | R²(log) | Spearman |",
        "|---|---|---|---|---|---|---|",
    ]
    for n, r in res.iterrows():
        L.append(f"| `{n}` | {r.MAE:.1f} | {r.MedAE:.1f} | {r.logMAE:.3f} | "
                 f"{r.within_2x:.1%} | {r.R2_log:.3f} | {r.Spearman:.3f} |")
    L += ["", "### 配对 bootstrap（gain > 0 表示更好）", "",
          abl_md.round(3).to_markdown(), "",
          "## 3. 门控 / 两段式模型", "",
          f"v6 的 `P(y<{SHORT:.0f})` 门控 AUC = **{auc:.3f}**（在同一折上训练）。", "",
          gate.round(2).to_markdown(), "",
          "## 4. 分组成员误差", "",
          byg.round(1).to_markdown(index=False), "",
          "## 5. 特征重要性（best set 整列打乱后的 ΔMAE）", "",
          imp.head(15).round(1).to_markdown(index=False), "",
          "## 6. 校准与区间", "",
          f"- P10-P90 实际覆盖率 **{cover:.1%}**（名义 80%），"
          f"区间中位宽度 {width:.0f} tok → "
          f"{'偏窄，需要 CQR 校准' if cover < 0.75 else '基本可用'}",
          f"- 十分位校准表见 `model_gbdt/calibration.csv`（pred/actual 中位比 "
          f"{cal.ratio.median():.2f}x）", "",
          f"## 7. 结论", "",
          f"本数据集最优特征集为 `{best}`：MAE **{res.loc[best,'MAE']:.1f}** tok，"
          f"±2 倍 **{res.loc[best,'within_2x']:.1%}**，logMAE "
          f"{res.loc[best,'logMAE']:.3f}，Spearman "
          f"{res.loc[best,'Spearman']:.3f}；门控后最好成绩为 "
          f"{gate['MAE'].min():.1f} tok。", "", fam_note, "",
          "逐行 OOF 预测已存为 `model_gbdt/oof_predictions.csv`，"
          "其他实验可直接复用这套划分做配对比较。", "",
          "图表：`figs_model_gbdt/*.png`；明细：`model_gbdt/*.csv`。", "",
    ]
    with open(os.path.join(OUT, "gbdt_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    summary = {
        "rows": int(len(df)),
        "best_set": best,
        "metrics": res.round(4).to_dict(orient="index"),
        "gate_best_mae": float(gate["MAE"].min()),
        "gate_auc": auc,
        "interval_coverage": cover,
    }
    with open(os.path.join(DST, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n-> {OUT}/gbdt_report.md")


if __name__ == "__main__":
    main()
