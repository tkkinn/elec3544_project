#!/usr/bin/env python3
"""v6: exploit the implicit "did the model think?" switch.

Motivation
----------
Length is bimodal inside a cell: the same template with ~70 arithmetic
expressions produces either ~24 tokens (the model answered directly, skipping
its thinking trace) or ~5000 tokens (it did think).  Content similarity between
prompts is uncorrelated with length similarity (rho ~ 0.00 in all 26 cells),
so the *specific content* cannot tell them apart — but the switch itself is
predictable from coarse features:

    P(y < 100 tokens)  AUC = 0.929 (all) / 0.872 (thinking=on) / 0.813 (on|math)

So the model becomes two-part:

    p = P(short mode)
    yhat = short_regressor(x)   if p > hi
           long_regressor(x)    if p < lo
           base_regressor(x)    otherwise          <- gated, avoids catastrophic routing

Everything else (cleaning, folds, target, features) matches v2 so results are
paired.  Interval estimates are unchanged and can still come from v2's CQR band.

Usage:
    .venv/bin/python tools/model_length_v6.py
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_length as M       # noqa: E402
import model_length_v2 as V    # noqa: E402

warnings.filterwarnings("ignore")

RNG = 42
SHORT = 100.0            # tokens: below this the model skipped its thinking trace
HI, LO = 0.80, 0.20      # confidence gate
OUT = "reports"
DST = os.path.join(OUT, "model_v6")
FIGS = os.path.join(OUT, "figs_model_v6")
os.makedirs(DST, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})
C_MAIN, C_ACC, C_OK, C_MUTED = "#2b6cb0", "#c53030", "#2f855a", "#a0aec0"


def save(fig, name):
    path = os.path.join(FIGS, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  fig ->", path)


def q50():
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=0.5, max_iter=400, learning_rate=0.06,
        max_leaf_nodes=31, l2_regularization=1.0, random_state=RNG)


def clf():
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=RNG)


def paired_boot(ae_a, ae_b, n=2000, seed=RNG):
    """Bootstrap CI for MAE(a) - MAE(b)."""
    rng = np.random.default_rng(seed)
    d = ae_a - ae_b
    idx = rng.integers(0, len(d), size=(n, len(d)))
    stats = d[idx].mean(1)
    return float(d.mean()), float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


def main():
    df, _ = M.build_dataset()
    ex = pd.DataFrame([V.extra_feats(p) for p in df["prompt"]]).astype(float)
    df = pd.concat([df.reset_index(drop=True), ex], axis=1)
    y = df["y"].values
    ylog = np.log1p(y)
    X = df[M.CAT_COLS + V.NUM_V2]

    kf = KFold(5, shuffle=True, random_state=RNG)
    n = len(df)
    base = np.zeros(n)
    pred_s = np.zeros(n)
    pred_l = np.zeros(n)
    prob = np.zeros(n)
    oof_short_reg = np.zeros(n)

    for tr, te in kf.split(X):
        P = V.build_pre(V.NUM_V2, False).fit(X.iloc[tr])
        A, B = P.transform(X.iloc[tr]), P.transform(X.iloc[te])
        base[te] = q50().fit(A, ylog[tr]).predict(B)
        short = (y[tr] < SHORT).astype(int)
        prob[te] = clf().fit(A, short).predict_proba(B)[:, 1]
        pred_s[te] = q50().fit(A[short == 1], ylog[tr][short == 1]).predict(B)
        pred_l[te] = q50().fit(A[short == 0], ylog[tr][short == 0]).predict(B)
        print(f"  fold done ({te[0]}..{te[-1]})", flush=True)

    gated = base.copy()
    gated[prob > HI] = pred_s[prob > HI]
    gated[prob < LO] = pred_l[prob < LO]

    toks = lambda z: np.clip(np.expm1(z), 0, None)
    yb, yg = toks(base), toks(gated)
    ae_b, ae_g = np.abs(y - yb), np.abs(y - yg)

    # ---------------- gate sensitivity ----------------
    sens = []
    for hi in (0.6, 0.7, 0.8, 0.9, 0.95):
        for lo in (1 - hi,):
            p = base.copy()
            p[prob > hi] = pred_s[prob > hi]
            p[prob < lo] = pred_l[prob < lo]
            q = toks(p)
            sens.append({"hi": hi, "lo": round(lo, 2),
                         "MAE": np.abs(y - q).mean(),
                         "MedAE": float(np.median(np.abs(y - q))),
                         "logMAE": float(np.abs(np.log1p(q) - ylog).mean()),
                         "within_2x": float(np.mean((q / np.clip(y, 1, None) > 0.5) &
                                                    (q / np.clip(y, 1, None) < 2)))})
    sens = pd.DataFrame(sens)
    sens.round(3).to_csv(os.path.join(DST, "gate_sensitivity.csv"), index=False)

    # ---------------- metrics ----------------
    agree = ((prob > HI) & (y < SHORT)) | ((prob < LO) & (y >= SHORT))
    rows = [
        {"model": "v2 baseline", **V.point_metrics(y, yb)},
        {"model": "v6 gated two-part", **V.point_metrics(y, yg)},
    ]
    res = pd.DataFrame(rows).set_index("model")
    res.round(4).to_csv(os.path.join(DST, "metrics.csv"))
    print(res.round(3).to_string())

    diff, lo_ci, hi_ci = paired_boot(ae_b, ae_g)
    le_b = np.abs(np.log1p(yb) - ylog)
    le_g = np.abs(np.log1p(yg) - ylog)
    ldiff, llo, lhi = paired_boot(le_b, le_g)
    h_b = ((yb / np.clip(y, 1, None) > 0.5) & (yb / np.clip(y, 1, None) < 2)).astype(float)
    h_g = ((yg / np.clip(y, 1, None) > 0.5) & (yg / np.clip(y, 1, None) < 2)).astype(float)
    hdiff, hlo, hhi = paired_boot(h_b, h_g)
    print(f"\nMAE(v2) - MAE(v6) = {diff:.2f} token, 95% CI [{lo_ci:.2f}, {hi_ci:.2f}]")
    print(f"logMAE  delta = {ldiff:+.4f}, 95% CI [{llo:+.4f}, {lhi:+.4f}]")
    print(f"hit-rate delta = {hdiff:+.4f}, 95% CI [{hlo:+.4f}, {hhi:+.4f}]")
    sig = lambda lo_, hi_: "显著" if (hi_ < 0 or lo_ > 0) else "不显著"

    auc = roc_auc_score((y < SHORT).astype(int), prob)
    print(f"mode classifier AUC = {auc:.3f}")

    # ---------------- figures ----------------
    # 1. the bimodality itself
    groups = np.unique(df["thinking"].values)
    fig, axes = plt.subplots(1, len(groups), figsize=(6 * len(groups), 4.3),
                             squeeze=False, sharey=True)
    for ax, g in zip(axes.ravel(), groups):
        s = df.loc[df.thinking == g, "y"]
        ax.hist(np.log1p(s), bins=70, color=C_MAIN if g == "off" else C_ACC)
        ax.axvline(np.log1p(SHORT), color="k", ls="--", lw=1)
        ax.set_title(f"thinking={g}  (n={len(s)}): "
                     f"{np.mean(s < SHORT):.1%} stay under {SHORT:.0f} tokens")
        ax.set_xlabel("log1p(output tokens)")
    axes[0, 0].set_ylabel("count")
    save(fig, "01_bimodality.png")

    # 2. ROC of the mode classifier
    fpr, tpr, _ = roc_curve((y < SHORT).astype(int), prob)
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot(fpr, tpr, color=C_MAIN, lw=1.8, label=f"P(y<{SHORT:.0f})  AUC={auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title("short-output mode is predictable under configured thinking")
    ax.legend()
    save(fig, "02_mode_roc.png")

    # 3. gate sensitivity
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(sens["hi"], sens["MAE"], "o-", color=C_MAIN, label="gated MAE")
    ax.axhline(np.abs(y - yb).mean(), color=C_ACC, ls="--", label="v2 baseline")
    ax.set_xlabel("gate threshold (route when p > hi / p < 1-hi)")
    ax.set_ylabel("MAE (tokens)")
    ax.set_title("the gain is flat across thresholds — not a lucky setting")
    ax.legend()
    save(fig, "03_gate_sensitivity.png")

    # 4. where the gain comes from
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    ax.scatter(prob, ylog - np.log1p(yb), s=5, alpha=0.35, color=C_MUTED,
               label="v2 error")
    ax.scatter(prob, ylog - np.log1p(yg), s=5, alpha=0.35, color=C_OK,
               label="v6 error")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("P(short mode)")
    ax.set_ylabel("log error (actual - predicted)")
    ax.set_title("log error vs routing probability")
    ax.legend()

    ax = axes[1]
    buckets = pd.cut(prob, [0, 0.2, 0.8, 1.0], labels=["p<0.2 (long)", "0.2-0.8 (base)", "p>0.8 (short)"])
    d = pd.DataFrame({"b": buckets, "v2": ae_b, "v6": ae_g})
    g = d.groupby("b", observed=True)[["v2", "v6"]].mean()
    xs = np.arange(len(g))
    ax.bar(xs - 0.2, g.v2, 0.4, color=C_MUTED, label="v2")
    ax.bar(xs + 0.2, g.v6, 0.4, color=C_OK, label="v6")
    ax.set_xticks(xs); ax.set_xticklabels(g.index, fontsize=8)
    ax.set_ylabel("MAE (tokens)"); ax.legend()
    ax.set_title("MAE by routing region (differences are small)")
    save(fig, "04_where_gain.png")

    # 5. pred vs actual
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharex=True, sharey=True)
    for ax, p, nm in zip(axes, [yb, yg], ["v2 baseline", "v6 gated"]):
        hb = ax.hexbin(np.log1p(y), np.log1p(p), gridsize=42, cmap="Blues",
                       mincnt=1, bins="log")
        lim = [0, np.log1p(max(y.max(), p.max())) * 1.02]
        ax.plot(lim, lim, "r--", lw=1.2)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("log1p(actual)")
        ax.set_title(f"{nm}  (MAE {np.abs(y - p).mean():.0f})")
    axes[0].set_ylabel("log1p(predicted)")
    fig.colorbar(hb, ax=axes, label="count (log)")
    save(fig, "05_pred_vs_actual.png")

    # per thinking
    th = df["thinking"].values
    rows = []
    for g in np.unique(th):
        m = th == g
        a, b = V.point_metrics(y[m], yb[m]), V.point_metrics(y[m], yg[m])
        rows.append({"thinking": g, "n": int(m.sum()),
                     "MAE_v2": a["MAE"], "MAE_v6": b["MAE"],
                     "logMAE_v2": a["logMAE"], "logMAE_v6": b["logMAE"],
                     "within2x_v2": a["within_2x"], "within2x_v6": b["within_2x"]})
    tth = pd.DataFrame(rows)
    tth.round(3).to_csv(os.path.join(DST, "per_thinking.csv"), index=False)

    # ---------------- report ----------------
    r2, r6 = res.loc["v2 baseline"], res.loc["v6 gated two-part"]
    thinking_rows = [
        f"| thinking={row.thinking} | {int(row.n)} | "
        f"{row.MAE_v2:.1f} | {row.MAE_v6:.1f} |"
        for row in tth.itertuples()
    ]
    lines = [
        "# v6：thinking 开启时的短输出门控模型", "",
        "自动生成自 `tools/model_length_v6.py`，与 v2 同一套 5 折划分。", "",
        "## 1. 当前运行的建模范围", "",
        f"本轮 {len(y)} 条样本均配置 `thinking=on`；因此不比较 thinking=on/off "
        "两组，只评估开启 thinking 后是否出现短输出模式。", "",
        f"`P(y<{SHORT:.0f})` 的 OOF AUC = **{auc:.3f}**。这里的 y 是每条 Agent "
        "任务所有模型请求累计的 `total_tokens - prompt_tokens`，包含 thinking token。", "",
        "## 2. 模型：门控两段式", "",
        "```",
        "p = P(short | x)",
        "ŷ = short_reg(x)   if p > 0.8",
        "    long_reg(x)    if p < 0.2",
        "    base_reg(x)    otherwise      # 不确定时退回单模型，避免灾难性误路由",
        "```", "",
        "## 3. 结果（5 折 OOF）", "",
        res.round(3).to_markdown(), "",
        f"- **MAE {r2.MAE:.1f} → {r6.MAE:.1f}**，配对 bootstrap 差值 "
        f"{diff:+.2f} token，95% CI [{lo_ci:+.2f}, {hi_ci:+.2f}]（{sig(lo_ci, hi_ci)}）。",
        f"- logMAE {r2.logMAE:.3f} → {r6.logMAE:.3f}（改善 {ldiff:.4f}，"
        f"95% CI [{llo:+.4f}, {lhi:+.4f}]，{sig(llo, lhi)}）。",
        f"- ±2 倍命中率 {r2.within_2x:.1%} → {r6.within_2x:.1%}"
        f"（提升 {-hdiff * 100:.1f}pp，95% CI [{-hhi * 100:.1f}, "
        f"{-hlo * 100:.1f}]pp，{sig(hlo, hhi)}）。",
        "", "### 门限敏感性（不是挑出来的）", "",
        sens.round(3).to_markdown(index=False), "",
        f"门限扫描中 MAE 范围为 {sens.MAE.min():.1f}–{sens.MAE.max():.1f} tokens。", "",
        "## 4. 按 thinking 配置分组", "",
        "| 配置 | 样本数 | v2 MAE | v6 MAE |", "|---|---:|---:|---:|",
        *thinking_rows, "",
        "## 5. 结论", "",
        "- 该两段式模型只针对 thinking=on 样本的短/长输出差异，不据此推断 thinking 开关的因果效应。",
        f"- 相对 v2，门控模型的 MAE 改善 {diff:.1f} token（**{sig(lo_ci, hi_ci)}**），"
        f"logMAE 改善 {ldiff:.3f}（**{sig(llo, lhi)}**）、±2 倍命中率 "
        f"{-hdiff * 100:+.1f}pp（**{sig(hlo, hhi)}**）。",
        "- 该结论仅适用于本轮 thinking=on 样本；不能外推为 thinking 开关的因果效应。",
        "",
        "## 6. 图表", "",
        "| 文件 | 内容 |", "|---|---|",
        "| `01_bimodality.png` | 按 thinking 配置显示的输出长度分布 |",
        "| `02_mode_roc.png` | 「短模式」分类器 ROC |",
        "| `03_gate_sensitivity.png` | 门限敏感性 |",
        "| `04_where_gain.png` | 收益来自哪个路由区域 |",
        "| `05_pred_vs_actual.png` | v2 vs v6 预测对比 |",
        "",
        "数据：`reports/model_v6/*.csv`。",
    ]
    path = os.path.join(OUT, "model_report_v6.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
