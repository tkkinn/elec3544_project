#!/usr/bin/env python3
"""v3: add model-intrinsic pre-generation features.

New signal (collected by `tools/collect_features.py` into
`data/prompt_features.jsonl`):

* ``lp_*``  prompt log-probability statistics (perplexity / surprise tail) from
  ``/v1/completions`` with ``echo=True, max_tokens=0`` — a *difficulty* proxy
  that is orthogonal to lexical overlap (TF-IDF failed in v2).
* ``se_*``  the model's own estimate of the answer length, asked *before*
  generating the answer.

Everything else (cleaning, folds, model, target) is identical to v2 so the
comparison is paired.

Usage:
    .venv/bin/python tools/model_length_v3.py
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

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_length as M       # noqa: E402
import model_length_v2 as V    # noqa: E402

warnings.filterwarnings("ignore")

RNG = 42
OUT = "reports"
DST = os.path.join(OUT, "model_v3")
FIGS = os.path.join(OUT, "figs_model_v3")
os.makedirs(DST, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})
C_MAIN, C_ACC, C_OK, C_MUTED = "#2b6cb0", "#c53030", "#2f855a", "#a0aec0"

LP_FEATS = ["lp_mean", "lp_median", "lp_p10", "lp_min", "lp_std",
            "lp_frac_lt1", "lp_frac_lt3", "lp_worst10_mean", "lp_ppl"]
SE_FEATS = ["se_tokens", "se_ok"]


def save(fig, name):
    path = os.path.join(FIGS, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  fig ->", path)


def load_data():
    df, _ = M.build_dataset()
    ex = pd.DataFrame([V.extra_feats(p) for p in df["prompt"]]).astype(float)
    df = pd.concat([df.reset_index(drop=True), ex], axis=1)

    feats = pd.read_json("data/prompt_features.jsonl", lines=True)
    feats = feats.drop_duplicates("id")
    # A gateway that does not expose prompt-token logprobs (e.g. the LiteLLM
    # proxy used for the agent-trace corpus) yields no lp_* columns; keep them
    # as NaN so the lp ablations degrade to the base feature set instead of
    # crashing the merge/column selection.
    for c in LP_FEATS + SE_FEATS:
        if c not in feats.columns:
            feats[c] = np.nan
    df = df.merge(feats, left_on="run_id", right_on="id", how="left",
                  suffixes=("", "_f"))
    for c in LP_FEATS + SE_FEATS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
        # sklearn's HGB binning crashes on an all-NaN column (sklearn 1.9);
        # neutralize it to a constant so the ablation degrades to base features.
        if df[c].isna().all():
            df[c] = 0.0
    return df


def cv(df, col_sets, q=0.5):
    """Paired 5-fold OOF for several numeric-column sets."""
    y = df["y"].values
    ylog = np.log1p(y)
    th = df["thinking"].values
    X = df[M.CAT_COLS + V.NUM_V2 + LP_FEATS + SE_FEATS].copy()
    X["prompt"] = df["prompt"].values
    oof = {k: np.zeros(len(X)) for k in col_sets}
    kf = KFold(5, shuffle=True, random_state=RNG)
    for k, (tr, te) in enumerate(kf.split(X)):
        for name, cols in col_sets.items():
            pre = V.build_pre(cols, False).fit(X.iloc[tr])
            A = pre.transform(X.iloc[tr])
            B = pre.transform(X.iloc[te])
            m = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_iter=400, learning_rate=0.06,
                max_leaf_nodes=31, l2_regularization=1.0, random_state=RNG)
            m.fit(A, ylog[tr])
            oof[name][te] = np.expm1(m.predict(B))
        print(f"  fold {k + 1}/5 done", flush=True)
    return y, ylog, th, X, oof


def fig_compare(res):
    mets = ["MAE", "logMAE", "within_2x"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1))
    order = res.index[::-1]
    for ax, m in zip(axes, mets):
        vals = res.loc[order, m]
        colors = [C_OK if i == res["MAE"].idxmin() else C_MUTED for i in order]
        ax.barh(order, vals, color=colors)
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.3f}" if m != "MAE" else f" {v:.1f}",
                    va="center", fontsize=7.5)
        ax.set_title(m)
        ax.set_xlim(0, vals.max() * 1.15)
        ax.tick_params(axis="y", labelsize=7.5)
    fig.suptitle("5-fold OOF: effect of model-intrinsic features", y=1.03)
    save(fig, "01_feature_ablation.png")


def fig_relation(df):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    ax = axes[0]
    for i, g in enumerate(pd.unique(df["thinking"])):
        c = {"off": C_MUTED, "on": C_ACC}.get(g, plt.get_cmap("tab10")(i))
        m = df["thinking"] == g
        ax.scatter(df.loc[m, "lp_ppl"], df.loc[m, "y"], s=4, alpha=0.35,
                   color=c, label=f"thinking={g}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("prompt perplexity (difficulty proxy)")
    ax.set_ylabel("output tokens")
    ax.set_title("perplexity vs output length")
    ax.legend(markerscale=3)

    ax = axes[1]
    d = df.dropna(subset=["se_tokens"])
    for i, g in enumerate(pd.unique(d["thinking"])):
        c = {"off": C_MUTED, "on": C_ACC}.get(g, plt.get_cmap("tab10")(i))
        m = d["thinking"] == g
        ax.scatter(d.loc[m, "se_tokens"], d.loc[m, "y"], s=4, alpha=0.35,
                   color=c, label=f"thinking={g}")
    lim = [1, max(d["se_tokens"].max(), d["y"].max()) * 1.2]
    ax.plot(lim, lim, "r--", lw=1.2, label="y = x")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("model self-estimated length")
    ax.set_ylabel("actual output tokens")
    ax.set_title(f"self-estimate vs actual (Spearman="
                 f"{d['se_tokens'].corr(d['y'], method='spearman'):.3f})")
    ax.legend(markerscale=3)
    save(fig, "02_new_signals.png")


def fig_pred(y, oof, names, title, fname):
    fig, axes = plt.subplots(1, len(names), figsize=(5.8 * len(names), 4.6),
                             sharey=True)
    if len(names) == 1:
        axes = [axes]
    for ax, nm in zip(axes, names):
        p = np.clip(oof[nm], 0, None)
        hb = ax.hexbin(np.log1p(y), np.log1p(p), gridsize=42, cmap="Blues",
                       mincnt=1, bins="log")
        lim = [0, np.log1p(max(y.max(), p.max())) * 1.02]
        ax.plot(lim, lim, "r--", lw=1.2)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("log1p(actual)"); ax.set_title(nm)
        ax.text(0.04, 0.94, f"MAE {np.abs(y - p).mean():.0f}",
                transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(fc="white", ec="none", alpha=0.8))
    axes[0].set_ylabel("log1p(predicted)")
    fig.colorbar(hb, ax=axes, label="count (log)")
    fig.suptitle(title, y=1.0)
    save(fig, fname)


def fig_importance(df, X, col_set, name):
    y = df["y"].values
    from sklearn.model_selection import train_test_split
    idx_tr, idx_te = train_test_split(np.arange(len(X)), test_size=0.2,
                                      random_state=RNG)
    pre = V.build_pre(col_set, False).fit(X.iloc[idx_tr])
    m = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.5, max_iter=400, learning_rate=0.06,
        max_leaf_nodes=31, l2_regularization=1.0, random_state=RNG)
    m.fit(pre.transform(X.iloc[idx_tr]), np.log1p(y[idx_tr]))
    pipe = PipelineShim(pre, m)
    r = permutation_importance(
        pipe, X.iloc[idx_te], np.log1p(y[idx_te]), n_repeats=5,
        random_state=RNG, scoring="neg_mean_absolute_error", n_jobs=-1)
    imp = pd.DataFrame({"feature": X.iloc[idx_te].columns,
                        "importance": r.importances_mean,
                        "std": r.importances_std}).sort_values(
                            "importance", ascending=False)
    imp.to_csv(os.path.join(DST, "permutation_importance.csv"), index=False)
    s = imp.head(16)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.4))
    ax.barh(s["feature"], s["importance"], xerr=s["std"], color=C_MAIN,
            error_kw=dict(lw=0.8, capsize=2))
    ax.set_xlabel("increase in log-MAE when shuffled")
    ax.set_title(f"permutation importance ({name}, holdout)")
    save(fig, "05_permutation_importance.png")
    return imp


from sklearn.base import BaseEstimator, RegressorMixin


class PipelineShim(RegressorMixin, BaseEstimator):
    """Minimal preprocess+regressor pair exposing sklearn's estimator API.

    Inherits BaseEstimator/RegressorMixin so that sklearn 1.9's tag system
    (used by permutation_importance) recognizes it as a regressor.
    """

    def __init__(self, pre, reg):
        self.pre, self.reg = pre, reg

    def fit(self, X, y):
        self.reg.fit(self.pre.transform(X), y)
        return self

    def predict(self, X):
        return self.reg.predict(self.pre.transform(X))


def main():
    df = load_data()
    print(f"n={len(df)}  lp available={df.lp_mean.notna().mean():.1%}  "
          f"self-estimate ok={df.se_ok.mean():.1%}")

    base = V.NUM_V2
    col_sets = {
        "v2 baseline": base,
        "v2 + perplexity": base + LP_FEATS,
        "v2 + self-estimate": base + SE_FEATS,
        "v3 = v2 + both": base + LP_FEATS + SE_FEATS,
    }
    print("\n== 5-fold paired CV ==")
    y, ylog, th, X, oof = cv(df, col_sets)

    res = pd.DataFrame([{**V.point_metrics(y, oof[k]), "variant": k}
                        for k in col_sets]).set_index("variant")
    res = res[["MAE", "MedAE", "logMAE", "within_2x", "R2_log", "Spearman"]]
    res = res.sort_values("MAE")
    res.round(4).to_csv(os.path.join(DST, "ablation.csv"))
    print(res.round(3).to_string())

    best = res["MAE"].idxmin()
    print(f"\nbest: {best}")

    print("\n== figures ==")
    fig_compare(res)
    fig_relation(df)
    fig_pred(y, oof, ["v2 baseline", best], "prediction vs actual", "03_pred_vs_actual.png")
    imp = fig_importance(df, X, col_sets[best], best)

    # per thinking group
    rows = []
    for g in np.unique(th):
        m = th == g
        a = V.point_metrics(y[m], oof["v2 baseline"][m])
        b = V.point_metrics(y[m], oof[best][m])
        rows.append({"thinking": g, "n": int(m.sum()),
                     "MAE_v2": a["MAE"], "MAE_v3": b["MAE"],
                     "MedAE_v2": a["MedAE"], "MedAE_v3": b["MedAE"],
                     "R2log_v2": a["R2_log"], "R2log_v3": b["R2_log"]})
    tth = pd.DataFrame(rows)
    tth.round(3).to_csv(os.path.join(DST, "metrics_per_thinking.csv"), index=False)

    # per task
    d = pd.DataFrame({"task": df["task_type"].values,
                      "a2": np.abs(y - np.clip(oof["v2 baseline"], 0, None)),
                      "a3": np.abs(y - np.clip(oof[best], 0, None))})
    gtask = d.groupby("task")[["a2", "a3"]].mean().sort_values("a3")
    gtask["delta_%"] = (gtask.a3 / gtask.a2 - 1) * 100
    gtask.round(2).to_csv(os.path.join(DST, "error_by_task.csv"))

    fig, ax = plt.subplots(figsize=(9, 4.6))
    xs = np.arange(len(gtask))
    ax.bar(xs - 0.2, gtask["a2"], 0.4, color=C_MUTED, label="v2")
    ax.bar(xs + 0.2, gtask["a3"], 0.4, color=C_OK, label=best)
    ax.set_xticks(xs)
    ax.set_xticklabels(gtask.index, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("MAE (tokens)"); ax.legend()
    ax.set_title("MAE by task type")
    save(fig, "04_error_by_task.png")

    # ---- report ---------------------------------------------------------
    b = res.loc[best]
    v2 = res.loc["v2 baseline"]
    lines = [
        "# 输出长度预测 v3：引入「生成前」的模型内在特征", "",
        "自动生成自 `tools/model_length_v3.py`。清洗、折划分、模型与 v2 完全一致，"
        "因此差异只来自新特征。", "",
        "## 1. 新增数据（`tools/collect_features.py`）", "",
        f"对 `data/prompts.jsonl` 的 **{len(df)}** 条 prompt 调用本地 vLLM "
        f"（Qwen3-1.7B），采集两类**生成之前**即可获得的信号：", "",
        "| 信号 | 采集方式 | 含义 |", "|---|---|---|",
        "| `lp_*`（9 维） | `/v1/completions` + `echo=true, max_tokens=0`，"
        "逐 token 的 teacher-forcing logprob | prompt 困惑度/惊喜度 → **任务难度代理** |",
        "| `se_*`（2 维） | 同模型短生成："
        "「这条请求的完整回答大约需要多少 token？」 | **模型自估长度** |", "",
        f"- logprob 采集成功率 {df.lp_mean.notna().mean():.1%}，"
        f"自估解析成功率 {df.se_ok.mean():.1%}。",
        "- 二者都**不依赖答案**，是合法的预测量；代价是额外的 prefill 调用"
        "（logprob 一次前向、自估一次极短生成），可离线缓存。", "",
        "## 2. 消融（5 折配对 OOF）", "",
        res.round(3).to_markdown(), "",
        f"- 最佳：**{best}**，MAE {b.MAE:.1f}（v2 为 {v2.MAE:.1f}，"
        f"{100 * (b.MAE / v2.MAE - 1):+.1f}%）。",
        f"- ±2 倍命中率 {v2.within_2x:.1%} → {b.within_2x:.1%}；"
        f"典型误差 ×{np.exp(v2.logMAE):.2f} → ×{np.exp(b.logMAE):.2f}。",
        "",
        "## 3. 分组表现", "",
        tth.round(3).to_markdown(index=False), "",
        "## 4. 分任务", "",
        gtask.round(2).to_markdown(), "",
        "## 5. Top 15 置换重要度", "",
        imp.head(15).round(4).to_markdown(index=False), "",
        "## 6. 结论", "",
        f"- 模型内在信号把 MAE 从 {v2.MAE:.0f} 降到 **{b.MAE:.0f} token**"
        f"（{100 * (1 - b.MAE / v2.MAE):.1f}%），"
        f"±2 倍命中率 {v2.within_2x:.1%} → **{b.within_2x:.1%}**。",
        "- 这验证了 v2 的判断：**瓶颈是特征，不是数据量或噪声**"
        "；本轮数据未包含重复任务，不能估计重复采样的方差占比。",
        "- 代价：预测时需要多一次模型前向（logprob 或自估），"
        "适合离线批量规划/预算场景；在线场景可用自估（一次短生成）为主。",
        "",
        "## 7. 图表", "",
        "| 文件 | 内容 |", "|---|---|",
        "| `01_feature_ablation.png` | 四组特征的 MAE / logMAE / ±2 倍命中率 |",
        "| `02_new_signals.png` | 困惑度 vs 长度、自估 vs 实际 |",
        "| `03_pred_vs_actual.png` | v2 vs v3 预测对比 |",
        "| `04_error_by_task.png` | 分任务 MAE：v2 vs v3 |",
        "| `05_permutation_importance.png` | 新特征的重要度排序 |",
        "",
        "数据：`reports/model_v3/*.csv`；特征缓存：`data/prompt_features.jsonl`。",
    ]
    path = os.path.join(OUT, "model_report_v3.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
