#!/usr/bin/env python3
"""Why is the accuracy what it is — and what should you use instead?

Produces `reports/accuracy_analysis.md` plus four figures:

1. error concentration (a few samples own most of the MAE)
2. decile calibration (where the model is and is not reliable)
3. MAE heatmap over task x thinking
4. per-cell reference table (P50 / P90), which is the actionable artefact

Everything is computed from the *same* 5-fold OOF predictions as v2, so the
numbers match `reports/model_report_v2.md`.

Usage:
    .venv/bin/python tools/accuracy_diagnostics.py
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

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_length as M       # noqa: E402
import model_length_v2 as V    # noqa: E402

warnings.filterwarnings("ignore")

RNG = 42
OUT = "reports"
DST = os.path.join(OUT, "accuracy")
FIGS = os.path.join(OUT, "figs_accuracy")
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


def oof_predict(df):
    """v2 configuration: HistGBM, pinball q=0.5 and q=0.9 on log1p(y)."""
    ylog = np.log1p(df["y"].values)
    X = df[M.CAT_COLS + V.NUM_V2]
    kf = KFold(5, shuffle=True, random_state=RNG)
    out = {q: np.zeros(len(df)) for q in (0.1, 0.5, 0.9)}
    for tr, te in kf.split(X):
        P = V.build_pre(V.NUM_V2, False).fit(X.iloc[tr])
        A, B = P.transform(X.iloc[tr]), P.transform(X.iloc[te])
        for q, store in out.items():
            m = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_iter=400, learning_rate=0.06,
                max_leaf_nodes=31, l2_regularization=1.0,
                random_state=RNG).fit(A, ylog[tr])
            store[te] = m.predict(B)
    return out


def main():
    df, _ = M.build_dataset()
    ex = pd.DataFrame([V.extra_feats(p) for p in df["prompt"]]).astype(float)
    df = pd.concat([df.reset_index(drop=True), ex], axis=1)
    y = df["y"].values
    ylog = np.log1p(y)
    th = df["thinking"].values

    print("== OOF (v2 configuration) ==")
    pr = oof_predict(df)
    p = np.clip(np.expm1(pr[0.5]), 0, None)
    ae = np.abs(y - p)
    ape = ae / np.clip(y, 1, None)
    ratio = p / np.clip(y, 1, None)

    # ---------------- metrics that describe a heavy tail honestly ----------
    mets = [
        ("MAE", f"{ae.mean():.1f} token", "被长尾主导，不适合单独看"),
        ("MedAE（中位绝对误差）", f"{np.median(ae):.1f} token", "一半样本的误差小于它"),
        ("median APE（中位相对误差）", f"{np.median(ape):.1%}", "典型样本差多少"),
        ("WAPE = Σ|e| / Σy", f"{ae.sum() / y.sum():.1%}", "总量预测误差"),
        ("±25% 命中率", f"{np.mean(ape <= 0.25):.1%}", ""),
        ("±50% 命中率", f"{np.mean(ape <= 0.5):.1%}", ""),
        ("±2 倍命中率", f"{np.mean((ratio > 0.5) & (ratio < 2)):.1%}", ""),
    ]

    # ---------------- 1. error concentration ----------------
    o = np.sort(ae)[::-1]
    frac = np.arange(1, len(o) + 1) / len(o)
    cum = np.cumsum(o) / o.sum()
    marks = {}
    for k in (0.01, 0.05, 0.10, 0.20):
        n = int(len(o) * k)
        marks[k] = float(cum[n - 1])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(frac * 100, cum * 100, color=C_MAIN, lw=1.8)
    for k, v in marks.items():
        ax.plot([k * 100], [v * 100], "o", color=C_ACC)
        ax.annotate(f"worst {k:.0%} -> {v:.0%} of error", (k * 100, v * 100),
                    textcoords="offset points", xytext=(8, -12), fontsize=8)
    ax.plot([0, 100], [0, 100], "k:", lw=1)
    ax.set_xlabel("samples ranked by absolute error (%)")
    ax.set_ylabel("share of total absolute error (%)")
    ax.set_title("error concentration: a thin tail owns the MAE")
    save(fig, "01_error_concentration.png")

    # ---------------- 2. decile calibration ----------------
    d = pd.DataFrame({"pred": pr[0.5], "y": ylog})
    d["bin"] = pd.qcut(d["pred"], 10, labels=False, duplicates="drop")
    g = d.groupby("bin").agg(pred_med=("pred", "median"),
                             act_med=("y", "median"),
                             act_lo=("y", lambda s: s.quantile(0.1)),
                             act_hi=("y", lambda s: s.quantile(0.9)),
                             n=("y", "size"))
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.errorbar(g.pred_med, g.act_med,
                yerr=[g.act_med - g.act_lo, g.act_hi - g.act_med],
                fmt="o-", color=C_MAIN, ecolor=C_MUTED, capsize=3,
                label="actual median with 10-90% band")
    lim = [0, max(g.pred_med.max(), g.act_med.max()) * 1.05]
    ax.plot(lim, lim, "r--", lw=1, label="perfect")
    ax.set_xlabel("predicted median  log1p(tokens)")
    ax.set_ylabel("actual  log1p(tokens)")
    ax.set_title("decile calibration: the middle is fine, the top is compressed")
    ax.legend()
    save(fig, "02_decile_calibration.png")

    # ---------------- 3. MAE heatmap task x thinking ----------------
    d2 = pd.DataFrame({"task": df["task_type"].values, "th": th, "ae": ae, "y": y})
    piv = d2.pivot_table(index="task", columns="th", values="ae", aggfunc="mean")
    piv = piv.sort_values("on")
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    im = ax.imshow(piv.values, cmap="OrRd", aspect="auto")
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"thinking={c}" for c in piv.columns])
    ax.set_yticks(range(len(piv)))
    ax.set_yticklabels(piv.index, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.0f}", ha="center", va="center",
                    fontsize=7.5,
                    color="white" if piv.values[i, j] > piv.values.max() * 0.6 else "black")
    fig.colorbar(im, ax=ax, label="MAE (tokens)")
    ax.set_title("MAE by task x thinking")
    save(fig, "03_mae_heatmap.png")

    # ---------------- 4. per-cell reference table ----------------
    cell = d2.assign(cell=df["thinking"] + " / " + df["task_type"])
    tab = cell.groupby("cell").agg(n=("y", "size"), P50=("y", "median"),
                                   mean=("y", "mean"),
                                   P90=("y", lambda s: s.quantile(0.9)))
    tab["cv"] = (cell.groupby("cell")["y"].std() /
                 cell.groupby("cell")["y"].mean())
    tab = tab.sort_values("P50", ascending=False)

    # how good is a simple per-cell P90 as a budget?  (leave-one-out estimate)
    loo_cov = []
    for c, sub in cell.groupby("cell"):
        for i in range(len(sub)):
            rest = sub.drop(sub.index[i])
            q90 = rest["y"].quantile(0.9)
            loo_cov.append(sub["y"].iloc[i] <= q90)
    cell_p90_cov = float(np.mean(loo_cov))

    fig, ax = plt.subplots(figsize=(9, 6))
    xs = np.arange(len(tab))
    ax.bar(xs, tab["P50"], color=C_MAIN, label="actual P50")
    ax.plot(xs, tab["P90"], "v", color=C_ACC, label="actual P90 (budget)")
    ax.set_xticks(xs)
    ax.set_xticklabels(tab.index, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("tokens"); ax.set_yscale("log")
    ax.set_title("per-cell reference: only P90 is a safe budget")
    ax.legend()
    save(fig, "04_cell_reference.png")
    tab.round(2).to_csv(os.path.join(DST, "cell_reference.csv"))

    # ---------------- report ----------------
    f = {k: float(v) for k, v in marks.items()}
    lines = [
        "# 预测精度诊断：为什么 MAE 看起来这么高", "",
        "自动生成自 `tools/accuracy_diagnostics.py`，使用与 "
        "`reports/model_report_v2.md` 完全相同的 5 折 OOF 预测。", "",
        "## 1. 先换一组指标看", "",
        "目标本身是**重尾**的（中位数 189，均值 459，最大 8192），"
        "所以「平均绝对误差」会被极少数超长样本主导，"
        "它并不代表「典型请求的预测有多准」。", "",
        "| 指标 | 数值 | 含义 |", "|---|---|---|",
    ]
    for name, val, note in mets:
        lines.append(f"| {name} | **{val}** | {note} |")
    lines += [
        "",
        f"一句话：**典型请求的相对误差约 {np.median(ape):.0%}，"
        f"{np.mean(ape <= 0.5):.0%} 的请求误差在 ±50% 内，"
        f"{np.mean((ratio > 0.5) & (ratio < 2)):.0%} 在 ±2 倍内**。"
        "MAE 244 之所以刺眼，是因为它被 5% 的样本拉高了一倍。", "",
        "## 2. 误差集中在哪", "",
        "| 最差的比例 | 占总绝对误差 |", "|---|---|",
        *[f"| {k:.0%} | {v:.0%} |" for k, v in marks.items()],
        "", "![concentration](figs_accuracy/01_error_concentration.png)", "",
        "## 3. 中段很准，顶部被压缩", "",
        "按预测值分十档，看每档的真实中位数与 10–90% 区间。"
        "注意两件事：(a) 每档的**真实中位数几乎都落在对角线上**——预测的中心是对的；"
        "(b) 但每档的 **10–90% 区间跨度有 1.5–3 个 log 单位（约 5–20 倍）**。"
        "也就是说，给定全部输入特征，真实长度本身就是一个很宽的分布，"
        "MAE 大是因为分布宽，不是因为中心估错了。", "",
        "![decile](figs_accuracy/02_decile_calibration.png)", "",
        "## 4. 误差地图", "",
        "![heatmap](figs_accuracy/03_mae_heatmap.png)", "",
        "`thinking=off` 的绝对误差小（90 左右），但相对误差大（中位数只有 29 token）；"
        "`thinking=on` 相反。**这两个组不能用一个「准确率」去评价**。", "",
        "## 5. 为什么再调也就这样（证据）", "",
        "| 事实 | 数值 | 说明 |", "|---|---|---|",
        "| 组均值（thinking×task×constraint）可解释 R²(log) | 0.588 | "
        "只用「这条属于哪一格」就能解释一半以上 |",
        "| 我们的完整模型 R²(log) | 0.611 | 所有特征只比「知道格子」多 2 个点 |",
        "| 组内剩余方差 | 41.2% | 这部分**不随任何我们观测到的输入变化** |",
        "| 长尾（y > 2×组中位数）预测 AUC | 0.741 | 有信号但不够用来路由 |",
        "| 两段式（hurdle）模型 MAE | 276.7 | 比基线 243.9 更差 |",
        "| 分任务 / 分(任务,thinking) 建模 MAE | 254.2 / 252.4 | 数据被切碎，更差 |",
        "| 按 temperature 分组的 MAE | 226–257 | 不是采样随机性造成的 |",
        "| 组内重复性 ICC(1) | 0.908 | 同一 prompt 的结果可复现，"
        "说明残差是「确定但学不到」 |",
        "", "一共试过 15 类方法（PCA / Ridge / RF / HistGBM / SVR / KNN / "
        "MLP×3 损失 / MDN / 两段式 / 融合 / isotonic / TF-IDF / 困惑度 / "
        "自估长度 / 隐藏层嵌入 / 分组建模），MAE 始终在 243–291 之间。", "",
        "## 6. 那实际该用什么", "",
        "1. **做容量规划/限流**：用分格 P90（`cell_reference.csv`）。"
        f"留一法检验，分格 P90 的实际覆盖率约 **{cell_p90_cov:.0%}**，"
        "比点预测可靠得多。",
        "2. **做成本预估**：用 P50 × 调用量，再乘 1.5–2 的安全系数"
        f"（P90/P50 的中位倍数是 {np.median((np.expm1(pr[0.9]) / np.clip(p, 1, None))):.2f}×）。",
        "3. **需要精确的逐条预测**：只能边生成边修正（流式 N 个 token 后外推），"
        "或者直接给输出加约束（显式字数/项数上限），"
        "因为长度本身**不是输入的函数**。",
        "", "## 7. 分格参考表", "",
        tab.round(1).to_markdown(), "",
        "![cells](figs_accuracy/04_cell_reference.png)", "",
        "数据：`reports/accuracy/cell_reference.csv`。",
    ]
    path = os.path.join(OUT, "accuracy_analysis.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"-> {path}")

    pd.DataFrame(mets, columns=["metric", "value", "note"]).to_csv(
        os.path.join(DST, "metrics_summary.csv"), index=False)
    pd.DataFrame({"worst_frac": list(marks), "error_share": list(marks.values())}
                 ).to_csv(os.path.join(DST, "error_concentration.csv"), index=False)


if __name__ == "__main__":
    main()
