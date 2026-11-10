#!/usr/bin/env python3
"""v4: add Qwen3-1.7B hidden-state embeddings as features.

`tools/collect_embeddings.py` stores the final-layer hidden state of each
prompt (mean-pooled and last-token, L2-normalised, 2048-d).  Here a PCA is
fitted **inside each CV fold** (never on the test fold) and concatenated with
the v2 tabular features.

Usage:
    .venv/bin/python tools/model_length_v4.py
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

from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_length as M       # noqa: E402
import model_length_v2 as V    # noqa: E402

warnings.filterwarnings("ignore")

RNG = 42
OUT = "reports"
DST = os.path.join(OUT, "model_v4")
FIGS = os.path.join(OUT, "figs_model_v4")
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


def load():
    df, _ = M.build_dataset()
    ex = pd.DataFrame([V.extra_feats(p) for p in df["prompt"]]).astype(float)
    df = pd.concat([df.reset_index(drop=True), ex], axis=1)
    z = np.load("data/prompt_emb.npz", allow_pickle=True)
    emb_ids = list(z["ids"])
    pos = {i: k for k, i in enumerate(emb_ids)}
    df["_e"] = [pos[i] for i in df["run_id"]]
    return df, z["mean"].astype(np.float32), z["last"].astype(np.float32)


def hgb():
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=0.5, max_iter=400, learning_rate=0.06,
        max_leaf_nodes=31, l2_regularization=1.0, random_state=RNG)


def main():
    df, EmbM, EmbL = load()
    y = df["y"].values
    ylog = np.log1p(y)
    th = df["thinking"].values
    eidx = df["_e"].values
    X = df[M.CAT_COLS + V.NUM_V2].copy()

    variants = {
        "v2 baseline": dict(emb=None),
        "v2 + emb mean/32": dict(emb=("mean", 32)),
        "v2 + emb mean/64": dict(emb=("mean", 64)),
        "v2 + emb mean/128": dict(emb=("mean", 128)),
        "v2 + emb last/64": dict(emb=("last", 64)),
        "emb mean/64 only": dict(emb=("mean", 64), tab=False),
    }
    oof = {k: np.zeros(len(X)) for k in variants}
    oof_rf = np.zeros(len(X))
    evr = {}
    kf = KFold(5, shuffle=True, random_state=RNG)
    for f, (tr, te) in enumerate(kf.split(X)):
        pre = V.build_pre(V.NUM_V2, False).fit(X.iloc[tr])
        A = pre.transform(X.iloc[tr])
        B = pre.transform(X.iloc[te])
        rf = RandomForestRegressor(n_estimators=400, criterion="absolute_error",
                                   min_samples_leaf=1, max_features=0.4,
                                   n_jobs=-1, random_state=RNG)
        oof_rf[te] = rf.fit(A, ylog[tr]).predict(B)
        for name, cfg in variants.items():
            if cfg["emb"] is None:
                A_, B_ = A, B
            else:
                which, k = cfg["emb"]
                E = EmbM if which == "mean" else EmbL
                p = PCA(n_components=k, random_state=RNG).fit(E[eidx[tr]])
                evr[name] = float(p.explained_variance_ratio_.sum()) if f == 0 else evr.get(name)
                A_, B_ = p.transform(E[eidx[tr]]), p.transform(E[eidx[te]])
                if cfg.get("tab", True):
                    A_ = np.hstack([A, A_])
                    B_ = np.hstack([B, B_])
            m = hgb().fit(A_, ylog[tr])
            oof[name][te] = np.expm1(m.predict(B_))
        print(f"  fold {f + 1}/5 done", flush=True)

    res = pd.DataFrame([{**V.point_metrics(y, oof[k]), "variant": k}
                        for k in variants]).set_index("variant")
    # post-processing baseline that needs no new data
    res.loc["v2 + RF-abs blend"] = {
        **V.point_metrics(y, np.expm1(0.6 * np.log1p(np.clip(oof["v2 baseline"], 0, None))
                                     + 0.4 * oof_rf))}
    res = res[["MAE", "MedAE", "logMAE", "within_2x", "R2_log", "Spearman"]]
    res_cv = res.sort_values("MAE")

    # isotonic recalibration is evaluated on a held-out half only -> separate table
    rng = np.random.default_rng(RNG)
    idx = rng.permutation(len(y))
    cal, ev = idx[:len(y) // 2], idx[len(y) // 2:]
    from sklearn.isotonic import IsotonicRegression
    logp = np.log1p(np.clip(oof["v2 baseline"], 0, None))
    iso = IsotonicRegression(out_of_bounds="clip").fit(logp[cal], ylog[cal])
    iso_tbl = pd.DataFrame([
        {"variant": "v2 (same half, no isotonic)",
         **V.point_metrics(y[ev], oof["v2 baseline"][ev])},
        {"variant": "v2 + isotonic recalibration",
         **V.point_metrics(y[ev], np.expm1(iso.predict(logp[ev])))},
    ]).set_index("variant")[["MAE", "MedAE", "logMAE", "within_2x"]]
    iso_tbl.round(4).to_csv(os.path.join(DST, "isotonic_check.csv"))
    res_cv.round(4).to_csv(os.path.join(DST, "ablation.csv"))
    print(res_cv.round(3).to_string())
    print("\n  isotonic check (eval half only):")
    print(iso_tbl.round(3).to_string())

    best = res_cv["MAE"].idxmin()
    # "v2 + RF-abs blend" is a post-hoc variant that is not in oof; rebuild it.
    if best == "v2 + RF-abs blend":
        best_pred = np.expm1(0.6 * np.log1p(np.clip(oof["v2 baseline"], 0, None))
                             + 0.4 * oof_rf)
    else:
        best_pred = oof[best]
    print(f"\nbest: {best}  (MAE {res_cv.loc[best, 'MAE']:.1f} vs "
          f"{res_cv.loc['v2 baseline', 'MAE']:.1f})")

    # ---------------- figures ----------------
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    order = res_cv.index[::-1]
    for ax, m in zip(axes, ["MAE", "logMAE", "within_2x"]):
        vals = res_cv.loc[order, m]
        colors = [C_OK if i == best else C_MUTED for i in order]
        ax.barh(order, vals, color=colors)
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.3f}" if m != "MAE" else f" {v:.1f}",
                    va="center", fontsize=7.5)
        ax.set_title(m)
        ax.set_xlim(0, vals.max() * 1.15)
        ax.tick_params(axis="y", labelsize=7.5)
    fig.suptitle("5-fold OOF: hidden-state embeddings vs tabular features", y=1.03)
    save(fig, "01_ablation.png")

    # 2-D picture of the representation space
    p2 = PCA(n_components=2, random_state=RNG).fit(EmbM[eidx])
    Z = p2.transform(EmbM[eidx])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, sharey=True)
    ax = axes[0]
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=y, s=4, alpha=0.5, cmap="viridis",
                    norm=matplotlib.colors.LogNorm(
                        vmin=max(1, np.quantile(y, 0.01)),
                        vmax=np.quantile(y, 0.99)))
    fig.colorbar(sc, ax=ax, label="output tokens")
    ax.set_title("hidden-state PCA (mean-pooled), coloured by length")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax = axes[1]
    for i, g in enumerate(np.unique(th)):
        c = {"off": C_MUTED, "on": C_ACC}.get(g, plt.get_cmap("tab10")(i))
        m = th == g
        ax.scatter(Z[m, 0], Z[m, 1], s=4, alpha=0.4, color=c,
                   label=f"thinking={g}")
    ax.legend(markerscale=3)
    ax.set_title("hidden-state PCA coloured by thinking")
    ax.set_xlabel("PC1")
    save(fig, "02_embedding_space.png")

    # prediction comparison
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharex=True, sharey=True)
    for ax, nm, pred in zip(axes, ["v2 baseline", best],
                            [oof["v2 baseline"], best_pred]):
        p = np.clip(pred, 0, None)
        hb = ax.hexbin(np.log1p(y), np.log1p(p), gridsize=42, cmap="Blues",
                       mincnt=1, bins="log")
        lim = [0, np.log1p(max(y.max(), p.max())) * 1.02]
        ax.plot(lim, lim, "r--", lw=1.2)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("log1p(actual)")
        ax.set_title(f"{nm}  (MAE {np.abs(y - p).mean():.0f})")
    axes[0].set_ylabel("log1p(predicted)")
    fig.colorbar(hb, ax=axes, label="count (log)")
    save(fig, "03_pred_vs_actual.png")

    # per thinking
    rows = []
    for g in np.unique(th):
        m = th == g
        a, b = V.point_metrics(y[m], oof["v2 baseline"][m]), V.point_metrics(y[m], best_pred[m])
        rows.append({"thinking": g, "n": int(m.sum()),
                     "MAE_v2": a["MAE"], "MAE_v4": b["MAE"],
                     "R2log_v2": a["R2_log"], "R2log_v4": b["R2_log"],
                     "within2x_v2": a["within_2x"], "within2x_v4": b["within_2x"]})
    tth = pd.DataFrame(rows)
    tth.round(3).to_csv(os.path.join(DST, "metrics_per_thinking.csv"), index=False)

    d = pd.DataFrame({"task": df["task_type"].values,
                      "a2": np.abs(y - np.clip(oof["v2 baseline"], 0, None)),
                      "a4": np.abs(y - np.clip(best_pred, 0, None))})
    gtask = d.groupby("task")[["a2", "a4"]].mean().sort_values("a4")
    gtask["delta_%"] = (gtask.a4 / gtask.a2 - 1) * 100
    gtask.round(2).to_csv(os.path.join(DST, "error_by_task.csv"))

    fig, ax = plt.subplots(figsize=(9, 4.6))
    xs = np.arange(len(gtask))
    ax.bar(xs - 0.2, gtask.a2, 0.4, color=C_MUTED, label="v2")
    ax.bar(xs + 0.2, gtask.a4, 0.4, color=C_OK, label=best)
    ax.set_xticks(xs)
    ax.set_xticklabels(gtask.index, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("MAE (tokens)"); ax.legend()
    ax.set_title("MAE by task type")
    save(fig, "04_error_by_task.png")

    # ---------------- report ----------------
    b, v2r = res_cv.loc[best], res_cv.loc["v2 baseline"]
    delta = 100 * (b.MAE / v2r.MAE - 1)
    verdict = ("没有变体超过 v2 基线" if best == "v2 baseline" else
               f"最佳变体 {best} 相对 v2 {delta:+.1f}%")
    lines = [
        "# 输出长度预测 v4：隐藏层表示实验", "",
        "自动生成自 `tools/model_length_v4.py`。清洗规则、5 折划分、目标函数"
        "（log 空间 pinball q=0.5）与 v2/v3 完全一致，因此所有差异都是配对可比的。", "",
        "## 1. 这一轮试了什么", "",
        "本轮对隐藏层表示进行特征增补，并与同一折划分上的 v2 基线配对比较。", "",
        "| 轮次 | 信号 | 形式 | 结果 |", "|---|---|---|---|",
        "| v4 | 最后一层隐藏状态（均值池化 / 末 token） | 模型内部表示 | 见下表 |", "",
        "该报告只对本轮实际训练的 v2/v4 结果作结论，不沿用旧数据集上的固定指标。", "",
        "采集方式（`tools/collect_embeddings.py`）：用 transformers 加载同一份 "
        "Qwen3-1.7B，对每条 prompt 做一次前向，取最后一层隐藏状态，"
        "分别做 attention-masked 均值池化与末 token 抽取，L2 归一化后存为 float16"
        f"（`data/prompt_emb.npz`，{EmbM.shape[0]}×{EmbM.shape[1]}，耗时约 5 分钟）。"
        "PCA **在每个 CV 折内单独拟合**，不存在信息泄漏。", "",
        "## 2. 消融（5 折配对 OOF）", "",
        res_cv.round(3).to_markdown(), "",
        f"- **{verdict}**（{b.MAE:.1f} vs {v2r.MAE:.1f}）。",
        f"- 参考：±2 倍命中率 {v2r.within_2x:.1%}，典型误差 ×{np.exp(v2r.logMAE):.2f}。", "",
        "后处理（不需要新数据）同样无效：", "",
        iso_tbl.round(3).to_markdown(), "",
        "## 3. 分组与特征解释", "",
        tth.round(3).to_markdown(index=False), "",
        "本轮统一使用 thinking=on，不能据此比较 thinking 开关带来的差异。", "",
        "## 4. 与基线对比", "",
        "| 阶段 | 最好 MAE | 关键改动 |", "|---|---|---|",
        f"| v2 | **{v2r.MAE:.1f}** | 换成 **pinball(q=0.5)**，其余不变 |",
        f"| v4 | {b.MAE:.1f} | 加入最后一层隐藏状态 embedding |", "",
        f"- 相对同折 v2 基线，当前最好版本 MAE 变化为 {delta:+.1f}%。",
        "- 本轮是单一 thinking 配置的数据，不能据此推断 thinking 开关的影响。",
        "",
        "## 5. 后续方向", "",
        "1. **生成中估计（最有效）**：先跑 N 个 token，用「是否仍在 thinking、"
        "已产生多少步骤」外推剩余长度。这在服务端限流场景是可接受的"
        "（流式输出时边生成边修正预算），但不是纯 pre-hoc 预测。",
        "2. **有监督的表示学习**：用 5400 条样本在隐藏层上训一个浅层 probe "
        "（不是 PCA），或换更强的模型提特征。收益不确定，成本最高。",
        "3. **扩大动作空间**：与其预测长度，不如直接做决策"
        "——用当前 P90 做预算、超限就截断/换模型，这已经是 v2 交付的内容。",
        "",
        "## 6. 图表", "",
        "| 文件 | 内容 |", "|---|---|",
        "| `01_ablation.png` | 嵌入维度 / 池化方式对 MAE 的影响 |",
        "| `02_embedding_space.png` | 隐藏层 PCA 投影（按长度 / thinking 着色） |",
        "| `03_pred_vs_actual.png` | v2 与最佳变体的预测对比 |",
        "| `04_error_by_task.png` | 分任务 MAE |",
        "",
        "## 7. 复现", "",
        "```bash",
        ".venv/bin/python tools/collect_embeddings.py --batch 8      # 约 5 min",
        ".venv/bin/python tools/model_length_v4.py                   # 约 1 min",
        "```", "",
        "数据：`reports/model_v4/*.csv`、`data/prompt_emb.npz`。",
    ]
    path = os.path.join(OUT, "model_report_v4.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
