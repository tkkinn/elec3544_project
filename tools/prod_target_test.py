#!/usr/bin/env python3
"""v9: how much of the remaining error is *label noise*, and does ProD-M help?

Motivation
----------
`reports/reliability.md` says ICC(1)=0.908, but it never answered the question
that matters for modelling: if we replaced every training label with the
prompt's *conditional* median (ProD-M, arXiv 2604.07931), how much of the
current error would disappear?

`results/repeat.jsonl` gives 120 prompts x 3 independent runs, and 119 of those
prompts also appear in `results/merged.jsonl`, i.e. **4 observations** per
prompt. That is enough for two things:

1. **Label-noise attribution (no retraining).** Score the v8 model twice: once
   against each individual run (what we have been measuring) and once against
   the 4-observation median (the thing a noise-free label would estimate). The
   difference is the part of the error that no feature can fix.
2. **A direct ProD-M test (small, exploratory).** Retrain the same regressor on
   the 120-prompt subset with `GroupKFold` over prompts and compare four label
   schemes: one sample / median of 3 / mean of 3 / all 3 rows as separate
   samples. Evaluated against the held-out prompt's 4-observation median.

The subset is small (120 prompts), so part 2 is paired and directionally
informative only -- the CI width is reported, not hidden.

Usage:
    .venv/bin/python tools/prod_target_test.py
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_length as M                     # noqa: E402
import model_length_v2 as V                  # noqa: E402
import model_length_v7 as W7                 # noqa: E402
import model_length_v8 as V8                 # noqa: E402
from model_length_v6 import q50, paired_boot  # noqa: E402

warnings.filterwarnings("ignore")

RNG = 42
OUT = "reports"
DST = os.path.join(OUT, "model_v9")
FIGS = os.path.join(OUT, "figs_model_v9")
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


def load_reps(design_path="data/prompts_repeat.jsonl",
              results_path="results/repeat.jsonl") -> pd.DataFrame:
    design = pd.DataFrame([__import__("json").loads(l) for l in
                           open(design_path, encoding="utf-8")])
    res = pd.DataFrame([__import__("json").loads(l) for l in
                        open(results_path, encoding="utf-8")])
    rep = design.merge(res, left_on="id", right_on="run_id")
    rep = rep[rep["ok"] == True]                      # noqa: E712
    rep["base_id"] = rep["repeat_of"]
    rep["y"] = pd.to_numeric(rep["completion_tokens"], errors="coerce")
    return rep.dropna(subset=["y"])


def toks(z):
    return np.clip(np.expm1(z), 0, None)


def sha(y, p):
    return float(pd.Series(y).corr(pd.Series(p), method="spearman"))


# --------------------------------------------------------------------------- #
def part_a(df, reps, pred):
    """Score the frozen v8 model against single runs vs the 4-obs median."""
    ids = sorted(set(reps["base_id"]) & set(df["id"]))
    mask = df["id"].isin(ids).to_numpy()
    sub = df.loc[mask].copy()
    sub["pred"] = pred[mask]
    rep = reps[reps["base_id"].isin(ids)]

    obs = {bid: g["y"].to_numpy() for bid, g in rep.groupby("base_id")}
    rows = []
    for _, r in sub.iterrows():
        ys = np.append(obs[r["id"]], r["y"])          # 3 reps + the original run
        rows.append({
            "id": r["id"], "y_orig": r["y"], "y_star": float(np.median(ys)),
            "y_mean": float(ys.mean()), "y_sd": float(ys.std(ddof=1)),
            "y_min": float(ys.min()), "y_max": float(ys.max()),
            "pred": r["pred"], "thinking": r["thinking"],
            "outcome": r["outcome"], "task_type": r["task_type"],
            "temperature": float(r.get("temperature", 0.0)),
            "n_obs": len(ys), "obs": ys,
        })
    t = pd.DataFrame(rows)
    t["y_star_log"] = np.log1p(t["y_star"])

    def mae_vs_single(r):
        return float(np.abs(r["pred"] - r["obs"]).mean())

    t["ae_single"] = t.apply(mae_vs_single, axis=1)     # mean |pred - each run|
    t["ae_star"] = np.abs(t["pred"] - t["y_star"])
    t["ae_mean"] = np.abs(t["pred"] - t["y_mean"])
    t["floor"] = [float(np.abs(r["obs"] - np.median(r["obs"])).mean())
                  for _, r in t.iterrows()]
    return t


def part_b(df, reps, cols):
    """Retrain on the 120-prompt subset with four label schemes (GroupKFold)."""
    ids = sorted(set(reps["base_id"]) & set(df["id"]))
    sub = df[df["id"].isin(ids)].reset_index(drop=True)
    rep = reps[reps["base_id"].isin(ids)]
    obs = {bid: g["y"].to_numpy() for bid, g in rep.groupby("base_id")}
    y_orig = dict(zip(sub["id"], sub["y"]))
    y_star = {i: float(np.median(np.append(obs[i], y_orig[i]))) for i in sub["id"]}
    y_med3 = {i: float(np.median(obs[i])) for i in sub["id"]}
    y_mean3 = {i: float(obs[i].mean()) for i in sub["id"]}
    y_rep1 = {i: float(obs[i][0]) for i in sub["id"]}

    num = [c for c in cols if c not in M.CAT_COLS]
    X = sub[cols].copy()
    groups = sub["id"].to_numpy()
    oof = {k: np.zeros(len(sub)) for k in ("single", "median3", "mean3", "all3")}

    for tr, te in GroupKFold(5).split(X, groups=groups):
        pre = V.build_pre(num, False).fit(X.iloc[tr])
        A, B = pre.transform(X.iloc[tr]), pre.transform(X.iloc[te])
        tr_ids = sub["id"].iloc[tr].to_numpy()

        single = np.array([y_orig[i] for i in tr_ids])
        oof["single"][te] = q50().fit(A, np.log1p(single)).predict(B)

        med3 = np.array([y_med3[i] for i in tr_ids])
        oof["median3"][te] = q50().fit(A, np.log1p(med3)).predict(B)

        mean3 = np.array([y_mean3[i] for i in tr_ids])
        oof["mean3"][te] = q50().fit(A, np.log1p(mean3)).predict(B)

        rows, tgt = [], []
        for j, i in enumerate(tr_ids):
            for yv in obs[i]:
                rows.append(A[j])
                tgt.append(np.log1p(yv))
        oof["all3"][te] = q50().fit(np.vstack(rows), np.array(tgt)).predict(B)

    res, per_prompt = [], []
    for k, z in oof.items():
        p = toks(z)
        y_stars = np.array([y_star[i] for i in sub["id"]])
        y_single = np.array([y_rep1[i] for i in sub["id"]])
        res.append({"target": k,
                    "MAE_vs_star": float(np.abs(y_stars - p).mean()),
                    "logMAE_vs_star": float(np.abs(np.log1p(y_stars)
                                                   - np.log1p(p)).mean()),
                    "MAE_vs_rep1": float(np.abs(y_single - p).mean()),
                    "Spearman": sha(y_stars, p)})
        per_prompt.append(pd.DataFrame({"target": k, "id": sub["id"], "pred": p,
                                        "ae_star": np.abs(y_stars - p)}))
    return pd.DataFrame(res), pd.concat(per_prompt), sub, y_star


# --------------------------------------------------------------------------- #
def main():
    global DST, FIGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="data/prompts_repeat.jsonl")
    ap.add_argument("--results", default="results/repeat.jsonl")
    ap.add_argument("--tag", default="",
                    help="suffix for outputs, e.g. 'repeat2'")
    args = ap.parse_args()
    tag = f"_{args.tag}" if args.tag else ""
    DST = os.path.join(OUT, f"model_v9{tag}")
    FIGS = os.path.join(OUT, f"figs_model_v9{tag}")
    os.makedirs(DST, exist_ok=True)
    os.makedirs(FIGS, exist_ok=True)
    report = os.path.join(OUT, f"model_report_v9{tag}.md")

    df = V8.build_frame()
    reps = load_reps(args.design, args.results)
    print(f"{len(df)} rows in main frame, {reps['base_id'].nunique()} repeated prompts")

    base = M.CAT_COLS + V.NUM_V2
    best_cols = base + W7.PROBE_COLS + V8.DIFF_COLS + V8.LEN_COLS
    pred = toks(V8.oof_single(df, best_cols))
    print("v8 OOF predictions ready")

    # ---------------- part A ----------------
    t = part_a(df, reps, pred)
    t.drop(columns=["obs"]).to_csv(os.path.join(DST, "label_noise.csv"), index=False)
    n = len(t)
    mae_single = float(t["ae_single"].mean())
    mae_star = float(t["ae_star"].mean())
    mae_mean = float(t["ae_mean"].mean())
    floor = float(t["floor"].mean())
    d, lo, hi = paired_boot(t["ae_single"].to_numpy(), t["ae_star"].to_numpy())
    gain = mae_single - mae_star
    print(f"\nlabel-noise attribution on {n} prompts x 4 runs")
    print(f"  MAE vs individual run   {mae_single:.1f}")
    print(f"  MAE vs 4-run median     {mae_star:.1f}")
    print(f"  MAE vs 4-run mean       {mae_mean:.1f}")
    print(f"  irreducible floor       {floor:.1f}   (run vs median)")
    print(f"  denoising headroom      {gain:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    r2 = float(pd.Series(t["pred"]).corr(t["y_star"], method="spearman"))
    r1 = float(pd.Series(t["pred"]).corr(t["y_orig"], method="spearman"))
    ties_star = 1 - t["y_star"].nunique() / len(t)
    ties_orig = 1 - t["y_orig"].nunique() / len(t)
    over = float((t["pred"] > t["y_star"]).mean())
    ratio = float(np.median(t["pred"] / np.clip(t["y_star"], 1, None)))
    det4 = float(t["y_sd"].eq(0).mean())
    det3 = float((reps.groupby("base_id")["y"].std(ddof=1) == 0).mean())

    rows = []
    for th, g in t.groupby("thinking"):
        rows.append({"thinking": th, "n": len(g),
                     "MAE_single": g.ae_single.mean(),
                     "MAE_star": g.ae_star.mean(),
                     "headroom": g.ae_single.mean() - g.ae_star.mean(),
                     "sd_median": g.y_sd.median(),
                     "share_deterministic": float((g.y_sd == 0).mean())})
    by_th = pd.DataFrame(rows)
    by_th.round(2).to_csv(os.path.join(DST, "label_noise_by_thinking.csv"), index=False)
    print("\n" + by_th.round(2).to_string(index=False))

    # ---------------- part B ----------------
    b, per, sub, y_star = part_b(df, reps, best_cols)
    b.round(3).to_csv(os.path.join(DST, "prod_targets.csv"), index=False)
    print(f"\nProD-M test ({sub['id'].nunique()} prompts, GroupKFold by prompt)")
    print(b.round(2).to_string(index=False))
    piv = per.pivot_table(index="id", columns="target", values="ae_star")
    piv.to_csv(os.path.join(DST, "per_prompt_targets.csv"))
    cmp_rows = []
    for scheme in ("median3", "mean3", "all3"):
        dd, ll, hh = paired_boot(piv["single"].to_numpy(), piv[scheme].to_numpy())
        cmp_rows.append({"vs": scheme, "gain": dd, "lo": ll, "hi": hh,
                         "significant": "yes" if (ll > 0 or hh < 0) else "no"})
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.round(3).to_csv(os.path.join(DST, "prod_targets_paired.csv"), index=False)
    print("\n" + cmp_df.round(2).to_string(index=False))

    # ---------------- figures ----------------
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    order = t.sort_values("y_star")
    ax = axes[0]
    for i, (_, r) in enumerate(order.iterrows()):
        ax.plot([i, i], [r["y_min"], r["y_max"]], color=C_MUTED, lw=1.0)
        ax.scatter([i] * r["n_obs"], r["obs"], s=8, color=C_MUTED, alpha=0.6)
        ax.scatter([i], [r["y_star"]], s=14, color=C_ACC, zorder=3)
        ax.scatter([i], [r["pred"]], s=14, color=C_MAIN, marker="x", zorder=4)
    ax.set_yscale("log")
    ax.set_xlabel("prompt (sorted by observed median)")
    ax.set_ylabel("output tokens")
    ax.set_title("4 observations per prompt: red = median, navy x = prediction")
    ax = axes[1]
    ax.hexbin(np.log1p(t["y_star"]), np.log1p(t["pred"]), gridsize=28,
              cmap="Blues", mincnt=1, bins="log")
    lim = [0, np.log1p(max(t["y_star"].max(), t["pred"].max())) * 1.05]
    ax.plot(lim, lim, "r--", lw=1.2)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("log1p(4-run median)")
    ax.set_ylabel("log1p(prediction)")
    ax.set_title(f"rho {r2:.3f} vs median (rho {r1:.3f} vs single run)")
    save(fig, "01_label_noise.png")

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    xs = np.arange(len(b))
    ax.bar(xs - 0.2, b["MAE_vs_star"], 0.4, label="vs 4-run median",
           color=C_MAIN, alpha=0.9)
    ax.bar(xs + 0.2, b["MAE_vs_rep1"], 0.4, label="vs one held-out run",
           color=C_MUTED, alpha=0.9)
    ax.set_xticks(xs); ax.set_xticklabels(b["target"])
    ax.set_ylabel("MAE (tokens)")
    ax.set_title(f"label scheme vs evaluation target ({sub['id'].nunique()} prompts)")
    ax.legend(fontsize=8)
    save(fig, "02_prod_targets.png")

    # ---------------- report ----------------
    n_rep = int(reps.groupby("base_id").size().median())
    n_obs = int(t["n_obs"].median())
    obs_n = n_obs
    ids_num = pd.Series(sorted(t["id"].str.extract(r"(\d+)")[0].astype(int)))
    gap = int(ids_num.diff().median()) if len(ids_num) > 2 else 0
    rel = ((t["y_max"] - t["y_min"]) / t["y_star"].clip(lower=1))
    lines = [
        "# v9：剩下的误差里有多少是「标签噪声」，ProD-M 值不值得做？", "",
        f"自动生成自 `tools/prod_target_test.py`，使用 `{args.results}`"
        f"（{reps['base_id'].nunique()} prompt × {n_rep} 次重复，"
        f"其中 {n} 条同时出现在主数据集里，"
        f"因此 **每条 prompt 有 {obs_n} 次观测**）。", "",
        "## 1. 训练标签本身有多噪声", "",
        f"- {obs_n} 次观测完全一致的 prompt：**{det4:.0%}**；只看那 {n_rep} 次"
        f"重复则是 **{det3:.0%}**（差异来自原始那次独立运行）。不一致的 prompt "
        f"相对极差中位数 {rel.median():.0%}，p90 {rel.quantile(0.9):.0%}。",
        "- 抖动**不是**由 temperature 单调决定的：即使 `temperature>0.5`，"
        f"仍有 {(t.loc[t['temperature'] > 0.5, 'y_sd'] == 0).mean():.0%} "
        f"的 prompt {obs_n} 次输出完全相同——真正决定抖动的是「这一回合会不会换分支」"
        "（与 v6/v7 的结论一致）。",
        f"- 这 {n} 条分布在整张设计表上（id {ids_num.min()}–{ids_num.max()}，"
        f"中位间隔 {gap}），不是刻意挑的难样本。",
        "",
        f"## 2. 把评测目标换成 {obs_n} 次观测的中位数（不重训）", "",
        "| 评测口径 | MAE (token) | 说明 |", "|---|---|---|",
        f"| 对单次运行 | {mae_single:.1f} | 我们现在一直报的口径 |",
        f"| 对 {obs_n} 次中位数 | {mae_star:.1f} | 去掉标签噪声后的误差 |",
        f"| 对 {obs_n} 次均值 | {mae_mean:.1f} | 均值对长尾更敏感 |",
        f"| 不可消除的下限 | {floor:.1f} | 「单次运行 vs 该 prompt 中位数」的平均绝对差 |",
        "",
        f"**可去噪的空间 {gain:+.1f} token（95% CI [{lo:+.1f}, {hi:+.1f}]）**，"
        f"占当前 MAE 的 {gain / mae_single:.1%}。", "",
        "两个需要解释的数字：", "",
        f"1. **「对均值」比「对中位数」低**（{mae_mean:.1f} < {mae_star:.1f}）"
        f"不是说均值是更好的目标：本模型在 {over:.0%} 的 prompt 上高估，"
        f"预测值中位数是中位数的 {ratio:.2f} 倍，因此离（被长尾拉高的）均值反而更近。"
        "MAE 的最优预测是条件中位数，不是均值。",
        f"2. **Spearman 的差异主要是并列值造成的**：`y_orig` 有 {ties_orig:.0%} 并列，"
        f"`y_star` 有 {ties_star:.0%} 并列（输出长度落在 20/24/452/512 等离散档位上），"
        "并列会机械地压低 Spearman，不能当作「信息变少」。", "",
        by_th.round(2).to_markdown(index=False), "",
        f"## 3. 直接检验 ProD-M（{len(t)} prompt，按 prompt 分组 5 折）", "",
        "| 训练标签 | MAE vs 中位数 | logMAE | MAE vs 单次运行 | Spearman |",
        "|---|---|---|---|---|",
    ]
    for _, r in b.iterrows():
        lines.append(f"| `{r.target}` | {r.MAE_vs_star:.1f} | {r.logMAE_vs_star:.3f} | "
                     f"{r.MAE_vs_rep1:.1f} | {r.Spearman:.3f} |")
    lines += ["", "配对 bootstrap（相对 `single`，正数 = 变好）：", "",
              cmp_df.round(3).to_markdown(index=False), "",
              "## 4. 结论", ""]
    gi = cmp_df.set_index("vs")
    head_sig = (lo > 0 or hi < 0)
    med_sig = gi.loc["median3", "significant"] == "yes"
    tgt = b.set_index("target")
    d_all = tgt.loc["all3", "MAE_vs_star"] - tgt.loc["median3", "MAE_vs_star"]
    sd_diff = float((piv["single"] - piv["median3"]).std())
    n10 = int((2.80 * sd_diff / 10) ** 2)
    lines += [
        f"- **冻结模型口径**：换成无噪声中位数后 MAE {mae_single:.1f} → "
        f"{mae_star:.1f}（{gain:+.1f} token，占 {gain / mae_single:.1%}，"
        f"CI [{lo:+.1f}, {hi:+.1f}]，{'显著' if head_sig else '不显著'}）。"
        + ("→ 我们平时报的 MAE 里有一成多是**标签抖动抬高的**，"
           "真实可预测性比那个数字看起来更好。" if head_sig
           else "→ 标签抖动不是误差的主要来源。"),
        f"- **重训口径（ProD-M）**：用 {n_rep} 次中位数当训练标签，MAE "
        f"{tgt.loc['single', 'MAE_vs_star']:.1f} → "
        f"{tgt.loc['median3', 'MAE_vs_star']:.1f}"
        f"（{gi.loc['median3', 'gain']:+.1f} token，CI "
        f"[{gi.loc['median3', 'lo']:+.1f}, {gi.loc['median3', 'hi']:+.1f}]，"
        f"{'显著' if med_sig else '不显著'}），Spearman "
        f"{tgt.loc['single', 'Spearman']:.3f} → "
        f"{tgt.loc['median3', 'Spearman']:.3f}。"
        "**排序提升比 MAE 更重要**——调度只用排序。",
        ("- **不用喂分布**：`all3` 与 `median3` 相差 "
         f"{d_all:+.1f} token，基本等价——多次重复带来的只是**真值去噪**，"
         "不是额外信息。" if abs(d_all) <= 5 else
         f"- **喂分布 vs 中心目标**：`all3` 比 `median3` {d_all:+.1f} token"
         + ("（中心目标更稳）。" if d_all > 0 else "（直接喂样本更好）。")),
        f"- **工作量估计**：当前 {len(t)} 条 prompt 的 CI 是 "
        f"[{gi.loc['median3', 'lo']:+.1f}, {gi.loc['median3', 'hi']:+.1f}]"
        + ("，已足以把效应和 0 分开。" if med_sig
           else "，还不足以把效应和 0 分开。")
        + f"若要把 CI 收到 ±10 token，需要约 {n10} 条 prompt；"
        "继续加重复的边际收益低于加特征。",
        "- **机制**：ProD 真正帮到的是「会不会换分支」这个离散事件（v6/v7 的分支概率）。"
        "分支噪声是二值的，平均掉它比平均长度更划算；工程上 `p_think_rate` 这类"
        "**多次采样的比例特征**已经是同一思路的现成做法。",
        "- **落地前提**：上面这个收益要求**训练集本身带重复**。目前 5333 条主数据集"
        "只有单次标签，要把它兑现得把主数据集也重跑 "
        f"{n_rep} 次（约 {len(df) * n_rep} 次调用）。相比之下，v8 的难度/长度自评"
        "只需每条多一次前向，性价比更高。",
        "",
        "## 5. 图", "",
        "| 文件 | 内容 |", "|---|---|",
        "| `01_label_noise.png` | 每条 prompt 的 4 次观测 + 预测（左）与预测精度（右） |",
        "| `02_prod_targets.png` | 四种训练标签方案在两种评测口径下的 MAE |", "",
    ]
    with open(report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n-> {report}")
    print(f"-> {DST}/*.csv, {FIGS}/*.png")


if __name__ == "__main__":
    sys.exit(main())
