#!/usr/bin/env python3
"""Test–retest reliability: same prompt + same settings, 3 independent runs.

Answers "how much of the observed output length is stochastic?" using a
one-way random-effects decomposition

    Var(y) = Var_between_prompt + Var_within_prompt
    ICC     = Var_between / (Var_between + Var_within)
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import dataio

OUT = "reports"


def main():
    df = dataio.load("data/prompts_repeat.jsonl", "results/repeat.jsonl")
    df["base_id"] = df["run_id"].str.replace(r"_rep\d+$", "", regex=True)
    n_rep = df.groupby("base_id").size()
    df = df[df["base_id"].isin(n_rep[n_rep >= 2].index)]

    g = df.groupby("base_id")["out_len"]
    between = pd.DataFrame({"mean": g.mean(), "std": g.std(ddof=1), "n": g.size()})
    meta = df.groupby("base_id")[["task_type", "thinking", "temperature", "max_tokens",
                                  "constraint"]].first()
    between = between.join(meta)

    grand = between["mean"].mean()
    # one-way random effects ANOVA
    k = between["n"].to_numpy()
    ni = k
    ss_b = float((ni * (between["mean"] - grand) ** 2).sum())
    ss_w = float(((df["out_len"] - df.groupby("base_id")["out_len"].transform("mean")) ** 2).sum())
    df_b = len(between) - 1
    df_w = len(df) - len(between)
    ms_b = ss_b / df_b
    ms_w = ss_w / df_w
    n0 = ni.mean()
    var_b = max(0.0, (ms_b - ms_w) / n0)
    icc = var_b / (var_b + ms_w) if (var_b + ms_w) > 0 else np.nan

    # truncation instability
    tr = df.groupby("base_id")["truncated"].mean()
    unstable = float(((tr > 0) & (tr < 1)).mean())

    lines = ["# 重复性（test–retest）分析", "",
             f"- 提示词：**{len(between)}** 条，每条重复 **{int(ni.min())}–{int(ni.max())}** 次，共 {len(df)} 次调用",
             f"- 平均输出：{df.out_len.mean():.1f} tokens；同提示词内的标准差中位数：**{between['std'].median():.1f}** tokens",
             f"- 提示词间标准差中位数：{between['mean'].std():.1f} tokens",
             f"- **ICC(1) = {icc:.3f}**（1 = 完全由提示词决定，0 = 纯随机）",
             f"- 组内变异占总方差 **{1-icc:.1%}**",
             f"- 同一提示词在不同重复中「有时截断、有时不截断」的比例：**{unstable:.1%}**", ""]

    per = between.groupby("thinking").agg(
        n=("mean", "size"),
        mean=("mean", "mean"),
        within_sd_median=("std", "median"),
        cv=("std", lambda s: float(np.nanmean(s / between.loc[s.index, "mean"].replace(0, np.nan)))),
    ).round(2)
    lines += ["## 按 thinking 分组", "", per.to_markdown(), ""]

    per_task = between.groupby("task_type").agg(
        n=("mean", "size"), mean=("mean", "mean"),
        within_sd_median=("std", "median")).round(2)
    lines += ["## 按任务类型", "", per_task.sort_values("mean", ascending=False).to_markdown(), ""]

    # ---- 排除"三次全部撞上 max_tokens"的组，避免上限掩盖真实抖动 ----
    tr_sum = df.groupby("base_id")["truncated"].sum()
    free = tr_sum[tr_sum == 0].index
    bf = between.loc[between.index.intersection(free)]
    lines += ["## 排除 `max_tokens` 撞顶组后的真实抖动", "",
              f"- 三次都自然结束的提示词：**{len(bf)} / {len(between)}**",
              f"- 组内标准差：中位 **{bf['std'].median():.1f}** tokens，p90 {bf['std'].quantile(0.9):.1f}，均值 {bf['std'].mean():.1f}",
              f"- 相对抖动（组内SD / 均值）中位：**{(bf['std'] / bf['mean'].replace(0, np.nan)).median():.1%}**", ""]
    bt = bf.groupby("thinking")["std"].agg(["count", "mean", "median",
                                              lambda s: s.quantile(0.9)])
    bt.columns = ["n", "mean_sd", "median_sd", "p90_sd"]
    lines += [bt.round(1).to_markdown(), ""]

    # 相关性：第 1 次 vs 第 2 次
    piv = df.pivot_table(index="base_id", columns="rep", values="out_len")
    if piv.shape[1] >= 2:
        r12 = float(piv[[1, 2]].corr().iloc[0, 1])
        lines += ["## 重复间相关", "",
                  f"- rep1 vs rep2 的 Pearson r = **{r12:.3f}**", ""]
        piv.to_csv(os.path.join(OUT, "repeat_pivot.csv"))

    with open(os.path.join(OUT, "reliability.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        top = between.sort_values("mean").tail(40)
        data = [df.loc[df.base_id == i, "out_len"].values for i in top.index]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(top) + 1))
        ax.set_xticklabels([t[:12] for t in top.index], rotation=90, fontsize=6)
        ax.set_ylabel("output tokens")
        ax.set_title("Within-prompt spread across 3 repeats (40 prompts)")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "figs", "repeat_spread.png"))
        plt.close(fig)
        print("fig -> reports/figs/repeat_spread.png")
    except Exception as e:
        print("plot failed:", e)


if __name__ == "__main__":
    main()
