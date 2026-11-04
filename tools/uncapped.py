#!/usr/bin/env python3
"""De-censoring analysis.

26.6% of the main run stopped at `max_tokens` (right-censored).  Those ids were
re-run once with `max_tokens=8192` (same prompt, same sampling params, same
thinking flag) and the results live in results/uncapped.jsonl.

This script reports
  * how much of the censored mass is recovered
  * the "true" length distribution of the censored subset (by thinking / task)
  * censoring-corrected population statistics for the whole design
  * input-length elasticity on the censored subset (no longer capped)
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import dataio

OUT = "reports"
FIGS = os.path.join(OUT, "figs")


def main():
    os.makedirs(FIGS, exist_ok=True)
    main_df = dataio.load()
    unc = dataio.load("data/prompts_uncapped.jsonl", "results/uncapped.jsonl")

    cens = main_df[main_df["truncated"] == 1].copy()
    print(f"censored in main run: {len(cens)} / {len(main_df)} ({len(cens)/len(main_df):.1%})")
    print(f"re-run available: {len(unc)}")

    m = cens.merge(unc[["run_id", "out_len", "truncated", "latency"]],
                   on="run_id", suffixes=("", "_unc"))
    m["still_truncated"] = m["truncated_unc"] == 1
    lines = ["# 截断（censoring）修正分析", "",
             f"- 主实验中被 `max_tokens` 截断：**{len(cens)}** / {len(main_df)}（{len(cens)/len(main_df):.1%}）",
             f"- 已用 `max_tokens=8192` 重跑：**{len(m)}** 条",
             f"- 重跑后仍在 8192 处截断：**{int(m['still_truncated'].sum())}**"
             f"（{m['still_truncated'].mean():.1%}）", ""]

    # ---- recovered length distribution ----
    g = m.groupby("thinking")["out_len_unc"].agg(["count", "mean", "median", "std"])
    g["p90"] = m.groupby("thinking")["out_len_unc"].quantile(0.9)
    g["p99"] = m.groupby("thinking")["out_len_unc"].quantile(0.99)
    g["max"] = m.groupby("thinking")["out_len_unc"].max()
    g["still_trunc"] = m.groupby("thinking")["still_truncated"].mean()
    lines += ["## 被截断样本的真实长度（8192 上限下）", "", g.round(1).to_markdown(), ""]

    gt = m.groupby("task_type")["out_len_unc"].agg(["count", "mean", "median"])
    gt["p90"] = m.groupby("task_type")["out_len_unc"].quantile(0.9)
    gt["still_trunc"] = m.groupby("task_type")["still_truncated"].mean()
    lines += ["## 按任务类型", "", gt.round(1).sort_values("mean", ascending=False).to_markdown(), ""]

    gc = m.groupby("constraint")["out_len_unc"].agg(["count", "mean", "median"])
    gc["still_trunc"] = m.groupby("constraint")["still_truncated"].mean()
    lines += ["## 按输出约束", "", gc.round(1).sort_values("mean", ascending=False).to_markdown(), ""]

    # ---- censoring-corrected population stats ----
    corrected = main_df.copy()
    corr_map = dict(zip(unc["run_id"], unc["out_len"]))
    corrected["out_len_corr"] = [corr_map.get(i, o) for i, o in
                                 zip(corrected["run_id"], corrected["out_len"])]
    corrected["truncated_corr"] = [
        int(unc.set_index("run_id")["truncated"].get(i, t))
        if i in corr_map else t
        for i, t in zip(corrected["run_id"], corrected["truncated"])]
    q = corrected["out_len_corr"].quantile([0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    lines += ["## 全样本修正前后对比", "",
              "| 统计量 | 原始（截断未修正） | 修正后 |", "|---|---|---|",
              f"| mean | {main_df.out_len.mean():.1f} | {corrected.out_len_corr.mean():.1f} |",
              f"| median | {main_df.out_len.median():.0f} | {corrected.out_len_corr.median():.0f} |"]
    for k, v in q.items():
        lines.append(f"| p{int(k*100)} | {main_df.out_len.quantile(k):.0f} | {v:.0f} |")
    lines += ["", f"仍被 8192 截断的比例：{corrected.truncated_corr.mean():.1%}", ""]
    corrected.to_csv(os.path.join(OUT, "analysis_uncapped_corrected.csv"), index=False)

    by_th = corrected.groupby("thinking")["out_len_corr"].agg(["count", "mean", "median"])
    by_th["p90"] = corrected.groupby("thinking")["out_len_corr"].quantile(0.9)
    lines += ["### 修正后 by thinking", "", by_th.round(1).to_markdown(), ""]

    # ---- elasticity without the cap (censored subset only) ----
    el = []
    for t, sub in m.groupby("task_type"):
        if len(sub) < 20:
            continue
        x = np.log(sub["prompt_tokens"].clip(lower=10).astype(float))
        y = np.log(sub["out_len_unc"] + 1.0)
        b = np.polyfit(x, y, 1)
        rho = x.corr(y, method="spearman")
        el.append({"task_type": t, "n": len(sub), "elasticity_unc": round(b[0], 3),
                   "spearman": round(float(rho), 3)})
    edf = pd.DataFrame(el).sort_values("elasticity_unc", ascending=False)
    edf.to_csv(os.path.join(OUT, "elasticity_uncapped.csv"), index=False)
    lines += ["## 去截断后的输入长度弹性（log-log 斜率，被截断子集）", "",
              edf.to_markdown(index=False), ""]

    # ---- thinking on/off gap at same cap ----
    if "thinking" in m:
        piv = m.pivot_table(index="task_type", columns="thinking",
                            values="out_len_unc", aggfunc="median")
        lines += ["## 中位真实长度：task × thinking", "", piv.round(0).to_markdown(), ""]

    with open(os.path.join(OUT, "uncapped_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines[:20]))
    print(f"\n-> {OUT}/uncapped_summary.md")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.hist(m["out_len_unc"].clip(upper=8192), bins=60, alpha=0.85)
        ax.set_xlabel("output tokens (8192 cap)"); ax.set_ylabel("count")
        ax.set_title(f"True length of samples censored in the main run (n={len(m)})")
        fig.tight_layout(); fig.savefig(os.path.join(FIGS, "uncapped_hist.png")); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 3.6))
        for th, sub in m.groupby("thinking"):
            ax.scatter(sub["prompt_tokens"], sub["out_len_unc"], s=5, alpha=0.35,
                       label=f"thinking={th}")
        ax.set_xscale("log"); ax.set_xlabel("prompt tokens"); ax.set_ylabel("output tokens")
        ax.legend(); ax.set_title("De-censored: output vs input")
        fig.tight_layout(); fig.savefig(os.path.join(FIGS, "uncapped_scatter.png")); plt.close(fig)
        print("figs written")
    except Exception as e:  # pragma: no cover
        print("plot failed:", e)


if __name__ == "__main__":
    main()
