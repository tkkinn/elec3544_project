#!/usr/bin/env python3
"""Statistics for the Goose x Qwen3-1.7B output-length study.

Primary target = `out_len_full`:
    the measured completion length, where samples that hit their configured
    `max_tokens` were re-run with a ceiling of 8192 (results/uncapped.jsonl).
    `out_len` keeps the *as-configured* (censored) length for comparison.

Outputs: reports/summary.md, reports/*.csv, reports/figs/*.png, reports/analysis.csv
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

import dataio

OUT = "reports"
FIGS = os.path.join(OUT, "figs")
RNG = np.random.default_rng(0)


def zh_ratio(s: str) -> float:
    if not s:
        return 0.0
    return sum(1 for c in s if "\u4e00" <= c <= "\u9fff") / max(1, len(s))


def text_feats(s: str) -> dict:
    words = re.findall(r"[A-Za-z']+", s)
    return {
        "input_chars": len(s),
        "input_words": len(words),
        "zh_char_ratio": zh_ratio(s),
        "has_code_fence": int("```" in s),
        "has_table": int(s.count("|") >= 6),
        "n_digits": sum(c.isdigit() for c in s),
        "n_newlines": s.count("\n"),
        "n_questions": s.count("?") + s.count("？"),
        "n_periods": s.count(".") + s.count("。"),
        "mean_line_len": float(np.mean([len(l) for l in s.split("\n")])) if s else 0.0,
        "unique_word_ratio": (len(set(w.lower() for w in words)) / len(words)) if words else 0.0,
        "ends_with_question": int(s.strip().endswith(("?", "？"))),
        "has_numbered_list": int(bool(re.search(r"(^|\n)\s*\d+[\.\)]", s))),
        "caps_ratio": sum(c.isupper() for c in s) / max(1, len(s)),
    }


def boot_ci(x, n=400):
    x = np.asarray(x, dtype=float)
    if len(x) < 3:
        return (np.nan, np.nan)
    means = [RNG.choice(x, size=len(x), replace=True).mean() for _ in range(n)]
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def ols(X: pd.DataFrame, y: np.ndarray):
    A = np.column_stack([np.ones(len(X)), X.values.astype(float)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return pd.Series(coef[1:], index=X.columns), (1 - ss_res / ss_tot if ss_tot else np.nan)


def load():
    design = pd.DataFrame([json.loads(l) for l in open("data/prompts.jsonl", encoding="utf-8")])
    rows = [json.loads(l) for l in open("results/merged.jsonl", encoding="utf-8")]
    rows = [
        row for row in rows
        if row.get("ok", True)
        and row.get("prompt_tokens") is not None
        and (row.get("total_tokens") is not None
             or row.get("tokens_ex_input") is not None
             or row.get("completion_tokens") is not None)
    ]
    r = pd.DataFrame(rows)
    df = design.merge(r, left_on="id", right_on="run_id", how="inner")
    print(f"merged {len(df)} / {len(design)} design rows")

    if os.path.exists("results/uncapped.jsonl"):
        unc = pd.DataFrame([json.loads(l) for l in
                            open("results/uncapped.jsonl", encoding="utf-8")])
        unc = unc[unc["ok"]].copy()
        unc["uncapped_tokens"] = dataio.tokens_excluding_input(unc)
        unc = unc.rename(columns={"finish_reason": "uncapped_finish"})
        df = df.merge(unc[["run_id", "uncapped_tokens", "uncapped_finish"]],
                      on="run_id", how="left")
    else:
        df["uncapped_tokens"], df["uncapped_finish"] = np.nan, None

    feats = df["prompt"].apply(text_feats).apply(pd.Series)
    df = pd.concat([df.reset_index(drop=True), feats], axis=1)
    df["tokens_ex_input"] = dataio.tokens_excluding_input(df)
    df["out_len"] = df["tokens_ex_input"].astype(float)
    df["out_len_full"] = df["uncapped_tokens"].fillna(df["out_len"]).astype(float)
    df["censored_orig"] = (df["finish_reason"] == "length").astype(int)
    df["censored_full"] = ((df["uncapped_finish"].fillna(df["finish_reason"])) == "length").astype(int)
    df["recovered"] = df["uncapped_tokens"].notna().astype(int)
    df["log_out"] = np.log1p(df["out_len_full"])
    df["log_in"] = np.log1p(df["prompt_tokens"].astype(float))
    df["out_in_ratio"] = df["out_len_full"] / df["prompt_tokens"].clip(lower=1)
    return df


CATS = ["task_type", "domain", "language", "length_bucket", "thinking", "constraint",
        "instruction_style", "system_style", "tools", "goose_mode", "fewshot_k"]
NUMS = ["prompt_tokens", "max_tokens", "temperature", "top_p", "presence_penalty",
        "zh_char_ratio", "n_digits", "n_questions", "n_newlines", "mean_line_len",
        "unique_word_ratio", "has_code_fence", "has_table", "tool_schema_chars"]

TARGET = "out_len_full"
MODEL_NAME = os.environ.get("STUDY_MODEL_NAME", "Qwen3-1.7B")


def main():
    os.makedirs(FIGS, exist_ok=True)
    df = load()
    df.to_csv(os.path.join(OUT, "analysis.csv"), index=False)
    y = df[TARGET]
    L = []

    # ------------------------------------------------------------ 1. overview
    q = y.quantile([0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    L += [f"# Goose × {MODEL_NAME} 输出长度研究", "",
          f"- 样本数 **{len(df)}**，每条 agent 任务最多 "
          f"{int(df['max_turns'].max()) if 'max_turns' in df else 1} 轮"
          f"（`goose run --max-turns ... --no-session`）",
          f"- 生成 token 用量（总 token 减输入 token，含 thinking，已消除 max_tokens 截断，n={len(df)}）：平均 **{y.mean():.0f}** / "
          f"中位 **{y.median():.0f}** / p90 **{q[0.9]:.0f}** / p99 **{q[0.99]:.0f}** tokens",
          f"- 按配置的 `max_tokens` 运行时截断率 **{df['censored_orig'].mean()*100:.1f}%**；"
          f"补跑后仍截断 **{df['censored_full'].mean()*100:.1f}%**",
          f"- 平均累计输入 {df['prompt_tokens'].mean():.0f} tokens（Goose system+工具模板约 "
          f"{(df['system_chars']/3.6).mean():.0f} tokens，占输入的 "
          f"{(df['system_chars']/3.6/df['prompt_tokens']).mean()*100:.0f}%）",
          f"- 平均时延 {df['latency'].mean():.2f}s（p90 {df['latency'].quantile(0.9):.2f}s）",
          f"- 输出/输入比中位数 {df['out_in_ratio'].median():.3f}", ""]
    L.append("| 分位 | 5% | 25% | 50% | 75% | 90% | 95% | 99% |")
    L.append("|---|---|---|---|---|---|---|---|")
    L.append("| generated tokens (total - input; incl. thinking) | "
             + " | ".join(f"{v:.0f}" for v in q.values) + " |")
    L.append("")

    # ------------------------------------------------------------ 1b. key drivers
    def gmean(c, v):
        s = df.loc[df[c] == v, TARGET]
        return s.mean() if len(s) else float("nan")
    th_on, th_off = gmean("thinking", "on"), gmean("thinking", "off")
    thinking_values = set(df["thinking"].dropna().unique())
    if {"on", "off"}.issubset(thinking_values):
        thinking_finding = (
            f"1. **思维链开关是压倒性主因**：thinking=on 平均 {th_on:.0f} tokens，"
            f"thinking=off 仅 {th_off:.0f} tokens（**{th_on/max(th_off,1):.1f}×**）。")
    else:
        thinking_finding = (
            f"1. **本轮全部开启 thinking**：生成 token 均值 {th_on:.0f}；"
            "数据中没有 thinking=off 样本，因此不比较开关差异。")
    task_hi = df.groupby("task_type")[TARGET].mean().idxmax()
    task_lo = df.groupby("task_type")[TARGET].mean().idxmin()
    ss = df.groupby("system_style")[TARGET].mean()
    L += ["## 关键发现", "",
          thinking_finding,
          f"2. **任务类型**：最高的 `{task_hi}` {df.groupby('task_type')[TARGET].mean().max():.0f}，"
          f"最低的 `{task_lo}` {df.groupby('task_type')[TARGET].mean().min():.0f}，"
          f"跨度约 {df.groupby('task_type')[TARGET].mean().max()/max(df.groupby('task_type')[TARGET].mean().min(),1):.1f}×。",
          f"3. **system prompt 风格**：custom_short {ss.get('custom_short', float('nan')):.0f} vs "
          f"goose_default {ss.get('goose_default', float('nan')):.0f} vs "
          f"custom_long {ss.get('custom_long', float('nan')):.0f} tokens。",
          f"4. **max_tokens 本身**会制造右删失：按配置运行时有 "
          f"{df['censored_orig'].mean()*100:.0f}% 被截断，不处理会系统性低估长输出。", ""]

    # ------------------------------------------------------------ 2. per feature
    for c in CATS:
        if c not in df:
            continue
        g = df.groupby(c)[TARGET]
        tab = pd.DataFrame({"n": g.size(), "mean": g.mean(), "median": g.median(),
                            "std": g.std(), "p90": g.quantile(0.9)})
        tab["ci_low"], tab["ci_high"] = zip(*[boot_ci(sub.values) for _, sub in df.groupby(c)[TARGET]])
        tab["trunc_frac"] = df.groupby(c)["censored_full"].mean()
        tab = tab.round(1).sort_values("mean", ascending=False)
        tab.to_csv(os.path.join(OUT, f"by_{c}.csv"))
        L += [f"## 按 `{c}` 分组（输出 tokens）", "", tab.to_markdown(), ""]

    # ------------------------------------------------------------ 3. correlations
    corr = {c: float(df[c].astype(float).corr(y, method="spearman"))
            for c in NUMS if c in df and df[c].notna().any()}
    corr = dict(sorted(corr.items(), key=lambda kv: -abs(kv[1])))
    L += ["## Spearman 相关（与输出长度）", "",
          pd.Series(corr).to_frame("rho").round(3).to_markdown(), ""]

    # ------------------------------------------------------------ 4. OLS
    cats = [c for c in CATS if c in df.columns]
    Xd = pd.get_dummies(df[cats].astype(str), drop_first=True, dtype=float)
    numcols = [c for c in ["log_in", "max_tokens", "temperature", "top_p", "presence_penalty",
                           "zh_char_ratio", "n_digits", "n_questions", "mean_line_len",
                           "unique_word_ratio", "tool_schema_chars"] if c in df.columns]
    N = df[numcols].astype(float)
    N = (N - N.mean()) / N.std().replace(0, 1)
    Xa = pd.concat([Xd, N], axis=1)
    Xa = Xa.loc[:, Xa.std() > 0]

    coefs, r2 = ols(Xa, y.values)
    coefs.sort_values(key=abs, ascending=False).to_frame("coef").to_csv(
        os.path.join(OUT, "ols_coefs.csv"))
    top = coefs.reindex(coefs.abs().sort_values(ascending=False).index)[:30]
    L += [f"## OLS（目标：输出 tokens）R² = {r2:.3f}", "", top.round(1).to_frame("coef").to_markdown(), ""]

    sub = df[df["censored_full"] == 0]
    Xl = pd.concat([Xd.loc[sub.index], N.loc[sub.index]], axis=1)
    Xl = Xl.loc[:, Xl.std() > 0]
    cl, r2l = ols(Xl, sub["log_out"].values)
    el = cl.reindex(cl.abs().sort_values(ascending=False).index)[:30]
    L += [f"## OLS（log(1+输出) ~ 特征，仅未截断 n={len(sub)}）R² = {r2l:.3f}", "",
          el.round(3).to_frame("coef").to_markdown(), ""]

    # ------------------------------------------------------------ 5. GBM
    imp = pd.Series(dtype=float)
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.inspection import permutation_importance
        from sklearn.model_selection import train_test_split
        Xtr, Xte, ytr, yte = train_test_split(Xa.values, y.values, test_size=0.2, random_state=0)
        m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.06,
                                          max_leaf_nodes=31, random_state=0)
        m.fit(Xtr, ytr)
        r2g = float(m.score(Xte, yte))
        idx = np.random.default_rng(0).choice(len(Xte), size=min(800, len(Xte)), replace=False)
        pi = permutation_importance(m, Xte[idx], yte[idx], n_repeats=5, random_state=0)
        imp = pd.Series(pi.importances_mean, index=Xa.columns).sort_values(ascending=False)
        imp.to_frame("importance").to_csv(os.path.join(OUT, "gbm_importance.csv"))
        L += [f"## 梯度提升树（留出集 R² = {r2g:.3f}）置换重要度 Top 20", "",
              imp.head(20).round(3).to_frame("perm_importance").to_markdown(), ""]
    except Exception as e:  # pragma: no cover
        L.append(f"sklearn 失败：{e}\n")

    # ------------------------------------------------------------ 6. interactions
    for a, b in [("task_type", "thinking"), ("max_tokens", "thinking"),
                 ("length_bucket", "thinking"), ("constraint", "thinking"),
                 ("temperature", "thinking")]:
        if a in df and b in df:
            piv = df.pivot_table(index=a, columns=b, values=TARGET, aggfunc="mean")
            piv.round(1).to_csv(os.path.join(OUT, f"inter_{a}_x_{b}.csv"))
            L += [f"## 交互：`{a}` × `{b}`（均值 tokens）", "", piv.round(1).to_markdown(), ""]

    rows = []
    for t, s in df[df.censored_full == 0].groupby("task_type"):
        if len(s) > 30 and s["log_in"].std() > 0:
            b = np.polyfit(s["log_in"], s["log_out"], 1)
            rows.append({"task_type": t, "n": len(s), "elasticity": round(float(b[0]), 4),
                         "spearman_in_out": round(float(s["prompt_tokens"].corr(
                             s[TARGET], method="spearman")), 3)})
    if rows:
        el_tab = pd.DataFrame(rows).sort_values("elasticity", ascending=False)
        el_tab.to_csv(os.path.join(OUT, "elasticity_by_task.csv"), index=False)
        L += ["## 输入长度弹性（log-log 斜率，未截断样本）", "",
              el_tab.to_markdown(index=False), ""]

    # ------------------------------------------------------------ 6b. censoring
    rec = df[df["recovered"] == 1]
    if len(rec):
        L += ["## 截断补跑：被截断样本的真实长度", "",
              f"- 补跑 {len(rec)} 条（每请求上限提到 8192），其中仍截断 {rec['censored_full'].sum()} 条",
              f"- 原截断值平均 {rec['out_len'].mean():.0f} → 真实平均 "
              f"**{rec['out_len_full'].mean():.0f}** tokens（被低估 "
              f"{rec['out_len_full'].mean()/rec['out_len'].mean():.2f}×）",
              f"- 真实长度分位：p50 {rec[TARGET].median():.0f} / p90 "
              f"{rec[TARGET].quantile(0.9):.0f} / max {rec[TARGET].max():.0f}", ""]
        by_mt = rec.groupby("max_tokens").agg(n=(TARGET, "size"), capped_mean=("out_len", "mean"),
                                              true_mean=(TARGET, "mean"))
        by_mt.round(1).to_csv(os.path.join(OUT, "censoring_by_max_tokens.csv"))
        L += [by_mt.round(1).to_markdown(), ""]

    # ------------------------------------------------------------ 7. plots
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"figure.dpi": 130, "font.size": 9})

        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.hist(df[TARGET], bins=90)
        ax.set_xlabel("output tokens"); ax.set_ylabel("count")
        ax.set_title("Output length distribution (censoring corrected)"); fig.tight_layout()
        fig.savefig(os.path.join(FIGS, "hist_out_len.png")); plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4.2))
        order = df.groupby("task_type")[TARGET].median().sort_values().index
        ax.boxplot([df.loc[df.task_type == t, TARGET] for t in order],
                   labels=order, vert=False, showfliers=False)
        ax.set_xlabel("output tokens"); ax.set_title("Output length by task type")
        fig.tight_layout(); fig.savefig(os.path.join(FIGS, "by_task.png")); plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.6, 4.2))
        for th, s in df.groupby("thinking"):
            ax.scatter(s["prompt_tokens"], s[TARGET], s=4, alpha=0.25, label=f"thinking={th}")
        ax.set_xscale("log"); ax.set_yscale("symlog")
        ax.set_xlabel("prompt tokens (log)"); ax.set_ylabel("output tokens (symlog)")
        ax.legend(); ax.set_title("Output vs input length"); fig.tight_layout()
        fig.savefig(os.path.join(FIGS, "scatter_input_out.png")); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4.2))
        t = coefs.reindex(coefs.abs().sort_values(ascending=False).index)[:16][::-1]
        ax.barh(range(len(t)), t.values)
        ax.set_yticks(range(len(t))); ax.set_yticklabels(t.index, fontsize=7)
        ax.set_xlabel("OLS coefficient (tokens)"); ax.set_title("Strongest drivers")
        fig.tight_layout(); fig.savefig(os.path.join(FIGS, "ols_drivers.png")); plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.6, 4))
        df.pivot_table(index="task_type", columns="thinking", values=TARGET,
                       aggfunc="mean").plot(kind="bar", ax=ax)
        ax.set_ylabel("mean output tokens"); ax.set_title("task x thinking")
        fig.tight_layout(); fig.savefig(os.path.join(FIGS, "task_thinking.png")); plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 4))
        df.groupby("max_tokens")["censored_orig"].mean().plot(kind="bar", ax=ax)
        ax.set_ylabel("fraction truncated"); ax.set_title("Truncation rate by max_tokens")
        fig.tight_layout(); fig.savefig(os.path.join(FIGS, "truncation.png")); plt.close(fig)

        if len(imp):
            fig, ax = plt.subplots(figsize=(7, 5))
            ii = imp.head(18)[::-1]
            ax.barh(range(len(ii)), ii.values)
            ax.set_yticks(range(len(ii))); ax.set_yticklabels(ii.index, fontsize=7)
            ax.set_xlabel("permutation importance (R2 drop)")
            ax.set_title("Gradient boosting feature importance")
            fig.tight_layout(); fig.savefig(os.path.join(FIGS, "gbm_importance.png")); plt.close(fig)
        L += [f"图表：`{FIGS}`", ""]
    except Exception as e:  # pragma: no cover
        L.append(f"绘图失败：{e}\n")

    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L[:16]))
    print(f"\n-> {OUT}/summary.md")


if __name__ == "__main__":
    main()
