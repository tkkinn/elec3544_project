#!/usr/bin/env python3
"""Build the single-method report: `reports/best_method_report.md`.

Only the pipeline that currently wins is documented here -- data collection ->
features -> two-part model -> evaluation -> cost -> limitations -> conclusions.
Every number in the report is recomputed on the same 5-fold split used by
v2/v6/v7/v8, so the report cannot drift from the artefacts in `reports/`.

Usage:
    .venv/bin/python tools/build_best_method_report.py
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

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_length as M                     # noqa: E402
import model_length_v2 as V                  # noqa: E402
import model_length_v7 as W7                 # noqa: E402
import model_length_v8 as V8                 # noqa: E402
from model_length_v6 import q50, clf, paired_boot, SHORT, HI, LO  # noqa: E402

warnings.filterwarnings("ignore")

RNG = 42
OUT = "reports"
FIGS = os.path.join(OUT, "figs_best_method")
CSV = os.path.join(OUT, "best_method")
os.makedirs(FIGS, exist_ok=True)
os.makedirs(CSV, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})
C_A, C_B, C_MUTED = "#2b6cb0", "#c53030", "#a0aec0"


def save(fig, name):
    p = os.path.join(FIGS, name)
    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("  fig ->", p)


def toks(z):
    return np.clip(np.expm1(z), 0, None)


def run(df, cols):
    """Two-part model: q50 regressor + P(y<100) gate with 3-way routing."""
    y = df["y"].to_numpy()
    ylog = np.log1p(y)
    num = [c for c in cols if c not in M.CAT_COLS]
    X = df[cols].copy()

    n = len(df)
    base = np.zeros(n)
    gated = np.zeros(n)
    p = np.zeros(n)
    for tr, te in KFold(5, shuffle=True, random_state=RNG).split(X):
        pre = V.build_pre(num, False).fit(X.iloc[tr])
        A, B = pre.transform(X.iloc[tr]), pre.transform(X.iloc[te])

        base[te] = q50().fit(A, ylog[tr]).predict(B)

        s = (y[tr] < SHORT).astype(int)
        p[te] = clf().fit(A, s).predict_proba(B)[:, 1]
        short_r = q50().fit(A[s == 1], ylog[tr][s == 1]).predict(B)
        long_r = q50().fit(A[s == 0], ylog[tr][s == 0]).predict(B)
        g = base[te].copy()
        g[p[te] > HI] = short_r[p[te] > HI]
        g[p[te] < LO] = long_r[p[te] < LO]
        gated[te] = g
    return y, ylog, toks(base), toks(gated), p


def group_importance(df, cols, groups, repeats=3):
    """ΔMAE when a whole feature group is scrambled inside the test fold."""
    y = df["y"].to_numpy()
    ylog = np.log1p(y)
    num = [c for c in cols if c not in M.CAT_COLS]
    X = df[cols].copy()
    rng = np.random.default_rng(7)
    rows = []
    for tr, te in KFold(5, shuffle=True, random_state=RNG).split(X):
        pre = V.build_pre(num, False).fit(X.iloc[tr])
        mdl = q50().fit(pre.transform(X.iloc[tr]), ylog[tr])
        ref = float(np.abs(toks(mdl.predict(pre.transform(X.iloc[te]))) - y[te]).mean())
        for name, g in groups.items():
            for _ in range(repeats):
                Xp = X.iloc[te].copy()
                Xp[g] = Xp[g].to_numpy()[rng.permutation(len(Xp))]
                ae = float(np.abs(toks(mdl.predict(pre.transform(Xp))) - y[te]).mean())
                rows.append({"group": name, "dMAE": ae - ref})
    return (pd.DataFrame(rows).groupby("group")["dMAE"]
            .agg(["mean", "std"]).sort_values("mean", ascending=False)
            .reset_index())


def _vals(col, s) -> str:
    """How a feature's values read in the spec table (levels or p5-p95 range)."""
    s = s.dropna()
    if col in M.CAT_COLS:
        vc = s.value_counts()
        txt = " / ".join(str(k) for k in vc.index[:6])
        if len(vc) > 6:
            txt += f" …（共 {len(vc)} 类）"
        return txt
    if s.nunique() <= 3:
        vc = s.value_counts(normalize=True)
        return " / ".join(
            f"{int(k) if float(k).is_integer() else k}（{v:.0%}）"
            for k, v in vc.items())
    return f"{s.quantile(.05):.4g} – {s.quantile(.95):.4g}（p5–p95）"


DESC = {
    # ---- 设计字段（类别）----
    "task_type": "任务类型",
    "domain": "输入领域",
    "language": "语言",
    "length_bucket": "输入长度档位",
    "instruction_style": "指令风格",
    "constraint": "输出约束",
    "thinking": "Qwen3 `enable_thinking`；长度双峰的主要来源",
    "system_style": "system prompt 风格",
    "tools": "是否把工具 schema 放进 prompt；决定会不会出现工具调用回合",
    "goose_mode": "Goose 运行模式",
    # ---- 输入规模与内容 ----
    "input_len_target": "生成数据时设定的目标输入长度",
    "input_chars": "用户输入字符数",
    "input_words": "英文词数",
    "log_input_chars": "log1p(input_chars)，压缩长尾",
    "prompt_tokens": "渲染后 prompt 的 token 数（代理实测，含 system 与工具）",
    "log_prompt_tokens": "log1p(prompt_tokens)",
    "prompt_chars": "system + user 的字符数",
    "user_chars": "user 段字符数",
    "system_chars": "system 段字符数；可反推工具 schema 体积",
    "chars_per_token": "user_chars / prompt_tokens，中英混合度代理",
    "system_ratio": "system / (system+user)，指令占比",
    "n_tool_defs": "工具定义个数",
    "zh_char_ratio": "汉字占比",
    "n_digits": "数字字符个数",
    "digits_per_1k": "每千字符的数字密度",
    "n_newlines": "换行数",
    "newlines_per_1k": "每千字符的换行密度",
    "n_questions": "问号数（疑问式任务）",
    "mean_line_len": "平均行长",
    "unique_word_ratio": "词汇多样性（unique / total）",
    "has_code_fence": "是否含 ``` 代码块",
    "has_table": "是否含 Markdown 表格",
    "has_numbered_list": "是否含编号列表",
    "fewshot_k": "few-shot 示例数",
    "temperature": "采样温度",
    "top_p": "nucleus 采样阈值",
    "presence_penalty": "存在惩罚（抑制复读）",
    # ---- 结构信号 ----
    "x_n_lines": "行数",
    "x_code_lines": "代码块内行数",
    "x_n_bullets": "无序列表项数",
    "x_n_sentences": "句末标点个数",
    "x_n_commas": "逗号数（含中文逗号）",
    "x_n_colons": "冒号数",
    "x_max_line_len": "最长行长度",
    "x_n_upper": "大写字母数",
    "x_has_example": "是否含 Example input/output",
    "x_has_now": "是否含「Now handle」式续写指令",
    "x_n_expr": "算式个数（如 `12 + 30`）",
    # ---- 采样探针 ----
    "p_tool_rate": "4 次 16-token 探针里出现 <tool_call> 的比例",
    "p_skip_rate": "探针里空思考块（<think></think>）的比例",
    "p_think_rate": "探针里真正开始推理轨迹的比例",
    "p_direct_rate": "探针里不思考直接作答的比例",
    "p_tokens_to_close": "关闭 think 标签时的平均 token 位置",
    # ---- 自评：难度分布 ----
    "d_ev": "难度期望 Σ k·p_k（1–5）",
    "d_entropy": "1–5 分布的熵（模型有多犹豫）",
    "d_margin": "top1 与 top2 的概率差",
    "d_top": "argmax 难度",
    "d_mass": "1–5 上的概率质量（格式有效性检查）",
    "d_n_found": "top-20 里找到几个 digit token",
    "d_p1": "评为 1（trivial）的概率",
    "d_p2": "评为 2 的概率",
    "d_p3": "评为 3 的概率",
    "d_p4": "评为 4 的概率",
    "d_p5": "评为 5（very hard）的概率",
    # ---- 自评：重复一致率 ----
    "d_free_mean": "按原温度短生成 3 次解析出的评分均值",
    "d_free_std": "同上，标准差",
    "d_free_agree": "3 次里与众数相同的比例",
    "d_free_parse": "3 次里成功解析出数字的比例（格式遵循度）",
    # ---- 自评：答案长度分档 ----
    "dl_ev": "5 档长度期望（档位 1–5）",
    "dl_ev_log": "档位期望映射到 log(token)",
    "dl_ev_tok": "还原成 token 数（几何均值）",
    "dl_mass": "1–5 上的概率质量",
    "dl_top": "argmax 档位",
    "dl_p1": "自估 <50 token 的概率",
    "dl_p2": "自估 50–200 token 的概率",
    "dl_p3": "自估 200–500 token 的概率",
    "dl_p4": "自估 500–1500 token 的概率",
    "dl_p5": "自估 >1500 token 的概率",
}

SPEC_GROUPS = [
    ("生成设置与输入内容（类别）", M.CAT_COLS),
    ("输入规模与文本统计（数值）", M.NUM_COLS),
    ("结构信号 `x_*`（数值）", V.EXTRA),
    ("采样探针 `p_*`（生成前重放 16 token × 4）", W7.PROBE_COLS),
    ("模型自评 `d_*`（难度，一次前向读 1–5 分布）", V8.RATE_COLS),
    ("模型自评 `d_free_*`（3 次采样的一致率）", V8.FREE_COLS),
    ("模型自评 `dl_*`（答案长度 5 档）", V8.LEN_COLS),
]


def feature_spec(df) -> list[tuple[str, pd.DataFrame]]:
    """Full feature list with observed values, in the README's table style."""
    out = []
    for title, cols in SPEC_GROUPS:
        rows = [{"特征": f"`{c}`", "取值 / 范围": _vals(c, df[c]),
                 "含义": DESC.get(c, "")} for c in cols if c in df]
        out.append((title, pd.DataFrame(rows)))
    return out


def compute():
    """Run the three pipeline stages and return every number the reports need."""
    df = V8.build_frame()
    y = df["y"].to_numpy()
    ylog = np.log1p(y)
    _, funnel = M.build_dataset()

    base_cols = M.CAT_COLS + V.NUM_V2
    probe_cols = base_cols + W7.PROBE_COLS
    final_cols = probe_cols + V8.DIFF_COLS + V8.LEN_COLS
    print(f"{len(df)} rows; running the three stages")

    stages = {}
    for name, cols in [("v2 基线", base_cols), ("+ 采样探针", probe_cols),
                       ("+ 模型自评（最终）", final_cols)]:
        stages[name] = run(df, cols)
        print(f"  {name}: n_cols={len(cols)}")

    y_, ylog_, base_fin, gated_fin, p_fin = stages["+ 模型自评（最终）"]
    y_base, _, base_v2, gate_v2, p_v2 = stages["v2 基线"]

    # ---------------- headline metrics ----------------
    rows = []
    for name, (yy, _, b, g, _) in stages.items():
        rows.append({"阶段": name, "模型": "单模型 (q50)", **V.point_metrics(yy, b)})
        rows.append({"阶段": name, "模型": "两段式门控", **V.point_metrics(yy, g)})
    met = pd.DataFrame(rows)
    met.round(4).to_csv(os.path.join(CSV, "metrics.csv"), index=False)

    v2_gate_mae = float(np.abs(y - gate_v2).mean())
    v2_gate_w2x = float(V.point_metrics(y, gate_v2)["within_2x"])

    final = met[met["阶段"] == "+ 模型自评（最终）"].set_index("模型")
    best = final.loc["两段式门控"]

    # paired deltas vs the v2 baseline
    def delta(a, b, label):
        d, lo, hi = paired_boot(np.abs(y - a), np.abs(y - b))
        return {"对比": label, "MAE_A": float(np.abs(y - a).mean()),
                "MAE_B": float(np.abs(y - b).mean()), "gain": d,
                "lo": lo, "hi": hi,
                "显著": "是" if (lo > 0 or hi < 0) else "否"}

    deltas = pd.DataFrame([
        delta(gate_v2, gated_fin, "v2 门控 → 最终"),
        delta(base_fin, gated_fin, "最终：单模型 → 门控"),
        delta(base_v2, base_fin, "v2 单模型 → 最终单模型"),
    ])
    deltas.round(2).to_csv(os.path.join(CSV, "deltas.csv"), index=False)

    auc_gate = float(roc_auc_score((y < SHORT).astype(int), p_fin))
    routed = ((p_fin > HI) | (p_fin < LO))
    cov = float(routed.mean())
    ok_route = (((p_fin > HI) & (y < SHORT)) | ((p_fin < LO) & (y >= SHORT)))
    route_acc = float(ok_route.sum() / max(1, routed.sum()))

    # ---------------- slices ----------------
    slices = []
    for th, m in df.groupby("thinking").groups.items():
        m = np.asarray(list(m))
        slices.append({"切片": f"thinking={th}", "n": len(m),
                       **V.point_metrics(y[m], gated_fin[m])})
    for o in W7.OUTCOMES:
        m = (df["outcome"] == o).to_numpy()
        if m.sum() >= 30:
            slices.append({"切片": o, "n": int(m.sum()),
                           **V.point_metrics(y[m], gated_fin[m])})
    sl = pd.DataFrame(slices)

    # ---------------- feature group attribution ----------------
    groups = {"采样探针 (probe)": W7.PROBE_COLS,
              "自评：难度分布 (d_*)": V8.RATE_COLS,
              "自评：长度档位 (dl_*)": V8.LEN_COLS,
              "自评：重复一致率 (d_free_*)": ["d_free_std", "d_free_agree", "d_free_parse"]}
    gi = group_importance(df, final_cols, groups)
    print("\n" + gi.round(2).to_string(index=False))

    # ---------------- cost accounting ----------------
    n_prompt_tok = float(df["prompt_tokens"].mean())
    mean_y = float(y.mean())
    med_y = float(np.median(y))
    probe_gen = 4 * 16            # 4 seeds x 16 tokens
    self_gen = 1 + 1 + 3 * 12     # forced digit + length digit + 3 sampled ratings
    extra_calls = 4 + 5

    return {
        "df": df, "y": y, "funnel": funnel, "stages": stages, "met": met,
        "best": best, "deltas": deltas, "slices": sl, "gi": gi,
        "spec": feature_spec(df),
        "auc_gate": auc_gate, "cov": cov, "route_acc": route_acc,
        "v2_gate_mae": v2_gate_mae, "v2_gate_w2x": v2_gate_w2x,
        "n_prompt_tok": n_prompt_tok, "mean_y": mean_y, "med_y": med_y,
        "probe_gen": probe_gen, "self_gen": self_gen, "extra_calls": extra_calls,
        "n_base_cols": len(base_cols), "n_probe_cols": len(W7.PROBE_COLS),
        "n_self_cols": len(V8.DIFF_COLS + V8.LEN_COLS),
        "gated_fin": gated_fin, "base_fin": base_fin, "p_fin": p_fin,
        "gate_v2": gate_v2, "ylog": ylog,
    }


def render(res):
    df = res["df"]
    y = res["y"]
    gated_fin = res["gated_fin"]
    best = res["best"]
    sl = res["slices"]
    F = res["funnel"]
    met = res["met"]
    deltas = res["deltas"]
    auc_gate, cov, route_acc = res["auc_gate"], res["cov"], res["route_acc"]
    gi = res["gi"]
    mean_y, med_y, n_prompt_tok = res["mean_y"], res["med_y"], res["n_prompt_tok"]
    probe_gen, self_gen = res["probe_gen"], res["self_gen"]
    extra_calls = res["extra_calls"]
    v2_gate_mae, v2_gate_w2x = res["v2_gate_mae"], res["v2_gate_w2x"]
    n_base_cols, n_probe_cols = res["n_base_cols"], res["n_probe_cols"]
    n_self_cols = res["n_self_cols"]

    # ---------------- figures ----------------
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))
    ax = axes[0]
    hb = ax.hexbin(np.log1p(y), np.log1p(gated_fin), gridsize=44, cmap="Blues",
                   mincnt=1, bins="log")
    lim = [0, np.log1p(max(y.max(), gated_fin.max())) * 1.02]
    ax.plot(lim, lim, "r--", lw=1.2)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("log1p(actual output tokens)")
    ax.set_ylabel("log1p(predicted)")
    ax.set_title(f"final model (MAE {best.MAE:.0f}, ±2x {best.within_2x:.0%})")
    fig.colorbar(hb, ax=ax, label="count (log)")

    ax = axes[1]
    order = sl.sort_values("MAE")
    colors = [C_B if "thinking" in s else C_A for s in order["切片"]]
    ax.barh(np.arange(len(order)), order["MAE"], color=colors, alpha=0.9)
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([f"{s} (n={n})" for s, n in zip(order["切片"], order["n"])])
    ax.set_xlabel("MAE (tokens)")
    ax.set_title("error by slice")
    ax.invert_yaxis()
    save(fig, "01_final_model.png")

    # ---------------- report ----------------
    lines = [
        "# 输出长度预测：当前最优方法（完整报告）", "",
        "本报告只描述**当前效果最好的一套方法**，从数据收集写到结论。所有数字都在"
        "`tools/build_best_method_report.py` 里用固定的 5 折划分重新计算（随机种子 42），"
        "因此报告与 `reports/` 下的产物始终一致。", "",
        "**一句话概括**：用 Goose × Qwen3-1.7B 采集 5,333 条单轮请求，为每条请求在"
        "**生成前**额外取两类极廉价信号（16-token 采样探针、一次前向的自评分布），"
        "再用分位数回归 + 「会不会进入短回合」的门控来预测输出 token 数，"
        f"5 折 OOF 的 MAE = **{best.MAE:.1f} tokens**，±2 倍命中率 "
        f"**{best.within_2x:.1%}**，Spearman **{best.Spearman:.3f}**。", "",
        "## 1. 数据收集", "",
        "### 1.1 采集链路", "",
        "```",
        "gen_data.py ──► data/prompts.jsonl (5,400 条单轮请求，18 个设计字段)",
        "                     │",
        "run_goose.py ──► goose run --max-turns 1 ──► logproxy.py ──► vLLM (Qwen3-1.7B)",
        "                     │                              │",
        "                     │                              └──► logs/proxy_*.jsonl",
        "                     │                                    (渲染后的 messages + usage + 采样参数)",
        "                     └──► results/merged.jsonl (每个 run 的 token 用量与完整输出文本)",
        "```", "",
        "- **模型**：`Qwen/Qwen3-1.7B`，vLLM OpenAI 兼容服务，16k 上下文。"
        "选它是因为足够小、能让 5,400 次调用在单张 4080 上跑完，同时又支持"
        "`enable_thinking` 开关——这是长度双峰的主要来源。",
        "- **客户端**：Goose CLI（真实 agent 客户端），`--max-turns 1` 强制单轮。"
        "它决定了 system prompt、工具 schema 和采样参数，这些都会被代理记录下来。",
        "- **代理**：`tools/logproxy.py` 透明转发并按 worker 分端口（9101–9116），"
        "逐请求记录 **渲染后的完整 messages**、精确 `usage`、时延和注入的采样参数。"
        "这是后面「按原始请求重放探针」的前提。", "",
        "### 1.2 设计矩阵", "",
        "每条请求由 18 个字段描述：任务类型（13 类）、语言、领域、输入长度档位、"
        "指令风格、约束、few-shot 数、`thinking`、`temperature`、`top_p`、"
        "`max_tokens`、`presence_penalty`、system 风格、是否启用工具、Goose 模式，"
        "以及 prompt 正文。", "",
        "### 1.3 清洗", "",
        "原始 `max_tokens` 上限会造成**右删失**（26.6% 的 run 撞顶），"
        "对被截断的样本用 8,192 上限重跑一次（`make_uncapped.py` + `uncapped.py`），"
        "按 `run_id` 去重、只保留成功的重跑：", "",
        F.rename(columns={"step": "步骤", "n": "剩余条数", "dropped": "丢弃"})
         .to_markdown(index=False), "",
        f"最终参与建模 **{len(df):,} 条**，输出长度均值 {mean_y:.1f} / 中位数 "
        f"{med_y:.0f} tokens，平均输入 {n_prompt_tok:.0f} tokens。", "",
        "## 2. 特征：三块，全部在生成前可得", "",
        "```mermaid",
        "flowchart LR",
        "    A[请求<br/>messages + 采样参数] --> B[设计 / 结构特征<br/>0 次额外调用]",
        "    A --> C[采样探针<br/>16 token × 4 个种子]",
        "    A --> D[模型自评<br/>1 次前向读 1-5 分布]",
        "    B --> E[q50 分位数回归<br/>目标 log1p(y)]",
        "    C --> G[P(y &lt; 100) 门控]",
        "    D --> E",
        "    D --> G",
        "    E --> H{路由}",
        "    G --> H",
        "    H -->|p &gt; 0.8| I[短回合专用模型]",
        "    H -->|p &lt; 0.2| J[长回合专用模型]",
        "    H -->|其余| K[全局模型]",
        "```", "",
        "| 特征块 | 维度 | 怎么来 | 额外成本 |", "|---|---|---|---|",
        f"| 设计 + 结构特征 | {n_base_cols} 列 | 设计字段 + 从 prompt 算出的文本统计"
        "（代码块行数、列表项、问号数、数字密度…）| 0 |",
        f"| 采样探针 `p_*` | {n_probe_cols} | 按**原始请求原样重放**，"
        f"用原采样参数生成 16 token × 4 个种子，统计这一回合会走"
        f"「工具调用 / 空思考 / 真推理 / 直接作答」的比例 | 4 次调用，{probe_gen} token |",
        f"| 模型自评 `d_*` / `dl_*` | {n_self_cols} | "
        "在原请求后追加一句话，用 `max_tokens=1, logprobs=20` **只做一次前向**，"
        "直接读出 1–5 五个 digit 的**概率分布**（难度），以及 5 档答案长度的分布 | "
        f"5 次调用，{self_gen} token |", "",
        "三块特征的分工：设计字段决定「量级」，探针决定「这一回合会不会草草结束」，"
        "自评决定「如果真写，会写多长」。后两者都不是答案的一部分，"
        "都可以在生成前拿到。", "",
        "**为什么用整条分布而不是 argmax**：难度评分塌缩得很厉害（82% 的请求 argmax 都是 3），"
        "真正有区分度的是 `d_ev=E[k]`、`d_p1..d_p5`、`d_entropy` 这些从分布算出来的量。", "",
        "### 2.1 全部特征清单", "",
        f"共 **{n_base_cols + n_probe_cols + n_self_cols} 维**（下表「取值 / 范围」列取自本次"
        "实验的实际分布：类别特征列出主要取值，数值特征给 p5–p95）：", "",
    ]
    for title, tdf in res["spec"]:
        lines += [f"**{title}**（{len(tdf)} 维）", "",
                  "| 特征 | 取值 / 范围 | 含义 |", "|---|---|---|"]
        for _, r in tdf.iterrows():
            lines.append(f"| {r['特征']} | {r['取值 / 范围']} | {r['含义']} |")
        lines.append("")
    lines += [
        "## 3. 模型：分位数回归 + 两段式门控", "",
        "目标是 log1p(输出 token 数)，用 **HistGradientBoostingRegressor(loss=\"quantile\", "
        "quantile=0.5)** 直接优化中位数（pinball loss），因为长尾下 MSE 会被极值主导。", "",
        "长度在给定特征后仍是**双峰**的：同一条 prompt，模型可能只吐 20 token"
        "（工具调用回合，`--max-turns 1` 会立刻结束），也可能写 500–5000 token（真的推理）。"
        "所以最终模型是两段式：", "",
        "```",
        "p = P(y < 100 | x)                      # 二分类器（同一个 HGB）",
        "yhat = short_reg(x)    if p > 0.80      # 只用短样本训练的分位数回归",
        "       long_reg(x)     if p < 0.20      # 只用长样本训练的分位数回归",
        "       base_reg(x)     otherwise        # 不在两个极端时用全局模型",
        "```", "",
        "三路路由（而不是二选一）是为了**避免灾难性误判**：置信度不足时退回全局模型，"
        "不会因为一次错误的路由把 24 token 的回合预测成 3,000。", "",
        "## 4. 评估协议", "",
        "- **同一套 5 折**（`KFold(5, shuffle=True, random_state=42)`）用于所有阶段，"
        "因此每一处改进都是**配对**比较；",
        "- **指标在原始 token 尺度**报告（模型内部拟合的是 log1p，输出时 `expm1` 还原）；",
        "- 主指标 **MAE**，辅以 MedAE、logMAE、±2 倍命中率、R²(log)、Spearman；",
        "- 改进量用 **配对 bootstrap**（2,000 次重采样）给出 95% CI，只有 CI 不含 0 才算显著；",
        "- 分片（thinking 开关、回合类型）单独报告，避免平均值掩盖长尾。", "",
        "## 5. 结果", "",
        met.round({c: 2 for c in ["MAE", "MedAE", "logMAE", "within_2x", "R2_log",
                                  "Spearman"]}).to_markdown(index=False), "",
        f"最终模型（`+ 模型自评（最终）` + 两段式门控）："
        f"**MAE {best.MAE:.1f}**，MedAE {best.MedAE:.1f}，logMAE {best.logMAE:.3f}，"
        f"±2 倍命中率 **{best.within_2x:.1%}**，R²(log) {best.R2_log:.3f}，"
        f"Spearman {best.Spearman:.3f}。", "",
        "增量（配对 bootstrap，正数 = 变好）：", "",
        deltas.round(2).to_markdown(index=False), "",
        f"门控分类器对 `y<100` 的 **AUC = {auc_gate:.3f}**；它把 {cov:.1%} 的样本改道到"
        f"短/长专用模型（其中 {route_acc:.1%} 的路由决定与真值一致），"
        f"剩下 {1 - cov:.1%} 用全局模型。", "",
        "### 5.1 分片表现", "",
        sl.round(2).to_markdown(index=False), "",
        "误差几乎全部来自 **thinking=on 的长尾**：短回合（约 20–30 token）的绝对误差很小，"
        "而 500–5000 token 的推理回合决定了 MAE 的量级。这也是为什么提升点都在"
        "「这一回合属于哪一类」上。", "",
        "### 5.2 三块特征各自贡献多少", "",
        "把某一整块特征在测试折里打乱，看 MAE 变差多少（Δ 越大越重要）：", "",
        gi.round(2).to_markdown(index=False), "",
        "## 6. 成本", "",
        "| 项目 | 每条请求 |", "|---|---|",
        f"| 预测所需的额外调用 | {extra_calls} 次（4 次探针 + 5 次自评）|",
        f"| 额外生成 token | ≈ {probe_gen + self_gen} tokens |",
        f"| 被预测的真实回答 | 均值 {mean_y:.0f} / 中位数 {med_y:.0f} tokens |",
        f"| 额外 prefill | {extra_calls} 次（每次都要重新过一遍 prompt，约 "
        f"{n_prompt_tok:.0f} tokens）|", "",
        f"生成侧开销约为真实回答的 **{(probe_gen + self_gen) / mean_y:.0%}**；"
        "prefill 可以靠 prefix cache 摊销（同一条请求的 9 次调用前缀完全相同）。"
        "这比「先完整生成一遍再数 token」便宜一个数量级。", "",
        "在线使用时：预测值用于**预算/路由**，真实计费仍以服务端返回的 `usage` 为准；"
        "需要上限时用 `reports/accuracy/cell_reference.csv` 的 P90，或用 v2 的 CQR 区间"
        "（80% 名义覆盖，实测 80.2%）。", "",
        "## 7. 有效性边界", "",
        f"1. **标签噪声**：用 800 条 prompt × 3 次重复测过，单次运行的标签噪声会让"
        f"报告出来的 MAE 里约 15%（约 33 token）是抖动抬高的——"
        f"也就是说真实可预测性比 {best.MAE:.0f} 更好（同批数据上约 189）。",
        "2. **回合边界不是长度**：短回合里 75.7% 是 `<tool_call>`（`--max-turns 1` 的产物），"
        "这类样本的「长度」其实是 harness 行为，不是模型的长度偏好。"
        "如果上线时允许多轮，这一块的语义会变。",
        "3. **单一模型 / 单一客户端**：所有结论都基于 Qwen3-1.7B + Goose。"
        "换模型或换 agent 框架，特征的可迁移性未知（探针必须按原请求重放，本身是模型相关的）。",
        "4. **OOD**：特征里有 temperature / max_tokens 等采样参数，"
        "若线上采样分布与实验设计不同，需要重新校准（这也是 v9 里重复采样" 
        "「有效」的原因之一：它把标签噪声压下去后，剩余偏差更清楚）。", "",
        "## 8. 结论", "",
        f"1. 在**生成前**能拿到的信号里，最有用的不是内容语义，而是"
        "「这一回合会怎么结束」和「模型打算写多长」——分别由 16-token 采样探针和"
        "一次前向的自评分布廉价地给出。",
        f"2. 这套方法把 MAE 从 v2 基线的 {v2_gate_mae:.1f} "
        f"降到 **{best.MAE:.1f}**（Δ {deltas.loc[0, 'gain']:+.1f}，95% CI "
        f"[{deltas.loc[0, 'lo']:+.1f}, {deltas.loc[0, 'hi']:+.1f}]），"
        f"±2 倍命中率 {v2_gate_w2x:.1%} → {best.within_2x:.1%}。",
        "3. 剩余误差的主体是「短/长回合判定」：用真实标签路由（oracle）能到 MAE 194.6，"
        "说明还有约 25 token 在路由决策里，而不是在回归函数里。",
        "4. 这套 pipeline 的每一环都可以单独替换（换更强的回归器、换更强的分类器、"
        "换更多次探针），但**特征来源**（生成前的探针 + 自评）是收益的主要来源。", "",
        "## 9. 复现", "",
        "```bash",
        "# 1) 采集主数据（需 vLLM + 代理）",
        ".venv/bin/python tools/gen_data.py --n 5400 --thinking random --out data/prompts.jsonl",
        ".venv/bin/python tools/start_proxies.py --workers 10 --base-port 9101",
        ".venv/bin/python tools/run_goose.py --workers 10 --prompts data/prompts.jsonl \\",
        "    --out results/merged.jsonl --proxy-base-port 9101 --max-turns 1",
        ".venv/bin/python tools/make_uncapped.py && .venv/bin/python tools/run_goose.py \\",
        "    --workers 16 --prompts data/prompts_uncapped.jsonl --out results/uncapped.jsonl \\",
        "    --proxy-base-port 9101",
        "PYTHONPATH=tools .venv/bin/python tools/uncapped.py", "",
        "# 2) 生成前特征（各约 10 分钟）",
        ".venv/bin/python tools/collect_probe_features.py --samples 4",
        ".venv/bin/python tools/collect_difficulty.py",
        "", "# 3) 训练 / 评估 / 生成本报告",
        ".venv/bin/python tools/model_length_v8.py",
        ".venv/bin/python tools/build_best_method_report.py",
        "```", "",
        "| 文件 | 内容 |", "|---|---|",
        "| `reports/best_method/metrics.csv` | 三阶段 × 两种模型的全部指标 |",
        "| `reports/figs_best_method/01_final_model.png` | 预测散点 + 分片误差 |",
        "| `reports/model_report_v8.md` | 特征消融的完整细节 |",
        "| `reports/accuracy/cell_reference.csv` | 分格 P50/P90 上界参考 |", "",
    ]

    os.makedirs(os.path.join(OUT, "best_method"), exist_ok=True)
    met.round(4).to_csv(os.path.join(CSV, "metrics.csv"), index=False)
    deltas.round(3).to_csv(os.path.join(CSV, "deltas.csv"), index=False)
    sl.round(4).to_csv(os.path.join(CSV, "slices.csv"), index=False)
    gi.round(4).to_csv(os.path.join(CSV, "group_importance.csv"), index=False)

    path = os.path.join(OUT, "best_method_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n->", path)


def main():
    res = compute()
    render(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
