#!/usr/bin/env python3
"""Build a PDF report for the full-thinking experiment."""
from __future__ import annotations

import argparse
import html
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from weasyprint import HTML


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "runs" / "thinking_on_20261106"


def image(run_dir: Path, relative: str, caption: str, width: str = "100%") -> str:
    path = (run_dir / "reports" / relative).resolve()
    if not path.is_file():
        return ""
    return (
        f'<figure><img src="{path.as_uri()}" style="width:{width}">'
        f"<figcaption>{html.escape(caption)}</figcaption></figure>"
    )


def table(frame: pd.DataFrame, formats: dict[str, str] | None = None) -> str:
    shown = frame.copy()
    for column, fmt in (formats or {}).items():
        if column in shown:
            shown[column] = shown[column].map(
                lambda value: fmt.format(value) if pd.notna(value) else "")
    shown = shown.fillna("")
    return shown.to_html(index=False, border=0, classes="tbl", escape=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if not (run_dir / "results" / "merged.jsonl").is_file():
        raise FileNotFoundError(f"experiment results not found under {run_dir}")
    output = args.output or run_dir / "reports" / "thinking_on_experiment_report.pdf"
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    os.chdir(run_dir)
    sys.path.insert(0, str(ROOT / "tools"))
    import dataio
    import model_length

    main_rows = dataio.load()
    uncapped = dataio.load("data/prompts_uncapped.jsonl", "results/uncapped.jsonl")
    uncapped = (uncapped.sort_values("out_len", ascending=False)
                .drop_duplicates("run_id", keep="first"))
    replacement = uncapped.set_index("run_id")["out_len"]
    corrected = main_rows["out_len"].copy()
    capped = main_rows["truncated"].astype(bool)
    corrected.loc[capped] = (
        main_rows.loc[capped, "run_id"].map(replacement)
        .fillna(main_rows.loc[capped, "out_len"])
    )
    final_censored = pd.Series(
        [
            bool(uncapped.set_index("run_id")["truncated"].get(run_id, is_capped))
            for run_id, is_capped in zip(main_rows["run_id"], capped)
        ],
        index=main_rows.index,
    )
    training, funnel = model_length.build_dataset()
    target = corrected.astype(float)

    v1 = pd.read_csv("reports/model/cv_metrics.csv")
    v2 = pd.read_csv("reports/model_v2/ablation.csv")
    v3 = pd.read_csv("reports/model_v3/ablation.csv")
    v4 = pd.read_csv("reports/model_v4/ablation.csv")
    v5 = pd.read_csv("reports/model_v5/model_comparison.csv")
    v6 = pd.read_csv("reports/model_v6/metrics.csv")
    accuracy = pd.read_csv("reports/accuracy/metrics_summary.csv")
    prefix_metrics = pd.read_csv("reports/prefix_estimate/metrics.csv")
    inline_available = (
        "inline_n" in prefix_metrics
        and bool(prefix_metrics["inline_n"].fillna(0).gt(0).any())
    )
    task = (pd.DataFrame({"task_type": main_rows["task_type"], "tokens": target})
            .groupby("task_type")["tokens"].mean().sort_values(ascending=False)
            .rename_axis("任务类型").reset_index(name="平均生成 token"))

    v1_best = v1.sort_values("MAE").iloc[0]
    v2_best = v2.loc[v2["variant"] == "v2: HGB / q50 (extra feats)"].iloc[0]
    v3_best = v3.sort_values("MAE").iloc[0]
    v4_best = v4.sort_values("MAE").iloc[0]
    v5_best = v5.sort_values("MAE").iloc[0]
    v6_best = v6.loc[v6["model"] == "v6 gated two-part"].iloc[0]
    model_rows = [
        ("v1", v1_best["model"], v1_best["MAE"], v1_best["MedAE"],
         v1_best["R2_log"], v1_best["Spearman"]),
        ("v2", "HistGBM q50", v2_best["MAE"], v2_best["MedAE"],
         v2_best["R2_log"], v2_best["Spearman"]),
        ("v3", v3_best["variant"], v3_best["MAE"], v3_best["MedAE"],
         v3_best["R2_log"], v3_best["Spearman"]),
        ("v4", v4_best["variant"], v4_best["MAE"], v4_best["MedAE"],
         v4_best["R2_log"], v4_best["Spearman"]),
        ("v5", v5_best["model"], v5_best["MAE"], v5_best["MedAE"],
         v5_best["R2_log"], v5_best["Spearman"]),
        ("v6", v6_best["model"], v6_best["MAE"], v6_best["MedAE"],
         v6_best["R2_log"], v6_best["Spearman"]),
    ]
    model_frame = pd.DataFrame(
        model_rows, columns=["版本", "本轮最佳模型", "MAE", "MedAE", "R²(log)", "Spearman"])
    accuracy = accuracy.rename(columns={
        "metric": "指标", "value": "结果", "note": "解释"
    })
    prefix_columns = [
        "prefix_chars", "n", "coverage", "baseline_MAE", "prefix_MAE",
        "token_prefix_MAE", "token_MAE_improvement_over_char",
        "token_improvement_ci_low", "token_improvement_ci_high",
        "token_prefix_within_2x",
    ]
    if inline_available:
        prefix_columns += [
            "inline_n", "baseline_inline_MAE", "prefix_inline_MAE",
            "token_prefix_inline_MAE", "inline_prefix_gain",
            "inline_prefix_ci_low", "inline_prefix_ci_high",
        ]
    prefix_table = prefix_metrics[prefix_columns].rename(columns={
        "prefix_chars": "前缀字符", "n": "样本数", "coverage": "覆盖率",
        "baseline_MAE": "v2 MAE", "prefix_MAE": "字符 MAE",
        "token_prefix_MAE": "Token MAE",
        "token_MAE_improvement_over_char": "Token 改善",
        "token_improvement_ci_low": "CI 下限", "token_improvement_ci_high": "CI 上限",
        "token_prefix_within_2x": "Token ±2 倍",
        "inline_n": "自评样本数",
        "baseline_inline_MAE": "v2+自评 MAE",
        "prefix_inline_MAE": "字符+自评 MAE",
        "token_prefix_inline_MAE": "Token+自评 MAE",
        "inline_prefix_gain": "字符前缀增益",
        "inline_prefix_ci_low": "自评 CI 下限",
        "inline_prefix_ci_high": "自评 CI 上限",
    })
    prefix_table["Token 改善 (95% CI)"] = prefix_table.apply(
        lambda row: (f"{row['Token 改善']:.1f} "
                     f"({row['CI 下限']:.1f}–{row['CI 上限']:.1f})"),
        axis=1,
    )
    prefix_table = prefix_table.drop(
        columns=["Token 改善", "CI 下限", "CI 上限"])
    prefix_64 = prefix_metrics.loc[prefix_metrics["prefix_chars"] == 64].iloc[0]
    prefix_1024 = prefix_metrics.loc[prefix_metrics["prefix_chars"] == 1024].iloc[0]
    inline_section = ""
    if inline_available:
        inline_rows = prefix_metrics[prefix_metrics["inline_n"].fillna(0).gt(0)]
        inline_row = inline_rows.iloc[0]
        inline_image_path = run_dir / "reports" / "prefix_estimate" / \
            "mae_with_inline_self_assessment.png"
        inline_figure = (
            fig("prefix_estimate/mae_with_inline_self_assessment.png",
                "图 10. 首段自评与生成前/前缀特征的组合效果")
            if inline_image_path.exists() else ""
        )
        inline_section = f"""
      <p>首段自评把难度和长度档位指令放在 prompt 前部，并从额外短探针的
      首行提取特征。在与未加自评的字符前缀模型完全相同的样本上，
      加入自评后的 MAE 为 {inline_row['prefix_inline_MAE']:.1f} token，
      配对 MAE 改善 {inline_row['inline_prefix_gain']:.1f} token（95% CI
      {inline_row['inline_prefix_ci_low']:.1f}–{inline_row['inline_prefix_ci_high']:.1f}；
      n={int(inline_row['inline_n'])}）。这是额外的修改 prompt 探针，不是原答案轨迹的一部分。</p>
      {inline_figure}
        """
    funnel = funnel.rename(columns={"step": "清洗步骤", "n": "保留样本", "dropped": "剔除样本"})

    fig = lambda name, caption, width="100%": image(run_dir, name, caption, width)
    styles = """
    @page { size: A4; margin: 18mm 17mm 17mm;
      @bottom-center { content: counter(page) " / " counter(pages);
        font: 8pt "Noto Sans CJK SC"; color: #718096; } }
    * { box-sizing: border-box; }
    body { font-family: "Noto Sans CJK SC", sans-serif; color: #1a202c;
      font-size: 9.5pt; line-height: 1.65; }
    h1 { font-size: 20pt; color: #1a365d; border-bottom: 2px solid #2b6cb0;
      padding-bottom: 6px; margin: 20px 0 12px; page-break-after: avoid; }
    h2 { font-size: 13pt; color: #2c5282; margin: 18px 0 8px;
      page-break-after: avoid; }
    h3 { font-size: 10.5pt; color: #2d3748; page-break-after: avoid; }
    p { margin: 6px 0; }
    .cover { min-height: 225mm; display: flex; flex-direction: column;
      justify-content: center; page-break-after: always; }
    .cover h1 { font-size: 27pt; border: 0; margin-bottom: 6px; }
    .subtitle { font-size: 14pt; color: #4a5568; }
    .meta { color: #718096; margin-top: 20px; }
    .callout { background: #ebf8ff; border-left: 4px solid #3182ce;
      padding: 10px 14px; margin: 12px 0; }
    table.tbl { border-collapse: collapse; width: 100%; font-size: 8pt;
      margin: 9px 0 14px; page-break-inside: avoid; }
    table.tbl th { background: #ebf4ff; color: #1a365d; text-align: left;
      border-bottom: 1px solid #90cdf4; padding: 5px 6px; }
    table.tbl td { border-bottom: 1px solid #e2e8f0; padding: 4px 6px; }
    table.tbl tr:nth-child(even) td { background: #f7fafc; }
    figure { margin: 12px 0 16px; text-align: center; page-break-inside: avoid; }
    figure img { max-width: 100%; }
    figcaption { color: #4a5568; font-size: 8pt; margin-top: 4px; }
    .small { color: #4a5568; font-size: 8.5pt; }
    """
    html_doc = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
      <style>{styles}</style></head><body>
      <section class="cover">
        <p>实验报告 · 2026 年 11 月</p>
        <h1>Thinking 全开条件下的<br>Agent 输出 Token 采集与预测</h1>
        <p class="subtitle">Goose × Qwen3-1.7B · 全量重采 · v1–v6 模型训练</p>
        <div class="callout"><b>核心口径：</b>每条 Agent run 累计所有模型请求的
          total_tokens − prompt_tokens。包含 thinking token，排除输入 token。</div>
        <p class="meta">实验目录：runs/thinking_on_20261106<br>
          原始任务：5,400 条，均配置 thinking=on；最多 20 轮，按请求统计 token usage。</p>
      </section>

      <h1>摘要</h1>
      <p>本实验重新采集 5,400 条任务数据，所有提示均开启 thinking，并累计每个 Agent
      run 内全部模型请求的输入外 token。主集 5,400 条运行成功；对 2,733 条发生截断的
      任务进行高上限补采，成功获得 2,710 条结果。按原实验清洗规则，最终 5,260 条样本
      用于模型训练。</p>
      <div class="callout"><b>输出长度（修正后，5,400 条）：</b>
        均值 {target.mean():,.0f}，中位数 {target.median():,.0f}，
        P90 {target.quantile(.9):,.0f}，P99 {target.quantile(.99):,.0f} token。
        仍有 {final_censored.sum():,} 条样本在补采时触及上限，按下界保留在描述统计中，
        但从训练集中剔除。</div>
      <p>五折 OOF 结果中，v2 HistGBM 的 MAE 为 {v2_best['MAE']:.1f}；
      v6 门控两段式 MAE 为 {v6_best['MAE']:.1f} token，±2 倍命中率
      {v6_best['within_2x']:.1%}。各版本结果详见下表。v6 的门控针对 thinking=on
      样本内部的短/长输出差异，并不估计 thinking 开关的因果效应。</p>

      <h1>1. 实验设计与数据处理</h1>
      <ul>
        <li>全部 5,400 条 prompt 配置 <code>thinking=on</code>；Goose 运行上限为 20 轮。</li>
        <li>代理记录每次服务端响应 usage；每条任务标签为所有请求累计的
          total_tokens − prompt_tokens。</li>
        <li>按 max_tokens 上限发生截断的任务以 8,192 上限补采；仍触及上限的样本不用于拟合。</li>
        <li>当前采集器禁用了工具调用（tool_choice=none），因此该实验是有界的多轮模型请求，
          并非可调用外部工具的开放式 Agent 执行。</li>
      </ul>
      {table(funnel)}
      <p class="small">按 v1–v6 相同的清洗流程，去除 140 条补采后仍截断的样本，
      得到 n={len(training)}。描述统计则仍包括其已观测 token 下界。</p>
      {fig("figs/01_cleaning.png", "图 1. 全样本截断修正与清洗流程")}

      <h1>2. 输出 Token 分布</h1>
      <p>输出长度呈明显长尾，任务类型间均值差异也较大。本轮数据只有 thinking=on，
      因此不比较 thinking 开关组间差异。</p>
      {table(task.head(8), {"平均生成 token": "{:.0f}"})}
      {fig("figs/hist_out_len.png", "图 2. 全体样本的输出长度分布")}
      {fig("figs/by_task.png", "图 3. 按任务类型的输出长度")}

      <h1>3. 预测模型结果</h1>
      <p>六个版本使用同一份经截断处理的 5,260 条训练样本；v2–v6 报告使用五折
      out-of-fold 预测。MAE 和 MedAE 单位均为 token。</p>
      {table(model_frame, {"MAE": "{:.1f}", "MedAE": "{:.1f}",
                           "R²(log)": "{:.3f}", "Spearman": "{:.3f}"})}
      <h2>模型迭代要点</h2>
      <ul>
        <li>v2 使用 log 空间 pinball 中位数回归，MAE 502.5；相较 v1 的 529.1 有改善。</li>
        <li>v3 增加生成前的 logprob 与模型自估长度特征，最佳 MAE 498.6，改善较小。</li>
        <li>v4 增加提示词隐藏层表示，最佳 MAE 501.8，未带来明显提升。</li>
        <li>v5 对照神经网络、混合密度、KNN 与 SVR；本轮最佳仍为 HistGBM 基线。</li>
        <li>v6 使用门控两段式预测，MAE 493.3、±2 倍命中率 74.1%；相较 v2 的配对
          bootstrap MAE 改善区间为 4.5–14.0 token。</li>
      </ul>
      {fig("figs_model_v2/01_ablation.png", "图 4. v2 消融与预测指标")}
      {fig("figs_model_v5/01_model_comparison.png", "图 5. v5 模型族比较")}
      {fig("figs_model_v6/05_pred_vs_actual.png", "图 6. v6 预测值与真实值")}

      <h1>4. 精度诊断与使用建议</h1>
      {table(accuracy)}
      {fig("figs_accuracy/01_error_concentration.png", "图 7. 总绝对误差集中度")}
      {fig("figs_accuracy/03_mae_heatmap.png", "图 8. 分任务与配置的误差热图")}
      <ul>
        <li>单条输出长度存在较大不确定性：中位相对误差 38.3%，约 61% 样本落在 ±50% 内。</li>
        <li>容量规划可优先参考分格 P90，而不是只用点预测；成本粗估可用 P50 并增加安全余量。</li>
        <li>若需要更精确的逐请求预测，可在生成过程中更新估计，或对输出长度施加明确约束。</li>
      </ul>

      <h1>5. 生成中途前缀估计：离线回测</h1>
      <p>利用保存的逐请求生成文本，按已观察字符数构造前缀特征，并在相同五折划分上
      与 v2 生成前基线作配对 OOF 比较。表中 MAE 改善为「同一批可用样本上的
      v2 MAE − 前缀模型 MAE」，95% bootstrap 区间上下界分别列出。</p>
      {table(prefix_table, {
          "覆盖率": "{:.1%}", "v2 MAE": "{:.1f}", "字符 MAE": "{:.1f}",
          "Token MAE": "{:.1f}", "Token ±2 倍": "{:.1%}",
          "自评样本数": "{:.0f}", "v2+自评 MAE": "{:.1f}",
          "字符+自评 MAE": "{:.1f}", "Token+自评 MAE": "{:.1f}",
          "字符前缀增益": "{:.1f}", "自评 CI 下限": "{:.1f}",
          "自评 CI 上限": "{:.1f}",
      })}
      {fig("prefix_estimate/mae_by_prefix.png", "图 9. 不同前缀检查点下的配对 OOF MAE")}
      {inline_section}
      <p>观察 64 个字符时，v2 基线、字符前缀模型、精确 tokenizer 计数模型的 MAE
      分别为 {prefix_64['baseline_MAE']:.1f}、{prefix_64['prefix_MAE']:.1f}、
      {prefix_64['token_prefix_MAE']:.1f} token，覆盖率 {prefix_64['coverage']:.1%}。
      tokenizer 计数模型相较字符前缀模型再降低
      {prefix_64['token_MAE_improvement_over_char']:.1f} token
      （95% CI {prefix_64['token_improvement_ci_low']:.1f}–{prefix_64['token_improvement_ci_high']:.1f}）；
      相较生成前 v2 基线降低 {prefix_64['token_MAE_improvement_over_baseline']:.1f}
      token（95% CI {prefix_64['token_baseline_ci_low']:.1f}–{prefix_64['token_baseline_ci_high']:.1f}）。
      1,024 字符检查点的 tokenizer 计数模型 MAE 为 {prefix_1024['token_prefix_MAE']:.1f}
      token、覆盖率 {prefix_1024['coverage']:.1%}。检查点仍按字符定义；
      特征中的前缀 token 数由本地 Qwen tokenizer 精确计数。
      它是离线回放，没有测在线预测延迟；保存文本可能包含 thinking
      内容，若线上无法访问推理流或仅能看到最终答案，需要在对应可见性条件下重新验证。</p>

      <h1>6. 结论与限制</h1>
      <ol>
        <li>标签采用所有 Agent 请求的累计输入外 token，明确包含 thinking token；不是仅统计最后一次回复。</li>
        <li>全 thinking 配置下，v6 在本数据的五折 OOF 指标优于 v2，但结果仅代表本次提示设计、
          模型与运行设置。</li>
        <li>补采后仍触及 8,192 上限的样本被排除训练；它们的潜在真实长度可能更高，长尾统计仍有下界影响。</li>
        <li>最多 20 轮且禁用工具调用；结果不能直接外推到无限轮 Agent 或实际工具执行工作流。</li>
        <li>由于无 thinking=off 对照，本报告不推断 thinking 开关导致的输出长度变化。</li>
      </ol>
      <p class="small">数据、完整模型报告与复现日志见同目录的 data/、results/、
      reports/model_report*.md 和 logs/training.log。</p>
      </body></html>"""

    HTML(string=html_doc, base_url=str(run_dir)).write_pdf(str(output))
    print(f"PDF written: {output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
