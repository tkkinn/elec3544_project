#!/usr/bin/env python3
"""Build a concise PDF report for the best validated prefix estimator."""
from __future__ import annotations

import argparse
import base64
import html
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
from weasyprint import HTML

font_manager.fontManager.addfont(
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "runs" / "thinking_on_20261106"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    prefix_dir = run_dir / "reports" / "prefix_estimate"
    metrics_path = prefix_dir / "metrics.csv"
    summary_path = prefix_dir / "trace_summary.json"
    if not metrics_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(f"prefix evaluation results not found under {prefix_dir}")

    metrics = pd.read_csv(metrics_path)
    selected = metrics.loc[metrics["prefix_chars"] == 64]
    if len(selected) != 1:
        raise ValueError("Expected exactly one 64-character checkpoint in prefix metrics")
    row = selected.iloc[0]
    summary = pd.read_json(summary_path, typ="series")
    output = args.output or run_dir / "reports" / "best_prefix_method_report.pdf"
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    labels = ["v2 基线", "字符前缀", "最佳 Tokenizer 前缀"]
    colors = ["#9aa9b8", "#5b8db8", "#168a83"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.55))
    charts = (
        (axes[0],
         [row["baseline_MAE"], row["prefix_MAE"], row["token_prefix_MAE"]],
         "预测误差（越低越好）", "MAE（token）", 560, lambda value: f"{value:.0f}"),
        (axes[1],
         [row["baseline_within_2x"], row["prefix_within_2x"],
          row["token_prefix_within_2x"]],
         "预测命中比例（越高越好）", "真实值的 2 倍范围内", 1.0,
         lambda value: f"{value:.1%}"),
    )
    for ax, values, title, xlabel, maximum, formatter in charts:
        bars = ax.barh(labels, values, color=colors, height=.56)
        ax.invert_yaxis()
        ax.set_xlim(0, maximum)
        ax.set_title(title, fontsize=11, color="#17365d", pad=10)
        ax.set_xlabel(xlabel, fontsize=9, color="#526579")
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#cbd5e0")
        ax.tick_params(axis="y", length=0, labelsize=9)
        ax.tick_params(axis="x", labelsize=8, colors="#526579")
        for bar, value in zip(bars, values):
            ax.text(
                min(value + maximum * .025, maximum * .91),
                bar.get_y() + bar.get_height() / 2,
                formatter(value), va="center", ha="left",
                fontsize=9, fontweight="bold", color="#243b53",
            )
    fig.patch.set_facecolor("white")
    fig.tight_layout(w_pad=2.1)
    image_buffer = BytesIO()
    fig.savefig(image_buffer, format="png", dpi=180, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    chart_data = base64.b64encode(image_buffer.getvalue()).decode("ascii")

    styles = """
    @page { size: A4; margin: 15mm 17mm 15mm;
      @bottom-center { content: counter(page);
        font: 8pt "Noto Sans CJK SC"; color: #718096; } }
    * { box-sizing: border-box; }
    body { font-family: "Noto Sans CJK SC", sans-serif; color: #1a202c;
      font-size: 9.5pt; line-height: 1.55; }
    h1 { font-size: 22pt; line-height: 1.25; color: #17365d; margin: 0 0 5px; }
    h2 { font-size: 12pt; color: #24527a; margin: 17px 0 6px; }
    p { margin: 5px 0; }
    .subtitle { color: #526579; font-size: 11pt; margin-bottom: 15px; }
    .hero { border-left: 4px solid #3182ce; background: #edf6ff;
      padding: 10px 13px; margin: 12px 0; }
    .metrics { width: 100%; border-collapse: collapse; margin: 9px 0 12px; }
    .metrics td { width: 25%; padding: 9px 7px; background: #f3f7fb;
      border-right: 3px solid white; vertical-align: top; }
    .value { display: block; color: #17365d; font-size: 16pt; font-weight: bold; }
    .label { display: block; color: #526579; font-size: 8pt; margin-top: 2px; }
    .steps { border-collapse: collapse; width: 100%; margin-top: 7px; }
    .steps td { padding: 6px 8px; border-bottom: 1px solid #e2e8f0; }
    .steps td:first-child { width: 25%; font-weight: bold; color: #24527a; }
    .chart { width: 100%; margin: 3px 0 8px; }
    .caption { color: #718096; font-size: 8pt; text-align: center; margin-top: -3px; }
    .note { color: #526579; font-size: 8.5pt; }
    .footer { margin-top: 15px; padding-top: 7px; border-top: 1px solid #cbd5e0;
      color: #718096; font-size: 8pt; }
    """
    ci_prefix = (
        f"{row['token_improvement_ci_low']:.1f}–"
        f"{row['token_improvement_ci_high']:.1f}"
    )
    ci_baseline = (
        f"{row['token_baseline_ci_low']:.1f}–"
        f"{row['token_baseline_ci_high']:.1f}"
    )
    html_doc = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
      <style>{styles}</style></head><body>
      <h1>生成中途输出长度估计</h1>
      <p class="subtitle">最终最佳方法 · Thinking 全开任务 · Goose × Qwen3-1.7B</p>

      <div class="hero"><b>核心结论：</b>观察到回答前 64 个字符后，使用精确的 Qwen
      tokenizer 前缀 token 数更新长度预测，离线五折 OOF 的 MAE 为
      <b>{row['token_prefix_MAE']:.1f} token</b>。在同一批可评估样本上，较生成前
      v2 基线的 {row['baseline_MAE']:.1f} token MAE 低
      <b>{row['token_MAE_improvement_over_baseline']:.1f} token</b>。</div>

      <table class="metrics"><tr>
        <td><span class="value">{row['token_prefix_MAE']:.1f}</span>
          <span class="label">MAE（token）</span></td>
        <td><span class="value">{row['token_prefix_MedAE']:.1f}</span>
          <span class="label">中位绝对误差（token）</span></td>
        <td><span class="value">{row['token_prefix_within_2x']:.1%}</span>
          <span class="label">误差在真实值 2 倍范围内</span></td>
        <td><span class="value">{row['coverage']:.1%}</span>
          <span class="label">64 字符检查点覆盖率</span></td>
      </tr></table>

      <h2>方法如何工作</h2>
      <p>模型不是把当前前缀长度直接当成最终输出，而是将前缀信号与生成前任务信息
      一起输入训练好的长度预测器，估算该任务最终累计生成用量。</p>
      <table class="steps">
        <tr><td>1 · 生成前信息</td><td>复用 v2 的任务类别与输入特征，得到基础预测信号。</td></tr>
        <tr><td>2 · 观察早期前缀</td><td>生成文本达到 64 个字符时，提取字符数、行/词/数字、
        中文比例、代码块/thinking 标记及已开始/完成的请求数。</td></tr>
        <tr><td>3 · 精确计数</td><td>用本地 Qwen tokenizer（不添加特殊 token）计算该可见前缀的
        token 数，并计算字符/token 比例。</td></tr>
        <tr><td>4 · 更新估计</td><td>将以上特征交给梯度提升中位数回归模型，输出最终累计生成
        token 的点估计。</td></tr>
      </table>

      <h2>验证结果</h2>
      <p>在达到 64 字符检查点的 {int(row['n']):,} 条样本上进行固定随机种子的
      五折 out-of-fold 评估；每条样本的预测来自未用于拟合该折模型的数据。
      相较字符前缀模型（MAE {row['prefix_MAE']:.1f}），精确 tokenizer 计数模型
      再降低 {row['token_MAE_improvement_over_char']:.1f} token
      （配对 bootstrap 95% CI：{ci_prefix}）；相较匹配样本上的生成前 v2 基线降低
      {row['token_MAE_improvement_over_baseline']:.1f} token
      （95% CI：{ci_baseline}）。</p>
      <img class="chart" alt="三种预测方法的 MAE 和两倍误差范围命中率对比"
        src="data:image/png;base64,{chart_data}">
      <p class="caption">图 1. 64 字符检查点的配对样本表现（n={int(row['n']):,}）；
      两倍误差范围命中率越高越好。</p>

      <h2>预测目标与适用范围</h2>
      <p>目标为每个任务所有模型请求的累计
      <code>Σ(total_tokens) − Σ(prompt_tokens)</code>：包含 thinking 等输入之外的
      token，不只是最后一条回复；不包含输入 token。本次训练样本为
      {int(summary['clean_training_rows']):,} 条，64 字符检查点可用
      {int(row['n']):,} 条。</p>
      <p class="note"><b>重要限制：</b>这是使用已保存生成轨迹进行的离线回放，不代表已经完成线上部署，
      也没有测量实时延迟。实验前缀可能包含 thinking 文本，而线上系统未必能访问这部分流；
      tokenizer 计数的是可见前缀文本，并不直接观测隐藏的 thinking token。若线上可见性不同，
      应在实际可见信号下重新验证。结果也仅代表本次任务、模型及运行设置。</p>

      <div class="footer">数据来源：runs/thinking_on_20261106 · 指标：prefix_estimate/metrics.csv
      · MAE 改善按同一批样本配对计算</div>
      </body></html>"""

    HTML(string=html_doc, base_url=str(run_dir)).write_pdf(str(output))
    print(f"PDF written: {output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
