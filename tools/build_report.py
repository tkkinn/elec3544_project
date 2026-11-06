#!/usr/bin/env python3
"""Build the Chinese technical report (PDF) from the artefacts in reports/.

    .venv/bin/python tools/build_report.py
    -> reports/LLM输出长度预测_技术报告.pdf

Rendering: HTML + CSS -> WeasyPrint (A4, Noto Sans CJK SC, page numbers,
target-counter based table of contents).
"""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "reports")
OUT_PDF = os.path.join(R, "LLM输出长度预测_技术报告.pdf")
OUT_HTML = os.path.join(R, "_report_build.html")


# --------------------------------------------------------------------------- #
def csv(path, **kw):
    return pd.read_csv(os.path.join(R, path), **kw)


def table(df: pd.DataFrame, cols: dict, fmt: dict | None = None, cls="tbl") -> str:
    d = df.copy()
    for c, f in (fmt or {}).items():
        if c in d:
            d[c] = d[c].map(lambda v: f.format(v) if pd.notna(v) else "")
    d = d.rename(columns=cols)
    d = d.fillna("")
    return d.to_html(index=False, classes=cls, border=0, escape=False)


def fig(name, caption, width="100%"):
    p = os.path.join(R, name)
    return (f'<figure><img src="file://{p}" style="width:{width}"/>'
            f'<figcaption>{caption}</figcaption></figure>')


# --------------------------------------------------------------------------- #
def main():
    v1 = csv("model/cv_metrics.csv")
    v2 = csv("model_v2/ablation.csv")
    iv2 = csv("model_v2/interval_coverage.csv")
    v3 = csv("model_v3/ablation.csv")
    v4 = csv("model_v4/ablation.csv")
    v5 = csv("model_v5/model_comparison.csv")
    v6 = csv("model_v6/metrics.csv")
    v6s = csv("model_v6/gate_sensitivity.csv")
    acc = csv("accuracy/metrics_summary.csv")

    t_v1 = table(v1, {"model": "模型", "MAE": "MAE", "RMSE": "RMSE", "R2": "R²",
                      "R2_log": "R²(log)", "Spearman": "Spearman", "MedAE": "MedAE",
                      "MAPE%": "MAPE%"},
                 {"MAE": "{:.1f}", "RMSE": "{:.1f}", "R2": "{:.3f}",
                  "R2_log": "{:.3f}", "Spearman": "{:.3f}", "MedAE": "{:.1f}",
                  "MAPE%": "{:.1f}"})

    t_v2 = table(v2, {"variant": "变体", "MAE": "MAE", "MedAE": "MedAE",
                      "logMAE": "logMAE", "within_2x": "±2 倍命中",
                      "R2_log": "R²(log)", "Spearman": "Spearman"},
                 {"MAE": "{:.1f}", "MedAE": "{:.1f}", "logMAE": "{:.3f}",
                  "within_2x": "{:.1%}", "R2_log": "{:.3f}", "Spearman": "{:.3f}"})

    t_iv2 = table(iv2, {"nominal": "名义覆盖率", "coverage_raw": "原始覆盖",
                        "coverage_cqr": "CQR 后覆盖", "width_raw": "原始宽度(tok)",
                        "width_cqr": "CQR 宽度(tok)"},
                  {"nominal": "{:.0%}", "coverage_raw": "{:.1%}",
                   "coverage_cqr": "{:.1%}", "width_raw": "{:.0f}",
                   "width_cqr": "{:.0f}"})

    t_v3 = table(v3, {"variant": "变体", "MAE": "MAE", "MedAE": "MedAE",
                      "logMAE": "logMAE", "within_2x": "±2 倍命中",
                      "R2_log": "R²(log)", "Spearman": "Spearman"},
                 {"MAE": "{:.1f}", "MedAE": "{:.1f}", "logMAE": "{:.3f}",
                  "within_2x": "{:.1%}", "R2_log": "{:.3f}", "Spearman": "{:.3f}"})

    t_v4 = table(v4, {"variant": "变体", "MAE": "MAE", "MedAE": "MedAE",
                      "logMAE": "logMAE", "within_2x": "±2 倍命中",
                      "R2_log": "R²(log)", "Spearman": "Spearman"},
                 {"MAE": "{:.1f}", "MedAE": "{:.1f}", "logMAE": "{:.3f}",
                  "within_2x": "{:.1%}", "R2_log": "{:.3f}", "Spearman": "{:.3f}"})

    t_v5 = table(v5, {"model": "模型", "MAE": "MAE", "MedAE": "MedAE",
                      "logMAE": "logMAE", "within_2x": "±2 倍命中",
                      "R2_log": "R²(log)", "Spearman": "Spearman"},
                 {"MAE": "{:.1f}", "MedAE": "{:.1f}", "logMAE": "{:.3f}",
                  "within_2x": "{:.1%}", "R2_log": "{:.3f}", "Spearman": "{:.3f}"})

    t_v6 = table(v6, {"model": "模型", "MAE": "MAE", "MedAE": "MedAE",
                      "logMAE": "logMAE", "within_2x": "±2 倍命中",
                      "R2_log": "R²(log)", "Spearman": "Spearman"},
                 {"MAE": "{:.1f}", "MedAE": "{:.1f}", "logMAE": "{:.3f}",
                  "within_2x": "{:.1%}", "R2_log": "{:.3f}", "Spearman": "{:.3f}"})

    t_v6s = table(v6s, {"hi": "短模式门限 p>", "lo": "长模式门限 p<", "MAE": "MAE",
                        "MedAE": "MedAE", "logMAE": "logMAE",
                        "within_2x": "±2 倍命中"},
                  {"hi": "{:.2f}", "lo": "{:.2f}", "MAE": "{:.1f}",
                   "MedAE": "{:.1f}", "logMAE": "{:.3f}", "within_2x": "{:.1%}"})

    t_acc = table(acc, {"metric": "指标", "value": "数值", "note": "说明"})

    css = """
    @page {
      size: A4;
      margin: 20mm 17mm 16mm 17mm;
      @top-right { content: string(chapter); font-size: 8pt; color: #a0aec0; }
      @bottom-center { content: counter(page) " / " counter(pages);
                       font-size: 8pt; color: #a0aec0; }
    }
    @page :first { @top-right { content: none; } @bottom-center { content: none; } }
    * { box-sizing: border-box; }
    body { font-family: "Noto Sans CJK SC", "Noto Sans CJK", sans-serif;
           font-size: 9.6pt; line-height: 1.72; color: #1a202c; margin: 0; }
    h1 { string-set: chapter content(); font-size: 17pt; color: #1a365d;
         border-bottom: 2px solid #2b6cb0; padding-bottom: 5px;
         margin: 0 0 14px 0; page-break-before: always; }
    h1.nobreak { page-break-before: avoid; }
    h2 { font-size: 12.5pt; color: #2c5282; margin: 18px 0 8px; }
    h3 { font-size: 10.8pt; color: #2d3748; margin: 14px 0 6px; }
    p { margin: 6px 0; text-align: justify; }
    ul, ol { margin: 6px 0 6px 18px; padding: 0; }
    li { margin: 3px 0; }
    table.tbl { border-collapse: collapse; width: 100%; font-size: 8.4pt;
                margin: 8px 0 12px; page-break-inside: avoid; }
    table.tbl th { background: #ebf4ff; color: #1a365d; font-weight: 600;
                   border-bottom: 1px solid #90cdf4; padding: 4px 6px;
                   text-align: left; }
    table.tbl td { border-bottom: 1px solid #e2e8f0; padding: 4px 6px; }
    table.tbl tr:nth-child(even) td { background: #f7fafc; }
    figure { margin: 10px 0 14px; page-break-inside: avoid; text-align: center; }
    figure img { max-width: 100%; }
    figcaption { font-size: 8.2pt; color: #4a5568; margin-top: 4px; }
    .note { background: #fffaf0; border-left: 3px solid #dd6b20;
            padding: 8px 12px; margin: 10px 0; font-size: 9pt; }
    .good { background: #f0fff4; border-left: 3px solid #2f855a;
            padding: 8px 12px; margin: 10px 0; font-size: 9pt; }
    code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.6pt;
           background: #f7fafc; padding: 1px 4px; border-radius: 3px; }
    pre { background: #f7fafc; border: 1px solid #e2e8f0; padding: 8px 10px;
          font-size: 8.2pt; line-height: 1.5; overflow-wrap: break-word;
          white-space: pre-wrap; }
    .cover { height: 245mm; display: flex; flex-direction: column;
             justify-content: center; }
    .cover .kicker { color: #2b6cb0; font-size: 11pt; letter-spacing: 2px; }
    .cover h1 { border: none; page-break-before: avoid; font-size: 27pt;
                line-height: 1.3; margin: 14px 0 8px; color: #1a365d;
                string-set: none; }
    .cover .sub { font-size: 12.5pt; color: #4a5568; margin-bottom: 26px; }
    .cover .meta { font-size: 9.4pt; color: #718096; line-height: 2; }
    .cover .rule { width: 70px; height: 4px; background: #2b6cb0; margin: 18px 0; }
    .abstract { background: #f7fafc; border: 1px solid #e2e8f0;
                padding: 14px 18px; margin-top: 22px; }
    .abstract h3 { margin-top: 0; }
    .toc { page-break-after: always; }
    .toc h1 { page-break-before: avoid; }
    .toc ul { list-style: none; margin: 0; padding: 0; }
    .toc li { margin: 7px 0; font-size: 10pt; }
    .toc li.sub { margin-left: 18px; font-size: 9.2pt; color: #4a5568; }
    .toc a { color: #1a202c; text-decoration: none; }
    .toc a::after { content: target-counter(attr(href), page);
                    float: right; color: #718096; }
    .kpi { display: flex; gap: 8px; margin: 10px 0 14px; }
    .kpi div { flex: 1; background: #ebf4ff; border-radius: 6px;
               padding: 8px 10px; text-align: center; }
    .kpi b { display: block; font-size: 15pt; color: #1a365d; }
    .kpi span { font-size: 8pt; color: #4a5568; }
    .small { font-size: 8.6pt; color: #4a5568; }
    """

    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
    <title>LLM 输出长度预测 技术报告</title><style>{css}</style></head><body>

    <!-- ============================ 封面 ============================ -->
    <div class="cover">
      <div class="kicker">技 术 报 告</div>
      <h1>大语言模型输出长度预测<br/>从数据采集到可预测性边界</h1>
      <div class="rule"></div>
      <div class="sub">Qwen3-1.7B · 5,333 条单轮请求 · 6 轮模型迭代</div>
      <div class="meta">
        数据来源：本地 vLLM 服务 + Goose CLI 遥测<br/>
        预测时点：答案生成之前（pre-hoc）<br/>
        报告日期：2026-11-04
      </div>

      <div class="abstract">
        <h3>摘要</h3>
        <p>本报告记录了一次完整的实证建模：给定一条单轮请求，能否在生成之前预测
        Qwen3-1.7B 会输出多少 token。我们构建了 5,400 条带完整特征标签的请求，
        对 26.6% 被 <code>max_tokens</code> 截断的样本做了去截断重跑，并逐一检验了
        词形、统计、模型内部表示三类共 15 种以上的特征与拟合方法。</p>
        <p><b>结论有三条。</b>其一，唯一带来稳定提升的是<b>损失函数</b>而非模型或特征：
        把平方误差换成对数空间的分位数损失（pinball q=0.5），MAE 从 253.6 降到 243.9。
        其二，所有"更多特征"的尝试（词袋、困惑度、模型自估长度、隐藏层嵌入）全部无效，
        因为<b>输出长度不由 prompt 的静态表示决定</b>——同一模板、内容相似度 0.9996 的
        两条请求，一条输出 24 token，另一条 5,041 token。其三，双峰的成因是模型在生成时
        一个<b>隐式的"要不要思考"开关</b>，该开关可由粗粒度特征预测（AUC 0.929）；
        据此构建的门控两段式模型把相对误差与 ±2 倍命中率显著改善
        （logMAE 0.672→0.647，±2 倍命中率 69.3%→70.9%）。</p>
        <p>最终交付：一个 MAE 240.9 token、典型相对误差 37.6% 的点预测模型，
        以及一套覆盖率 80% 的预测区间；对容量规划场景，推荐使用分格 P90 查表
        （留一法覆盖率 90%）。</p>
      </div>
    </div>

    <!-- ============================ 目录 ============================ -->
    <div class="toc">
      <h1 class="nobreak">目录</h1>
      <ul>
        <li><a href="#s1">1　研究目标与问题定义</a></li>
        <li><a href="#s2">2　数据采集与实验设计</a></li>
        <li class="sub"><a href="#s2-1">2.1　技术栈与运行环境</a></li>
        <li class="sub"><a href="#s2-2">2.2　设计变量：我们控制了什么</a></li>
        <li class="sub"><a href="#s2-3">2.3　去截断与重复性实验</a></li>
        <li><a href="#s3">3　数据清洗与目标构建</a></li>
        <li><a href="#s4">4　特征工程与 PCA 降维</a></li>
        <li><a href="#s5">5　模型迭代：六轮实验</a></li>
        <li class="sub"><a href="#s5-1">5.1　v1 基线</a></li>
        <li class="sub"><a href="#s5-2">5.2　v2 关键改进：换损失函数</a></li>
        <li class="sub"><a href="#s5-3">5.3　v3/v4 特征类消融（负结果）</a></li>
        <li class="sub"><a href="#s5-4">5.4　v5 神经网络与其它拟合方法</a></li>
        <li class="sub"><a href="#s5-5">5.5　v6 门控两段式</a></li>
        <li><a href="#s6">6　精度诊断：MAE 为什么看起来很高</a></li>
        <li><a href="#s7">7　结论与工程建议</a></li>
        <li><a href="#s8">8　附录</a></li>
      </ul>
    </div>

    <!-- ============================ 1 ============================ -->
    <h1 id="s1">1　研究目标与问题定义</h1>

    <h2>1.1　为什么关心输出长度</h2>
    <p>在 LLM 服务中，输出 token 数直接决定三件事：<b>成本</b>（按 token 计费）、
    <b>并发容量</b>（KV cache 与解码时间）、<b>超时风险</b>。如果能在大模型开始生成
    之前估计长度，就可以提前预留显存、设置超时、选择是否降级模型。</p>

    <h2>1.2　预测时点的界定</h2>
    <p>本报告严格限定为 <b>pre-hoc 预测</b>：只使用"生成之前"就能获得的信息
    （请求文本本身、生成参数、以及一次额外的模型前向）。不采用"先生成再修正"的方案，
    因为那需要已经付出生成成本。</p>

    <div class="note"><b>定义。</b>给定请求 <code>x</code>，预测 <code>y</code> = 模型自然结束时的
    每条 Agent 任务所有请求的累计生成 token（累计 <code>total_tokens</code>
    减去累计 <code>prompt_tokens</code>，包含 thinking token）。任一请求被
    <code>max_tokens</code> 截断的观测视为右删失，
    需先修正（见 2.3）。</div>

    <h2>1.3　评价口径</h2>
    <p>目标变量是重尾分布（中位数 189、均值 459、最大 8,192），因此单一指标会误导。
    本报告同时报告：MAE、MedAE、logMAE（对数空间平均绝对误差，等价于平均相对误差的
    对数形式）、±2 倍命中率、Spearman 秩相关。</p>

    <!-- ============================ 2 ============================ -->
    <h1 id="s2">2　数据采集与实验设计</h1>

    <h2 id="s2-1">2.1　技术栈与运行环境</h2>
    <table class="tbl">
      <tr><th style="width:26%">组件</th><th>作用</th></tr>
      <tr><td>vLLM 0.33</td><td>本地部署 <code>Qwen/Qwen3-1.7B</code>，
        OpenAI 兼容接口，监听 <code>127.0.0.1:8000</code></td></tr>
      <tr><td>Goose CLI 1.57</td><td>真实 Agent 客户端，负责构造 system prompt、
        工具定义与采样参数</td></tr>
      <tr><td><code>tools/logproxy.py</code></td><td>透明日志代理，逐请求记录
        渲染后的完整消息、精确 usage 与时延，并注入采样参数</td></tr>
      <tr><td><code>tools/gen_data.py</code></td><td>生成带特征标签的单轮 prompt</td></tr>
      <tr><td><code>tools/run_goose.py</code></td><td>N 并发 worker 驱动
        <code>goose run</code>，结果落 JSONL</td></tr>
    </table>
    <p>硬件为单卡 NVIDIA RTX 4080（16 GB）。所有请求均为
    <code>--max-turns 1 --no-session</code>，即"每次任务只有一次总输入"，
    排除多轮上下文带来的干扰。</p>

    <h2 id="s2-2">2.2　设计变量：我们控制了什么</h2>
    <p>数据不是"随手抓的日志"，而是<b>按因子设计生成</b>的：每个请求由两组变量交叉组合而成，
    使得因果归因成为可能。</p>

    <h3>A. 生成设置（服务端 / 客户端注入）</h3>
    <table class="tbl">
      <tr><th style="width:24%">特征</th><th style="width:36%">取值</th><th>研究假设</th></tr>
      <tr><td><code>thinking</code></td><td>on / off（Qwen3 <code>enable_thinking</code>）</td>
        <td>开启思维链显著拉长输出</td></tr>
      <tr><td><code>temperature</code></td><td>0.0 / 0.2 / 0.6 / 1.0</td>
        <td>高温度更冗长</td></tr>
      <tr><td><code>top_p</code></td><td>0.8 / 0.95 / 1.0</td><td>次要</td></tr>
      <tr><td><code>max_tokens</code></td><td>256 / 512 / 1024 / 2048</td>
        <td>截断比例（观测上限）</td></tr>
      <tr><td><code>presence_penalty</code></td><td>0 / 1.5</td><td>抑制复读</td></tr>
      <tr><td><code>system_style</code></td><td>goose_default / custom_short / custom_long</td>
        <td>系统提示词影响风格</td></tr>
      <tr><td><code>tools</code></td><td>off / on</td><td>工具定义进入 prompt</td></tr>
      <tr><td><code>goose_mode</code></td><td>chat / auto</td><td>Agent 决策策略</td></tr>
    </table>

    <h3>B. 输入内容</h3>
    <table class="tbl">
      <tr><th style="width:24%">特征</th><th>取值</th></tr>
      <tr><td><code>task_type</code></td><td>summarize, translate, code_generate,
        code_explain, code_fix, math, extract_json, classify, creative, qa, rewrite,
        plan, data_analysis（13 类）</td></tr>
      <tr><td><code>domain</code></td><td>prose / code / table / dialogue / list /
        math / mixed</td></tr>
      <tr><td><code>language</code></td><td>en / zh / mixed</td></tr>
      <tr><td><code>length_bucket</code></td><td>tiny / short / medium / long / very_long</td></tr>
      <tr><td><code>instruction_style</code></td><td>imperative / question / implicit</td></tr>
      <tr><td><code>constraint</code></td><td>none / brief / word_limit / count_items /
        json_schema / detailed</td></tr>
      <tr><td><code>fewshot_k</code></td><td>0 / 1 / 3</td></tr>
    </table>

    <p>此外还计算了一组派生文本特征：输入字符数/词数、实测 <code>prompt_tokens</code>、
    中文字符占比、代码块与表格标志、数字密度、换行密度、重复词比例、编号列表标志、
    代码行数、句子数、算术表达式个数等，共 <b>38 个数值特征</b>，
    与 10 个类别特征一起构成特征空间。</p>

    <h2 id="s2-3">2.3　去截断与重复性实验</h2>
    <h3>右删失</h3>
    <p>主实验 5,400 条中有 <b>1,439 条（26.6%）</b>因命中 <code>max_tokens</code> 提前停止，
    其观测长度只是真实长度的下界。若不处理，模型会学到"输出 = 上限"的捷径。处理方式：
    对这些 id 用 <code>max_tokens=8192</code> 重跑一次（其余采样参数不变），
    替换为真实长度；重跑后仍在 8192 处截断的 67 条剔除。</p>

    <h3>重复性（test–retest）</h3>
    <p>另取 120 条 prompt 各重复 3 次，用于估计"同一请求的长度抖动"：</p>
    <ul>
      <li>ICC(1) = <b>0.908</b>，即 90.8% 的方差来自请求之间，只有 <b>9.2%</b> 来自重复随机性；</li>
      <li>三次都自然结束的 82 条，组内标准差中位数仅 2.6 token；</li>
      <li>排除撞顶样本后，相对抖动（组内 SD / 均值）中位数 <b>2.5%</b>。</li>
    </ul>
    <p class="small">这条结果很关键：它意味着模型残差<b>不是</b>采样噪声造成的，
    后续所有"不可预测"的结论都以此为基准。</p>

    <!-- ============================ 3 ============================ -->
    <h1 id="s3">3　数据清洗与目标构建</h1>
    <p>清洗流程与最终样本量：</p>
    <table class="tbl">
      <tr><th>步骤</th><th>剩余条数</th><th>剔除</th></tr>
      <tr><td>主实验运行结果</td><td>5,400</td><td>0</td></tr>
      <tr><td>按 <code>run_id</code> 去重</td><td>5,400</td><td>0</td></tr>
      <tr><td>剔除 8192 仍被截断</td><td>5,333</td><td>67</td></tr>
      <tr><td>剔除 y &lt; 2 token 的退化输出</td><td><b>5,333</b></td><td>0</td></tr>
    </table>

    <h3>目标变换</h3>
    <p>建模目标取 <code>log1p(y)</code>。原因是长度跨越两个数量级，
    对数空间让"误差 30 token"在 30 token 和 3,000 token 的样本上具有可比的意义。
    所有指标在报告时换算回原始 token 尺度。</p>

    <h3>刻意排除的特征</h3>
    <p><code>max_tokens</code> 不作为特征。它是机械上限而非内容驱动因素，一旦加入，
    模型会直接学到"输出接近上限"。同理排除 <code>latency</code>、<code>response_text</code>、
    <code>finish_reason</code> 等事后字段，防止泄漏。</p>

    <!-- ============================ 4 ============================ -->
    <h1 id="s4">4　特征工程与 PCA 降维</h1>
    <p>类别特征做 one-hot（低频合并阈值 10），数值特征做标准化，得到
    <b>73 维</b>编码矩阵。按要求用 PCA 保留 95% 方差：</p>
    <div class="kpi">
      <div><b>73 → 29</b><span>95.27% 方差 / 压缩到 40%</span></div>
      <div><b>5,333</b><span>建模样本</span></div>
      <div><b>2,731 / 2,602</b><span>thinking off / on</span></div>
    </div>
    {fig("figs_model/02_pca_variance.png", "图 4-1　各主成分解释方差与累计曲线，95% 在第 29 个主成分处达到。")}
    {fig("figs_model/03_pca_scatter.png", "图 4-2　PC1–PC2 投影：左图按输出长度着色，右图按 thinking 模式着色。")}

    <h3>主成分载荷</h3>
    <p>前两个主成分主要由 <code>thinking</code>、输入规模与工具定义驱动，
    这解释了为什么后续模型对 <code>thinking</code> 的置换重要度压倒性最高。</p>
    {fig("figs_model/04_pca_loadings.png", "图 4-3　PC1 与 PC2 的原始特征载荷（按权重绝对值取前 12）。")}

    <div class="note"><b>一个提前暴露的信号。</b>PCA 95% 在校验集上并未提升精度
    （5.1 节：Ridge 在 PCA 空间 MAE 282.1，在原始特征空间 276.2）。
    对本数据而言，信息分散在大量低方差的 one-hot 列上，压缩是有损的。
    PCA 的价值在可解释的二维投影，而不在精度。</div>

    <!-- ============================ 5 ============================ -->
    <h1 id="s5">5　模型迭代：六轮实验</h1>
    <p>全部实验共用同一套 5 折划分（随机种子 42），因此任意两行都可配对比较。</p>

    <h2 id="s5-1">5.1　v1 基线</h2>
    <p>目标 <code>log1p(y)</code>，平方误差损失，网格/树/线性三类模型各两种配置：</p>
    {t_v1}
    <p>结论：树模型最好，PCA 一致地略微降低精度，梯度提升与随机森林差距在噪声范围内。</p>

    <h2 id="s5-2">5.2　v2 关键改进：换损失函数</h2>
    <p>v1 用平方误差最小化条件均值，但长度是重尾分布，平方误差被极少数超长样本主导，
    预测被拉向均值。改为<b>对数空间的 pinball 损失（q = 0.5）</b>，即直接拟合条件中位数：</p>
    {t_v2}
    <div class="good"><b>这是全部六轮迭代中唯一稳定的精度提升。</b>
    MAE 253.6 → 243.9（−3.8%），±2 倍命中率 64.1% → 69.3%，典型误差 ×2.05 → ×1.96。
    需要说明：R²(log) 从 0.630 略降到 0.611，这是有意的取舍——R² 奖励平方误差、
    对右尾极度敏感，与"长度预算"的实际目标不一致。</div>

    <h3>预测区间与 CQR 校准</h3>
    <p>分位数模型直接输出的 P10–P90 区间<b>欠离散</b>（名义 80% 只覆盖 64.2%），
    因此叠加 <b>CQR（保形分位回归）</b>：用一半 OOF 样本拟合 conformity score 的
    分位数，另一半评估，把区间对称放宽。</p>
    {t_iv2}
    {fig("figs_model_v2/03_prediction_interval.png", "图 5-1　v2 的 P10–P90 预测区间（CQR 校准后，全折合并）。")}

    <h2 id="s5-3">5.3　v3/v4 特征类消融（负结果）</h2>
    <p>既然损失函数已经调好，剩下的问题是：<b>是不是特征不够？</b>
    我们分三批采集了新的"生成前"信号，全部采集自本地模型，可离线缓存：</p>

    <h3>(a) prompt 困惑度与模型自估长度（v3）</h3>
    <p>对全部 5,400 条 prompt 调用 <code>/v1/completions</code>，
    以 <code>echo=true, max_tokens=0</code> 取逐 token 的 teacher-forcing logprob，
    聚合为困惑度与惊喜度统计；同时让模型自估"这条回答大约要多少 token"。</p>
    {t_v3}
    <p>结论：<b>无效</b>。困惑度与长度的相关性仅 ±0.03；自估长度与真实长度的
    Spearman 只有 0.011——在 <code>thinking=on</code> 组里真实中位数是 622 token，
    而模型自估的中位数是 45 token。它对"自己会不会思考"毫无概念。</p>

    <h3>(b) 隐藏层表示（v4）</h3>
    <p>用 transformers 加载同一份 Qwen3-1.7B，对每条 prompt 做一次前向，
    取最后一层隐藏状态（均值池化与末 token 两种），存为 5,400×2,048 的矩阵。
    PCA 在每个 CV 折内单独拟合：</p>
    {t_v4}
    {fig("figs_model_v4/02_embedding_space.png", "图 5-2　隐藏层 PCA 投影。左：按输出长度着色；右：按 thinking 着色。聚类结构对应任务类型，簇内颜色无梯度。", "96%")}
    <p>结论：<b>无效，而且更差</b>。逐主成分检验显示，PC2 对 <code>task_type</code> 的
    η² 高达 0.56，但与长度的 |ρ| 只有 0.05——隐藏层确实编码了任务类型，
    却几乎不编码长度。直接用 2,048 维嵌入做 kNN 或 Ridge，MAE 都在 413 以上。</p>
    <div class="note">原因很直白：这些信息在设计矩阵里<b>已经显式给出</b>
    （task_type / domain / language / constraint 都是 one-hot）。嵌入只是把它们
    重新编码了一遍，再掺入噪声。</div>

    <h2 id="s5-4">5.4　v5 神经网络与其它拟合方法</h2>
    <p>换模型族是否能突破？我们用 PyTorch 构建带类别嵌入的 MLP，
    比较三种输出头与三种损失，并加入核方法与近邻方法：</p>
    <pre>categorical(10) --> Embedding(min(8, card//2)) --+
                                                 +--> MLP(256) - BN - SiLU - Dropout
numeric(38)     --> StandardScaler --------------+    MLP(128) - BN - SiLU - Dropout
                                                      heads (1 / 5 quantiles / 3 Gaussians)</pre>
    {t_v5}
    {fig("figs_model_v5/01_model_comparison.png", "图 5-3　七个模型的 MAE / logMAE / ±2 倍命中率对比。")}
    <p>结论：<b>树模型仍然最好</b>，这与表格数据的普遍经验一致。
    但网络内部有一个有价值的现象：<b>损失函数比结构重要</b>——
    同一个 MLP，MSE 290.5 → pinball 272.6 → 混合密度 264.4。</p>
    <div class="good"><b>MDN 的一个独有优势：</b>混合密度网络（3 个高斯）输出的分位数
    <b>原生就已校准</b>——名义 80% 区间实测覆盖 79.1%，不需要任何后处理；
    而 HistGBM 的原始分位数只覆盖 64.2%。代价是区间更宽（1,219 vs 667 token），
    即"校准但不锐利"。若需要任意分位数而不想训练多个模型，MDN 是合适的备选。</div>

    <h2 id="s5-5">5.5　v6 门控两段式</h2>
    <h3>问题：内容能不能区分长度？</h3>
    <p>这是最自然的追问。我们在 26 个 (thinking × task) 格内，逐对计算
    "内容相似度"与"长度相似度"的秩相关：</p>
    <table class="tbl">
      <tr><th style="width:46%">表示方式</th><th>平均 ρ（内容越像 → 长度越像）</th></tr>
      <tr><td>隐藏层嵌入（末层均值池化）</td><td><b>−0.005</b></td></tr>
      <tr><td>字符 n-gram TF-IDF → SVD（64 维）</td><td><b>+0.003</b></td></tr>
    </table>
    <p>最直观的例子：<code>on|math</code> 里最相似的一对 prompt，同一模板、
    各约 70 个四则运算、文本相似度 0.9996，分别产出 <b>24</b> 与 <b>5,041</b> token。</p>

    <h3>真实成因：一个隐式的「要不要思考」开关</h3>
    {fig("figs_model_v6/01_bimodality.png", "图 5-4　两个 thinking 组的长度分布。虚线为 100 token。")}
    <table class="tbl">
      <tr><th>组</th><th>n</th><th>y &lt; 100 比例</th><th>y &gt; 1000 比例</th><th>中位数</th></tr>
      <tr><td>thinking = off</td><td>2,731</td><td>78.2%</td><td>1.8%</td><td>29</td></tr>
      <tr><td>thinking = on</td><td>2,602</td><td><b>10.7%</b></td><td>25.5%</td><td>622</td></tr>
    </table>
    <p>即使 <code>thinking=on</code>，也有约 11% 的请求被直接答掉（~24 token），
    完全没有走思维链；<code>thinking=off</code> 也有 4.5% 变成上千 token 的长篇。
    这就是双峰的来源，也是 10–90% 区间跨度巨大的原因。</p>

    <h3>好消息：这个开关可预测</h3>
    {fig("figs_model_v6/02_mode_roc.png", "图 5-5　「短模式」分类器（y &lt; 100）的 ROC，AUC = 0.929。", "72%")}
    <p>P(y &lt; 100) 的 AUC：全体 0.929、thinking=on 组 0.872、on·math 格 0.813、
    thinking=off 的长尾（y &gt; 500）0.785。</p>

    <h3>模型与结果</h3>
    <pre>p = P(short | x)
ŷ = short_reg(x)  if p &gt; 0.8
    long_reg(x)   if p &lt; 0.2
    base_reg(x)   否则        ← 不确定时退回单模型，避免灾难性误路由</pre>
    {t_v6}
    <p>配对 bootstrap 检验：</p>
    <ul>
      <li>MAE 差值 +2.99 token，95% CI [−0.19, +6.26] → <b>不显著</b>；</li>
      <li>logMAE 差值 0.0258，95% CI [+0.0176, +0.0340] → <b>显著</b>；</li>
      <li>±2 倍命中率提升 1.6pp，95% CI [+0.8pp, +2.4pp] → <b>显著</b>。</li>
    </ul>
    <p>门限敏感性（说明收益不是挑出来的）：</p>
    {t_v6s}
    <p>所有门限都落在 240–244 之间。MAE 不显著而相对指标显著的原因是：
    MAE 由少数超长样本主导，而这些样本正是开关误判代价最大的地方；
    门控已经把它们挡在外面，所以收益体现在"典型请求更准"而非"平均值更好看"。</p>

    <!-- ============================ 6 ============================ -->
    <h1 id="s6">6　精度诊断：MAE 为什么看起来很高</h1>

    <h2>6.1　换一组指标</h2>
    {t_acc}
    <p>典型请求的相对误差约 <b>37.6%</b>，60% 的请求误差在 ±50% 内，
    69% 在 ±2 倍内。MAE 240.9 之所以刺眼，是因为它被 5% 的样本拉高了一倍。</p>

    <h2>6.2　误差高度集中</h2>
    {fig("figs_accuracy/01_error_concentration.png", "图 6-1　按绝对误差降序排列的累计占比。", "78%")}
    <table class="tbl">
      <tr><th>最差样本比例</th><th>占总绝对误差</th></tr>
      <tr><td>1%</td><td>16%</td></tr>
      <tr><td>5%</td><td>39%</td></tr>
      <tr><td>10%</td><td>54%</td></tr>
      <tr><td>20%</td><td>74%</td></tr>
    </table>

    <h2>6.3　中心估对了，是分布本身宽</h2>
    {fig("figs_accuracy/02_decile_calibration.png", "图 6-2　按预测值分十档，每档的真实中位数（点）与 10–90% 区间（误差棒）。", "74%")}
    <p>每档的真实中位数几乎都落在对角线上——<b>预测的中心是无偏的</b>；
    但每档的 10–90% 区间跨度有 1.5–3 个 log 单位（约 5–20 倍）。
    也就是说，给定全部输入特征，真实长度本身就是一个很宽的分布。</p>

    <h2>6.4　可预测性边界的四条证据</h2>
    <table class="tbl">
      <tr><th style="width:52%">事实</th><th>数值</th></tr>
      <tr><td>只用「属于哪一格」(thinking × task × constraint) 的解释力</td><td>R²(log) <b>0.588</b></td></tr>
      <tr><td>全部特征加起来的解释力</td><td>R²(log) <b>0.611</b>（只多 2 个点）</td></tr>
      <tr><td>格内剩余方差</td><td><b>41.2%</b>，不随任何观测到的输入变化</td></tr>
      <tr><td>按 temperature 分组的 MAE（0.0 → 1.0）</td><td>226 – 257，几乎不变 → <b>不是采样噪声</b></td></tr>
      <tr><td>组内重复性 ICC(1)</td><td>0.908（可复现，但学不到）</td></tr>
    </table>
    <p>此外还试过：两段式（阈值取组中位数，MAE 276.7）、分任务建模（254.2）、
    分 (任务, thinking) 建模（252.4）、格中位数目标编码（244.6）、
    HGB+RF 融合（245.3）、isotonic 重标定（变差）。<b>全部没有超过 243.9。</b></p>

    {fig("figs_accuracy/03_mae_heatmap.png", "图 6-3　按任务 × thinking 的 MAE（token）。", "62%")}
    <p class="small">注意：<code>thinking=off</code> 的绝对误差小（约 90 token），
    但相对误差大（中位数仅 29 token）；<code>thinking=on</code> 相反。
    这两组不能用同一个"准确率"评价。</p>

    <!-- ============================ 7 ============================ -->
    <h1 id="s7">7　结论与工程建议</h1>

    <h2>7.1　主要发现</h2>
    <ol>
      <li><b>损失函数是唯一有效的杠杆。</b>对数空间 pinball(q=0.5) 相对平方误差
        把 MAE 降低 3.8%，这是六轮迭代中唯一稳定的精度提升。</li>
      <li><b>特征信息量已经到顶。</b>只用「任务 × thinking × 约束」这一格的信息
        就能解释 R²(log) = 0.588，全部特征只多 2 个点。</li>
      <li><b>内容不能区分长度。</b>同格内内容相似度与长度相似度的相关系数 ≈ 0；
        内容相似度 0.9996 的两条请求可以差 200 倍。</li>
      <li><b>双峰来自模型的隐式开关。</b>10.7% 的 <code>thinking=on</code> 请求
        不走思维链，4.5% 的 <code>thinking=off</code> 请求反而长篇输出。</li>
      <li><b>该开关可预测</b>（AUC 0.929），门控两段式模型在相对误差与
        ±2 倍命中率上取得显著改善。</li>
      <li><b>不是采样噪声。</b>ICC = 0.908，temperature 对 MAE 无影响，
        残差是"确定但学不到"的部分。</li>
      <li><b>PCA(95%) 对本数据是有损的。</b>压缩到 29/73 维后精度一致下降。</li>
      <li><b>神经网络没有优势，但 MDN 的分布原生校准</b>，适合需要任意分位数的场景。</li>
    </ol>

    <h2>7.2　工程建议</h2>
    <table class="tbl">
      <tr><th style="width:30%">场景</th><th>建议做法</th></tr>
      <tr><td>容量规划 / 限流</td>
        <td>用分格 P90 查表（<code>reports/accuracy/cell_reference.csv</code>）。
          留一法检验实际覆盖率约 <b>90%</b>，比点预测可靠得多。</td></tr>
      <tr><td>成本预估</td>
        <td>P50 × 调用量 × 1.5–2。P90/P50 的中位倍数约 <b>2.27×</b>。</td></tr>
      <tr><td>需要逐条精确</td>
        <td>只能边生成边修正（流式 N 个 token 后外推），或直接给输出加约束。
          长度本身不是输入的函数。</td></tr>
      <tr><td>成本/延迟优化</td>
        <td>用 P(short) 做路由：高置信短模式请求可走
          <code>thinking=off</code>，直接省下一个数量级的解码量。</td></tr>
    </table>

    <h2>7.3　局限</h2>
    <ul>
      <li>结论针对 <b>Qwen3-1.7B + Goose 单轮</b>场景；换模型或换 Agent 框架需重测。</li>
      <li>prompt 由模板生成，内容多样性有限；真实业务流量的措辞分布可能更宽。</li>
      <li>去截断重跑只做了一次（8192 上限），仍被截断的 67 条被剔除。</li>
      <li>门控阈值在 OOF 上选取，虽然敏感性表显示区间平坦，但仍属超参数搜索。</li>
    </ul>

    <!-- ============================ 8 ============================ -->
    <h1 id="s8">8　附录</h1>
    <h2>8.1　产物清单</h2>
    <table class="tbl">
      <tr><th style="width:34%">文件</th><th>内容</th></tr>
      <tr><td><code>tools/model_length.py</code></td><td>v1：清洗 + PCA(95%) + 回归 + 可视化</td></tr>
      <tr><td><code>tools/model_length_v2.py</code></td><td>v2：分位数目标 + CQR 区间</td></tr>
      <tr><td><code>tools/collect_features.py</code></td><td>采集 prompt logprob 与自估长度</td></tr>
      <tr><td><code>tools/model_length_v3.py</code></td><td>v3：内在特征配对消融</td></tr>
      <tr><td><code>tools/collect_embeddings.py</code></td><td>采集隐藏层表示（5,400×2,048）</td></tr>
      <tr><td><code>tools/model_length_v4.py</code></td><td>v4：嵌入消融 + 可预测性边界</td></tr>
      <tr><td><code>tools/model_length_v5.py</code></td><td>v5：MLP / 多分位数头 / MDN / KNN / SVR</td></tr>
      <tr><td><code>tools/model_length_v6.py</code></td><td>v6：门控两段式</td></tr>
      <tr><td><code>tools/accuracy_diagnostics.py</code></td><td>精度诊断与分格参考表</td></tr>
      <tr><td><code>reports/model_report*.md</code></td><td>各轮详细报告</td></tr>
      <tr><td><code>reports/figs_*/</code></td><td>全部图表</td></tr>
    </table>

    <h2>8.2　复现命令</h2>
    <pre># 1. 服务与数据
.venv/bin/vllm serve Qwen/Qwen3-1.7B --served-model-name Qwen3-1.7B \
    --max-model-len 16384 --gpu-memory-utilization 0.5 --port 8000
python3 tools/gen_data.py --n 5400 --out data/prompts.jsonl
.venv/bin/python tools/start_proxies.py --workers 10 --base-port 9101
.venv/bin/python tools/run_goose.py --workers 10 --prompts data/prompts.jsonl \
    --out results/merged.jsonl --proxy-base-port 9101

# 2. 去截断
.venv/bin/python tools/make_uncapped.py
.venv/bin/python tools/run_goose.py --workers 16 \
    --prompts data/prompts_uncapped.jsonl --out results/uncapped.jsonl

# 3. 建模（每步独立可复现）
.venv/bin/python tools/model_length.py          # v1
.venv/bin/python tools/model_length_v2.py       # v2
.venv/bin/python tools/collect_features.py      # v3 特征
.venv/bin/python tools/model_length_v3.py
.venv/bin/python tools/collect_embeddings.py    # v4 特征
.venv/bin/python tools/model_length_v4.py
.venv/bin/python tools/model_length_v5.py       # v5
.venv/bin/python tools/model_length_v6.py       # v6
.venv/bin/python tools/accuracy_diagnostics.py  # 诊断

# 4. 生成本报告
.venv/bin/python tools/build_report.py</pre>
    </body></html>"""

    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)

    from weasyprint import HTML
    HTML(string=html, base_url=ROOT).write_pdf(OUT_PDF)
    if os.path.exists(OUT_HTML):
        os.remove(OUT_HTML)
    print(f"-> {OUT_PDF}")
    print(f"   ({os.path.getsize(OUT_PDF) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
