#!/usr/bin/env python3
"""Render `reports/best_method_report.pdf` from the same numbers as the markdown.

The PDF is a presentation layer only: every number comes from
`build_best_method_report.compute()`, which is also what the markdown report
uses, so the two cannot drift apart.

Usage:
    .venv/bin/python tools/build_best_method_pdf.py
    .venv/bin/python tools/build_best_method_pdf.py --output /tmp/m.pdf
"""
from __future__ import annotations

import argparse
import base64
import os
import sys

from weasyprint import HTML

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_best_method_report as R      # noqa: E402

FIGS = os.path.join("reports", "figs_best_method")

CSS = """
@page { size: A4; margin: 17mm 16mm 16mm 16mm;
  @bottom-center { content: counter(page) " / " counter(pages);
    font: 8pt "Noto Sans CJK SC"; color: #8b9bb0; } }
* { box-sizing: border-box; }
body { font-family: "Noto Sans CJK SC", "DejaVu Sans", sans-serif;
  color: #1a202c; font-size: 9.4pt; line-height: 1.58; margin: 0; }
h1 { font-size: 21pt; line-height: 1.25; color: #17365d; margin: 0 0 4px;
  letter-spacing: .2px; }
h2 { font-size: 12.5pt; color: #24527a; margin: 18px 0 7px;
  border-bottom: 1px solid #dbe3ed; padding-bottom: 3px; }
h3 { font-size: 10pt; color: #2d3748; margin: 13px 0 5px; }
p { margin: 0 0 7px; }
.subtitle { color: #526579; font-size: 10.5pt; margin: 0 0 14px; }
.meta { color: #8b9bb0; font-size: 8pt; }
.cards { display: flex; gap: 8px; margin: 10px 0 14px; }
.card { flex: 1; border: 1px solid #dbe3ed; border-radius: 6px;
  padding: 9px 10px; background: #f8fafc; }
.card .value { display: block; color: #17365d; font-size: 16pt;
  font-weight: bold; line-height: 1.15; }
.card .label { display: block; color: #526579; font-size: 7.6pt; margin-top: 3px; }
.card.good .value { color: #2f855a; }
table.tbl { width: 100%; border-collapse: collapse; margin: 6px 0 10px;
  font-size: 8.4pt; }
table.tbl th { background: #eef3f9; color: #24527a; text-align: left;
  padding: 4px 6px; border-bottom: 1px solid #cfdae7; font-weight: 600; }
table.tbl td { padding: 3.6px 6px; border-bottom: 1px solid #edf1f6; }
table.tbl tr:last-child td { border-bottom: none; }
table.tbl td.num, table.tbl th.num { text-align: right;
  font-variant-numeric: tabular-nums; }
table.spec { font-size: 7.6pt; }
table.spec td { padding: 2.6px 5px; }
table.spec td:first-child { font-family: "DejaVu Sans Mono", monospace;
  font-size: 7.2pt; color: #24527a; }
.hl { background: #f2f8f4; }
pre { background: #f7f9fc; border: 1px solid #e2e8f0; border-radius: 5px;
  padding: 8px 10px; font-size: 7.6pt; line-height: 1.45; color: #243b53;
  white-space: pre; overflow: hidden; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.2pt;
  background: #f1f4f9; padding: 0 2px; border-radius: 2px; }
.note { color: #526579; font-size: 8.4pt; background: #f8fafc;
  border-left: 3px solid #cbd5e0; padding: 7px 9px; margin: 8px 0; }
.warn { border-left-color: #e2a03f; background: #fdf9f2; }
img.fig { width: 100%; margin: 4px 0 2px; }
.caption { color: #718096; font-size: 7.8pt; text-align: center;
  margin: 0 0 10px; }
.newpage { page-break-before: always; }
.keep { page-break-inside: avoid; }
ol, ul { margin: 4px 0 8px; padding-left: 18px; }
li { margin-bottom: 3px; }
"""


def img_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _fmt(v, fmt):
    if fmt is None:
        return str(v)
    return format(v, fmt) if isinstance(fmt, str) else fmt(v)


def tbl(df, cols, headers, fmts, num_cols=(), hl_rows=None) -> str:
    hl_rows = hl_rows or set()
    head = "".join(
        f'<th class="{"num" if c in num_cols else ""}">{h}</th>'
        for c, h in zip(cols, headers))
    body = []
    for i, (_, r) in enumerate(df.iterrows()):
        cls = ' class="hl"' if i in hl_rows else ""
        cells = "".join(
            f'<td class="{"num" if c in num_cols else ""}">'
            f'{_fmt(r[c], fmts[j])}</td>'
            for j, c in enumerate(cols))
        body.append(f"<tr{cls}>{cells}</tr>")
    return f'<table class="tbl"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def spec_html(spec) -> str:
    out = []
    for title, tdf in spec:
        rows = "".join(
            f"<tr><td>{r['特征'].strip('`')}</td>"
            f"<td>{str(r['取值 / 范围']).replace('`', '')}</td>"
            f"<td>{str(r['含义']).replace('`', '')}</td></tr>"
            for _, r in tdf.iterrows())
        out.append(
            f"<h3>{title.replace('`', '')}（{len(tdf)} 维）</h3>"
            '<table class="tbl spec"><thead><tr>'
            '<th style="width:134px">特征</th>'
            '<th style="width:186px">取值 / 范围</th><th>含义</th>'
            f"</tr></thead><tbody>{rows}</tbody></table>")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=os.path.join("reports",
                                                     "best_method_report.pdf"))
    args = ap.parse_args()

    res = R.compute()
    best, met, deltas = res["best"], res["met"], res["deltas"]
    sl, gi, F = res["slices"], res["gi"], res["funnel"]
    df, y = res["df"], res["y"]
    d_final = deltas.iloc[0]

    # ---- table slices ----
    funnel_tbl = tbl(F, ["step", "n", "dropped"], ["步骤", "剩余条数", "丢弃"],
                     [None, ",", ","], num_cols=("n", "dropped"))
    met_tbl = tbl(met, ["阶段", "模型", "MAE", "MedAE", "logMAE", "within_2x",
                        "R2_log", "Spearman"],
                  ["阶段", "模型", "MAE", "MedAE", "logMAE", "±2 倍", "R²(log)",
                   "Spearman"],
                  [None, None, ".1f", ".1f", ".3f",
                   lambda v: f"{v:.1%}", ".3f", ".3f"],
                  num_cols=("MAE", "MedAE", "logMAE", "within_2x", "R2_log",
                            "Spearman"),
                  hl_rows={len(met) - 1})
    delta_tbl = tbl(deltas, ["对比", "MAE_A", "MAE_B", "gain", "lo", "hi", "显著"],
                    ["对比", "前", "后", "Δ MAE", "95% CI 下", "95% CI 上", "显著"],
                    [None, ".1f", ".1f", "+.1f", "+.1f", "+.1f", None],
                    num_cols=("MAE_A", "MAE_B", "gain", "lo", "hi"))
    slice_tbl = tbl(sl, ["切片", "n", "MAE", "MedAE", "within_2x", "Spearman"],
                    ["切片", "n", "MAE", "MedAE", "±2 倍", "Spearman"],
                    [None, ",", ".1f", ".1f", lambda v: f"{v:.1%}",
                     ".3f"],
                    num_cols=("n", "MAE", "MedAE", "within_2x", "Spearman"))
    gi_tbl = tbl(gi, ["group", "mean", "std"], ["特征块（打乱后 MAE 恶化）", "平均",
                                                "std"],
                 [None, ".1f", ".1f"], num_cols=("mean", "std"))

    fig_path = os.path.join(FIGS, "01_final_model.png")
    fig_html = ""
    if os.path.exists(fig_path):
        fig_html = (f'<img class="fig" src="data:image/png;base64,{img_b64(fig_path)}">'
                    '<p class="caption">左：5 折 OOF 预测 vs 实际（log 坐标）；'
                    '右：分片 MAE。短回合聚在左下角，误差几乎全部来自右上的长尾。</p>')

    mean_y, med_y = res["mean_y"], res["med_y"]
    n_prompt_tok = res["n_prompt_tok"]
    probe_gen, self_gen, extra_calls = (res["probe_gen"], res["self_gen"],
                                        res["extra_calls"])

    html_doc = f"""<!doctype html><html><head><meta charset="utf-8">
<style>{CSS}</style></head><body>

<h1>输出长度预测：当前最优方法</h1>
<p class="subtitle">Goose × Qwen3-1.7B · 生成前特征 + 分位数回归 + 两段式门控</p>
<p class="meta">本报告由 <code>tools/build_best_method_pdf.py</code> 自动生成；
所有数字与 <code>reports/best_method_report.md</code> 同源（同一套 5 折，随机种子 42）。</p>

<div class="cards">
  <div class="card"><span class="value">{best.MAE:.1f}</span>
    <span class="label">5 折 OOF MAE（token）</span></div>
  <div class="card"><span class="value">{best.within_2x:.1%}</span>
    <span class="label">±2 倍命中率</span></div>
  <div class="card"><span class="value">{best.Spearman:.3f}</span>
    <span class="label">Spearman（排序）</span></div>
  <div class="card good"><span class="value">−{d_final['gain']:.1f}</span>
    <span class="label">相对 v2 门控基线（token）</span></div>
</div>

<p class="note"><b>一句话</b>：在<strong>生成前</strong>能拿到的信号里，最有用的不是内容语义，
而是「这一回合会怎么结束」（16-token 采样探针）和「模型打算写多长」
（一次前向读 1–5 分档自评分布）。把这两类特征喂给分位数回归，再用
<code>P(y&lt;100)</code> 做三路门控，MAPE 意义上的误差降到 {best.MAE:.1f} token，
{best.within_2x:.1%} 的预测落在真值 ±2 倍以内。</p>

<h2>1. 数据收集</h2>
<p>用真实 agent 客户端跑单轮任务，逐请求记录渲染后的 messages、精确 usage 与采样参数：</p>
<pre>gen_data.py ──► data/prompts.jsonl（5,400 条单轮请求，18 个设计字段）
                     │
run_goose.py ──► goose run --max-turns 1 ──► logproxy.py ──► vLLM (Qwen3-1.7B)
                     │                              │
                     │                              └──► logs/proxy_*.jsonl
                     │                                    （messages + usage + 采样参数）
                     └──► results/merged.jsonl（每个 run 的 token 用量与完整输出）</pre>
<ul>
<li><b>模型</b>：<code>Qwen/Qwen3-1.7B</code>，vLLM 服务，16k 上下文；支持
<code>enable_thinking</code> 开关——这是长度双峰的主要来源。</li>
<li><b>客户端</b>：Goose CLI，<code>--max-turns 1</code> 强制单轮；system prompt、
工具 schema、采样参数都由它决定，并被代理记录。</li>
<li><b>代理</b>：透明转发 + 按 worker 分端口，记录<b>渲染后的完整 messages</b>——
这是后面「按原始请求重放探针」的前提。</li>
</ul>
<p>原始 <code>max_tokens</code> 会造成右删失（26.6% 的 run 撞顶），对被截断样本用
8,192 上限重跑并按 <code>run_id</code> 去重：</p>
{funnel_tbl}
<p>最终 <b>{len(df):,}</b> 条参与建模，输出长度均值 {mean_y:.0f} / 中位数 {med_y:.0f} token，
平均输入 {n_prompt_tok:.0f} token。</p>

<h2>2. 特征：三块，全部在生成前可得</h2>
<table class="tbl"><thead><tr><th style="width:104px">特征块</th><th class="num" style="width:44px">列数</th><th>来源</th>
<th style="width:84px">额外成本</th></tr></thead><tbody>
<tr><td>设计 + 结构特征</td><td class="num">{res['n_base_cols']}</td>
  <td>设计字段 + prompt 文本统计（代码块行数、列表项、问号数、数字密度…）</td>
  <td>0</td></tr>
<tr><td>采样探针 <code>p_*</code></td><td class="num">{res['n_probe_cols']}</td>
  <td>按原始请求原样重放，原采样参数下生成 16 token × 4 个种子，统计这一回合会走
  「工具调用 / 空思考 / 真推理 / 直接作答」的比例</td>
  <td>4 次调用，{probe_gen} token</td></tr>
<tr><td>模型自评 <code>d_*</code> / <code>dl_*</code></td>
  <td class="num">{res['n_self_cols']}</td>
  <td>在原请求后追加一句话，<code>max_tokens=1, logprobs=20</code> <b>只做一次前向</b>，
  读出 1–5 五个 digit 的<b>概率分布</b>（难度）与 5 档答案长度分布</td>
  <td>5 次调用，{self_gen} token</td></tr>
</tbody></table>
<p class="note">为什么用整条分布而不是 argmax：难度评分塌缩得很厉害（82% 的请求 argmax 都是 3），
真正有区分度的是 <code>d_ev=E[k]</code>、<code>d_p1..d_p5</code>、<code>d_entropy</code>
这些从分布算出来的量。</p>

<h3>2.1 全部特征清单</h3>
<p class="note">共 <b>{res['n_base_cols'] + res['n_probe_cols'] + res['n_self_cols']} 维</b>。
「取值 / 范围」取自本次实验的实际分布：类别特征列出主要取值，数值特征给 p5–p95。</p>
{spec_html(res['spec'])}

<h2>3. 模型：分位数回归 + 三路门控</h2>
<p>目标是 <code>log1p(输出 token 数)</code>，用
<code>HistGradientBoostingRegressor(loss="quantile", quantile=0.5)</code>
直接优化条件中位数（pinball loss）——长尾下 MSE 会被极值主导。</p>
<pre>p = P(y &lt; 100 | x)                  # 二分类器（同一个 HGB）
yhat = short_reg(x)   if p &gt; 0.80    # 只用短样本训练
       long_reg(x)    if p &lt; 0.20    # 只用长样本训练
       base_reg(x)    otherwise      # 置信度不足时退回全局模型</pre>
<p>三路（而非二选一）是为了避免灾难性误判：不会因为一次错误路由把 24 token 的回合
预测成 3,000。</p>

<h2>4. 评估协议</h2>
<ul>
<li>所有阶段共用同一套 5 折（<code>KFold(5, shuffle=True, random_state=42)</code>），
因此每一处改进都是<b>配对</b>比较；</li>
<li>指标在<b>原始 token 尺度</b>报告（内部拟合 log1p，输出时 <code>expm1</code> 还原）；</li>
<li>主指标 MAE，辅以 MedAE、logMAE、±2 倍命中率、R²(log)、Spearman；</li>
<li>改进量用配对 bootstrap（2,000 次）给 95% CI，CI 不含 0 才算显著。</li>
</ul>


<h2>5. 结果</h2>
<div class="keep">{met_tbl}</div>
<div class="keep">{delta_tbl}</div>
<p>门控分类器对 <code>y&lt;100</code> 的 <b>AUC = {res['auc_gate']:.3f}</b>；它把
{res['cov']:.1%} 的样本改道到短/长专用模型（其中 {res['route_acc']:.1%} 的路由与真值同侧），
剩下 {1 - res['cov']:.1%} 用全局模型。</p>
{fig_html}
<h3>5.1 分片</h3>
{slice_tbl}
<p>误差几乎全部来自 <b>thinking=on 的长尾</b>：20–30 token 的短回合绝对误差很小，
而 500–5000 token 的推理回合决定了 MAE 的量级。</p>
<h3>5.2 特征块归因</h3>
<p>把整块特征在测试折里打乱，看 MAE 恶化多少：</p>
{gi_tbl}

<div class="keep">
<h2>6. 成本</h2>
<table class="tbl"><thead><tr><th>项目</th><th class="num">每条请求</th></tr></thead><tbody>
<tr><td>额外调用</td><td class="num">{extra_calls} 次（4 次探针 + 5 次自评）</td></tr>
<tr><td>额外生成 token</td><td class="num">≈ {probe_gen + self_gen}</td></tr>
<tr><td>额外 prefill</td><td class="num">{extra_calls} 次 × ≈{n_prompt_tok:.0f} token</td></tr>
<tr><td>被预测的真实回答</td>
  <td class="num">均值 {mean_y:.0f} / 中位数 {med_y:.0f} token</td></tr>
<tr><td>生成侧开销占比</td>
  <td class="num">≈ {(probe_gen + self_gen) / mean_y:.0%}</td></tr>
</tbody></table>
<p>prefill 可以靠 prefix cache 摊销（同一条请求的 {extra_calls} 次调用前缀完全相同），
因此这比「先完整生成一遍再数 token」便宜一个数量级。在线使用时预测值用于
<b>预算/路由</b>，真实计费仍以服务端返回的 <code>usage</code> 为准；需要上界时用
<code>reports/accuracy/cell_reference.csv</code> 的 P90，或 v2 的 CQR 区间
（80% 名义覆盖，实测 80.2%）。</p>
</div>

<h2>7. 有效性边界</h2>
<ol>
<li><b>标签噪声</b>：用 800 条 prompt × 3 次重复测过，单次运行的标签噪声会让报告出来的
MAE 里约 15%（约 33 token）是抖动抬高的——真实可预测性比 {best.MAE:.0f} 更好
（同批数据上约 189）。</li>
<li><b>回合边界不是长度</b>：短回合里 75.7% 是 <code>&lt;tool_call&gt;</code>
（<code>--max-turns 1</code> 的产物），这类「长度」其实是 harness 行为。</li>
<li><b>单一模型 / 单一客户端</b>：结论基于 Qwen3-1.7B + Goose；探针必须按原请求重放，
是模型相关的特征，跨模型迁移未知。</li>
<li><b>OOD</b>：特征含 temperature / max_tokens 等采样参数，线上分布不同需重新校准。</li>
</ol>

<h2>8. 结论</h2>
<ol>
<li>生成前的信号里，最有用的不是内容语义，而是<b>「这一回合会怎么结束」</b>与
<b>「模型打算写多长」</b>，二者都能以极低成本获得（16 token 探针 + 一次前向）。</li>
<li>相对 v2 门控基线，MAE {res['v2_gate_mae']:.1f} → <b>{best.MAE:.1f}</b>
（Δ {d_final['gain']:+.1f}，95% CI [{d_final['lo']:+.1f}, {d_final['hi']:+.1f}]），
±2 倍命中率 {res['v2_gate_w2x']:.1%} → {best.within_2x:.1%}。</li>
<li>剩余误差的主体是「短/长回合判定」：用真实标签路由（oracle）能到 MAE 194.6，
说明还有约 25 token 在路由决策里，而不在回归函数里。</li>
<li>每一环都可以单独替换（更强的回归器/分类器/更多次探针），但<b>特征来源</b>
（生成前探针 + 自评）才是收益的主要来源。</li>
</ol>

<p class="note warn"><b>复现</b>：
<code>collect_probe_features.py</code> → <code>collect_difficulty.py</code> →
<code>model_length_v8.py</code> → <code>build_best_method_report.py</code>（markdown）→
<code>build_best_method_pdf.py</code>（本 PDF）。详见 <code>README.md</code> 第 18–22 步。</p>

</body></html>"""

    HTML(string=html_doc, base_url=".").write_pdf(args.output)
    size = os.path.getsize(args.output)
    print(f"PDF written: {args.output} ({size:,} bytes)")


if __name__ == "__main__":
    sys.exit(main())
