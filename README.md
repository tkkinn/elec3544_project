# LLM 输出长度实证研究：Goose × Qwen3-1.7B

原始研究目标：在**单轮（one-shot）**输入的前提下，量化「任务类型 / 输入内容 / 输入长度 / 生成设置」等特征
对 Qwen3-1.7B **输出 token 长度**的影响。

## 组件

| 组件 | 作用 |
|---|---|
| vLLM 0.33 (OpenAI 兼容 server) | 本地部署 `Qwen/Qwen3-1.7B`，`127.0.0.1:8000` |
| Goose CLI 1.57 (`goose run`) | 实际的 agent 客户端，负责构造 system prompt / 工具定义 / 采样参数 |
| `tools/logproxy.py` | 透明日志代理，逐请求记录 **rendered messages + 精确 usage + 时延**，并从 `/__meta` 注入每次运行的采样参数 |
| `tools/gen_data.py` | 生成带特征标签的 5400 条单轮 prompt |
| `tools/run_goose.py` | N 并发 worker 驱动 `goose run`，结果落 `results/merged.jsonl` |
| `tools/analyze.py` | 描述统计 / Spearman / OLS / 梯度提升重要度 / 图表 / `reports/summary.md` |
| `tools/model_length.py` | 输出长度预测：去截断清洗 + 特征工程 + PCA(95%) + 回归 + 预测区间 / `reports/model_report.md` |
| `tools/model_length_v2.py` | v2：分位数目标（P10/P25/P50/P75/P90）+ CQR 区间校准 + 消融实验 / `reports/model_report_v2.md` |
| `tools/collect_features.py` | 采集生成前特征：prompt logprob 统计（难度代理）+ 模型自估长度 / `data/prompt_features.jsonl` |
| `tools/model_length_v3.py` | v3：在 v2 上加入上述内在特征并做配对消融 / `reports/model_report_v3.md` |
| `tools/collect_embeddings.py` | 采集 prompt 的最后一层隐藏状态（均值池化 / 末 token）/ `data/prompt_emb.npz` |
| `tools/model_length_v4.py` | v4：隐藏层嵌入消融 + 全部尝试的汇总与可预测性边界 / `reports/model_report_v4.md` |
| `tools/model_length_v5.py` | v5：类别嵌入 MLP（MSE / pinball / 多分位数头）+ 混合密度网络 MDN + KNN/SVR / `reports/model_report_v5.md` |
| `tools/accuracy_diagnostics.py` | 精度诊断：误差集中度、分档校准、分格 P50/P90 参考表 / `reports/accuracy_analysis.md` |
| `tools/model_length_v6.py` | v6：识别双峰「思考/不思考」开关 + 门控两段式模型 / `reports/model_report_v6.md` |
| `tools/estimate_from_prefix.py` | 离线回测：观察生成文本前缀并调用本地 Qwen tokenizer 计数，预测最终累计输出长度 / `runs/thinking_on_20261106/reports/prefix_estimate/` |
| `tools/build_thinking_report.py` | 生成全 thinking 重采实验的 PDF 报告 |
| `tools/build_best_prefix_report.py` | 生成只介绍最终最佳前缀方法的精简 PDF / `runs/thinking_on_20261106/reports/best_prefix_method_report.pdf` |

## 流水线

```bash
# 1. 启动模型（约 3.4GB 权重）
.venv/bin/vllm serve Qwen/Qwen3-1.7B --served-model-name Qwen3-1.7B \
    --max-model-len 16384 --gpu-memory-utilization 0.5 --port 8000

# 2. 生成数据
python3 tools/gen_data.py --n 5400 --thinking random --out data/prompts.jsonl

# 3. 启动 per-worker 日志代理
.venv/bin/python tools/start_proxies.py --workers 10 --base-port 9101

# 4. 跑实验（可反复执行，自动跳过已完成）
.venv/bin/python tools/run_goose.py --workers 10 --prompts data/prompts.jsonl \
    --out results/merged.jsonl --proxy-base-port 9101 --max-turns 1

# 5. 统计
.venv/bin/python tools/analyze.py

# 6. 去截断（对被 max_tokens 截断的样本用 8192 上限重跑）
.venv/bin/python tools/make_uncapped.py          # 生成 data/prompts_uncapped.jsonl
.venv/bin/python tools/run_goose.py --workers 16 --prompts data/prompts_uncapped.jsonl \
    --out results/uncapped.jsonl --proxy-base-port 9101
PYTHONPATH=tools .venv/bin/python tools/uncapped.py

# 7. 重复性（120 条 × 3 次）
.venv/bin/python tools/run_goose.py --workers 16 --prompts data/prompts_repeat.jsonl \
    --out results/repeat.jsonl --proxy-base-port 9101
PYTHONPATH=tools .venv/bin/python tools/reliability.py

# 8. 输出长度预测模型（清洗 -> PCA 95% -> 回归 -> 可视化）
.venv/bin/python tools/model_length.py
#   -> reports/model_report.md, reports/model/*.csv, reports/figs_model/*.png

# 9. v2 改进版（分位数目标 + CQR 区间 + 结构化特征，无 PCA）
.venv/bin/python tools/model_length_v2.py            # 加 --with-text 复现 TF-IDF 负结果
#   -> reports/model_report_v2.md, reports/model_v2/*.csv, reports/figs_model_v2/*.png

# 10. v3：采集「生成前」的模型内在特征（需 vLLM 在线）
.venv/bin/python tools/collect_features.py --workers 16   # ~7 min, 结果缓存到 data/prompt_features.jsonl
.venv/bin/python tools/model_length_v3.py
#   -> reports/model_report_v3.md, reports/model_v3/*.csv, reports/figs_model_v3/*.png

# 11. v4：隐藏层表示（需 GPU 空闲 ~7GB）
.venv/bin/python tools/collect_embeddings.py --batch 8   # ~5 min -> data/prompt_emb.npz
.venv/bin/python tools/model_length_v4.py
#   -> reports/model_report_v4.md（含全部尝试的汇总与可预测性边界）

# 12. v5：神经网络（带类别嵌入的 MLP / 多分位数头 / 混合密度网络）与其它拟合方法
.venv/bin/python tools/model_length_v5.py            # ~30s，加 --quick 可快速跑通
#   -> reports/model_report_v5.md, reports/model_v5/*.csv, reports/figs_model_v5/*.png

# 13. 精度诊断：误差结构、可预测性上限、分格 P50/P90 参考表
.venv/bin/python tools/accuracy_diagnostics.py
#   -> reports/accuracy_analysis.md, reports/accuracy/*.csv, reports/figs_accuracy/*.png

# 14. v6：利用「要不要思考」的隐式开关（门控两段式）
.venv/bin/python tools/model_length_v6.py
#   -> reports/model_report_v6.md, reports/model_v6/*.csv, reports/figs_model_v6/*.png

# 15. thinking 全开实验：离线回测生成中途前缀能否改善预测
.venv/bin/python tools/estimate_from_prefix.py
#   -> runs/thinking_on_20261106/reports/prefix_estimate/

# 16. 生成或更新全 thinking 实验 PDF（包含前缀回测结果）
.venv/bin/python tools/build_thinking_report.py
#   -> runs/thinking_on_20261106/reports/thinking_on_experiment_report.pdf

# 17. 只报告最终最佳的前缀估计方法
.venv/bin/python tools/build_best_prefix_report.py
#   -> runs/thinking_on_20261106/reports/best_prefix_method_report.pdf
```

## 研究特征（自变量）

### A. 生成设置（Goose / 服务端注入）
| 特征 | 取值 | 假设 |
|---|---|---|
| `thinking` | on / off（Qwen3 `enable_thinking`） | 开启思维链显著拉长输出 |
| `temperature` | 0.0 / 0.2 / 0.6 / 1.0 | 高温度更冗长、更易离题 |
| `top_p` | 0.8 / 0.95 / 1.0 | 次要 |
| `max_tokens` | 256 / 512 / 1024 / 2048 | 截断比例，直接影响观测长度 |
| `presence_penalty` | 0 / 1.5 | 抑制复读 → 长度变化 |
| `system_style` | goose_default / custom_short / custom_long | system prompt 指令影响风格与长度 |
| `tools` | off / on（builtin `developer`） | 工具定义进 prompt，agent 可能产生工具调用文本 |
| `goose_mode` | chat / auto | agent 决策策略 |

### B. 输入内容
| 特征 | 取值 |
|---|---|
| `task_type` | summarize, translate, code_generate, code_explain, code_fix, math, extract_json, classify, creative, qa, rewrite, plan, data_analysis |
| `domain` | prose / code / table / dialogue / list / math / mixed |
| `language` | en / zh / mixed |
| `length_bucket` | tiny(10-40) / short(60-200) / medium(250-700) / long(800-1800) / very_long(2000-4000) |
| `instruction_style` | imperative / question / implicit |
| `constraint` | none / brief / word_limit / count_items / json_schema / detailed |
| `fewshot_k` | 0 / 1 / 3 |

### C. 派生文本特征（`analyze.py` 计算）
`input_chars`、`input_words`、`prompt_tokens`（实测）、`zh_char_ratio`、`has_code_fence`、
`has_table`、`n_digits`、`n_questions`、`n_newlines`、`mean_line_len`、`unique_word_ratio`、
`caps_ratio`、`has_numbered_list`、`system_chars`。

## 输出

- `results/merged.jsonl` — 每条样本累计所有 Agent 请求的 `prompt_tokens` /
  `completion_tokens` / `total_tokens`；建模目标为累计 `total_tokens - prompt_tokens`
  （包含 thinking token）；任一请求触顶即标记为截断
- `logs/proxy_*.jsonl` — 原始请求（含 Goose 渲染后的完整 system+user 消息）
- `reports/summary.md`、`reports/*.csv`、`reports/figs/*.png`

## 注意事项

- 原始对照实验使用 **`--max-turns 1` + `--no-session`**。thinking 全开重跑保存在
  `runs/thinking_on_20261106/`：5400 条任务、`thinking=on`、最多 20 轮。
- 达到 `max_tokens` 的样本在分析中单独标记（`finish_reason=length`，右删失）。
- 采样参数由代理按 `/__meta` 强制注入，避免 Goose 版本差异导致设置失效。
- `gen_data.py --thinking on` 可生成 thinking 全开的数据集；`run_goose.py --max-turns N`
  可调整每条 Agent 任务的轮数上限（默认 `1`）。采集器仍通过 `tool_choice=none` 禁止工具调用。
- 每条任务的目标 token 数为所有 Agent 请求累计的 `total_tokens - prompt_tokens`，
  因此包括 thinking token、排除输入 token。
