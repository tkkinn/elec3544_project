# LLM 输出长度实证研究：Goose × Qwen3-1.7B

目标：在**单轮（one-shot）**输入的前提下，量化「任务类型 / 输入内容 / 输入长度 / 生成设置」等特征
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

## 流水线

```bash
# 1. 启动模型（约 3.4GB 权重）
.venv/bin/vllm serve Qwen/Qwen3-1.7B --served-model-name Qwen3-1.7B \
    --max-model-len 16384 --gpu-memory-utilization 0.5 --port 8000

# 2. 生成数据
python3 tools/gen_data.py --n 5400 --out data/prompts.jsonl

# 3. 启动 per-worker 日志代理
.venv/bin/python tools/start_proxies.py --workers 10 --base-port 9101

# 4. 跑实验（可反复执行，自动跳过已完成）
.venv/bin/python tools/run_goose.py --workers 10 --prompts data/prompts.jsonl \
    --out results/merged.jsonl --proxy-base-port 9101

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

- `results/merged.jsonl` — 每条样本：实测 `prompt_tokens` / `completion_tokens` / `finish_reason` /
  时延 / 服务端最终请求参数
- `logs/proxy_*.jsonl` — 原始请求（含 Goose 渲染后的完整 system+user 消息）
- `reports/summary.md`、`reports/*.csv`、`reports/figs/*.png`

## 注意事项

- 所有运行均为 **`--max-turns 1` + `--no-session`**，即"每次任务只有一次总输入"。
- 达到 `max_tokens` 的样本在分析中单独标记（`finish_reason=length`，右删失）。
- 采样参数由代理按 `/__meta` 强制注入，避免 Goose 版本差异导致设置失效。
