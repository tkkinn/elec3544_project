# 输出长度预测：当前最优方法（完整报告）

本报告只描述**当前效果最好的一套方法**，从数据收集写到结论。所有数字都在`tools/build_best_method_report.py` 里用固定的 5 折划分重新计算（随机种子 42），因此报告与 `reports/` 下的产物始终一致。

**一句话概括**：用 Goose × Qwen3-1.7B 采集 5,333 条单轮请求，为每条请求在**生成前**额外取两类极廉价信号（16-token 采样探针、一次前向的自评分布），再用分位数回归 + 「会不会进入短回合」的门控来预测输出 token 数，5 折 OOF 的 MAE = **221.0 tokens**，±2 倍命中率 **74.2%**，Spearman **0.808**。

## 1. 数据收集

### 1.1 采集链路

```
gen_data.py ──► data/prompts.jsonl (5,400 条单轮请求，18 个设计字段)
                     │
run_goose.py ──► goose run --max-turns 1 ──► logproxy.py ──► vLLM (Qwen3-1.7B)
                     │                              │
                     │                              └──► logs/proxy_*.jsonl
                     │                                    (渲染后的 messages + usage + 采样参数)
                     └──► results/merged.jsonl (每个 run 的 token 用量与完整输出文本)
```

- **模型**：`Qwen/Qwen3-1.7B`，vLLM OpenAI 兼容服务，16k 上下文。选它是因为足够小、能让 5,400 次调用在单张 4080 上跑完，同时又支持`enable_thinking` 开关——这是长度双峰的主要来源。
- **客户端**：Goose CLI（真实 agent 客户端），`--max-turns 1` 强制单轮。它决定了 system prompt、工具 schema 和采样参数，这些都会被代理记录下来。
- **代理**：`tools/logproxy.py` 透明转发并按 worker 分端口（9101–9116），逐请求记录 **渲染后的完整 messages**、精确 `usage`、时延和注入的采样参数。这是后面「按原始请求重放探针」的前提。

### 1.2 设计矩阵

每条请求由 18 个字段描述：任务类型（13 类）、语言、领域、输入长度档位、指令风格、约束、few-shot 数、`thinking`、`temperature`、`top_p`、`max_tokens`、`presence_penalty`、system 风格、是否启用工具、Goose 模式，以及 prompt 正文。

### 1.3 清洗

原始 `max_tokens` 上限会造成**右删失**（26.6% 的 run 撞顶），对被截断的样本用 8,192 上限重跑一次（`make_uncapped.py` + `uncapped.py`），按 `run_id` 去重、只保留成功的重跑：

| 步骤                        |   剩余条数 |   丢弃 |
|:--------------------------|-------:|-----:|
| raw merged runs           |   5400 |    0 |
| dedupe run_id             |   5400 |    0 |
| drop still censored @8192 |   5333 |   67 |
| drop y < 2 tokens         |   5333 |    0 |

最终参与建模 **5,333 条**，输出长度均值 458.8 / 中位数 189 tokens，平均输入 1734 tokens。

## 2. 特征：三块，全部在生成前可得

```mermaid
flowchart LR
    A[请求<br/>messages + 采样参数] --> B[设计 / 结构特征<br/>0 次额外调用]
    A --> C[采样探针<br/>16 token × 4 个种子]
    A --> D[模型自评<br/>1 次前向读 1-5 分布]
    B --> E[q50 分位数回归<br/>目标 log1p(y)]
    C --> G[P(y &lt; 100) 门控]
    D --> E
    D --> G
    E --> H{路由}
    G --> H
    H -->|p &gt; 0.8| I[短回合专用模型]
    H -->|p &lt; 0.2| J[长回合专用模型]
    H -->|其余| K[全局模型]
```

| 特征块 | 维度 | 怎么来 | 额外成本 |
|---|---|---|---|
| 设计 + 结构特征 | 48 列 | 设计字段 + 从 prompt 算出的文本统计（代码块行数、列表项、问号数、数字密度…）| 0 |
| 采样探针 `p_*` | 5 | 按**原始请求原样重放**，用原采样参数生成 16 token × 4 个种子，统计这一回合会走「工具调用 / 空思考 / 真推理 / 直接作答」的比例 | 4 次调用，64 token |
| 模型自评 `d_*` / `dl_*` | 25 | 在原请求后追加一句话，用 `max_tokens=1, logprobs=20` **只做一次前向**，直接读出 1–5 五个 digit 的**概率分布**（难度），以及 5 档答案长度的分布 | 5 次调用，38 token |

三块特征的分工：设计字段决定「量级」，探针决定「这一回合会不会草草结束」，自评决定「如果真写，会写多长」。后两者都不是答案的一部分，都可以在生成前拿到。

**为什么用整条分布而不是 argmax**：难度评分塌缩得很厉害（82% 的请求 argmax 都是 3），真正有区分度的是 `d_ev=E[k]`、`d_p1..d_p5`、`d_entropy` 这些从分布算出来的量。

### 2.1 全部特征清单

共 **78 维**（下表「取值 / 范围」列取自本次实验的实际分布：类别特征列出主要取值，数值特征给 p5–p95）：

**生成设置与输入内容（类别）**（10 维）

| 特征 | 取值 / 范围 | 含义 |
|---|---|---|
| `task_type` | translate / code_explain / math / summarize / rewrite / code_generate …（共 13 类） | 任务类型 |
| `domain` | code / prose / math / list / table / mixed …（共 7 类） | 输入领域 |
| `language` | en / zh / mixed | 语言 |
| `length_bucket` | medium / short / long / tiny / very_long | 输入长度档位 |
| `instruction_style` | imperative / question / implicit | 指令风格 |
| `constraint` | none / brief / detailed / json_schema / count_items / word_limit | 输出约束 |
| `thinking` | off / on | Qwen3 `enable_thinking`；长度双峰的主要来源 |
| `system_style` | goose_default / custom_short / custom_long | system prompt 风格 |
| `tools` | off / on | 是否把工具 schema 放进 prompt；决定会不会出现工具调用回合 |
| `goose_mode` | chat / auto | Goose 运行模式 |

**输入规模与文本统计（数值）**（27 维）

| 特征 | 取值 / 范围 | 含义 |
|---|---|---|
| `input_len_target` | 21 – 3015（p5–p95） | 生成数据时设定的目标输入长度 |
| `input_chars` | 214.6 – 1.169e+04（p5–p95） | 用户输入字符数 |
| `input_words` | 12 – 1602（p5–p95） | 英文词数 |
| `log_input_chars` | 5.373 – 9.366（p5–p95） | log1p(input_chars)，压缩长尾 |
| `prompt_tokens` | 754 – 3918（p5–p95） | 渲染后 prompt 的 token 数（代理实测，含 system 与工具） |
| `log_prompt_tokens` | 6.627 – 8.274（p5–p95） | log1p(prompt_tokens) |
| `prompt_chars` | 2100 – 1.38e+04（p5–p95） | system + user 的字符数 |
| `user_chars` | 366.6 – 1.184e+04（p5–p95） | user 段字符数 |
| `system_chars` | 1595 – 3251（p5–p95） | system 段字符数；可反推工具 schema 体积 |
| `chars_per_token` | 0.2839 – 3.742（p5–p95） | user_chars / prompt_tokens，中英混合度代理 |
| `system_ratio` | 0.1356 – 0.8588（p5–p95） | system / (system+user)，指令占比 |
| `n_tool_defs` | 1（75%） / 6（24%） / 0（1%） | 工具定义个数 |
| `zh_char_ratio` | 0 – 0.4547（p5–p95） | 汉字占比 |
| `n_digits` | 3 – 576.4（p5–p95） | 数字字符个数 |
| `digits_per_1k` | 6.348 – 366.3（p5–p95） | 每千字符的数字密度 |
| `n_newlines` | 2 – 183（p5–p95） | 换行数 |
| `newlines_per_1k` | 0.8828 – 37.84（p5–p95） | 每千字符的换行密度 |
| `n_questions` | 0（69%） / 1（29%） / 2（2%） | 问号数（疑问式任务） |
| `mean_line_len` | 24.83 – 819.9（p5–p95） | 平均行长 |
| `unique_word_ratio` | 0.07265 – 1（p5–p95） | 词汇多样性（unique / total） |
| `has_code_fence` | 0（80%） / 1（20%） | 是否含 ``` 代码块 |
| `has_table` | 0（83%） / 1（17%） | 是否含 Markdown 表格 |
| `has_numbered_list` | 0（72%） / 1（28%） | 是否含编号列表 |
| `fewshot_k` | 0（70%） / 1（19%） / 3（12%） | few-shot 示例数 |
| `temperature` | 0 – 1（p5–p95） | 采样温度 |
| `top_p` | 0.8（34%） / 1（33%） / 0.95（33%） | nucleus 采样阈值 |
| `presence_penalty` | 0（67%） / 1.5（33%） | 存在惩罚（抑制复读） |

**结构信号 `x_*`（数值）**（11 维）

| 特征 | 取值 / 范围 | 含义 |
|---|---|---|
| `x_n_lines` | 3 – 184（p5–p95） | 行数 |
| `x_code_lines` | 0 – 121（p5–p95） | 代码块内行数 |
| `x_n_bullets` | 0（100%） | 无序列表项数 |
| `x_n_sentences` | 2 – 180（p5–p95） | 句末标点个数 |
| `x_n_commas` | 0 – 97.4（p5–p95） | 逗号数（含中文逗号） |
| `x_n_colons` | 0 – 66.4（p5–p95） | 冒号数 |
| `x_max_line_len` | 61.6 – 5041（p5–p95） | 最长行长度 |
| `x_n_upper` | 2 – 127（p5–p95） | 大写字母数 |
| `x_has_example` | 0（70%） / 1（30%） | 是否含 Example input/output |
| `x_has_now` | 0（70%） / 1（30%） | 是否含「Now handle」式续写指令 |
| `x_n_expr` | 0 – 48（p5–p95） | 算式个数（如 `12 + 30`） |

**采样探针 `p_*`（生成前重放 16 token × 4）**（5 维）

| 特征 | 取值 / 范围 | 含义 |
|---|---|---|
| `p_tool_rate` | 0（100%） / 1（0%） | 4 次 16-token 探针里出现 <tool_call> 的比例 |
| `p_skip_rate` | 0 – 1（p5–p95） | 探针里空思考块（<think></think>）的比例 |
| `p_think_rate` | 0 – 1（p5–p95） | 探针里真正开始推理轨迹的比例 |
| `p_direct_rate` | 1（51%） / 0（49%） | 探针里不思考直接作答的比例 |
| `p_tokens_to_close` | 0（100%） / 0.25（0%） | 关闭 think 标签时的平均 token 位置 |

**模型自评 `d_*`（难度，一次前向读 1–5 分布）**（11 维）

| 特征 | 取值 / 范围 | 含义 |
|---|---|---|
| `d_ev` | 2.142 – 3.094（p5–p95） | 难度期望 Σ k·p_k（1–5） |
| `d_entropy` | 0.05622 – 1.142（p5–p95） | 1–5 分布的熵（模型有多犹豫） |
| `d_margin` | 0.09321 – 0.9852（p5–p95） | top1 与 top2 的概率差 |
| `d_top` | 2 – 3（p5–p95） | argmax 难度 |
| `d_mass` | 0.9836 – 1（p5–p95） | 1–5 上的概率质量（格式有效性检查） |
| `d_n_found` | 5 – 5（p5–p95） | top-20 里找到几个 digit token |
| `d_p1` | 0.0002141 – 0.2759（p5–p95） | 评为 1（trivial）的概率 |
| `d_p2` | 0.002177 – 0.6006（p5–p95） | 评为 2 的概率 |
| `d_p3` | 0.1846 – 0.9896（p5–p95） | 评为 3 的概率 |
| `d_p4` | 0.0006993 – 0.1274（p5–p95） | 评为 4 的概率 |
| `d_p5` | 7.921e-05 – 0.02852（p5–p95） | 评为 5（very hard）的概率 |

**模型自评 `d_free_*`（3 次采样的一致率）**（4 维）

| 特征 | 取值 / 范围 | 含义 |
|---|---|---|
| `d_free_mean` | 2 – 3（p5–p95） | 按原温度短生成 3 次解析出的评分均值 |
| `d_free_std` | 0 – 0.4714（p5–p95） | 同上，标准差 |
| `d_free_agree` | 0.6667 – 1（p5–p95） | 3 次里与众数相同的比例 |
| `d_free_parse` | 1 – 1（p5–p95） | 3 次里成功解析出数字的比例（格式遵循度） |

**模型自评 `dl_*`（答案长度 5 档）**（10 维）

| 特征 | 取值 / 范围 | 含义 |
|---|---|---|
| `dl_ev` | 1.002 – 2.987（p5–p95） | 5 档长度期望（档位 1–5） |
| `dl_ev_log` | 3.222 – 5.841（p5–p95） | 档位期望映射到 log(token) |
| `dl_ev_tok` | 25.08 – 344.1（p5–p95） | 还原成 token 数（几何均值） |
| `dl_mass` | 1 – 1（p5–p95） | 1–5 上的概率质量 |
| `dl_top` | 3（68%） / 2（18%） / 1（15%） | argmax 档位 |
| `dl_p1` | 0.0006622 – 0.9986（p5–p95） | 自估 <50 token 的概率 |
| `dl_p2` | 0.0005244 – 0.6615（p5–p95） | 自估 50–200 token 的概率 |
| `dl_p3` | 0.0005525 – 0.98（p5–p95） | 自估 200–500 token 的概率 |
| `dl_p4` | 3.535e-05 – 0.006592（p5–p95） | 自估 500–1500 token 的概率 |
| `dl_p5` | 2.867e-06 – 0.0005109（p5–p95） | 自估 >1500 token 的概率 |

## 3. 模型：分位数回归 + 两段式门控

目标是 log1p(输出 token 数)，用 **HistGradientBoostingRegressor(loss="quantile", quantile=0.5)** 直接优化中位数（pinball loss），因为长尾下 MSE 会被极值主导。

长度在给定特征后仍是**双峰**的：同一条 prompt，模型可能只吐 20 token（工具调用回合，`--max-turns 1` 会立刻结束），也可能写 500–5000 token（真的推理）。所以最终模型是两段式：

```
p = P(y < 100 | x)                      # 二分类器（同一个 HGB）
yhat = short_reg(x)    if p > 0.80      # 只用短样本训练的分位数回归
       long_reg(x)     if p < 0.20      # 只用长样本训练的分位数回归
       base_reg(x)     otherwise        # 不在两个极端时用全局模型
```

三路路由（而不是二选一）是为了**避免灾难性误判**：置信度不足时退回全局模型，不会因为一次错误的路由把 24 token 的回合预测成 3,000。

## 4. 评估协议

- **同一套 5 折**（`KFold(5, shuffle=True, random_state=42)`）用于所有阶段，因此每一处改进都是**配对**比较；
- **指标在原始 token 尺度**报告（模型内部拟合的是 log1p，输出时 `expm1` 还原）；
- 主指标 **MAE**，辅以 MedAE、logMAE、±2 倍命中率、R²(log)、Spearman；
- 改进量用 **配对 bootstrap**（2,000 次重采样）给出 95% CI，只有 CI 不含 0 才算显著；
- 分片（thinking 开关、回合类型）单独报告，避免平均值掩盖长尾。

## 5. 结果

| 阶段         | 模型        |    MAE |   MedAE |   logMAE |   within_2x |   R2_log |   Spearman |
|:-----------|:----------|-------:|--------:|---------:|------------:|---------:|-----------:|
| v2 基线      | 单模型 (q50) | 243.91 |   69.36 |     0.67 |        0.69 |     0.61 |       0.78 |
| v2 基线      | 两段式门控     | 240.92 |   68.01 |     0.65 |        0.71 |     0.6  |       0.78 |
| + 采样探针     | 单模型 (q50) | 238.03 |   71.02 |     0.66 |        0.7  |     0.64 |       0.79 |
| + 采样探针     | 两段式门控     | 235.79 |   70.32 |     0.63 |        0.71 |     0.62 |       0.79 |
| + 模型自评（最终） | 单模型 (q50) | 224.3  |   64.76 |     0.62 |        0.72 |     0.66 |       0.81 |
| + 模型自评（最终） | 两段式门控     | 220.99 |   62.8  |     0.59 |        0.74 |     0.65 |       0.81 |

最终模型（`+ 模型自评（最终）` + 两段式门控）：**MAE 221.0**，MedAE 62.8，logMAE 0.588，±2 倍命中率 **74.2%**，R²(log) 0.649，Spearman 0.808。

增量（配对 bootstrap，正数 = 变好）：

| 对比             |   MAE_A |   MAE_B |   gain |    lo |    hi | 显著   |
|:---------------|--------:|--------:|-------:|------:|------:|:-----|
| v2 门控 → 最终     |  240.92 |  220.99 |  19.93 | 14.78 | 25.03 | 是    |
| 最终：单模型 → 门控    |  224.3  |  220.99 |   3.31 |  0.77 |  6.07 | 是    |
| v2 单模型 → 最终单模型 |  243.91 |  224.3  |  19.61 | 15.28 | 24.07 | 是    |

门控分类器对 `y<100` 的 **AUC = 0.938**；它把 83.6% 的样本改道到短/长专用模型（其中 92.0% 的路由决定与真值一致），剩下 16.4% 用全局模型。

### 5.1 分片表现

| 切片            |    n |    MAE |   MedAE |   logMAE |   within_2x |   R2_log |   Spearman |
|:--------------|-----:|-------:|--------:|---------:|------------:|---------:|-----------:|
| thinking=off  | 2731 |  88.32 |    8.43 |     0.62 |        0.68 |     0.15 |       0.53 |
| thinking=on   | 2602 | 360.24 |  204.23 |     0.55 |        0.8  |     0.37 |       0.63 |
| tool_plain    | 2026 |  77.63 |    2.55 |     0.5  |        0.78 |    -0.33 |       0.61 |
| tool_traced   |  675 | 268.91 |  163.93 |     0.38 |        0.88 |    -0.16 |       0.56 |
| answer_plain  | 2041 | 350.88 |  139.77 |     0.81 |        0.62 |     0.49 |       0.77 |
| answer_traced |  591 | 209.14 |  152.63 |     0.37 |        0.89 |    -0.11 |       0.58 |

误差几乎全部来自 **thinking=on 的长尾**：短回合（约 20–30 token）的绝对误差很小，而 500–5000 token 的推理回合决定了 MAE 的量级。这也是为什么提升点都在「这一回合属于哪一类」上。

### 5.2 三块特征各自贡献多少

把某一整块特征在测试折里打乱，看 MAE 变差多少（Δ 越大越重要）：

| group               |   mean |   std |
|:--------------------|-------:|------:|
| 自评：长度档位 (dl_*)      |  34.59 |  2.85 |
| 采样探针 (probe)        |  23.36 |  3.57 |
| 自评：难度分布 (d_*)       |   2.91 |  2.07 |
| 自评：重复一致率 (d_free_*) |   0.09 |  0.24 |

## 6. 成本

| 项目 | 每条请求 |
|---|---|
| 预测所需的额外调用 | 9 次（4 次探针 + 5 次自评）|
| 额外生成 token | ≈ 102 tokens |
| 被预测的真实回答 | 均值 459 / 中位数 189 tokens |
| 额外 prefill | 9 次（每次都要重新过一遍 prompt，约 1734 tokens）|

生成侧开销约为真实回答的 **22%**；prefill 可以靠 prefix cache 摊销（同一条请求的 9 次调用前缀完全相同）。这比「先完整生成一遍再数 token」便宜一个数量级。

在线使用时：预测值用于**预算/路由**，真实计费仍以服务端返回的 `usage` 为准；需要上限时用 `reports/accuracy/cell_reference.csv` 的 P90，或用 v2 的 CQR 区间（80% 名义覆盖，实测 80.2%）。

## 7. 有效性边界

1. **标签噪声**：用 800 条 prompt × 3 次重复测过，单次运行的标签噪声会让报告出来的 MAE 里约 15%（约 33 token）是抖动抬高的——也就是说真实可预测性比 221 更好（同批数据上约 189）。
2. **回合边界不是长度**：短回合里 75.7% 是 `<tool_call>`（`--max-turns 1` 的产物），这类样本的「长度」其实是 harness 行为，不是模型的长度偏好。如果上线时允许多轮，这一块的语义会变。
3. **单一模型 / 单一客户端**：所有结论都基于 Qwen3-1.7B + Goose。换模型或换 agent 框架，特征的可迁移性未知（探针必须按原请求重放，本身是模型相关的）。
4. **OOD**：特征里有 temperature / max_tokens 等采样参数，若线上采样分布与实验设计不同，需要重新校准（这也是 v9 里重复采样「有效」的原因之一：它把标签噪声压下去后，剩余偏差更清楚）。

## 8. 结论

1. 在**生成前**能拿到的信号里，最有用的不是内容语义，而是「这一回合会怎么结束」和「模型打算写多长」——分别由 16-token 采样探针和一次前向的自评分布廉价地给出。
2. 这套方法把 MAE 从 v2 基线的 240.9 降到 **221.0**（Δ +19.9，95% CI [+14.8, +25.0]），±2 倍命中率 70.9% → 74.2%。
3. 剩余误差的主体是「短/长回合判定」：用真实标签路由（oracle）能到 MAE 194.6，说明还有约 25 token 在路由决策里，而不是在回归函数里。
4. 这套 pipeline 的每一环都可以单独替换（换更强的回归器、换更强的分类器、换更多次探针），但**特征来源**（生成前的探针 + 自评）是收益的主要来源。

## 9. 复现

```bash
# 1) 采集主数据（需 vLLM + 代理）
.venv/bin/python tools/gen_data.py --n 5400 --thinking random --out data/prompts.jsonl
.venv/bin/python tools/start_proxies.py --workers 10 --base-port 9101
.venv/bin/python tools/run_goose.py --workers 10 --prompts data/prompts.jsonl \
    --out results/merged.jsonl --proxy-base-port 9101 --max-turns 1
.venv/bin/python tools/make_uncapped.py && .venv/bin/python tools/run_goose.py \
    --workers 16 --prompts data/prompts_uncapped.jsonl --out results/uncapped.jsonl \
    --proxy-base-port 9101
PYTHONPATH=tools .venv/bin/python tools/uncapped.py

# 2) 生成前特征（各约 10 分钟）
.venv/bin/python tools/collect_probe_features.py --samples 4
.venv/bin/python tools/collect_difficulty.py

# 3) 训练 / 评估 / 生成本报告
.venv/bin/python tools/model_length_v8.py
.venv/bin/python tools/build_best_method_report.py
```

| 文件 | 内容 |
|---|---|
| `reports/best_method/metrics.csv` | 三阶段 × 两种模型的全部指标 |
| `reports/figs_best_method/01_final_model.png` | 预测散点 + 分片误差 |
| `reports/model_report_v8.md` | 特征消融的完整细节 |
| `reports/accuracy/cell_reference.csv` | 分格 P50/P90 上界参考 |
