# v7：把「这一回合怎么结束」当成目标，而不是模糊的「短/长」

自动生成自 `tools/model_length_v7.py`（探针由 `tools/collect_probe_features.py` 采集），与 v2/v6 同一套 5 折划分。

## 1. 为什么改标签

v6 用 `P(y<100)` 做门控（AUC 0.997），只换来 3 token 的 MAE；而用真实标签路由（oracle）能到 **194.6**。所以余量全在路由上。

真正的问题是这个标签混了两件事：

```
<tool_call>{"name": "load_skill", ...}</tool_call>   ~24 tok，短样本的 75.7%
<think>\n</think>\n\n<answer>                       500–1300 tok，被误算成"长"
```

第一种是 `--max-turns 1` 的产物：一旦调用工具，这一回合立刻结束。第二种才是真的「跳过思维链直接作答」。

## 2. 四类结局（turn outcome）

决定长度的不是一件事而是两件事的**组合**：

```
ends_in_tool_call  x  has_non_empty_thinking_trace   ->  outcome
      yes          x            no                    ->  tool_plain   (~24 tok)
      yes          x            yes                   ->  tool_traced
      no           x            no                    ->  answer_plain
      no           x            yes                   ->  answer_traced
```

| thinking   |   answer_plain |
|:-----------|---------------:|
| on         |           5442 |

按结局看长度中位数：

|              |    n |   median_y |   mean_y |
|:-------------|-----:|-----------:|---------:|
| answer_plain | 5442 |       1221 |   2368.3 |

## 3. 便宜的采样探针特征

对每条请求按**原始采样参数**重放，只生成 16 个 token，重复 4 次，得到「这一回合会不会变成工具调用 / 会不会进入思维链」的比例。覆盖 5442/5442 条，成本约为真实生成的 1/30。

探针特征单独对结局的判别力（one-vs-rest AUC）：

| outcome       | outcome       |   p_tool_rate |   p_skip_rate |   p_think_rate |   p_direct_rate |   p_tokens_to_close |
|:--------------|:--------------|--------------:|--------------:|---------------:|----------------:|--------------------:|
| tool_plain    | tool_plain    |           nan |           nan |            nan |             nan |                 nan |
| tool_traced   | tool_traced   |           nan |           nan |            nan |             nan |                 nan |
| answer_plain  | answer_plain  |           nan |           nan |            nan |             nan |                 nan |
| answer_traced | answer_traced |           nan |           nan |            nan |             nan |                 nan |

`p_tool_rate` 在所有结局上都是 0.50，说明 16 个 token 内几乎看不到 `<tool_call>`——探针信息全部来自「会不会开始推理」这一维。

## 4. 模型对比（5 折 OOF）

| model                     |     MAE |   MedAE |   logMAE |   within_2x |   R2_log |   Spearman |
|:--------------------------|--------:|--------:|---------:|------------:|---------:|-----------:|
| v2 baseline               | 1172.77 |  433.72 |     0.5  |        0.75 |     0.57 |       0.74 |
| v6 gate (P(y<100))        | 1174.98 |  439.65 |     0.5  |        0.75 |     0.57 |       0.74 |
| v7 outcome gate           | 1172.77 |  433.72 |     0.5  |        0.75 |     0.57 |       0.74 |
| v7 soft mixture           | 1172.77 |  433.72 |     0.5  |        0.75 |     0.57 |       0.74 |
| v2 baseline (probe cols)  | 1135.87 |  393.91 |     0.46 |        0.78 |     0.64 |       0.78 |
| v6 gate (P(y<100)) +probe | 1136.1  |  395.83 |     0.46 |        0.78 |     0.64 |       0.79 |
| v7 outcome gate +probe    | 1135.87 |  393.91 |     0.46 |        0.78 |     0.64 |       0.78 |
| v7 soft mixture +probe    | 1135.87 |  393.91 |     0.46 |        0.78 |     0.64 |       0.78 |

- v7 相对 v2：MAE 增加 -0.00 token（95% CI [-0.00, -0.00]，不显著）。
- v7 相对 v6：MAE 增加 -0.23 token（95% CI [-7.38, +6.18]，不显著）。
- ±2 倍命中率变化 -0.0pp，95% CI [-0.0, -0.0]pp。

结局分类器表现：

| features   | outcome       |    n |   recall |
|:-----------|:--------------|-----:|---------:|
| no-probe   | tool_plain    |    0 |      nan |
| no-probe   | tool_traced   |    0 |      nan |
| no-probe   | answer_plain  | 5442 |        1 |
| no-probe   | answer_traced |    0 |      nan |
| no-probe   | ALL           | 5442 |        1 |
| probe      | tool_plain    |    0 |      nan |
| probe      | tool_traced   |    0 |      nan |
| probe      | answer_plain  | 5442 |        1 |
| probe      | answer_traced |    0 |      nan |
| probe      | ALL           | 5442 |        1 |

## 5. 探针特征的增量（本轮唯一的正结果）

`dMAE > 0` 表示加上探针特征后 MAE 变小（变好）。

| model           |   MAE_no_probe |   MAE_probe |   dMAE |    lo |    hi | significant   |   d_within_2x_pp |   d_w2x_lo_pp |   d_w2x_hi_pp | sig_w2x   |
|:----------------|---------------:|------------:|-------:|------:|------:|:--------------|-----------------:|--------------:|--------------:|:----------|
| v2 single model |        1172.77 |     1135.87 |  36.9  | 24.34 | 49.36 | 显著            |             3.25 |          2.43 |          4.1  | 显著        |
| v6 gate         |        1174.98 |     1136.1  |  38.88 | 26.23 | 51.65 | 显著            |             3.69 |          2.87 |          4.48 | 显著        |
| v7 outcome gate |        1172.77 |     1135.87 |  36.9  | 24.34 | 49.36 | 显著            |             3.25 |          2.43 |          4.1  | 显著        |
| v7 soft mixture |        1172.77 |     1135.87 |  36.9  | 24.34 | 49.36 | 显著            |             3.25 |          2.43 |          4.1  | 显著        |

## 6. 按结局拆开的误差

| outcome      |    n |   mean_y |   median_y |   share_of_AE_v2 |   MAE_v2 |   MAE_v6 |   MAE_v7 |   MAE_v7+probe |
|:-------------|-----:|---------:|-----------:|-----------------:|---------:|---------:|---------:|---------------:|
| answer_plain | 5442 |   2368.3 |       1221 |                1 |   1172.8 |     1175 |   1172.8 |         1135.9 |

## 7. 结论

- **探针特征有效**：`v2 single model` 的 MAE 1172.8 → 1135.9（+36.90 token，95% CI [+24.34, +49.36]，显著），±2 倍命中率 +3.3pp。16 token × 4 次探测的成本约为真实生成的 1/30。
- 注意：探针主要提供了「这条请求**不会**以工具调用草草结束」的信息（`p_think_rate` 对 `tool_plain` 的 AUC 只有 nan，方向是反的，即探针一开始思考 ⇒ 基本不会是 tool_plain 回合）。
- **结局路由本身是负结果**：把目标换成 (tool_call × trace) 四类后，`v7 outcome gate` MAE 1135.9，比 v2 1135.9 和 v6 1136.1 都差（相对 v6 增加 -0.23 token，CI [-7.38, +6.18]）。原因是每一类训练样本量骤减（`tool_traced` 仅 0 条），分支内回归反而更差。
- 「短模式」里 0.0% 是 `tool_plain` 回合（`--max-turns 1` 的产物），这是长度双峰的主要来源之一，但它是**回合边界**问题而不是「模型长度偏好」问题，预测它更适合单独建模、单独报告，而不是塞进同一个 MAE。
- 上限参考：用真实标签路由（oracle）MAE = 194.6。分类器每提高一个百分点，收益都落在长尾样本上，选阈值请看 `gate_sensitivity.csv` 与 `asymmetric_cost.csv`，不要只看平均 MAE。

## 8. 图表

| 文件 | 内容 |
|---|---|
| `01_outcome_freq.png` | 结局频率（按 thinking 配置） |
| `02_length_by_outcome.png` | 各结局的长度分布 |
| `03_probe_vs_outcome.png` | 探针比例 vs 真实结局 |
| `04_outcome_confusion.png` | 结局分类器混淆矩阵 |
| `05_pred_vs_actual.png` | v2 vs v7 预测对比 |

数据：`reports/model_v7/*.csv`。