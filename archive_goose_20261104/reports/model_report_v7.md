# v7：把「这一回合怎么结束」当成目标，而不是模糊的「短/长」

自动生成自 `tools/model_length_v7.py`（探针由 `tools/collect_probe_features.py` 采集），与 v2/v6 同一套 5 折划分。

## 1. 为什么改标签

v6 用 `P(y<100)` 做门控（AUC 0.934），只换来 3 token 的 MAE；而用真实标签路由（oracle）能到 **194.6**。所以余量全在路由上。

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

| thinking   |   answer_plain |   answer_traced |   tool_plain |   tool_traced |
|:-----------|---------------:|----------------:|-------------:|--------------:|
| off        |            969 |               0 |         1762 |             0 |
| on         |           1072 |             591 |          264 |           675 |

按结局看长度中位数：

|               |    n |   median_y |   mean_y |
|:--------------|-----:|-----------:|---------:|
| tool_plain    | 2026 |         20 |     69.3 |
| tool_traced   |  675 |        602 |    750.6 |
| answer_plain  | 2041 |        439 |    698.5 |
| answer_traced |  591 |        533 |    632.8 |

## 3. 便宜的采样探针特征

对每条请求按**原始采样参数**重放，只生成 16 个 token，重复 4 次，得到「这一回合会不会变成工具调用 / 会不会进入思维链」的比例。覆盖 5333/5333 条，成本约为真实生成的 1/30。

探针特征单独对结局的判别力（one-vs-rest AUC）：

| outcome       | outcome       |   p_tool_rate |   p_skip_rate |   p_think_rate |   p_direct_rate |   p_tokens_to_close |
|:--------------|:--------------|--------------:|--------------:|---------------:|----------------:|--------------------:|
| tool_plain    | tool_plain    |      0.500342 |      0.395032 |       0.291592 |        0.787997 |            0.499093 |
| tool_traced   | tool_traced   |      0.499678 |      0.593287 |       0.725488 |        0.20717  |            0.500204 |
| answer_plain  | answer_plain  |      0.499941 |      0.508583 |       0.52284  |        0.469824 |            0.500279 |
| answer_traced | answer_traced |      0.499684 |      0.625711 |       0.690507 |        0.212358 |            0.50127  |

`p_tool_rate` 在所有结局上都是 0.50，说明 16 个 token 内几乎看不到 `<tool_call>`——探针信息全部来自「会不会开始推理」这一维。

## 4. 模型对比（5 折 OOF）

| model                     |    MAE |   MedAE |   logMAE |   within_2x |   R2_log |   Spearman |
|:--------------------------|-------:|--------:|---------:|------------:|---------:|-----------:|
| v2 baseline               | 243.91 |   69.36 |     0.67 |        0.69 |     0.61 |       0.78 |
| v6 gate (P(y<100))        | 240.92 |   68.01 |     0.65 |        0.71 |     0.6  |       0.78 |
| v7 outcome gate           | 251.66 |   76.51 |     0.67 |        0.71 |     0.55 |       0.75 |
| v7 soft mixture           | 246.5  |   71.88 |     0.67 |        0.69 |     0.62 |       0.78 |
| v2 baseline (probe cols)  | 238.03 |   71.02 |     0.66 |        0.7  |     0.64 |       0.79 |
| v6 gate (P(y<100)) +probe | 235.79 |   70.32 |     0.63 |        0.71 |     0.62 |       0.79 |
| v7 outcome gate +probe    | 246.39 |   73.18 |     0.64 |        0.72 |     0.59 |       0.77 |
| v7 soft mixture +probe    | 239.82 |   70.4  |     0.65 |        0.69 |     0.65 |       0.79 |

- v7 相对 v2：MAE 增加 +8.36 token（95% CI [+3.89, +13.44]，显著）。
- v7 相对 v6：MAE 增加 +10.60 token（95% CI [+6.13, +15.30]，显著）。
- ±2 倍命中率变化 +1.9pp，95% CI [+0.8, +3.1]pp。

结局分类器表现：

| features   | outcome       |    n |   recall |
|:-----------|:--------------|-----:|---------:|
| no-probe   | tool_plain    | 2026 |    0.833 |
| no-probe   | tool_traced   |  675 |    0.4   |
| no-probe   | answer_plain  | 2041 |    0.658 |
| no-probe   | answer_traced |  591 |    0.44  |
| no-probe   | ALL           | 5333 |    0.668 |
| probe      | tool_plain    | 2026 |    0.838 |
| probe      | tool_traced   |  675 |    0.369 |
| probe      | answer_plain  | 2041 |    0.668 |
| probe      | answer_traced |  591 |    0.426 |
| probe      | ALL           | 5333 |    0.668 |

## 5. 探针特征的增量（本轮唯一的正结果）

`dMAE > 0` 表示加上探针特征后 MAE 变小（变好）。

| model           |   MAE_no_probe |   MAE_probe |   dMAE |   lo |    hi | significant   |   d_within_2x_pp |   d_w2x_lo_pp |   d_w2x_hi_pp | sig_w2x   |
|:----------------|---------------:|------------:|-------:|-----:|------:|:--------------|-----------------:|--------------:|--------------:|:----------|
| v2 single model |         243.91 |      238.03 |   5.88 | 2.57 |  9.31 | 显著            |             0.43 |         -0.26 |          1.18 | 不显著       |
| v6 gate         |         240.92 |      235.79 |   5.13 | 1.62 |  8.67 | 显著            |             0.47 |         -0.21 |          1.13 | 不显著       |
| v7 outcome gate |         251.66 |      246.39 |   5.27 | 0.67 |  9.85 | 显著            |             0.62 |         -0.09 |          1.39 | 不显著       |
| v7 soft mixture |         246.5  |      239.82 |   6.68 | 3.3  | 10.17 | 显著            |             0.68 |         -0.08 |          1.44 | 不显著       |

## 6. 按结局拆开的误差

| outcome       |    n |   mean_y |   median_y |   share_of_AE_v2 |   MAE_v2 |   MAE_v6 |   MAE_v7 |   MAE_v7+probe |
|:--------------|-----:|---------:|-----------:|-----------------:|---------:|---------:|---------:|---------------:|
| tool_plain    | 2026 |     69.3 |         20 |              0.1 |     90.8 |     97.7 |    105.8 |           91.2 |
| tool_traced   |  675 |    750.6 |        602 |              0.2 |    294.8 |    303.1 |    330.3 |          339.7 |
| answer_plain  | 2041 |    698.5 |        439 |              0.6 |    386.2 |    370.7 |    373   |          366.6 |
| answer_traced |  591 |    632.8 |        533 |              0.1 |    219.3 |    212.9 |    242.9 |          256.7 |

## 7. 结论

- **探针特征有效**：`v6 gate` 的 MAE 240.9 → 235.8（+5.13 token，95% CI [+1.62, +8.67]，显著），±2 倍命中率 +0.5pp。16 token × 4 次探测的成本约为真实生成的 1/30。
- 注意：探针主要提供了「这条请求**不会**以工具调用草草结束」的信息（`p_think_rate` 对 `tool_plain` 的 AUC 只有 0.292，方向是反的，即探针一开始思考 ⇒ 基本不会是 tool_plain 回合）。
- **结局路由本身是负结果**：把目标换成 (tool_call × trace) 四类后，`v7 outcome gate` MAE 246.4，比 v2 238.0 和 v6 235.8 都差（相对 v6 增加 +10.60 token，CI [+6.13, +15.30]）。原因是每一类训练样本量骤减（`tool_traced` 仅 675 条），分支内回归反而更差。
- 「短模式」里 75.5% 是 `tool_plain` 回合（`--max-turns 1` 的产物），这是长度双峰的主要来源之一，但它是**回合边界**问题而不是「模型长度偏好」问题，预测它更适合单独建模、单独报告，而不是塞进同一个 MAE。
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