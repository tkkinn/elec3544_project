# v9：短输出分档分类与校准

由 `tools/model_length_v9.py` 生成。五折 OOF；所有回归器、分类器和概率校准均只在对应训练折拟合。

分档为 `2–32`、`33–128`、`129–512` 和 `>512` tokens。多档模型先预测分档概率，再取概率最高档的条件中位数；若最高档概率低于阈值，则回退到 v2 基线。主报告使用预先固定的 0.7 阈值，同时列出阈值敏感性，不在 OOF 测试标签上挑最佳阈值。

## 整体 OOF 指标

| model                        |     MAE |   MedAE |   logMAE |   within_2x |   R2_log |   Spearman |
|:-----------------------------|--------:|--------:|---------:|------------:|---------:|-----------:|
| v2 baseline                  | 502.506 | 276.728 |    0.639 |       0.715 |    0.342 |      0.627 |
| v6 binary gate               | 494.595 | 280.318 |    0.626 |       0.731 |    0.329 |      0.63  |
| multi-band argmax            | 539.41  | 355.613 |    0.674 |       0.714 |    0.195 |      0.584 |
| multi-band gate 0.5          | 530.982 | 343.157 |    0.664 |       0.706 |    0.258 |      0.598 |
| multi-band gate 0.6          | 516.14  | 314.705 |    0.648 |       0.708 |    0.305 |      0.613 |
| multi-band gate 0.7          | 501.854 | 286.912 |    0.639 |       0.716 |    0.33  |      0.626 |
| multi-band gate 0.8          | 499.86  | 277.216 |    0.638 |       0.716 |    0.342 |      0.629 |
| low-band gate raw 0.1        | 516.042 | 287.069 |    0.73  |       0.71  |    0.004 |      0.597 |
| low-band gate raw 0.2        | 505.803 | 277.87  |    0.658 |       0.726 |    0.22  |      0.618 |
| low-band gate raw 0.3        | 504.176 | 277.07  |    0.644 |       0.728 |    0.269 |      0.622 |
| low-band gate raw 0.4        | 502.844 | 276.728 |    0.635 |       0.728 |    0.301 |      0.624 |
| low-band gate raw 0.5        | 502.529 | 277.133 |    0.633 |       0.726 |    0.318 |      0.626 |
| low-band gate calibrated 0.1 | 530.768 | 298.245 |    0.828 |       0.692 |   -0.305 |      0.561 |
| low-band gate calibrated 0.2 | 506.566 | 279.113 |    0.661 |       0.726 |    0.207 |      0.616 |
| low-band gate calibrated 0.3 | 502.543 | 276.876 |    0.635 |       0.729 |    0.298 |      0.626 |
| low-band gate calibrated 0.4 | 502.253 | 277.07  |    0.632 |       0.726 |    0.322 |      0.627 |
| low-band gate calibrated 0.5 | 502.188 | 276.998 |    0.632 |       0.72  |    0.344 |      0.627 |

![Predicted vs actual](figs_model_v9/03_pred_vs_actual.png)

## 低 token 档的核心指标

正的 mean log bias 表示高估；`geometric_ratio` 是 `(预测+1)/(实际+1)` 的几何平均比率。

![按真实长度档比较高估](figs_model_v9/01_error_by_actual_band.png)

| actual_band   | model                 |   n |     MAE |   mean_log_bias_pred_minus_actual |   overestimate_rate |
|:--------------|:----------------------|----:|--------:|----------------------------------:|--------------------:|
| 2–32          | v2 baseline           | 300 | 413.593 |                             2.314 |               0.937 |
| 33–128        | v2 baseline           | 207 | 543.075 |                             2.11  |               0.981 |
| 2–32          | v6 binary gate        | 300 | 456.655 |                             2.225 |               0.893 |
| 33–128        | v6 binary gate        | 207 | 610.491 |                             2.141 |               0.937 |
| 2–32          | multi-band argmax     | 300 | 586.801 |                             2.286 |               0.73  |
| 33–128        | multi-band argmax     | 207 | 833.642 |                             2.296 |               0.899 |
| 2–32          | multi-band gate 0.7   | 300 | 453.699 |                             2.337 |               0.933 |
| 33–128        | multi-band gate 0.7   | 207 | 595.278 |                             2.158 |               0.981 |
| 2–32          | low-band gate raw 0.1 | 300 | 307.813 |                             1.348 |               0.587 |
| 33–128        | low-band gate raw 0.1 | 207 | 495.007 |                             1.831 |               0.894 |
| 2–32          | low-band gate raw 0.2 | 300 | 343.558 |                             1.544 |               0.62  |
| 33–128        | low-band gate raw 0.2 | 207 | 529.065 |                             2.016 |               0.952 |

完整分档结果见 `model_v9/per_actual_bin.csv`；各阈值对比见 `model_v9/threshold_sensitivity.csv`。

![低档门控阈值权衡](figs_model_v9/02_low_gate_tradeoff.png)

例如，raw `P(y≤32)≥0.1` 门控将 `2–32` 档 MAE 从 413.6 降至 307.8，高估率从 93.7% 降至 58.7%；但全局 MAE 从 502.5 增至 516.0。此门控只覆盖 9.1% 的样本，其中 39.4% 实际落在 32 tokens 内；这是面向低输出风险的取舍，不应默认替代全局模型。

注意：raw 0.1 仅作为阈值敏感性中的探索性示例；是在查看这轮 OOF 对照后选来展示低档/全局误差取舍的，不是独立的阈值验证。上线前应在训练折内嵌套选择阈值，或用单独留出的验证集确认。

该低档门控的选择率、精确率和召回率见 `model_v9/low_gate_coverage.csv`。

## 分档概率校准

| probabilities      |   multiclass_brier |   macro_classwise_ece |
|:-------------------|-------------------:|----------------------:|
| uncalibrated       |             0.3785 |                0.028  |
| sigmoid calibrated |             0.3802 |                0.0295 |

多分类 Brier 分数和宏平均 classwise ECE 越低越好。校准使用训练折内 3 折 sigmoid 校准，再对外层测试折预测。

低档识别能力（OOF）：

- `2–32`：ROC AUC 0.897；average precision 0.559。
- `33–128`：ROC AUC 0.894；average precision 0.379。
- `129–512`：ROC AUC 0.818；average precision 0.629。
- `>512`：ROC AUC 0.812；average precision 0.876。

低档专用门控只在 `P(y≤32)` 达到阈值时切换到该档的条件中位数；否则保留 v2 预测。raw 与 sigmoid-calibrated 概率、多个固定阈值的对照都在阈值敏感性表中。整体 Brier/ECE 显示本数据上的 sigmoid 校准没有改善，因此 raw 分数更适合本次排序门控实验；部署时应在目标流量上做训练折内校准，并按误报/漏报代价选阈值。

OOF 概率及每种方法的逐样本预测保存在 `model_v9/oof_predictions.csv`。这些概率适用于当前实验分布；部署前应在目标流量上重新验证。