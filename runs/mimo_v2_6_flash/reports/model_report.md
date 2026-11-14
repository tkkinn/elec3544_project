# 输出长度预测模型：数据清洗 / PCA 降维 / 回归 / 可视化

自动生成自 `tools/model_length.py`（随机种子 42）。

## 1. 目标与数据清洗

- 预测目标：每条 Agent 任务所有请求的 **累计 `total_tokens - prompt_tokens`**（包含 thinking token）；建模时取 `log1p`，指标换算回原始 token 尺度。
- 截断处理：主实验中 2984 条任务有请求命中`max_tokens`，使用 2984 条逐级提高输出上限的重跑结果修正（最高至 32,768）；最高上限后仍被截断的 28 条直接剔除。
- `max_tokens` **不作为特征**（它是机械上限，不是内容驱动因素），避免模型学到“输出=上限”的捷径。

| step                      |    n |   dropped |
|:--------------------------|-----:|----------:|
| raw merged runs           | 5398 |         0 |
| dedupe run_id             | 5398 |         0 |
| drop still censored @8192 | 5370 |        28 |
| drop y < 2 tokens         | 5370 |         0 |

清洗后样本量 **n = 5370**，均值 1729、中位数 848 token。

### 特征

- 类别特征（one-hot，10 列）：`task_type`, `domain`, `language`, `length_bucket`, `instruction_style`, `constraint`, `thinking`, `system_style`, `tools`, `goose_mode`
- 数值特征（标准化，27 列）：输入规模、实测 `prompt_tokens`、中英比例、代码块/表格/编号列表标志、数字密度、换行密度、词重复率、temperature / top_p / presence_penalty / fewshot_k 等。
- 排除：`latency`、`wall_s`、`response_text`、`finish_reason` 等事后或标签相关字段（防泄漏）。

## 2. PCA 降维

- 编码后共 **72** 维，保留 **95%** 方差需要 **28** 个主成分（压缩到 39%）。
- 由于 one-hot 特征方差低、信息分散，PCA 对本数据的压缩率有限，主成分的主要方向见 `04_pca_loadings.png`。

## 3. 交叉验证结果（5 折，OOF，原始 token 尺度）

| model                 |      MAE |    RMSE |     R2 |   R2_log |   Spearman |   MedAE |   MAPE% |
|:----------------------|---------:|--------:|-------:|---------:|-----------:|--------:|--------:|
| HistGBM (no PCA)      |  902.764 | 1882.66 |  0.362 |    0.575 |      0.757 | 343.27  |  69.291 |
| RandomForest (no PCA) |  935.578 | 1938.75 |  0.323 |    0.547 |      0.74  | 360.986 |  71.858 |
| Ridge (no PCA)        |  956.944 | 1932.41 |  0.328 |    0.511 |      0.717 | 393.276 |  76.622 |
| RandomForest (PCA95)  | 1023.64  | 2066.22 |  0.231 |    0.439 |      0.66  | 414.993 |  83.634 |
| HistGBM (PCA95)       | 1028.95  | 2065.82 |  0.232 |    0.432 |      0.654 | 414.943 |  85.174 |
| Ridge (PCA95)         | 1111.35  | 2146.57 |  0.17  |    0.333 |      0.571 | 478.919 |  96.755 |
| Baseline (median)     | 1299.62  | 2515.96 | -0.14  |   -0.007 |     -0.015 | 554     | 111.828 |

## 4. 留出集（20%）

|     MAE |    RMSE |    R2 |   R2_log |   Spearman |   MedAE |   MAPE% | model            |
|--------:|--------:|------:|---------:|-----------:|--------:|--------:|:-----------------|
| 894.639 | 1920.51 | 0.349 |    0.556 |      0.738 | 341.046 |  73.096 | HistGBM (no PCA) |

- 80% 分位区间实际覆盖率 **79.2%**，平均宽度 **2486** token。

## 5. Top 15 置换重要度（HistGBM (no PCA)，留出集）

| feature          |   importance |    std |
|:-----------------|-------------:|-------:|
| constraint       |      374.06  | 20.185 |
| input_len_target |      184.563 |  8.226 |
| task_type        |      172.666 | 14.414 |
| tools            |       30.36  |  4.432 |
| digits_per_1k    |       27.596 |  8.079 |
| n_digits         |       22.031 |  2.735 |
| mean_line_len    |        7.82  |  1.271 |
| zh_char_ratio    |        7.276 |  1.772 |
| chars_per_token  |        6.613 |  1.745 |
| newlines_per_1k  |        5.987 |  1.642 |
| input_words      |        4.962 |  3.314 |
| system_style     |        4.802 |  4.66  |
| domain           |        3.693 |  0.937 |
| system_ratio     |        3.615 |  0.959 |
| language         |        2.738 |  0.87  |

## 6. 分任务误差

| task_type     |   n |     MAE |   MedAE |   MAPE |
|:--------------|----:|--------:|--------:|-------:|
| qa            |  85 |  466.03 |  275.59 |  59.54 |
| code_explain  |  83 |  474.7  |  117.09 |  44.97 |
| creative      |  70 |  516.3  |  216.41 |  55.05 |
| summarize     |  85 |  557.91 |  171.71 |  67.3  |
| plan          |  90 |  905.83 |  435.31 |  79.82 |
| rewrite       |  76 |  972.53 |  353.98 |  86.91 |
| classify      | 101 |  993.64 |  432.27 |  76.18 |
| translate     |  86 | 1015.05 |  414.5  |  65.73 |
| code_fix      |  73 | 1025.16 |  562.5  |  54.47 |
| code_generate |  90 | 1055.11 |  345.17 |  67.59 |
| extract_json  |  67 | 1132.51 |  352.33 |  49.59 |
| data_analysis |  76 | 1202.22 |  520.34 | 151.76 |
| math          |  92 | 1284.06 |  584.07 |  87.89 |

## 7. 图表

| 文件 | 内容 |
|---|---|
| `01_cleaning.png` | 原始/去截断后目标分布、清洗漏斗、截断效应 |
| `02_pca_variance.png` | 各主成分解释方差与累计曲线（95% 线） |
| `03_pca_scatter.png` | PC1-PC2 散点，按输出长度 / thinking 着色 |
| `04_pca_loadings.png` | PC1、PC2 的原始特征载荷 |
| `05_cv_metrics.png` | 7 个模型的 CV MAE / R²(log) / Spearman |
| `06_pred_vs_actual.png` | 留出集预测 vs 实际（log 与原始尺度） |
| `07_residuals.png` | 残差分布与分箱漂移 |
| `08_permutation_importance.png` | 原始列置换重要度 |
| `09_error_by_task.png` | 各任务类型 MAE / 相对误差 |
| `10_prediction_interval.png` | 经 OOF 残差校准的 80% / 90% 预测区间 |
| `11_learning_curve.png` | 学习曲线（是否缺数据） |

## 8. 结论

- 最佳模型 **HistGBM (no PCA)** 在留出集上 MAE ≈ 895 token（中位 341）、log 空间 R² = 0.556、Spearman = 0.738。
- 本轮数据统一使用 thinking=on，无法从该数据估计 on/off 配置差异。
- 任务类型、输入内容特征与生成设置的相对贡献见本次交叉验证和置换重要度结果。
- PCA 95% 在本数据上并未显著提升精度（见 Ridge PCA vs no-PCA），它的价值在于可解释的二维投影；若只追求精度，直接使用原始特征更好。
- 若目标是「可用的长度预算」，建议采用**分位数/区间输出**；由于本轮全部为 thinking=on，无法比较按 thinking 开关分组建模。

数据文件：`reports/model/*.csv`；图表：`reports/figs_model/`。