# 输出长度预测模型：数据清洗 / PCA 降维 / 回归 / 可视化

自动生成自 `tools/model_length.py`（随机种子 42）。

## 1. 目标与数据清洗

- 预测目标：每条 Agent 任务所有请求的 **累计 `total_tokens - prompt_tokens`**（包含 thinking token）；建模时取 `log1p`，指标换算回原始 token 尺度。
- 截断处理：主实验中 250 条任务有请求命中`max_tokens`，使用 0 条 8192 上限重跑结果修正；重跑后仍被截断的 250 条直接剔除。
- `max_tokens` **不作为特征**（它是机械上限，不是内容驱动因素），避免模型学到“输出=上限”的捷径。

| step                      |    n |   dropped |
|:--------------------------|-----:|----------:|
| raw merged runs           | 5692 |         0 |
| dedupe run_id             | 5692 |         0 |
| drop still censored @8192 | 5442 |       250 |
| drop y < 2 tokens         | 5442 |         0 |

清洗后样本量 **n = 5442**，均值 2368、中位数 1221 token。

### 特征

- 类别特征（one-hot，10 列）：`task_type`, `domain`, `language`, `length_bucket`, `instruction_style`, `constraint`, `thinking`, `system_style`, `tools`, `goose_mode`
- 数值特征（标准化，27 列）：输入规模、实测 `prompt_tokens`、中英比例、代码块/表格/编号列表标志、数字密度、换行密度、词重复率、temperature / top_p / presence_penalty / fewshot_k 等。
- 排除：`latency`、`wall_s`、`response_text`、`finish_reason` 等事后或标签相关字段（防泄漏）。

## 2. PCA 降维

- 编码后共 **58** 维，保留 **95%** 方差需要 **11** 个主成分（压缩到 19%）。
- 由于 one-hot 特征方差低、信息分散，PCA 对本数据的压缩率有限，主成分的主要方向见 `04_pca_loadings.png`。

## 3. 交叉验证结果（5 折，OOF，原始 token 尺度）

| model                 |     MAE |    RMSE |     R2 |   R2_log |   Spearman |   MedAE |   MAPE% |
|:----------------------|--------:|--------:|-------:|---------:|-----------:|--------:|--------:|
| RandomForest (no PCA) | 1180.77 | 3008.11 |  0.334 |    0.551 |      0.725 | 476.767 |  59.147 |
| HistGBM (no PCA)      | 1193.27 | 3113.16 |  0.287 |    0.577 |      0.743 | 448.759 |  56.313 |
| RandomForest (PCA95)  | 1205.86 | 3078.55 |  0.303 |    0.532 |      0.711 | 489.819 |  62.067 |
| Ridge (no PCA)        | 1236.79 | 3173.49 |  0.259 |    0.566 |      0.741 | 458.844 |  58.163 |
| HistGBM (PCA95)       | 1239.25 | 3178.96 |  0.257 |    0.523 |      0.709 | 473.861 |  62.979 |
| Ridge (PCA95)         | 1509.05 | 3581.41 |  0.057 |    0.264 |      0.525 | 639     |  91.432 |
| Baseline (median)     | 1718.14 | 3861.41 | -0.097 |   -0.009 |     -0.015 | 767.5   |  97.088 |

## 4. 留出集（20%）

|     MAE |    RMSE |    R2 |   R2_log |   Spearman |   MedAE |   MAPE% | model                 |
|--------:|--------:|------:|---------:|-----------:|--------:|--------:|:----------------------|
| 1185.09 | 3171.97 | 0.362 |     0.55 |      0.717 | 502.109 |  62.076 | RandomForest (no PCA) |

- 80% 分位区间实际覆盖率 **80.0%**，平均宽度 **3381** token。

## 5. Top 15 置换重要度（RandomForest (no PCA)，留出集）

| feature           |   importance |    std |
|:------------------|-------------:|-------:|
| task_type         |      184.794 | 15.262 |
| input_words       |       68.597 | 13.355 |
| newlines_per_1k   |       50.217 | 15.925 |
| unique_word_ratio |       43.995 |  6.312 |
| mean_line_len     |       36.521 | 11.822 |
| log_prompt_tokens |       30.607 | 15.032 |
| prompt_tokens     |       26.344 | 13.861 |
| digits_per_1k     |       24.934 |  6.15  |
| system_ratio      |       21.987 |  9.528 |
| prompt_chars      |       16.205 |  9.531 |
| user_chars        |        9.958 |  7.978 |
| chars_per_token   |        9.423 |  8.158 |
| input_chars       |        7.6   |  7.118 |
| log_input_chars   |        3.608 |  5.679 |
| n_questions       |        0.328 |  2.004 |

## 6. 分任务误差

| task_type         |   n |      MAE |    MedAE |   MAPE |
|:------------------|----:|---------:|---------:|-------:|
| smoke             |   1 |    12.24 |    12.24 |   7.84 |
| tau2              |  19 |    87.29 |    50.48 |  32.42 |
| bfcl              |  44 |   386.65 |   235.02 |  61.5  |
| locomo            | 303 |   449.45 |   297.69 |  59.37 |
| mind2web          |   8 |   452.43 |    84.77 |  49.17 |
| longmemeval       |  31 |   639.49 |   545.06 |  89.96 |
| frames            | 167 |   773.97 |   526.28 |  56.95 |
| appworld          |  38 |   774.31 |   626.22 |  39.54 |
| dabench           |  39 |   797.85 |   359.68 |  70.82 |
| corebench         |  10 |   887.72 |   503.6  |  28.56 |
| webvoyager        |  34 |  1049.44 |   926.95 |  67.9  |
| agentharm         |  79 |  1246.73 |   956.36 | 134.34 |
| alfworld          |  31 |  1346.84 |   651.12 |  50.5  |
| gaia              |  28 |  1476.52 |   725.65 |  44    |
| theagentcompany   |  34 |  1539.3  |   569.81 |  25.38 |
| officebench       |  67 |  1709.04 |  1198.11 |  67.26 |
| scienceagentbench |  18 |  1712.87 |  1329.89 |  47.79 |
| dsbench           |  53 |  2259.67 |  1135.63 |  61.23 |
| spreadsheetbench  |  77 |  3745.84 |  1291.08 |  43.58 |
| spreadsheetbench2 |   8 | 11306.1  | 10776    |  61    |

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

- 最佳模型 **RandomForest (no PCA)** 在留出集上 MAE ≈ 1185 token（中位 502）、log 空间 R² = 0.550、Spearman = 0.717。
- 本轮数据统一使用 thinking=on，无法从该数据估计 on/off 配置差异。
- 任务类型、输入内容特征与生成设置的相对贡献见本次交叉验证和置换重要度结果。
- PCA 95% 在本数据上并未显著提升精度（见 Ridge PCA vs no-PCA），它的价值在于可解释的二维投影；若只追求精度，直接使用原始特征更好。
- 若目标是「可用的长度预算」，建议采用**分位数/区间输出**；由于本轮全部为 thinking=on，无法比较按 thinking 开关分组建模。

数据文件：`reports/model/*.csv`；图表：`reports/figs_model/`。