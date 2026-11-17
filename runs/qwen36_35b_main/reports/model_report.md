# 输出长度预测模型：数据清洗 / PCA 降维 / 回归 / 可视化

自动生成自 `tools/model_length.py`（随机种子 42）。

## 1. 目标与数据清洗

- 预测目标：每条 Agent 任务所有请求的 **累计 `total_tokens - prompt_tokens`**（包含 thinking token）；建模时取 `log1p`，指标换算回原始 token 尺度。
- 截断处理：主实验中 250 条任务有请求命中`max_tokens`；没有匹配的 uncapped 重跑数据，故排除这 250 条截断样本，只用未截断观测训练。
- `max_tokens` **不作为特征**（它是机械上限，不是内容驱动因素），避免模型学到“输出=上限”的捷径。

| step                               |    n |   dropped |
|:-----------------------------------|-----:|----------:|
| raw merged runs                    | 5692 |         0 |
| dedupe run_id                      | 5692 |         0 |
| drop censored (no uncapped reruns) | 5442 |       250 |
| drop y < 2 tokens                  | 5442 |         0 |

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
| RandomForest (no PCA) | 1181.37 | 3007.93 |  0.335 |    0.551 |      0.725 | 479.255 |  59.213 |
| HistGBM (no PCA)      | 1195.37 | 3118.34 |  0.285 |    0.576 |      0.743 | 451.731 |  56.463 |
| RandomForest (PCA95)  | 1205.74 | 3079.45 |  0.302 |    0.532 |      0.711 | 488.117 |  62.066 |
| Ridge (no PCA)        | 1236.79 | 3173.49 |  0.259 |    0.566 |      0.741 | 458.844 |  58.163 |
| HistGBM (PCA95)       | 1242.75 | 3194.02 |  0.25  |    0.526 |      0.712 | 478.2   |  62.801 |
| Ridge (PCA95)         | 1509.05 | 3581.41 |  0.057 |    0.264 |      0.525 | 639     |  91.432 |
| Baseline (median)     | 1718.14 | 3861.41 | -0.097 |   -0.009 |     -0.015 | 767.5   |  97.088 |

## 4. 留出集（20%）

|     MAE |    RMSE |    R2 |   R2_log |   Spearman |   MedAE |   MAPE% | model                 |
|--------:|--------:|------:|---------:|-----------:|--------:|--------:|:----------------------|
| 1185.28 | 3160.95 | 0.367 |    0.549 |      0.717 | 507.464 |  62.293 | RandomForest (no PCA) |

- 80% 分位区间实际覆盖率 **79.6%**，平均宽度 **3405** token。

## 5. Top 15 置换重要度（RandomForest (no PCA)，留出集）

| feature           |   importance |    std |
|:------------------|-------------:|-------:|
| task_type         |      177.615 | 15.062 |
| input_words       |       79.437 | 13.684 |
| unique_word_ratio |       50.117 |  6.894 |
| mean_line_len     |       40.163 | 11.264 |
| newlines_per_1k   |       39.826 | 14.193 |
| log_prompt_tokens |       31.637 | 14.987 |
| prompt_tokens     |       29.545 | 13.36  |
| digits_per_1k     |       23.182 |  5.964 |
| system_ratio      |       20.515 |  8.972 |
| user_chars        |       13.324 |  8.118 |
| input_chars       |       11.359 |  6.307 |
| prompt_chars      |       10.347 |  7.186 |
| chars_per_token   |       10.117 |  7.661 |
| log_input_chars   |        3.3   |  5.909 |
| n_questions       |        1.64  |  2.401 |

## 6. 分任务误差

| task_type         |   n |      MAE |    MedAE |   MAPE |
|:------------------|----:|---------:|---------:|-------:|
| smoke             |   1 |    13.14 |    13.14 |   8.42 |
| tau2              |  19 |    89.13 |    48.32 |  33.04 |
| bfcl              |  44 |   386.44 |   244.3  |  61.42 |
| locomo            | 303 |   449.8  |   298.28 |  59.42 |
| mind2web          |   8 |   457.58 |    90.1  |  50.33 |
| longmemeval       |  31 |   647.11 |   547.22 |  90.79 |
| frames            | 167 |   771.63 |   535.38 |  57.06 |
| appworld          |  38 |   777.73 |   636.96 |  39.47 |
| dabench           |  39 |   804.98 |   333.82 |  71.35 |
| corebench         |  10 |   911.19 |   544.61 |  29.36 |
| webvoyager        |  34 |  1059.27 |   962.53 |  68.05 |
| agentharm         |  79 |  1250.14 |  1005.01 | 136.73 |
| alfworld          |  31 |  1344.61 |   651.12 |  50.46 |
| gaia              |  28 |  1488.22 |   783.89 |  45.14 |
| theagentcompany   |  34 |  1515.72 |   585.92 |  24.66 |
| officebench       |  67 |  1685.57 |  1153.96 |  66.08 |
| scienceagentbench |  18 |  1738.3  |  1335.07 |  47.08 |
| dsbench           |  53 |  2237.61 |  1050.44 |  61.15 |
| spreadsheetbench  |  77 |  3765.6  |  1330.64 |  43.95 |
| spreadsheetbench2 |   8 | 11336.9  | 10820.6  |  61.45 |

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

- 最佳模型 **RandomForest (no PCA)** 在留出集上 MAE ≈ 1185 token（中位 507）、log 空间 R² = 0.549、Spearman = 0.717。
- 本轮数据统一使用 thinking=on，无法从该数据估计 on/off 配置差异。
- 任务类型、输入内容特征与生成设置的相对贡献见本次交叉验证和置换重要度结果。
- PCA 95% 在本数据上并未显著提升精度（见 Ridge PCA vs no-PCA），它的价值在于可解释的二维投影；若只追求精度，直接使用原始特征更好。
- 若目标是「可用的长度预算」，建议采用**分位数/区间输出**；由于本轮全部为 thinking=on，无法比较按 thinking 开关分组建模。

数据文件：`reports/model/*.csv`；图表：`reports/figs_model/`。