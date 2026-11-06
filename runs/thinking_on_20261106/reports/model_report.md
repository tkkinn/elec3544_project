# 输出长度预测模型：数据清洗 / PCA 降维 / 回归 / 可视化

自动生成自 `tools/model_length.py`（随机种子 42）。

## 1. 目标与数据清洗

- 预测目标：每条 Agent 任务所有请求的 **累计 `total_tokens - prompt_tokens`**（包含 thinking token）；建模时取 `log1p`，指标换算回原始 token 尺度。
- 截断处理：主实验中 2733 条任务有请求命中`max_tokens`，使用 2710 条 8192 上限重跑结果修正；重跑后仍被截断的 140 条直接剔除。
- `max_tokens` **不作为特征**（它是机械上限，不是内容驱动因素），避免模型学到“输出=上限”的捷径。

| step                      |    n |   dropped |
|:--------------------------|-----:|----------:|
| raw merged runs           | 5400 |         0 |
| dedupe run_id             | 5400 |         0 |
| drop still censored @8192 | 5260 |       140 |
| drop y < 2 tokens         | 5260 |         0 |

清洗后样本量 **n = 5260**，均值 1020、中位数 675 token。

### 特征

- 类别特征（one-hot，10 列）：`task_type`, `domain`, `language`, `length_bucket`, `instruction_style`, `constraint`, `thinking`, `system_style`, `tools`, `goose_mode`
- 数值特征（标准化，27 列）：输入规模、实测 `prompt_tokens`、中英比例、代码块/表格/编号列表标志、数字密度、换行密度、词重复率、temperature / top_p / presence_penalty / fewshot_k 等。
- 排除：`latency`、`wall_s`、`response_text`、`finish_reason` 等事后或标签相关字段（防泄漏）。

## 2. PCA 降维

- 编码后共 **72** 维，保留 **95%** 方差需要 **30** 个主成分（压缩到 42%）。
- 由于 one-hot 特征方差低、信息分散，PCA 对本数据的压缩率有限，主成分的主要方向见 `04_pca_loadings.png`。

## 3. 交叉验证结果（5 折，OOF，原始 token 尺度）

| model                 |     MAE |     RMSE |     R2 |   R2_log |   Spearman |   MedAE |   MAPE% |
|:----------------------|--------:|---------:|-------:|---------:|-----------:|--------:|--------:|
| RandomForest (no PCA) | 529.104 |  911.248 |  0.174 |    0.363 |      0.588 | 290.194 | 191.964 |
| HistGBM (no PCA)      | 529.703 |  907.019 |  0.182 |    0.37  |      0.601 | 294.62  | 195.101 |
| Ridge (no PCA)        | 554.392 |  933.139 |  0.134 |    0.303 |      0.583 | 319.768 | 202.333 |
| RandomForest (PCA95)  | 560.374 |  950.473 |  0.101 |    0.299 |      0.526 | 313.805 | 202.935 |
| HistGBM (PCA95)       | 569.284 |  950.109 |  0.102 |    0.296 |      0.514 | 332.273 | 203.255 |
| Ridge (PCA95)         | 585.516 |  963.292 |  0.077 |    0.266 |      0.513 | 349.64  | 204.447 |
| Baseline (median)     | 645.457 | 1060.17  | -0.118 |   -0.008 |     -0.026 | 336.5   | 345.805 |

## 4. 留出集（20%）

|     MAE |    RMSE |   R2 |   R2_log |   Spearman |   MedAE |   MAPE% | model                 |
|--------:|--------:|-----:|---------:|-----------:|--------:|--------:|:----------------------|
| 520.607 | 899.304 | 0.18 |    0.367 |      0.596 | 280.828 | 192.745 | RandomForest (no PCA) |

- 80% 分位区间实际覆盖率 **76.6%**，平均宽度 **1445** token。

## 5. Top 15 置换重要度（RandomForest (no PCA)，留出集）

| feature           |   importance |   std |
|:------------------|-------------:|------:|
| system_chars      |       74.549 | 5.298 |
| task_type         |       35.761 | 2.414 |
| prompt_chars      |       34.046 | 2.443 |
| digits_per_1k     |       22.581 | 2.13  |
| constraint        |       20.855 | 4.436 |
| n_newlines        |       18.923 | 2.772 |
| n_digits          |       18.263 | 0.827 |
| log_input_chars   |       16.835 | 1.951 |
| chars_per_token   |       16.2   | 0.85  |
| prompt_tokens     |       14.479 | 1.815 |
| input_len_target  |       14.187 | 0.917 |
| input_chars       |       14.161 | 1.634 |
| log_prompt_tokens |       14.003 | 1.644 |
| user_chars        |       13.486 | 0.816 |
| system_ratio      |       11.155 | 1.312 |

## 6. 分任务误差

| task_type     |   n |    MAE |   MedAE |   MAPE |
|:--------------|----:|-------:|--------:|-------:|
| creative      |  75 | 204.87 |  130.45 |  47.28 |
| code_explain  |  77 | 294.62 |  200.81 | 260.41 |
| plan          |  81 | 315.78 |  194.55 | 291.51 |
| qa            |  85 | 435.57 |  273.72 | 141.75 |
| summarize     |  88 | 444.21 |  260.78 | 267.54 |
| rewrite       |  85 | 455.8  |  260.2  | 142.05 |
| code_generate | 102 | 505.77 |  355.54 | 153.13 |
| translate     |  97 | 531.28 |  312.44 | 209.41 |
| data_analysis |  57 | 559.96 |  468.29 | 276.67 |
| code_fix      |  78 | 625.19 |  451.1  | 210.46 |
| classify      |  68 | 708.48 |  335.27 | 267.86 |
| math          |  91 | 862.47 |  450.86 | 158.93 |
| extract_json  |  68 | 863.59 |  461.91 | 104.36 |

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

- 最佳模型 **RandomForest (no PCA)** 在留出集上 MAE ≈ 521 token（中位 281）、log 空间 R² = 0.367、Spearman = 0.596。
- 本轮数据统一使用 thinking=on，无法从该数据估计 on/off 配置差异。
- 任务类型、输入内容特征与生成设置的相对贡献见本次交叉验证和置换重要度结果。
- PCA 95% 在本数据上并未显著提升精度（见 Ridge PCA vs no-PCA），它的价值在于可解释的二维投影；若只追求精度，直接使用原始特征更好。
- 若目标是「可用的长度预算」，建议采用**分位数/区间输出**；由于本轮全部为 thinking=on，无法比较按 thinking 开关分组建模。

数据文件：`reports/model/*.csv`；图表：`reports/figs_model/`。