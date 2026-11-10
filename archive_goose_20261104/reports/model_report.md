# 输出长度预测模型：数据清洗 / PCA 降维 / 回归 / 可视化

自动生成自 `tools/model_length.py`（随机种子 42）。

## 1. 目标与数据清洗

- 预测目标：**`completion_tokens`（去截断后）**，建模时取 `log1p`，指标换算回原始 token 尺度。
- 截断处理：主实验中 1439 条被 `max_tokens` 命中（右删失），用 8192 上限的重跑结果替换；8192 仍被截断的 67 条直接剔除。
- `max_tokens` **不作为特征**（它是机械上限，不是内容驱动因素），避免模型学到“输出=上限”的捷径。

| step                      |    n |   dropped |
|:--------------------------|-----:|----------:|
| raw merged runs           | 5400 |         0 |
| dedupe run_id             | 5400 |         0 |
| drop still censored @8192 | 5333 |        67 |
| drop y < 2 tokens         | 5333 |         0 |

清洗后样本量 **n = 5333**，均值 459、中位数 189 token。

### 特征

- 类别特征（one-hot，10 列）：`task_type`, `domain`, `language`, `length_bucket`, `instruction_style`, `constraint`, `thinking`, `system_style`, `tools`, `goose_mode`
- 数值特征（标准化，27 列）：输入规模、实测 `prompt_tokens`、中英比例、代码块/表格/编号列表标志、数字密度、换行密度、词重复率、temperature / top_p / presence_penalty / fewshot_k 等。
- 排除：`latency`、`wall_s`、`response_text`、`finish_reason` 等事后或标签相关字段（防泄漏）。

## 2. PCA 降维

- 编码后共 **73** 维，保留 **95%** 方差需要 **29** 个主成分（压缩到 40%）。
- 由于 one-hot 特征方差低、信息分散，PCA 对本数据的压缩率有限，但主成分仍主要捕获「thinking 模式 / 输入规模 / 任务类型」三个方向（见 `04_pca_loadings.png`）。

## 3. 交叉验证结果（5 折，OOF，原始 token 尺度）

| model                 |     MAE |    RMSE |     R2 |   R2_log |   Spearman |   MedAE |   MAPE% |
|:----------------------|--------:|--------:|-------:|---------:|-----------:|--------:|--------:|
| RandomForest (no PCA) | 253.641 | 576.889 |  0.266 |    0.63  |      0.783 |  73.202 | 137.888 |
| HistGBM (no PCA)      | 256.552 | 579.351 |  0.259 |    0.629 |      0.778 |  75.494 | 139.867 |
| RandomForest (PCA95)  | 268.072 | 593.965 |  0.222 |    0.597 |      0.756 |  79.453 | 154.348 |
| HistGBM (PCA95)       | 272.29  | 601.118 |  0.203 |    0.588 |      0.743 |  79.698 | 154.783 |
| Ridge (no PCA)        | 276.224 | 599.924 |  0.206 |    0.566 |      0.716 |  77.178 | 166.326 |
| Ridge (PCA95)         | 282.144 | 609.735 |  0.18  |    0.55  |      0.696 |  79.994 | 172.531 |
| Baseline (median)     | 419.052 | 724.837 | -0.159 |   -0.029 |     -0.025 | 182     | 404.419 |

## 4. 留出集（20%）

|     MAE |    RMSE |    R2 |   R2_log |   Spearman |   MedAE |   MAPE% | model                 |
|--------:|--------:|------:|---------:|-----------:|--------:|--------:|:----------------------|
| 254.238 | 613.863 | 0.231 |    0.637 |      0.791 |  64.135 |  135.83 | RandomForest (no PCA) |

- 80% 分位区间实际覆盖率 **79.8%**，平均宽度 **765** token。

## 5. Top 15 置换重要度（RandomForest (no PCA)，留出集）

| feature           |   importance |   std |
|:------------------|-------------:|------:|
| thinking          |      199.665 | 3.518 |
| task_type         |       13.623 | 1.703 |
| constraint        |        6.109 | 0.552 |
| log_prompt_tokens |        5.757 | 1.882 |
| prompt_tokens     |        5.66  | 2.048 |
| digits_per_1k     |        5.573 | 1.398 |
| n_digits          |        5.199 | 0.676 |
| system_style      |        3.868 | 1.081 |
| system_chars      |        3.722 | 1.292 |
| fewshot_k         |        3.473 | 1.198 |
| input_len_target  |        3.043 | 1.401 |
| chars_per_token   |        2.583 | 0.286 |
| system_ratio      |        2.29  | 0.25  |
| prompt_chars      |        2.256 | 0.677 |
| mean_line_len     |        1.852 | 0.875 |

## 6. 分任务误差

| task_type     |   n |    MAE |   MedAE |   MAPE |
|:--------------|----:|-------:|--------:|-------:|
| creative      |  69 | 107.19 |   37.37 | 130.05 |
| summarize     | 100 | 124.48 |   39.82 | 108.76 |
| plan          |  75 | 130.68 |   48.62 | 201.21 |
| qa            |  85 | 189.18 |   44.29 |  89.59 |
| code_generate |  89 | 190.53 |   48.06 |  83.44 |
| extract_json  |  78 | 213.91 |   55.47 | 174.26 |
| code_explain  |  77 | 229.13 |  142.49 |  95.52 |
| classify      |  92 | 270.97 |  110.14 | 174.98 |
| translate     |  72 | 303.21 |   95.94 | 230.99 |
| rewrite       |  86 | 314.26 |   47.87 |  91.56 |
| code_fix      |  81 | 336.15 |   78.31 |  71.05 |
| data_analysis |  84 | 363.11 |   91.7  | 112.36 |
| math          |  79 | 541.07 |  144.93 | 230.43 |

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

- 最佳模型 **RandomForest (no PCA)** 在留出集上 MAE ≈ 254 token（中位 64）、log 空间 R² = 0.637、Spearman = 0.791。
- 输出长度的可预测性主要来自 **thinking 开关**（单独贡献约 200 token 的 MAE）、任务类型与输出约束，输入长度次之。
- **注意 R²(log)=0.63 大部分来自 thinking 的二分**：分组后 thinking=off 的 MAE≈94、thinking=on 的 MAE≈421，而组内 log 空间 R² 只有约 0.22。
- 与「thinking × task_type 中位数」查表启发式（MAE≈259）相比，当前模型（MAE≈254）仅小幅领先；典型相对误差约 2 倍，仅约 64% 的预测落在真值 ±2 倍内。
- `reports/reliability.md` 显示 ICC(1)=0.908（同一 prompt 重复仅贡献 9.2% 方差），因此残差主要来自**特征不足**（缺少语义/难度信息），而不是采样噪声，模型仍有明确提升空间。
- PCA 95% 在本数据上并未显著提升精度（见 Ridge PCA vs no-PCA），它的价值在于可解释的二维投影；若只追求精度，直接使用原始特征更好。
- 若目标是「可用的长度预算」，建议改用**分位数/区间输出**（当前 80% 区间已校准到 79.8%，但平均宽度 765 token），或按 thinking 分组建模。

数据文件：`reports/model/*.csv`；图表：`reports/figs_model/`。