# 三语料对照（Qwen3-1.7B / MiMo-v2.6-Flash / Qwen3.6-35B-A3B）

全部数字由 `tools/three_model_comparison.py` 在本仓库内重算：同一套清洗规则（去重 → 去删失 → 丢弃 y<2）与同一个 v2 模型（HistGBM，log1p 空间 pinball q=0.5），五折 OOF，种子 42。没有从任何现成报告里抄数。

| model           |    n |   censored_dropped |   target_mean |   target_median |   target_p90 |      MAE |   MedAE |   logMAE |   within_2x |   R2_log |   Spearman |   median_ape |   mae_over_medae |
|:----------------|-----:|-------------------:|--------------:|----------------:|-------------:|---------:|--------:|---------:|------------:|---------:|-----------:|-------------:|-----------------:|
| Qwen3-1.7B      | 5260 |                140 |        1020.2 |             675 |       2270.1 |  502.506 | 276.728 |    0.639 |       0.715 |    0.342 |      0.627 |        0.383 |             1.82 |
| MiMo-v2.6-Flash | 5370 |                 28 |        1728.5 |             848 |       4512.2 |  885.439 | 330.407 |    0.542 |       0.707 |    0.582 |      0.764 |        0.397 |             2.68 |
| Qwen3.6-35B-A3B | 5442 |                250 |        2368.3 |            1221 |       4761.8 | 1166.64  | 436.799 |    0.501 |       0.749 |    0.576 |      0.743 |        0.379 |             2.67 |

## 怎么读这张表

- **MAE 不能跨行直接比**：它是 token 尺度，随目标量级变化。`target_mean/median` 三行差 2–20 倍，所以 35B 的 1,166 token 并不比 Qwen3-1.7B 的 502 token 「差 2.3 倍」。
- **可跨行比较的是** `logMAE`、`within_2x`、`Spearman`、`median_ape`：它们与尺度无关。
- `mae_over_medae` 越大，说明误差越被长尾支配（少数超长任务贡献了大部分 MAE）。
- `censored_dropped` 是被清洗规则丢弃的、撞到配置上限且没有去删失重跑的样本数。

## 语料关系（重要）

| 对比 | 是否同一批提示词 | 可以做的比较 |
|---|---|---|
| Qwen3-1.7B ↔ MiMo-v2.6-Flash | 是（5,239 条同 ID） | 配对比较、迁移性检验 |
| Qwen3-1.7B ↔ Qwen3.6-35B-A3B | 否 | 只能比方法/量级 |
| MiMo ↔ Qwen3.6-35B-A3B | 否 | 只能比方法/量级 |

35B 语料来自 `origin/main` 的 bench-eval v2 agent trace（多轮 agent 运行，目标是累计生成 token），导入过程见 `runs/qwen36_35b_main/PROVENANCE.md`。

## 复现

```bash
python tools/import_main_35b.py --with-features   # 首次导入 35B 语料
python tools/three_model_comparison.py            # 重算本表
```
