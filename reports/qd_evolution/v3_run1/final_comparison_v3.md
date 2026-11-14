# v3 QD-Evolve run analysis (Pareto-dominance search)

Run directory: `v3_run1`

## Search statistics

- candidates logged: 34 (evaluated OK: 33, invalid: 0, eval errors: 1)
- generations completed: 5; archive cells filled: 5
- lineage edges: 23; improved children: 6
- LLM tokens: 208152; wall time: 2592.6s

### Mutation mode effectiveness

| mode | evaluated | improved | improve rate | mean delta | archive entries |
|---|---|---|---|---|---|
| combine | 5 | 1 | 0.20 | -0.0248 | 5 |
| exploit | 5 | 4 | 0.80 | 0.0083 | 5 |
| feature | 5 | 0 | 0.00 | -0.0440 | 5 |
| model | 4 | 1 | 0.25 | -0.0050 | 4 |
| refine | 4 | 0 | 0.00 | -0.0286 | 0 |
| seed | 10 | 0 | 0.00 | - | 10 |

### Model attribution

| model | proposals | improved | tokens |
|---|---|---|---|
| Qwen/Qwen3.8-27B | 12 | 5 | 97678 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 7 | 1 | 47115 |
| seed/none | 14 | 0 | 56500 |

## Finalist comparison (full 4-fold LOBO re-check)

| design | source | in-dist MAE | failure AUC | LOBO MAPE % | LOBO AUC | budget agg err % | P90 cov | triage recall@P0.80 | frontier flags |
|---|---|---|---|---|---|---|---|---|---|
| best_manual_seed | prior | 1119.9 | 0.8449 | 55.6 | 0.5786 | 0.0071 | 0.9253 | 0.655 | mae:N/auc:N/lobo_mape:N/lobo_auc:N |
| v2_best_evolved | prior | 1117.3 | 0.8579 | 51.9 | 0.6297 | 0.0149 | 0.9349 | 0.701 | mae:N/auc:N/lobo_mape:Y/lobo_auc:Y |
| v1_best_manual | prior | 1088.6 | 0.8604 | 77.6 | 0.5998 | 0.0177 | 0.9266 | 0.739 | mae:Y/auc:Y/lobo_mape:N/lobo_auc:N |
| v3_best_dominance | v3 | 1081.2 | 0.8636 | 49.0 | 0.7249 | 0.0204 | 0.9286 | 0.683 | mae:Y/auc:Y/lobo_mape:Y/lobo_auc:Y |
| v3_best_mae | v3 | 1057.5 | 0.8671 | 61.5 | 0.7325 | 0.0282 | 0.9290 | 0.730 | mae:Y/auc:Y/lobo_mape:N/lobo_auc:Y |
| v3_best_auc | v3 | 1070.4 | 0.8683 | 58.4 | 0.7175 | 0.0229 | 0.9292 | 0.732 | mae:Y/auc:Y/lobo_mape:N/lobo_auc:Y |

Prior-best frontier anchors: {"mae": 1088.5762526291899, "auc": 0.860360128072021, "lobo_mape_pct": 51.875647963697304, "lobo_auc": 0.629692697327843, "budget_score": 0.9887652613309843, "triage_recall": 0.739}

## Figures

- `best_fitness_v3.png`
- `pareto_mae_vs_lobo.png`
- `mode_effectiveness.png`
- `archive_coverage.png`
- `feature_group_usage.png`

