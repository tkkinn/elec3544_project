# Goose × mimo-v2.6-flash 输出长度研究

- 样本数 **5398**，每条 agent 任务最多 1 轮（`goose run --max-turns ... --no-session`）
- 生成 token 用量（总 token 减输入 token，含 thinking，已消除 max_tokens 截断，n=5398）：平均 **689** / 中位 **550** / p90 **1282** / p99 **2172** tokens
- 按配置的 `max_tokens` 运行时截断率 **55.3%**；补跑后仍截断 **55.3%**
- 平均累计输入 2870 tokens（Goose system+工具模板约 975 tokens，占输入的 46%）
- 平均时延 20.13s（p90 40.46s）
- 输出/输入比中位数 0.231

| 分位 | 5% | 25% | 50% | 75% | 90% | 95% | 99% |
|---|---|---|---|---|---|---|---|
| generated tokens (total - input; incl. thinking) | 181 | 324 | 550 | 963 | 1282 | 2104 | 2172 |

## 关键发现

1. **本轮全部开启 thinking**：生成 token 均值 689；数据中没有 thinking=off 样本，因此不比较开关差异。
2. **任务类型**：最高的 `code_fix` 865，最低的 `summarize` 538，跨度约 1.6×。
3. **system prompt 风格**：custom_short 650 vs goose_default 696 vs custom_long 714 tokens。
4. **max_tokens 本身**会制造右删失：按配置运行时有 55% 被截断，不处理会系统性低估长输出。

## 按 `task_type` 分组（输出 tokens）

| task_type     |   n |   mean |   median |   std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:--------------|----:|-------:|---------:|------:|-------:|---------:|----------:|-------------:|
| code_fix      | 404 |  864.8 |    613   | 574.8 | 2090.1 |    802.1 |     921   |          0.8 |
| classify      | 409 |  764.3 |    581   | 540.3 | 1586.8 |    717   |     817.3 |          0.5 |
| data_analysis | 417 |  740.2 |    565   | 561.3 | 2019.8 |    686.7 |     796.5 |          0.6 |
| extract_json  | 401 |  739.2 |    570   | 521.2 | 1438   |    695.2 |     792.9 |          0.6 |
| math          | 451 |  713.3 |    536   | 577.7 | 1919   |    665.5 |     768.4 |          0.7 |
| translate     | 463 |  703.9 |    583   | 499.2 | 1190.2 |    658.2 |     745.9 |          0.6 |
| code_generate | 405 |  690.7 |    545   | 518.2 | 1222.8 |    638.4 |     741.1 |          0.5 |
| rewrite       | 420 |  682.3 |    554.5 | 511.5 | 1201.7 |    634.4 |     737   |          0.5 |
| plan          | 395 |  670.8 |    546   | 497.2 | 1205.2 |    624.7 |     718.3 |          0.5 |
| creative      | 368 |  638.9 |    494.5 | 478.8 | 1149.5 |    586.2 |     687.6 |          0.5 |
| qa            | 385 |  628.2 |    452   | 482.9 | 1143   |    583.6 |     674.9 |          0.5 |
| code_explain  | 450 |  586.9 |    420.5 | 470.3 | 1109.2 |    541.6 |     628.2 |          0.4 |
| summarize     | 430 |  538   |    377   | 448.4 | 1105.1 |    497.7 |     579.4 |          0.4 |

## 按 `domain` 分组（输出 tokens）

| domain   |    n |   mean |   median |   std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:---------|-----:|-------:|---------:|------:|-------:|---------:|----------:|-------------:|
| mixed    |  317 |  716.3 |    578   | 532   | 1410.6 |    654.8 |     782   |          0.5 |
| math     |  734 |  712.4 |    545.5 | 559.4 | 1737   |    672   |     750.7 |          0.6 |
| list     |  585 |  707.2 |    554   | 527.6 | 1334.2 |    665   |     750.7 |          0.6 |
| code     | 1591 |  687.9 |    552   | 520.7 | 1282   |    663.8 |     713.8 |          0.5 |
| prose    | 1271 |  686.1 |    551   | 523.2 | 1252   |    658.4 |     716.4 |          0.5 |
| table    |  585 |  663.6 |    544   | 491.8 | 1129.2 |    622.9 |     699.7 |          0.6 |
| dialogue |  315 |  635.2 |    549   | 447   | 1127.2 |    582.4 |     687.7 |          0.5 |

## 按 `language` 分组（输出 tokens）

| language   |    n |   mean |   median |   std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:-----------|-----:|-------:|---------:|------:|-------:|---------:|----------:|-------------:|
| mixed      |  512 |  783.3 |      586 | 563.2 | 1869.6 |    736.7 |     830.3 |          0.6 |
| zh         | 1647 |  680.2 |      554 | 503.9 | 1169.4 |    656.3 |     704.5 |          0.6 |
| en         | 3239 |  678.3 |      542 | 521.7 | 1244   |    660.7 |     696.9 |          0.5 |

## 按 `length_bucket` 分组（输出 tokens）

| length_bucket   |    n |   mean |   median |   std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:----------------|-----:|-------:|---------:|------:|-------:|---------:|----------:|-------------:|
| very_long       |  559 |  832   |    592   | 617   | 2107.2 |    783.7 |     879.2 |          0.7 |
| long            | 1090 |  803   |    587.5 | 592.2 | 2088   |    768   |     837.5 |          0.7 |
| medium          | 1589 |  718.6 |    566   | 520.6 | 1403.2 |    689.3 |     746.3 |          0.6 |
| short           | 1480 |  598   |    477.5 | 419   | 1110   |    578.8 |     621.8 |          0.4 |
| tiny            |  680 |  516.4 |    366   | 424.7 | 1084.3 |    487   |     547.4 |          0.3 |

## 按 `thinking` 分组（输出 tokens）

| thinking   |    n |   mean |   median |   std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:-----------|-----:|-------:|---------:|------:|-------:|---------:|----------:|-------------:|
| on         | 5398 |  688.8 |      550 | 521.2 | 1282.3 |    675.4 |     703.5 |          0.6 |

## 按 `constraint` 分组（输出 tokens）

| constraint   |    n |   mean |   median |   std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:-------------|-----:|-------:|---------:|------:|-------:|---------:|----------:|-------------:|
| detailed     |  776 |  911.3 |      617 | 611.5 | 2110   |    868.4 |     959.9 |          0.9 |
| count_items  |  744 |  772   |      597 | 507.6 | 1434.7 |    734.6 |     814.8 |          0.6 |
| json_schema  |  770 |  756.7 |      581 | 519   | 1455.2 |    718.8 |     789.9 |          0.6 |
| none         | 1496 |  725.7 |      566 | 525.1 | 1425   |    699.9 |     751.7 |          0.6 |
| word_limit   |  737 |  484.6 |      351 | 392   | 1052.8 |    461.8 |     512.4 |          0.3 |
| brief        |  875 |  470.1 |      340 | 387   | 1012   |    446.6 |     497.9 |          0.3 |

## 按 `instruction_style` 分组（输出 tokens）

| instruction_style   |    n |   mean |   median |   std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:--------------------|-----:|-------:|---------:|------:|-------:|---------:|----------:|-------------:|
| question            | 1348 |  715   |    561.5 | 538   | 1435.8 |    687.4 |     744.2 |          0.6 |
| imperative          | 3246 |  681.8 |    550   | 514.4 | 1225.5 |    663.5 |     700.4 |          0.5 |
| implicit            |  804 |  673.4 |    523.5 | 519.1 | 1215   |    639.3 |     713.2 |          0.6 |

## 按 `system_style` 分组（输出 tokens）

| system_style   |    n |   mean |   median |   std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:---------------|-----:|-------:|---------:|------:|-------:|---------:|----------:|-------------:|
| custom_long    | 1288 |  714   |      557 | 530.7 | 1364.3 |    688.4 |     739   |          0.6 |
| goose_default  | 2784 |  695.5 |      553 | 528.2 | 1380.5 |    675.5 |     715.9 |          0.6 |
| custom_short   | 1326 |  650.4 |      524 | 495   | 1159.5 |    625.6 |     674.3 |          0.5 |

## 按 `tools` 分组（输出 tokens）

| tools   |    n |   mean |   median |   std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:--------|-----:|-------:|---------:|------:|-------:|---------:|----------:|-------------:|
| off     | 4050 |  694   |    551   | 525.5 | 1316.5 |    679.5 |     708.7 |          0.6 |
| on      | 1348 |  673.4 |    547.5 | 507.9 | 1180.9 |    647.6 |     700.5 |          0.5 |

## 按 `goose_mode` 分组（输出 tokens）

| goose_mode   |    n |   mean |   median |   std |   p90 |   ci_low |   ci_high |   trunc_frac |
|:-------------|-----:|-------:|---------:|------:|------:|---------:|----------:|-------------:|
| auto         | 1745 |  692.7 |      554 | 527.2 |  1333 |    668.5 |     717.2 |          0.5 |
| chat         | 3653 |  687   |      549 | 518.4 |  1251 |    671.2 |     705   |          0.6 |

## 按 `fewshot_k` 分组（输出 tokens）

|   fewshot_k |    n |   mean |   median |   std |    p90 |   ci_low |   ci_high |   trunc_frac |
|------------:|-----:|-------:|---------:|------:|-------:|---------:|----------:|-------------:|
|           1 | 1004 |  704   |    562.5 | 517.5 | 1372.2 |    674.3 |     735.6 |          0.6 |
|           3 |  617 |  688.5 |    563   | 488.9 | 1175.6 |    652.4 |     727.9 |          0.6 |
|           0 | 3777 |  684.9 |    544   | 527.4 | 1290   |    669.3 |     702.3 |          0.5 |

## Spearman 相关（与输出长度）

|                   |    rho |
|:------------------|-------:|
| max_tokens        |  0.538 |
| prompt_tokens     |  0.172 |
| n_digits          |  0.165 |
| unique_word_ratio | -0.122 |
| mean_line_len     |  0.109 |
| n_newlines        |  0.096 |
| zh_char_ratio     |  0.092 |
| top_p             | -0.029 |
| presence_penalty  | -0.02  |
| n_questions       |  0.011 |
| tool_schema_chars | -0.007 |
| temperature       | -0.005 |
| has_table         | -0.001 |
| has_code_fence    |  0     |

## OLS（目标：输出 tokens）R² = 0.505

|                            |   coef |
|:---------------------------|-------:|
| constraint_detailed        |  448.9 |
| max_tokens                 |  303.6 |
| constraint_json_schema     |  279.2 |
| constraint_count_items     |  262.4 |
| constraint_none            |  239.8 |
| length_bucket_tiny         | -238.6 |
| task_type_summarize        | -224.4 |
| tools_on                   | -211.7 |
| task_type_code_fix         |  180.2 |
| length_bucket_short        | -159   |
| instruction_style_question |  146.1 |
| language_mixed             |   98.1 |
| task_type_code_explain     |  -85.7 |
| task_type_creative         |  -80.7 |
| length_bucket_very_long    |  -75.2 |
| task_type_plan             |  -74.9 |
| tool_schema_chars          |   69.5 |
| domain_mixed               |   69.4 |
| n_questions                |  -64   |
| domain_list                |   62   |
| system_style_custom_short  |  -60.7 |
| task_type_rewrite          |  -56.7 |
| task_type_math             |  -48   |
| domain_math                |   46.3 |
| domain_dialogue            |   44.3 |
| length_bucket_medium       |  -41.9 |
| n_digits                   |   39.2 |
| zh_char_ratio              |   36.8 |
| fewshot_k_1                |   36.5 |
| task_type_extract_json     |   35.6 |

## OLS（log(1+输出) ~ 特征，仅未截断 n=2414）R² = 0.454

|                            |   coef |
|:---------------------------|-------:|
| tools_on                   | -1.571 |
| constraint_detailed        |  1.01  |
| instruction_style_question |  0.927 |
| task_type_qa               |  0.755 |
| constraint_count_items     |  0.662 |
| tool_schema_chars          |  0.623 |
| constraint_json_schema     |  0.618 |
| constraint_none            |  0.523 |
| task_type_summarize        | -0.499 |
| task_type_code_fix         |  0.461 |
| n_questions                | -0.46  |
| length_bucket_tiny         | -0.268 |
| length_bucket_very_long    | -0.267 |
| task_type_math             | -0.25  |
| language_mixed             |  0.221 |
| max_tokens                 |  0.211 |
| task_type_code_explain     | -0.186 |
| domain_mixed               |  0.18  |
| domain_math                |  0.166 |
| domain_list                |  0.134 |
| system_style_custom_short  | -0.131 |
| task_type_extract_json     |  0.125 |
| task_type_creative         | -0.118 |
| task_type_plan             | -0.109 |
| zh_char_ratio              |  0.104 |
| domain_dialogue            |  0.103 |
| task_type_rewrite          | -0.102 |
| log_in                     |  0.101 |
| system_style_goose_default | -0.095 |
| fewshot_k_1                |  0.095 |

## 梯度提升树（留出集 R² = 0.702）置换重要度 Top 20

|                            |   perm_importance |
|:---------------------------|------------------:|
| max_tokens                 |             1.029 |
| constraint_detailed        |             0.197 |
| n_digits                   |             0.115 |
| constraint_none            |             0.108 |
| constraint_count_items     |             0.082 |
| constraint_json_schema     |             0.056 |
| task_type_code_fix         |             0.052 |
| mean_line_len              |             0.049 |
| log_in                     |             0.032 |
| zh_char_ratio              |             0.031 |
| task_type_summarize        |             0.031 |
| task_type_plan             |             0.015 |
| tools_on                   |             0.01  |
| system_style_custom_short  |             0.009 |
| unique_word_ratio          |             0.009 |
| task_type_creative         |             0.009 |
| task_type_data_analysis    |             0.007 |
| length_bucket_medium       |             0.005 |
| task_type_code_explain     |             0.004 |
| system_style_goose_default |             0.004 |

## 交互：`task_type` × `thinking`（均值 tokens）

| task_type     |    on |
|:--------------|------:|
| classify      | 764.3 |
| code_explain  | 586.9 |
| code_fix      | 864.8 |
| code_generate | 690.7 |
| creative      | 638.9 |
| data_analysis | 740.2 |
| extract_json  | 739.2 |
| math          | 713.3 |
| plan          | 670.8 |
| qa            | 628.2 |
| rewrite       | 682.3 |
| summarize     | 538   |
| translate     | 703.9 |

## 交互：`max_tokens` × `thinking`（均值 tokens）

|   max_tokens |     on |
|-------------:|-------:|
|          256 |  316.4 |
|          512 |  509.2 |
|         1024 |  786.2 |
|         2048 | 1137.6 |

## 交互：`length_bucket` × `thinking`（均值 tokens）

| length_bucket   |    on |
|:----------------|------:|
| long            | 803   |
| medium          | 718.6 |
| short           | 598   |
| tiny            | 516.4 |
| very_long       | 832   |

## 交互：`constraint` × `thinking`（均值 tokens）

| constraint   |    on |
|:-------------|------:|
| brief        | 470.1 |
| count_items  | 772   |
| detailed     | 911.3 |
| json_schema  | 756.7 |
| none         | 725.7 |
| word_limit   | 484.6 |

## 交互：`temperature` × `thinking`（均值 tokens）

|   temperature |    on |
|--------------:|------:|
|           0   | 693.4 |
|           0.2 | 687.8 |
|           0.6 | 690.9 |
|           1   | 683.1 |

## 输入长度弹性（log-log 斜率，未截断样本）

| task_type     |   n |   elasticity |   spearman_in_out |
|:--------------|----:|-------------:|------------------:|
| math          | 156 |       0.6502 |             0.335 |
| extract_json  | 144 |       0.4778 |             0.323 |
| translate     | 196 |       0.3612 |             0.306 |
| qa            | 202 |       0.3148 |             0.355 |
| classify      | 186 |       0.3142 |             0.228 |
| code_explain  | 249 |       0.1951 |             0.128 |
| summarize     | 258 |       0.1469 |             0.089 |
| rewrite       | 199 |       0.1109 |             0.078 |
| code_generate | 189 |       0.0798 |             0.074 |
| data_analysis | 156 |       0.0417 |             0.012 |
| creative      | 189 |       0.0244 |             0.016 |
| code_fix      |  99 |      -0.0742 |            -0.066 |
| plan          | 191 |      -0.151  |            -0.135 |

图表：`reports/figs`
