# Goose × Qwen3-1.7B 输出长度研究

- 样本数 **5400**，每条 agent 任务最多 20 轮（`goose run --max-turns ... --no-session`）
- 生成 token 用量（总 token 减输入 token，含 thinking，已消除 max_tokens 截断，n=5400）：平均 **1192** / 中位 **695** / p90 **2481** / p99 **8995** tokens
- 按配置的 `max_tokens` 运行时截断率 **50.6%**；补跑后仍截断 **2.6%**
- 平均累计输入 2643 tokens（Goose system+工具模板约 862 tokens，占输入的 43%）
- 平均时延 14.51s（p90 30.37s）
- 输出/输入比中位数 0.378

| 分位 | 5% | 25% | 50% | 75% | 90% | 95% | 99% |
|---|---|---|---|---|---|---|---|
| generated tokens (total - input; incl. thinking) | 25 | 425 | 695 | 1435 | 2481 | 3535 | 8995 |

## 关键发现

1. **本轮全部开启 thinking**：生成 token 均值 1192；数据中没有 thinking=off 样本，因此不比较开关差异。
2. **任务类型**：最高的 `data_analysis` 2100，最低的 `creative` 613，跨度约 3.4×。
3. **system prompt 风格**：custom_short 976 vs goose_default 1298 vs custom_long 1186 tokens。
4. **max_tokens 本身**会制造右删失：按配置运行时有 51% 被截断，不处理会系统性低估长输出。

## 按 `task_type` 分组（输出 tokens）

| task_type     |   n |   mean |   median |    std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:--------------|----:|-------:|---------:|-------:|-------:|---------:|----------:|-------------:|
| data_analysis | 417 | 2099.9 |    928   | 2703.5 | 8201   |   1868.2 |    2373.8 |          0.1 |
| math          | 451 | 1835.5 |   1086   | 2133.4 | 4008   |   1642.8 |    2046.9 |          0   |
| code_fix      | 404 | 1475   |   1287   | 1050.4 | 2696.3 |   1378.6 |    1584.9 |          0   |
| extract_json  | 401 | 1437.4 |    860   | 1625.3 | 3013   |   1273.3 |    1587.8 |          0   |
| classify      | 409 | 1396.1 |    806   | 1749.3 | 2880   |   1231.1 |    1554.5 |          0   |
| code_generate | 405 | 1186.4 |    947   | 1084.7 | 2125   |   1092.2 |    1296.5 |          0   |
| qa            | 385 | 1123.9 |    677   | 1534.4 | 2297.4 |    976.2 |    1284.3 |          0   |
| translate     | 463 | 1083.5 |    740   | 1149.1 | 2343.2 |    980.4 |    1188.9 |          0   |
| rewrite       | 420 | 1057.2 |    694   | 1165.1 | 2036.8 |    947.2 |    1167.4 |          0   |
| summarize     | 431 |  875   |    498   | 1171.2 | 1972   |    766.9 |     990.9 |          0   |
| code_explain  | 450 |  633   |    529.5 |  469.7 | 1255.4 |    589.9 |     672.1 |          0   |
| plan          | 396 |  618.3 |    493   |  606.2 | 1165.5 |    559.2 |     670.2 |          0   |
| creative      | 368 |  613.4 |    459.5 |  958.8 |  966.9 |    525.8 |     720.5 |          0   |

## 按 `domain` 分组（输出 tokens）

| domain   |    n |   mean |   median |    std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:---------|-----:|-------:|---------:|-------:|-------:|---------:|----------:|-------------:|
| math     |  734 | 1741   |   1115   | 1962.6 | 3746.4 |   1592.4 |    1876.3 |          0   |
| table    |  585 | 1387.2 |    704   | 1974.5 | 2871.2 |   1238.6 |    1546.4 |          0.1 |
| list     |  585 | 1374.7 |    750   | 1683.3 | 2968.8 |   1249.9 |    1513.6 |          0   |
| prose    | 1272 | 1103.1 |    552   | 1676.6 | 2241.1 |   1013.6 |    1206.7 |          0   |
| code     | 1591 | 1003.1 |    775   |  930.1 | 2028   |    955   |    1049.6 |          0   |
| dialogue |  315 |  901.6 |    571   |  965.7 | 1878.2 |    794.7 |    1000.3 |          0   |
| mixed    |  318 |  822.2 |    589.5 |  849.2 | 1718.6 |    735.3 |     913.5 |          0   |

## 按 `language` 分组（输出 tokens）

| language   |    n |   mean |   median |    std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:-----------|-----:|-------:|---------:|-------:|-------:|---------:|----------:|-------------:|
| en         | 3240 | 1241.3 |    694.5 | 1623.9 | 2614   |   1179.3 |    1294.1 |            0 |
| zh         | 1648 | 1161.9 |    716.5 | 1445.9 | 2365.4 |   1090.5 |    1232   |            0 |
| mixed      |  512 |  979.6 |    636   | 1089.9 | 2224   |    885.2 |    1076.5 |            0 |

## 按 `length_bucket` 分组（输出 tokens）

| length_bucket   |    n |   mean |   median |    std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:----------------|-----:|-------:|---------:|-------:|-------:|---------:|----------:|-------------:|
| very_long       |  559 | 1715.1 |      748 | 2530.8 | 5888.2 |   1512.5 |    1917.1 |          0.1 |
| long            | 1091 | 1383.4 |      686 | 1999.9 | 3387   |   1264.8 |    1508.3 |          0   |
| medium          | 1589 | 1257.2 |      801 | 1333.3 | 2670.4 |   1198.1 |    1319.3 |          0   |
| short           | 1480 |  968.3 |      681 |  876.9 | 2013.9 |    923.2 |    1009.1 |          0   |
| tiny            |  681 |  792.2 |      504 |  715.6 | 1789   |    742.4 |     846.3 |          0   |

## 按 `thinking` 分组（输出 tokens）

| thinking   |    n |   mean |   median |    std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:-----------|-----:|-------:|---------:|-------:|-------:|---------:|----------:|-------------:|
| on         | 5400 | 1192.3 |      695 | 1529.2 | 2481.2 |   1150.5 |    1231.8 |            0 |

## 按 `constraint` 分组（输出 tokens）

| constraint   |    n |   mean |   median |    std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:-------------|-----:|-------:|---------:|-------:|-------:|---------:|----------:|-------------:|
| json_schema  |  770 | 1424.9 |    811.5 | 1864.9 | 2892.6 |   1309.8 |    1551.6 |            0 |
| detailed     |  776 | 1305.7 |    798.5 | 1556.4 | 2459   |   1195.8 |    1423.3 |            0 |
| none         | 1496 | 1256.2 |    768   | 1465.5 | 2667.5 |   1183.2 |    1325.5 |            0 |
| count_items  |  744 | 1232.3 |    789   | 1428.3 | 2488.5 |   1143.8 |    1353.5 |            0 |
| brief        |  877 | 1029.3 |    551   | 1527.8 | 2112   |    940.2 |    1121.2 |            0 |
| word_limit   |  737 |  853.4 |    480   | 1241.8 | 1812   |    771.4 |     944.4 |            0 |

## 按 `instruction_style` 分组（输出 tokens）

| instruction_style   |    n |   mean |   median |    std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:--------------------|-----:|-------:|---------:|-------:|-------:|---------:|----------:|-------------:|
| imperative          | 3247 | 1235.6 |    702   | 1614.2 | 2548.8 |   1176.2 |    1291.9 |            0 |
| implicit            |  805 | 1196.5 |    714   | 1413.5 | 2504.6 |   1095.5 |    1302.8 |            0 |
| question            | 1348 | 1085.3 |    668.5 | 1372.9 | 2240.2 |   1011   |    1164.7 |            0 |

## 按 `system_style` 分组（输出 tokens）

| system_style   |    n |   mean |   median |    std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:---------------|-----:|-------:|---------:|-------:|-------:|---------:|----------:|-------------:|
| goose_default  | 2785 | 1298.5 |    760   | 1595   | 2672.4 |   1242.6 |    1365.9 |            0 |
| custom_long    | 1288 | 1185.9 |    697.5 | 1584.7 | 2453.5 |   1106.5 |    1275.4 |            0 |
| custom_short   | 1327 |  975.5 |    561   | 1292.7 | 2209.6 |    906.9 |    1044.9 |            0 |

## 按 `tools` 分组（输出 tokens）

| tools   |    n |   mean |   median |    std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:--------|-----:|-------:|---------:|-------:|-------:|---------:|----------:|-------------:|
| off     | 4052 | 1199.5 |    706   | 1476   | 2504.9 |   1157.6 |    1243.7 |            0 |
| on      | 1348 | 1170.5 |    650.5 | 1679.1 | 2377.5 |   1077.4 |    1252   |            0 |

## 按 `goose_mode` 分组（输出 tokens）

| goose_mode   |    n |   mean |   median |    std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:-------------|-----:|-------:|---------:|-------:|-------:|---------:|----------:|-------------:|
| auto         | 1745 | 1216.9 |      715 | 1508.4 | 2566.6 |   1143.5 |    1280.8 |            0 |
| chat         | 3655 | 1180.5 |      687 | 1539   | 2437.6 |   1132.5 |    1232.5 |            0 |

## 按 `fewshot_k` 分组（输出 tokens）

|   fewshot_k |    n |   mean |   median |    std |    p90 |   ci_low |   ci_high |   trunc_frac |
|------------:|-----:|-------:|---------:|-------:|-------:|---------:|----------:|-------------:|
|           0 | 3778 | 1254.3 |    713.5 | 1599   | 2569.8 |   1207.4 |    1309   |            0 |
|           1 | 1005 | 1051   |    650   | 1310.7 | 2279.2 |    975.2 |    1143.1 |            0 |
|           3 |  617 | 1042.7 |    624   | 1392.5 | 2209.6 |    945.6 |    1144.8 |            0 |

## Spearman 相关（与输出长度）

|                   |    rho |
|:------------------|-------:|
| tool_schema_chars |  0.236 |
| prompt_tokens     |  0.168 |
| n_digits          |  0.105 |
| zh_char_ratio     | -0.089 |
| temperature       | -0.042 |
| n_questions       | -0.041 |
| presence_penalty  | -0.036 |
| top_p             | -0.032 |
| has_table         | -0.032 |
| mean_line_len     |  0.028 |
| has_code_fence    | -0.025 |
| max_tokens        | -0.012 |
| n_newlines        | -0.01  |
| unique_word_ratio | -0.004 |

## OLS（目标：输出 tokens）R² = 0.224

|                            |   coef |
|:---------------------------|-------:|
| log_in                     |  843.4 |
| length_bucket_very_long    | -767.2 |
| task_type_creative         | -725.3 |
| length_bucket_short        |  669.3 |
| task_type_plan             | -652.9 |
| task_type_data_analysis    |  602.8 |
| length_bucket_tiny         |  598.3 |
| length_bucket_medium       |  551.1 |
| task_type_summarize        | -502.9 |
| fewshot_k_3                | -488.7 |
| domain_math                |  462.3 |
| task_type_code_explain     | -447.7 |
| constraint_json_schema     |  425.4 |
| task_type_code_fix         |  370   |
| domain_dialogue            |  365.9 |
| domain_list                |  355.5 |
| fewshot_k_1                | -336.3 |
| tool_schema_chars          | -308.3 |
| constraint_detailed        |  300.7 |
| domain_prose               |  299.2 |
| task_type_translate        | -298.9 |
| task_type_rewrite          | -295.3 |
| language_mixed             | -243.5 |
| constraint_none            |  213.9 |
| unique_word_ratio          |  193.4 |
| constraint_count_items     |  186.6 |
| n_digits                   |  164.5 |
| n_questions                | -159.8 |
| system_style_goose_default |  153.3 |
| system_style_custom_short  | -127.1 |

## OLS（log(1+输出) ~ 特征，仅未截断 n=5260）R² = 0.285

|                            |   coef |
|:---------------------------|-------:|
| tools_on                   | -1.65  |
| length_bucket_short        |  1.193 |
| length_bucket_tiny         |  1.114 |
| log_in                     |  0.944 |
| length_bucket_medium       |  0.87  |
| task_type_qa               |  0.794 |
| instruction_style_question |  0.769 |
| length_bucket_very_long    | -0.754 |
| domain_math                |  0.619 |
| task_type_code_fix         |  0.605 |
| fewshot_k_3                | -0.554 |
| domain_dialogue            |  0.54  |
| n_questions                | -0.448 |
| domain_list                |  0.429 |
| fewshot_k_1                | -0.413 |
| constraint_none            |  0.38  |
| task_type_code_generate    |  0.361 |
| constraint_detailed        |  0.348 |
| tool_schema_chars          |  0.322 |
| constraint_count_items     |  0.303 |
| task_type_math             | -0.294 |
| task_type_plan             | -0.284 |
| system_style_goose_default |  0.276 |
| domain_prose               |  0.247 |
| task_type_creative         | -0.244 |
| unique_word_ratio          |  0.207 |
| constraint_json_schema     |  0.196 |
| task_type_summarize        | -0.193 |
| n_digits                   | -0.189 |
| task_type_extract_json     |  0.179 |

## 梯度提升树（留出集 R² = 0.152）置换重要度 Top 20

|                            |   perm_importance |
|:---------------------------|------------------:|
| tool_schema_chars          |             0.1   |
| n_digits                   |             0.048 |
| unique_word_ratio          |             0.035 |
| task_type_plan             |             0.029 |
| mean_line_len              |             0.026 |
| zh_char_ratio              |             0.024 |
| system_style_goose_default |             0.022 |
| top_p                      |             0.022 |
| presence_penalty           |             0.021 |
| log_in                     |             0.015 |
| constraint_json_schema     |             0.013 |
| constraint_none            |             0.011 |
| task_type_rewrite          |             0.01  |
| fewshot_k_3                |             0.007 |
| task_type_code_fix         |             0.006 |
| task_type_translate        |             0.006 |
| constraint_count_items     |             0.003 |
| fewshot_k_1                |             0.003 |
| temperature                |             0.003 |
| language_mixed             |             0.002 |

## 交互：`task_type` × `thinking`（均值 tokens）

| task_type     |     on |
|:--------------|-------:|
| classify      | 1396.1 |
| code_explain  |  633   |
| code_fix      | 1475   |
| code_generate | 1186.4 |
| creative      |  613.4 |
| data_analysis | 2099.9 |
| extract_json  | 1437.4 |
| math          | 1835.5 |
| plan          |  618.3 |
| qa            | 1123.9 |
| rewrite       | 1057.2 |
| summarize     |  875   |
| translate     | 1083.5 |

## 交互：`max_tokens` × `thinking`（均值 tokens）

|   max_tokens |     on |
|-------------:|-------:|
|          256 | 1245.6 |
|          512 | 1269.6 |
|         1024 | 1112   |
|         2048 | 1143.3 |

## 交互：`length_bucket` × `thinking`（均值 tokens）

| length_bucket   |     on |
|:----------------|-------:|
| long            | 1383.4 |
| medium          | 1257.2 |
| short           |  968.3 |
| tiny            |  792.2 |
| very_long       | 1715.1 |

## 交互：`constraint` × `thinking`（均值 tokens）

| constraint   |     on |
|:-------------|-------:|
| brief        | 1029.3 |
| count_items  | 1232.3 |
| detailed     | 1305.7 |
| json_schema  | 1424.9 |
| none         | 1256.2 |
| word_limit   |  853.4 |

## 交互：`temperature` × `thinking`（均值 tokens）

|   temperature |     on |
|--------------:|-------:|
|           0   | 1254   |
|           0.2 | 1274.7 |
|           0.6 | 1158.4 |
|           1   | 1081.6 |

## 输入长度弹性（log-log 斜率，未截断样本）

| task_type     |   n |   elasticity |   spearman_in_out |
|:--------------|----:|-------------:|------------------:|
| classify      | 396 |       0.2979 |             0.254 |
| code_explain  | 450 |       0.2452 |             0.146 |
| math          | 434 |       0.228  |             0.233 |
| qa            | 372 |       0.1357 |             0.171 |
| extract_json  | 387 |       0.133  |             0.181 |
| summarize     | 425 |       0.1193 |             0.2   |
| translate     | 456 |       0.1004 |             0.186 |
| creative      | 360 |       0.0865 |             0.26  |
| data_analysis | 369 |       0.0859 |             0.139 |
| rewrite       | 416 |       0.0257 |             0.079 |
| code_generate | 399 |      -0.0745 |            -0.035 |
| plan          | 395 |      -0.0749 |             0.059 |
| code_fix      | 401 |      -0.1141 |            -0.068 |

## 截断补跑：被截断样本的真实长度

- 补跑 2710 条（每请求上限提到 8192），其中仍截断 117 条
- 原截断值平均 864 → 真实平均 **1729** tokens（被低估 2.00×）
- 真实长度分位：p50 1072 / p90 3525 / max 16384

|   max_tokens |    n |   capped_mean |   true_mean |
|-------------:|-----:|--------------:|------------:|
|          256 | 1172 |         417.9 |      1369.9 |
|          512 |  975 |         843.6 |      1669.4 |
|         1024 |  424 |        1546   |      2284.8 |
|         2048 |  139 |        2681.5 |      3478   |

图表：`reports/figs`
