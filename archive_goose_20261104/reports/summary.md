# Goose × Qwen3-1.7B 输出长度研究

- 样本数：**5400**（单轮 `--max-turns 1 --no-session`）
- 平均输出：**322.1** tokens；中位数 **256**；p90 **880**；p99 **2048**；max **2048**
- 截断（`finish_reason=length`）：**26.6%**
- 平均输入（prompt）：**1751** tokens；Goose system+工具模板平均 **573** tokens
- 平均时延：**6.05s**（p90 15.67s）
- 输出/输入比（中位）：**0.120**

| 分位 | 5% | 25% | 50% | 75% | 90% | 95% | 99% |
|---|---|---|---|---|---|---|---|
| output tokens | 19 | 24 | 256 | 512 | 880 | 1024 | 2048 |

## 按 `task_type` 分组

| task_type     |   n |   mean |   median |    std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:--------------|----:|-------:|---------:|-------:|-------:|---------:|----------:|-------------:|
| code_fix      | 404 | 400.5  |      256 | 494.31 | 1024   |   349.58 |    456.59 |         0.35 |
| math          | 451 | 379.64 |      256 | 482.63 | 1024   |   338.27 |    425.25 |         0.33 |
| code_generate | 405 | 357.32 |      187 | 434.56 | 1024   |   319.06 |    395.15 |         0.29 |
| classify      | 409 | 349.14 |      256 | 426.66 |  891   |   310.65 |    388.91 |         0.28 |
| data_analysis | 417 | 342.43 |      239 | 438.92 | 1002.4 |   298.89 |    385.33 |         0.29 |
| extract_json  | 401 | 333.38 |      170 | 413.96 | 1011   |   294.92 |    370.2  |         0.28 |
| translate     | 463 | 329.63 |      256 | 378.51 |  849.8 |   298.43 |    369.08 |         0.27 |
| rewrite       | 420 | 329.47 |      192 | 409.56 | 1024   |   295.01 |    375.19 |         0.26 |
| code_explain  | 450 | 304.77 |      256 | 304.37 |  707.1 |   274.2  |    334.57 |         0.25 |
| qa            | 385 | 301.33 |      188 | 357.26 |  808.6 |   266.82 |    335.18 |         0.27 |
| summarize     | 431 | 263.9  |      198 | 301.54 |  555   |   237.96 |    291.58 |         0.21 |
| creative      | 368 | 243.27 |      252 | 254.03 |  512   |   218.97 |    268.42 |         0.2  |
| plan          | 396 | 239.2  |      132 | 272.18 |  568   |   212.71 |    264.56 |         0.19 |

## 按 `domain` 分组

| domain   |    n |   mean |   median |    std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:---------|-----:|-------:|---------:|-------:|-------:|---------:|----------:|-------------:|
| math     |  734 | 380.52 |      256 | 468.8  | 1024   |   345.97 |    411.77 |         0.36 |
| list     |  585 | 345.88 |      256 | 437.7  |  997.4 |   308.42 |    377.35 |         0.28 |
| code     | 1591 | 335.69 |      256 | 396.96 |  984   |   316.24 |    355.42 |         0.27 |
| table    |  585 | 296.82 |       87 | 384.11 |  847.4 |   272.03 |    328.37 |         0.24 |
| mixed    |  318 | 291.25 |      154 | 371.35 |  602   |   248.96 |    338.54 |         0.23 |
| prose    | 1272 | 288.09 |      249 | 336.64 |  642.8 |   269.14 |    304.99 |         0.23 |
| dialogue |  315 | 287.99 |      256 | 311.15 |  702.8 |   252.33 |    324.35 |         0.23 |

## 按 `language` 分组

| language   |    n |   mean |   median |    std |   p90 |   ci_low |   ci_high |   trunc_frac |
|:-----------|-----:|-------:|---------:|-------:|------:|---------:|----------:|-------------:|
| zh         | 1648 | 325.65 |    256   | 392.26 | 920   |   308.34 |    343.89 |         0.27 |
| en         | 3240 | 321.23 |    247.5 | 395.4  | 871.1 |   309.57 |    335.83 |         0.27 |
| mixed      |  512 | 315.83 |    256   | 379.56 | 870.7 |   283.15 |    348.09 |         0.25 |

## 按 `length_bucket` 分组

| length_bucket   |    n |   mean |   median |    std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:----------------|-----:|-------:|---------:|-------:|-------:|---------:|----------:|-------------:|
| very_long       |  559 | 381    |      256 | 474.05 | 1024   |   342.13 |    418.21 |         0.34 |
| medium          | 1589 | 337.43 |      256 | 399.59 |  943.6 |   316.19 |    357.1  |         0.3  |
| long            | 1091 | 322.53 |       80 | 443.26 |  960   |   297.29 |    345.84 |         0.26 |
| short           | 1480 | 305.69 |      231 | 340.33 |  780.1 |   288.9  |    324.52 |         0.23 |
| tiny            |  681 | 272.68 |      221 | 308.42 |  585   |   249.05 |    294.93 |         0.22 |

## 按 `thinking` 分组

| thinking   |    n |   mean |   median |    std |   p90 |   ci_low |   ci_high |   trunc_frac |
|:-----------|-----:|-------:|---------:|-------:|------:|---------:|----------:|-------------:|
| on         | 2658 | 543.96 |      512 | 405.97 |  1024 |   531.46 |    559    |         0.48 |
| off        | 2742 | 106.97 |       32 | 224.24 |   256 |    98.66 |    115.72 |         0.05 |

## 按 `constraint` 分组

| constraint   |    n |   mean |   median |    std |    p90 |   ci_low |   ci_high |   trunc_frac |
|:-------------|-----:|-------:|---------:|-------:|-------:|---------:|----------:|-------------:|
| none         | 1496 | 349.79 |      256 | 403.75 |  930   |   331.28 |    370.49 |         0.29 |
| count_items  |  744 | 334.14 |      252 | 408.96 | 1024   |   305.86 |    363.22 |         0.28 |
| detailed     |  776 | 332.35 |      256 | 391.29 |  846   |   303.1  |    362.84 |         0.3  |
| json_schema  |  770 | 302.55 |       57 | 425.23 | 1024   |   274.98 |    332.63 |         0.27 |
| word_limit   |  737 | 301.74 |      245 | 332.55 |  680.8 |   278.93 |    324.37 |         0.2  |
| brief        |  877 | 289.64 |      157 | 375.55 |  748.2 |   266.22 |    313.3  |         0.24 |

## 按 `instruction_style` 分组

| instruction_style   |    n |   mean |   median |    std |   p90 |   ci_low |   ci_high |   trunc_frac |
|:--------------------|-----:|-------:|---------:|-------:|------:|---------:|----------:|-------------:|
| implicit            |  805 | 327.11 |      250 | 396.07 | 892.4 |   300.47 |    352    |         0.26 |
| imperative          | 3247 | 324.58 |      256 | 393.75 | 897   |   311.43 |    338.13 |         0.27 |
| question            | 1348 | 313.01 |      197 | 389.11 | 846.2 |   292.92 |    336.41 |         0.25 |

## 按 `system_style` 分组

| system_style   |    n |   mean |   median |    std |   p90 |   ci_low |   ci_high |   trunc_frac |
|:---------------|-----:|-------:|---------:|-------:|------:|---------:|----------:|-------------:|
| custom_long    | 1288 | 338.4  |      256 | 397.94 | 927.4 |   316.27 |    361.54 |         0.26 |
| goose_default  | 2785 | 335.29 |      256 | 408.61 | 956.6 |   321.08 |    349.61 |         0.28 |
| custom_short   | 1327 | 278.45 |      155 | 348.98 | 689.8 |   259.75 |    296.03 |         0.24 |

## 按 `tools` 分组

| tools   |    n |   mean |   median |    std |   p90 |   ci_low |   ci_high |   trunc_frac |
|:--------|-----:|-------:|---------:|-------:|------:|---------:|----------:|-------------:|
| off     | 4052 | 322.67 |    256   | 387.27 | 871.9 |   311.54 |    334.52 |         0.27 |
| on      | 1348 | 320.26 |    150.5 | 409.53 | 920.1 |   298.53 |    341.63 |         0.25 |

## 按 `goose_mode` 分组

| goose_mode   |    n |   mean |   median |    std |   p90 |   ci_low |   ci_high |   trunc_frac |
|:-------------|-----:|-------:|---------:|-------:|------:|---------:|----------:|-------------:|
| chat         | 3655 | 327.32 |      256 | 394.66 |   897 |   316.34 |    339.27 |         0.26 |
| auto         | 1745 | 311.06 |      184 | 389.09 |   856 |   292.18 |    330.82 |         0.27 |

## 按 `fewshot_k` 分组

|   fewshot_k |    n |   mean |   median |    std |   p90 |   ci_low |   ci_high |   trunc_frac |
|------------:|-----:|-------:|---------:|-------:|------:|---------:|----------:|-------------:|
|           0 | 3778 | 341.62 |      256 | 396.57 | 920.6 |   329.4  |    353.1  |         0.28 |
|           1 | 1005 | 276.64 |       62 | 387.54 | 753.6 |   254.15 |    303.73 |         0.23 |
|           3 |  617 | 276.3  |       61 | 368.99 | 751.4 |   249.53 |    304.96 |         0.24 |

## 与输出长度的 Spearman 相关

|                   |    rho |
|:------------------|-------:|
| max_tokens        |  0.188 |
| tool_schema_chars |  0.102 |
| n_newlines        | -0.046 |
| has_table         | -0.038 |
| prompt_tokens     |  0.033 |
| has_code_fence    |  0.029 |
| zh_char_ratio     | -0.026 |
| n_questions       | -0.016 |
| unique_word_ratio |  0.013 |
| top_p             | -0.011 |
| presence_penalty  | -0.009 |
| temperature       |  0.009 |
| mean_line_len     | -0.008 |
| n_digits          | -0.006 |

## OLS（输出 tokens，全部样本） R² = 0.441

|                            |    coef |
|:---------------------------|--------:|
| thinking_on                |  440.11 |
| tools_on                   | -158.11 |
| domain_math                |  128.16 |
| max_tokens                 |  120.62 |
| task_type_code_fix         |  115.1  |
| task_type_plan             |  -83.54 |
| task_type_code_generate    |   80.17 |
| domain_list                |   75.99 |
| fewshot_k_1                |  -58.77 |
| task_type_creative         |  -57.12 |
| task_type_summarize        |  -56.43 |
| tool_schema_chars          |   54.55 |
| system_style_custom_short  |  -54.38 |
| fewshot_k_3                |  -54.25 |
| constraint_none            |   42.27 |
| domain_table               |   40.71 |
| domain_mixed               |   40.24 |
| constraint_detailed        |   39.95 |
| length_bucket_medium       |   33.87 |
| length_bucket_very_long    |   33.64 |
| domain_prose               |   32.28 |
| log_in                     |   30.39 |
| domain_dialogue            |   28.68 |
| task_type_rewrite          |   26.82 |
| task_type_data_analysis    |   25.96 |
| length_bucket_tiny         |  -24.71 |
| constraint_count_items     |   19.55 |
| task_type_extract_json     |   18.88 |
| task_type_code_explain     |   17.36 |
| instruction_style_implicit |   16.89 |

## OLS（log(1+输出) ~ 特征，仅未截断样本 n=3961） R² = 0.576

|                            |   coef |
|:---------------------------|-------:|
| thinking_on                |  2.016 |
| tools_on                   | -1.763 |
| tool_schema_chars          |  0.767 |
| length_bucket_short        |  0.593 |
| task_type_qa               |  0.581 |
| length_bucket_tiny         |  0.531 |
| fewshot_k_3                | -0.512 |
| fewshot_k_1                | -0.484 |
| instruction_style_question |  0.422 |
| domain_math                |  0.413 |
| constraint_word_limit      |  0.39  |
| length_bucket_medium       |  0.388 |
| task_type_code_explain     |  0.362 |
| system_style_custom_short  | -0.29  |
| constraint_none            |  0.287 |
| n_questions                | -0.236 |
| max_tokens                 |  0.231 |
| task_type_translate        |  0.212 |
| task_type_code_fix         |  0.206 |
| n_digits                   | -0.182 |
| task_type_rewrite          |  0.159 |
| system_style_goose_default | -0.153 |
| domain_list                |  0.153 |
| domain_table               |  0.147 |
| task_type_code_generate    |  0.143 |
| log_in                     |  0.142 |
| unique_word_ratio          | -0.142 |
| constraint_json_schema     | -0.126 |
| length_bucket_very_long    |  0.125 |
| domain_dialogue            |  0.122 |

## 梯度提升树（留出集 R² = 0.570）— 置换重要度 Top 20

|                           |   perm_importance |
|:--------------------------|------------------:|
| thinking_on               |             0.803 |
| max_tokens                |             0.408 |
| task_type_code_fix        |             0.036 |
| n_digits                  |             0.027 |
| unique_word_ratio         |             0.024 |
| mean_line_len             |             0.013 |
| domain_math               |             0.011 |
| task_type_summarize       |             0.011 |
| fewshot_k_1               |             0.01  |
| system_style_custom_short |             0.009 |
| constraint_none           |             0.008 |
| log_in                    |             0.008 |
| domain_list               |             0.007 |
| task_type_code_generate   |             0.007 |
| task_type_data_analysis   |             0.007 |
| task_type_code_explain    |             0.007 |
| goose_mode_chat           |             0.007 |
| task_type_plan            |             0.006 |
| task_type_creative        |             0.004 |
| temperature               |             0.004 |

## 交互效应：`task_type` × `thinking`（均值 tokens）

| task_type     |   off |    on |
|:--------------|------:|------:|
| classify      | 118.5 | 557.3 |
| code_explain  | 130.1 | 468.9 |
| code_fix      |  96.5 | 716.7 |
| code_generate |  62   | 681.7 |
| creative      |  89.7 | 398.5 |
| data_analysis |  77.5 | 629.8 |
| extract_json  |  68.8 | 612.9 |
| math          | 206.7 | 559.6 |
| plan          |  58.9 | 414.1 |
| qa            | 114.3 | 503.5 |
| rewrite       | 104.3 | 594.3 |
| summarize     |  96.9 | 441.3 |
| translate     | 149   | 508   |

## 交互效应：`max_tokens` × `thinking`（均值 tokens）

|   max_tokens |   off |    on |
|-------------:|------:|------:|
|          256 |  69.6 | 233.6 |
|          512 |  91   | 435.6 |
|         1024 | 110.3 | 667.7 |
|         2048 | 154.8 | 841   |

## 交互效应：`length_bucket` × `thinking`（均值 tokens）

| length_bucket   |   off |    on |
|:----------------|------:|------:|
| long            | 123.1 | 532.1 |
| medium          | 118.1 | 564.9 |
| short           |  79   | 543   |
| tiny            |  63.2 | 480.4 |
| very_long       | 171.7 | 588.1 |

## 交互效应：`constraint` × `thinking`（均值 tokens）

| constraint   |   off |    on |
|:-------------|------:|------:|
| brief        |  78.9 | 509.7 |
| count_items  |  87.4 | 580.9 |
| detailed     | 109.9 | 561.8 |
| json_schema  |  74.2 | 557.3 |
| none         | 124.2 | 573.6 |
| word_limit   | 157.8 | 452.4 |

## 输入长度弹性（按任务，未截断样本，log-log 斜率）

| task_type     |   n |   elasticity |   spearman_in_out |
|:--------------|----:|-------------:|------------------:|
| code_fix      | 264 |       0.3115 |             0.149 |
| code_generate | 288 |       0.1878 |             0.178 |
| code_explain  | 339 |       0.0903 |             0.054 |
| qa            | 281 |      -0.0001 |             0.042 |
| rewrite       | 312 |      -0.0072 |             0.012 |
| translate     | 340 |      -0.0403 |             0.04  |
| creative      | 294 |      -0.057  |             0.085 |
| extract_json  | 287 |      -0.2101 |             0.054 |
| summarize     | 342 |      -0.2135 |            -0.026 |
| plan          | 322 |      -0.3098 |            -0.021 |
| data_analysis | 295 |      -0.4005 |            -0.054 |
| classify      | 296 |      -0.4332 |            -0.057 |
| math          | 301 |      -0.6827 |            -0.175 |

图表：`reports/figs`
