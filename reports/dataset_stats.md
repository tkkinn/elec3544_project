# Descriptive statistics — three output-length corpora

Corpora compared throughout:

* **D1** — Qwen3-1.7B (`runs/thinking_on_20261106`): Qwen3-1.7B, all-thinking, synthetic task design.
* **D2** — MiMo-v2.6-Flash (`runs/mimo_v2_6_flash`): MiMo-v2.6-Flash, same prompt design as D1.
* **D3** — Qwen3.6-35B-A3B (`runs/qwen36_35b_main`): Qwen3.6-35B-A3B, bench-eval agent traces, own prompt set.

`D1` and `D2` share the prompt design and are paired on `run_id`; `D3` has its own prompt set, so its statistics are marginal only. Counts are post-cleaning (still-censored rows dropped, duplicate `run_id` collapsed, `y >= 2`). `y` is generated tokens excluding the prompt, measured after the cap-relaxed re-run where one exists.

## 1. Prompt design only — the state before any run

| corpus | prompts | task types | domains | languages | tools on (%) | thinking on (%) | median prompt chars | p95 prompt chars | median max_tokens |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B (D1) | 5,400 | 13 | 7 | 3 | 25 | 100 | 1,228 | 11,862 | 1,024 |
| MiMo-v2.6-Flash (D2) | 5,400 | 13 | 7 | 3 | 25 | 100 | 1,228 | 11,862 | 1,024 |
| Qwen3.6-35B-A3B (D3) | 5,692 | 20 | 1 | 1 | 100 | 100 | 439 | 2,825 | 16,384 |

`prompts` counts rows in `data/prompts.jsonl`: the design itself, with no model output involved. `median prompt chars` is the raw rendered prompt length.

## 2. Headline comparison (after cleaning)

* Prompts shared by D1 and D2: **5,239** (Jaccard on `run_id` = 0.97).
* Paired Spearman rho of output length = **0.30**; paired length ratio (D2 / D1) median **1.11x**, IQR 0.57–2.79x.
* Prompts shared with D3: **0** (different prompt family — no pairing possible).

| corpus | y.n | y.mean | y.sd | y.p25 | y.p50 | y.p75 | y.p90 | y.p99 | y.max | y.cv | y.skew | in_chars.p50 | in_chars.p99 | prompt_tok.p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B (D1) | 5,260 | 1,020.2 | 1,002.6 | 419.0 | 675.0 | 1,357.0 | 2,270.1 | 4,823.2 | 9,418.0 | 1.0 | 2.4 | 1,204.5 | 21,166.6 | 2,018.5 |
| MiMo-v2.6-Flash (D2) | 5,370 | 1,728.5 | 2,356.8 | 405.0 | 848.0 | 2,020.8 | 4,512.2 | 10,578.2 | 31,380.0 | 1.4 | 4.0 | 1,219.0 | 21,426.7 | 2,331.0 |
| Qwen3.6-35B-A3B (D3) | 5,442 | 2,368.3 | 3,687.5 | 636.2 | 1,221.0 | 2,803.2 | 4,761.8 | 18,879.8 | 77,616.0 | 1.6 | 6.7 | 417.0 | 6,236.6 | 1,476.0 |

### Reading notes

* **Qwen3-1.7B (D1) vs MiMo-v2.6-Flash (D2): same task mix, different length profile.** Median 675 vs 848 tokens (1.26x), mean 1,020 vs 1,729 (1.69x) — the mean gap comes from the upper tail.
* **Qwen3.6-35B-A3B (D3) is a different population, not a re-run.** Its prompts are a distinct bench-eval agent-trace set, so it is unpaired with the others: median 1,221, mean 2,368, p99 18,880, max 77,616 tokens (mean 2.32x D1).
* **All corpora are strongly right-skewed** (CV 0.98 / 1.36 / 1.56; skew 2.4 / 4.0 / 6.7) — a log transform is the natural modelling target.
* **Per-prompt agreement is weak.** On the 5,239 prompts answered by both D1 and D2, Spearman rho = 0.30 (rho^2 ~ 0.09); the paired ratio has IQR 0.57–2.79x. Cross-model length transfers only weakly.
* **Degenerate short turns in Qwen3-1.7B (D1).** 6.8% of rows are under 50 tokens (8.7% carry an empty `<think>` block), mostly tool-call-only turns. They anchor the low end of the distribution and should be inspected before modelling.
* **Censoring caveat.** Qwen3.6-35B-A3B (D3) has no cap-relaxed re-run, so right-censored rows were dropped instead of recovered: its upper-tail statistics (p90/p99/max) are biased downward relative to the corpora measured past the 8k cap and are not directly comparable.
* **Cleaning moves the numbers, so always state the stage.** Qwen3-1.7B: n 5,400 -> 5,260, median 520 -> 675, p99 3,004 -> 4,823, mean 758 -> 1,020; MiMo-v2.6-Flash: n 5,398 -> 5,370, median 550 -> 848, p99 2,172 -> 10,578, mean 689 -> 1,729; Qwen3.6-35B-A3B: n 5,692 -> 5,442, median 1,310 -> 1,221, p99 539,811 -> 18,880, mean 19,609 -> 2,368. `raw` keeps cap-truncated lengths and duplicate retries; `clean` replaces truncated runs with a cap-relaxed re-run where one exists and drops the rest.

Figures:

![fig0_prompt_task_counts](fig0_prompt_task_counts.png)

![fig0b_prompt_lengths_design](fig0b_prompt_lengths_design.png)

![fig1_output_length_distribution](fig1_output_length_distribution.png)

![fig2_output_length_ecdf](fig2_output_length_ecdf.png)

![fig3_input_vs_output](fig3_input_vs_output.png)

![fig4_task_type_medians](fig4_task_type_medians.png)

![fig4b_task_type_medians_raw](fig4b_task_type_medians_raw.png)

![fig5_composition](fig5_composition.png)

![fig6_cleaning_funnel](fig6_cleaning_funnel.png)

![fig7_paired_prompts](fig7_paired_prompts.png)

![fig8_raw_vs_clean](fig8_raw_vs_clean.png)

## 3. Before vs after cleaning (output tokens)

| corpus | stage | n | mean | sd | p50 | p90 | p99 | p99.9 | max | cv | skew | truncated at cap (%) | rescued by re-run (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B (D1) | before (raw merged runs) | 5,400 | 758.0 | 604.8 | 520.0 | 1,659.2 | 3,004.1 | 3,868.5 | 4,096.0 | 0.8 | 1.8 | 50.6 | — |
| Qwen3-1.7B (D1) | after (cleaning pipeline) | 5,260 | 1,020.2 | 1,002.6 | 675.0 | 2,270.1 | 4,823.2 | 8,131.1 | 9,418.0 | 1.0 | 2.4 | 49.3 | 49.3 |
| MiMo-v2.6-Flash (D2) | before (raw merged runs) | 5,398 | 688.8 | 521.2 | 550.0 | 1,282.3 | 2,172.0 | 2,259.2 | 2,301.0 | 0.8 | 1.5 | 55.3 | — |
| MiMo-v2.6-Flash (D2) | after (cleaning pipeline) | 5,370 | 1,728.5 | 2,356.8 | 848.0 | 4,512.2 | 10,578.2 | 24,007.5 | 31,380.0 | 1.4 | 4.0 | 55.0 | 55.0 |
| Qwen3.6-35B-A3B (D3) | before (raw merged runs) | 5,692 | 19,609.1 | 111,045.2 | 1,309.5 | 6,892.8 | 539,810.9 | 1,403,057.2 | 1,863,489.0 | 5.7 | 9.2 | 4.4 | — |
| Qwen3.6-35B-A3B (D3) | after (cleaning pipeline) | 5,442 | 2,368.3 | 3,687.5 | 1,221.0 | 4,761.8 | 18,879.8 | 34,732.8 | 77,616.0 | 1.6 | 6.7 | 0.0 | 0.0 |

`before` = `results/merged.jsonl` exactly as recorded: duplicate retries kept, lengths still bounded by the per-request `max_tokens` and no cap-relaxed substitution. `after` = the modelling target used everywhere else in this report.
Observed raw maxima — Qwen3-1.7B max 4,096; MiMo-v2.6-Flash max 2,301; Qwen3.6-35B-A3B max 1,863,489 — so the `before` tail simply stops where each run's cap was.

**Median output tokens per task type, before vs after cleaning** (top 8 per corpus)

*Qwen3-1.7B (D1)*

| task_type | n_before | median_before | n_after | median_after | delta (%) |
|---|---|---|---|---|---|
| translate | 463 | 527 | 456 | 720 | 37 |
| code_explain | 450 | 450 | 450 | 530 | 18 |
| math | 451 | 598 | 434 | 980 | 64 |
| summarize | 431 | 512 | 425 | 498 | -3 |
| rewrite | 420 | 532 | 416 | 690 | 30 |
| code_fix | 404 | 558 | 401 | 1,278 | 129 |
| code_generate | 405 | 661 | 399 | 941 | 42 |
| classify | 409 | 606 | 396 | 781 | 29 |

*MiMo-v2.6-Flash (D2)*

| task_type | n_before | median_before | n_after | median_after | delta (%) |
|---|---|---|---|---|---|
| translate | 463 | 583 | 463 | 825 | 42 |
| code_explain | 450 | 420 | 450 | 705 | 68 |
| math | 451 | 536 | 448 | 1,444 | 169 |
| summarize | 430 | 377 | 428 | 436 | 16 |
| rewrite | 420 | 554 | 419 | 724 | 31 |
| classify | 409 | 581 | 408 | 939 | 62 |
| code_fix | 404 | 613 | 404 | 1,652 | 170 |
| data_analysis | 417 | 565 | 404 | 1,096 | 94 |

*Qwen3.6-35B-A3B (D3)*

| task_type | n_before | median_before | n_after | median_after | delta (%) |
|---|---|---|---|---|---|
| locomo | 1,542 | 710 | 1,539 | 710 | -0 |
| frames | 824 | 1,234 | 819 | 1,231 | -0 |
| spreadsheetbench | 597 | 9,250 | 388 | 4,672 | -49 |
| agentharm | 352 | 1,100 | 351 | 1,100 | 0 |
| officebench | 300 | 2,551 | 298 | 2,546 | -0 |
| dsbench | 300 | 2,666 | 288 | 2,531 | -5 |
| longmemeval | 200 | 754 | 200 | 754 | 0 |
| bfcl | 200 | 514 | 200 | 514 | 0 |

## 4. Full quantile table — output tokens (after cleaning)

| stat | Qwen3-1.7B (D1) | MiMo-v2.6-Flash (D2) | Qwen3.6-35B-A3B (D3) |
|---|---|---|---|
| n | 5,260 | 5,370 | 5,442 |
| mean | 1020.2 | 1728.5 | 2368.3 |
| sd | 1002.6 | 2356.8 | 3687.5 |
| min | 7.0 | 30.0 | 89.0 |
| max | 9418.0 | 31380.0 | 77616.0 |
| cv | 1.0 | 1.4 | 1.6 |
| skew | 2.4 | 4.0 | 6.7 |
| kurtosis | 9.4 | 27.8 | 82.0 |
| iqr | 938.0 | 1615.8 | 2167.0 |
| p5 | 24.0 | 176.4 | 287.1 |
| p10 | 170.8 | 239.9 | 385.0 |
| p25 | 419.0 | 405.0 | 636.2 |
| p50 | 675.0 | 848.0 | 1221.0 |
| p75 | 1357.0 | 2020.8 | 2803.2 |
| p90 | 2270.1 | 4512.2 | 4761.8 |
| p95 | 2895.1 | 6371.6 | 7611.3 |
| p99 | 4823.2 | 10578.2 | 18879.8 |
| stage | clean | clean | clean |

## 5. Prompt-side statistics (input chars, after cleaning)

| stat | Qwen3-1.7B (D1) | MiMo-v2.6-Flash (D2) | Qwen3.6-35B-A3B (D3) |
|---|---|---|---|
| n | 5,260 | 5,370 | 5,442 |
| mean | 2868.9 | 2930.2 | 736.4 |
| sd | 4193.2 | 4258.7 | 1141.4 |
| min | 51.0 | 51.0 | 105.0 |
| max | 39682.0 | 39682.0 | 6427.0 |
| cv | 1.5 | 1.5 | 1.6 |
| skew | 3.0 | 3.0 | 3.7 |
| kurtosis | 11.7 | 11.1 | 13.8 |
| iqr | 2924.2 | 2978.8 | 567.0 |
| p5 | 214.0 | 215.0 | 130.1 |
| p10 | 290.0 | 293.9 | 138.0 |
| p25 | 478.0 | 483.0 | 161.0 |
| p50 | 1204.5 | 1219.0 | 417.0 |
| p75 | 3402.2 | 3461.8 | 728.0 |
| p90 | 7666.5 | 7813.6 | 1149.7 |
| p95 | 11414.2 | 11686.5 | 2838.4 |
| p99 | 21166.6 | 21426.7 | 6236.6 |
| stage | clean | clean | clean |

## 6. Prompt-design composition (% of prompts, after cleaning)

**task_type**

| task_type | Qwen3-1.7B (D1) | MiMo-v2.6-Flash (D2) | Qwen3.6-35B-A3B (D3) |
|---|---|---|---|
| translate | 8.7 | 8.6 | 0.0 |
| code_explain | 8.6 | 8.4 | 0.0 |
| math | 8.3 | 8.3 | 0.0 |
| summarize | 8.1 | 8.0 | 0.0 |
| rewrite | 7.9 | 7.8 | 0.0 |
| code_fix | 7.6 | 7.5 | 0.0 |
| code_generate | 7.6 | 7.5 | 0.0 |
| classify | 7.5 | 7.6 | 0.0 |
| plan | 7.5 | 7.3 | 0.0 |
| extract_json | 7.4 | 7.4 | 0.0 |
| qa | 7.1 | 7.2 | 0.0 |
| data_analysis | 7.0 | 7.5 | 0.0 |
| creative | 6.8 | 6.9 | 0.0 |
| spreadsheetbench2 | 0.0 | 0.0 | 0.3 |
| corebench | 0.0 | 0.0 | 0.8 |
| mind2web | 0.0 | 0.0 | 1.2 |
| dabench | 0.0 | 0.0 | 3.6 |
| tau2 | 0.0 | 0.0 | 1.8 |
| scienceagentbench | 0.0 | 0.0 | 1.9 |
| gaia | 0.0 | 0.0 | 2.3 |
| alfworld | 0.0 | 0.0 | 2.4 |
| theagentcompany | 0.0 | 0.0 | 3.2 |
| agentharm | 0.0 | 0.0 | 6.4 |
| appworld | 0.0 | 0.0 | 3.7 |
| webvoyager | 0.0 | 0.0 | 3.7 |
| bfcl | 0.0 | 0.0 | 3.7 |
| longmemeval | 0.0 | 0.0 | 3.7 |
| dsbench | 0.0 | 0.0 | 5.3 |
| officebench | 0.0 | 0.0 | 5.5 |
| spreadsheetbench | 0.0 | 0.0 | 7.1 |
| frames | 0.0 | 0.0 | 15.0 |
| locomo | 0.0 | 0.0 | 28.3 |
| smoke | 0.0 | 0.0 | 0.1 |

**thinking**

| thinking | Qwen3-1.7B (D1) | MiMo-v2.6-Flash (D2) | Qwen3.6-35B-A3B (D3) |
|---|---|---|---|
| on | 100.0 | 100.0 | 100.0 |

**language**

| language | Qwen3-1.7B (D1) | MiMo-v2.6-Flash (D2) | Qwen3.6-35B-A3B (D3) |
|---|---|---|---|
| en | 59.7 | 60.1 | 0.0 |
| zh | 30.7 | 30.4 | 0.0 |
| mixed | 9.6 | 9.5 | 100.0 |

**length_bucket**

| length_bucket | Qwen3-1.7B (D1) | MiMo-v2.6-Flash (D2) | Qwen3.6-35B-A3B (D3) |
|---|---|---|---|
| medium | 29.7 | 29.6 | 57.3 |
| short | 27.9 | 27.6 | 34.9 |
| long | 19.8 | 20.1 | 7.8 |
| tiny | 12.9 | 12.6 | 0.0 |
| very_long | 9.7 | 10.1 | 0.0 |

**constraint**

| constraint | Qwen3-1.7B (D1) | MiMo-v2.6-Flash (D2) | Qwen3.6-35B-A3B (D3) |
|---|---|---|---|
| none | 27.9 | 27.7 | 100.0 |
| brief | 16.2 | 16.3 | 0.0 |
| detailed | 14.3 | 14.2 | 0.0 |
| json_schema | 14.0 | 14.3 | 0.0 |
| count_items | 13.9 | 13.8 | 0.0 |
| word_limit | 13.8 | 13.7 | 0.0 |

**instruction_style**

| instruction_style | Qwen3-1.7B (D1) | MiMo-v2.6-Flash (D2) | Qwen3.6-35B-A3B (D3) |
|---|---|---|---|
| imperative | 60.0 | 60.2 | 100.0 |
| question | 25.0 | 25.0 | 0.0 |
| implicit | 15.0 | 14.8 | 0.0 |

**domain**

| domain | Qwen3-1.7B (D1) | MiMo-v2.6-Flash (D2) | Qwen3.6-35B-A3B (D3) |
|---|---|---|---|
| code | 30.0 | 29.6 | 0.0 |
| prose | 23.2 | 23.5 | 0.0 |
| math | 13.5 | 13.6 | 0.0 |
| list | 10.8 | 10.9 | 0.0 |
| table | 10.6 | 10.7 | 0.0 |
| mixed | 6.0 | 5.9 | 0.0 |
| dialogue | 5.9 | 5.9 | 0.0 |
| bench_eval | 0.0 | 0.0 | 100.0 |

**tools**

| tools | Qwen3-1.7B (D1) | MiMo-v2.6-Flash (D2) | Qwen3.6-35B-A3B (D3) |
|---|---|---|---|
| off | 75.2 | 74.9 | 0.0 |
| on | 24.8 | 25.1 | 100.0 |

## 7. Cleaning funnel

| corpus | step | rule | n | dropped |
|---|---|---|---|---|
| Qwen3-1.7B (D1) | raw merged runs | raw merged runs | 5,400 | 0 |
| Qwen3-1.7B (D1) | dedupe run_id | dedupe run_id | 5,400 | 0 |
| Qwen3-1.7B (D1) | drop censored | drop still censored @8192 | 5,260 | 140 |
| Qwen3-1.7B (D1) | drop y < 2 tokens | drop y < 2 tokens | 5,260 | 0 |
| MiMo-v2.6-Flash (D2) | raw merged runs | raw merged runs | 5,398 | 0 |
| MiMo-v2.6-Flash (D2) | dedupe run_id | dedupe run_id | 5,398 | 0 |
| MiMo-v2.6-Flash (D2) | drop censored | drop still censored @8192 | 5,370 | 28 |
| MiMo-v2.6-Flash (D2) | drop y < 2 tokens | drop y < 2 tokens | 5,370 | 0 |
| Qwen3.6-35B-A3B (D3) | raw merged runs | raw merged runs | 5,692 | 0 |
| Qwen3.6-35B-A3B (D3) | dedupe run_id | dedupe run_id | 5,692 | 0 |
| Qwen3.6-35B-A3B (D3) | drop censored | drop censored (no uncapped reruns) | 5,442 | 250 |
| Qwen3.6-35B-A3B (D3) | drop y < 2 tokens | drop y < 2 tokens | 5,442 | 0 |

## 8. Data-quality flags (after cleaning)

| corpus | n | y < 50 tokens (%) | y < 100 tokens (%) | empty <think> (%) | ends in tool_call (%) | distinct y values | top-5 lengths cover (%) | top-5 lengths |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B (D1) | 5,260 | 6.8 | 9.4 | 8.7 | 28.8 | 2,103 | 4.8 | 24, 52, 8, 9, 23 |
| MiMo-v2.6-Flash (D2) | 5,370 | 0.1 | 1.1 | 0.0 | 0.0 | 2,715 | 1.0 | 385, 524, 161, 331, 314 |
| Qwen3.6-35B-A3B (D3) | 5,442 | 0.0 | 0.0 | 0.0 | 0.0 | 3,061 | 0.8 | 516, 767, 378, 622, 614 |

## 9. Reproduce

```bash
python tools/dataset_stats.py            # all three corpora
python tools/dataset_stats.py --corpora D1 D2
```
