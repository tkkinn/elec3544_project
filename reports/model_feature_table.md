# Feature table — output-length prediction models

Every column below is read from the prompt *before* the measured generation starts, so none of them leaks the target. Column lists are imported from the model modules (`model_length`, `model_length_v2`, `model_length_v7`, `model_length_v8`), so this table cannot drift from the code.

`D1 %`, `D2 %`, `D3 %` = share of that corpus's cleaned rows with a non-null value for the group (cleaned n: D1 5,260, D2 5,370, D3 5,442).

## 1. What each model version consumes

| model | n input features | groups |
|---|---|---|
| v1 / v2 baseline | 48 | A + B1 + B2 + B3 + C |
| v6 (gated) | 49 | same features, plus a two-class gate |
| v7 (probe) | 53 | + D |
| v8 (final) | 78 | + D + E1 + E2 + E3 |
| v8 + log-likelihood | 87 | + D + E + F |
| + text branch (optional) | 48 + 128 | TF-IDF word 1-2gram (40k) + char_wb 2-4gram (40k) -> TruncatedSVD(128) |

The target is always `log1p(y)` with `y` = generated tokens excluding the prompt, fitted as a conditional median (HistGradientBoosting, `loss=quantile, quantile=0.5`).

## 2. Feature groups

### A. Design knobs (categorical, one-hot) — 10 features

| feature | type | description | D1 % | D2 % | D3 % |
|---|---|---|---|---|---|
| `task_type` | categorical | Task family from the prompt design (13 types in D1/D2, 20 bench tasks in D3) | 100.0 | 100.0 | 100.0 |
| `domain` | categorical | Output medium the prompt asks for (code / prose / math / list / table / ...) | 100.0 | 100.0 | 100.0 |
| `language` | categorical | Prompt language (en / zh / mixed) | 100.0 | 100.0 | 100.0 |
| `length_bucket` | categorical | Target length class the prompt was built for (tiny -> very_long) | 100.0 | 100.0 | 100.0 |
| `instruction_style` | categorical | How the request is phrased (imperative / question / implicit) | 100.0 | 100.0 | 100.0 |
| `constraint` | categorical | Output constraint (none / brief / detailed / json_schema / count_items / word_limit) | 100.0 | 100.0 | 100.0 |
| `thinking` | categorical | Whether the run had thinking enabled (main source of the bimodal length) | 100.0 | 100.0 | 100.0 |
| `system_style` | categorical | System-prompt variant in the design | 100.0 | 100.0 | 100.0 |
| `tools` | categorical | Whether tool schemas were placed in the prompt (decides if a tool-call turn can happen) | 100.0 | 100.0 | 100.0 |
| `goose_mode` | categorical | Goose run mode | 100.0 | 100.0 | 100.0 |

### B1. Input size and shape — 12 features

| feature | type | description | D1 % | D2 % | D3 % |
|---|---|---|---|---|---|
| `input_len_target` | numeric | Requested input size when the prompt was generated (0 = not applicable) | 100.0 | 100.0 | 100.0 |
| `input_chars` | numeric | Characters in the user prompt | 100.0 | 100.0 | 100.0 |
| `input_words` | numeric | English word tokens in the user prompt | 100.0 | 100.0 | 100.0 |
| `log_input_chars` | numeric | log1p(input_chars), compresses the long tail | 100.0 | 100.0 | 100.0 |
| `prompt_tokens` | numeric | Tokenised prompt length measured by the proxy (system + tools + user) | 100.0 | 100.0 | 100.0 |
| `log_prompt_tokens` | numeric | log1p(prompt_tokens) | 100.0 | 100.0 | 100.0 |
| `prompt_chars` | numeric | system_chars + user_chars | 100.0 | 100.0 | 100.0 |
| `user_chars` | numeric | Characters in the user message | 100.0 | 100.0 | 100.0 |
| `system_chars` | numeric | Characters in the system message (a proxy for tool-schema size) | 100.0 | 100.0 | 100.0 |
| `chars_per_token` | numeric | user_chars / prompt_tokens, proxy for en/zh mix | 100.0 | 100.0 | 100.0 |
| `system_ratio` | numeric | system_chars / prompt_chars, how much of the prompt is instruction | 100.0 | 100.0 | 100.0 |
| `n_tool_defs` | numeric | Number of tool definitions in the request | 100.0 | 100.0 | 100.0 |

### B2. Content signals — 11 features

| feature | type | description | D1 % | D2 % | D3 % |
|---|---|---|---|---|---|
| `zh_char_ratio` | numeric | Share of CJK characters | 100.0 | 100.0 | 100.0 |
| `n_digits` | numeric | Count of digit characters | 100.0 | 100.0 | 100.0 |
| `digits_per_1k` | numeric | Digit density per 1k characters | 100.0 | 100.0 | 100.0 |
| `n_newlines` | numeric | Count of newlines | 100.0 | 100.0 | 100.0 |
| `newlines_per_1k` | numeric | Newline density per 1k characters | 100.0 | 100.0 | 100.0 |
| `n_questions` | numeric | Count of '?' and full-width question marks | 100.0 | 100.0 | 100.0 |
| `mean_line_len` | numeric | Mean line length in characters | 100.0 | 100.0 | 100.0 |
| `unique_word_ratio` | numeric | Type/token ratio of the prompt | 100.0 | 100.0 | 100.0 |
| `has_code_fence` | numeric | Contains a ``` fenced block | 100.0 | 100.0 | 100.0 |
| `has_table` | numeric | Contains a Markdown table (>= 6 pipes) | 100.0 | 100.0 | 100.0 |
| `has_numbered_list` | numeric | Contains a numbered list | 100.0 | 100.0 | 100.0 |

### B3. Generation settings — 4 features

| feature | type | description | D1 % | D2 % | D3 % |
|---|---|---|---|---|---|
| `fewshot_k` | numeric | Number of few-shot examples | 100.0 | 100.0 | 100.0 |
| `temperature` | numeric | Sampling temperature | 100.0 | 100.0 | 100.0 |
| `top_p` | numeric | Nucleus-sampling threshold | 100.0 | 100.0 | 100.0 |
| `presence_penalty` | numeric | Presence penalty | 100.0 | 100.0 | 100.0 |

### C. Structural text signals (v2, `x_*`) — 11 features

| feature | type | description | D1 % | D2 % | D3 % |
|---|---|---|---|---|---|
| `x_n_lines` | numeric | Line count | 100.0 | 100.0 | 100.0 |
| `x_code_lines` | numeric | Lines inside fenced code blocks | 100.0 | 100.0 | 100.0 |
| `x_n_bullets` | numeric | Count of bullet items | 100.0 | 100.0 | 100.0 |
| `x_n_sentences` | numeric | Count of sentence-final punctuation | 100.0 | 100.0 | 100.0 |
| `x_n_commas` | numeric | Comma count (ASCII + full-width) | 100.0 | 100.0 | 100.0 |
| `x_n_colons` | numeric | Colon count (ASCII + full-width) | 100.0 | 100.0 | 100.0 |
| `x_max_line_len` | numeric | Longest line length | 100.0 | 100.0 | 100.0 |
| `x_n_upper` | numeric | Count of upper-case characters | 100.0 | 100.0 | 100.0 |
| `x_has_example` | numeric | Contains 'Example input' / 'Example output' | 100.0 | 100.0 | 100.0 |
| `x_has_now` | numeric | Contains a 'Now handle ...' continuation instruction | 100.0 | 100.0 | 100.0 |
| `x_n_expr` | numeric | Count of inline arithmetic expressions | 100.0 | 100.0 | 100.0 |

### D. Sampled-probe branch signals (v7, `p_*`) — 5 features

| feature | type | description | D1 % | D2 % | D3 % |
|---|---|---|---|---|---|
| `p_tool_rate` | numeric | Share of 16-token probes whose prefix contains <tool_call> | 100.0 | 0.0 | 100.0 |
| `p_skip_rate` | numeric | Share of probes that emit an empty <think></think> block | 100.0 | 0.0 | 100.0 |
| `p_think_rate` | numeric | Share of probes that start a real reasoning trace | 100.0 | 0.0 | 100.0 |
| `p_direct_rate` | numeric | Share of probes that answer directly without thinking | 100.0 | 0.0 | 100.0 |
| `p_tokens_to_close` | numeric | Mean token position where </think> closes | 100.0 | 0.0 | 100.0 |

### E1. Self-rated difficulty distribution (v8, `d_*`) — 11 features

| feature | type | description | D1 % | D2 % | D3 % |
|---|---|---|---|---|---|
| `d_ev` | numeric | Expected difficulty SUM(k*p_k) on the 1-5 scale | 100.0 | 0.0 | 100.0 |
| `d_entropy` | numeric | Entropy of the 1-5 distribution (how undecided the model is) | 100.0 | 0.0 | 100.0 |
| `d_margin` | numeric | Probability gap between the top-1 and top-2 rating | 100.0 | 0.0 | 100.0 |
| `d_top` | numeric | argmax difficulty rating | 100.0 | 0.0 | 100.0 |
| `d_mass` | numeric | Probability mass landing on digits 1-5 (format-validity check) | 100.0 | 0.0 | 100.0 |
| `d_n_found` | numeric | How many digit tokens appear in the top-20 | 100.0 | 0.0 | 100.0 |
| `d_p1` | numeric | P(rating = 1, trivial) | 100.0 | 0.0 | 100.0 |
| `d_p2` | numeric | P(rating = 2) | 100.0 | 0.0 | 100.0 |
| `d_p3` | numeric | P(rating = 3) | 100.0 | 0.0 | 100.0 |
| `d_p4` | numeric | P(rating = 4) | 100.0 | 0.0 | 100.0 |
| `d_p5` | numeric | P(rating = 5, very hard) | 100.0 | 0.0 | 100.0 |

### E2. Self-rated difficulty consistency (v8, `d_free_*`) — 4 features

| feature | type | description | D1 % | D2 % | D3 % |
|---|---|---|---|---|---|
| `d_free_mean` | numeric | Mean of the digit ratings parsed from 3 short samples | 99.1 | 0.0 | 99.9 |
| `d_free_std` | numeric | Standard deviation of those ratings | 99.1 | 0.0 | 99.9 |
| `d_free_agree` | numeric | Share of the 3 samples matching the mode | 99.1 | 0.0 | 99.9 |
| `d_free_parse` | numeric | Share of the 3 samples that parsed as a digit | 100.0 | 0.0 | 100.0 |

### E3. Self-rated answer length (v8, `dl_*`) — 10 features

| feature | type | description | D1 % | D2 % | D3 % |
|---|---|---|---|---|---|
| `dl_ev` | numeric | Expected answer-length bucket on the 1-5 scale | 100.0 | 0.0 | 100.0 |
| `dl_ev_log` | numeric | Bucket expectation mapped to log(tokens) | 100.0 | 0.0 | 100.0 |
| `dl_ev_tok` | numeric | Bucket expectation mapped back to tokens (geometric mean) | 100.0 | 0.0 | 100.0 |
| `dl_mass` | numeric | Probability mass on the five length buckets | 100.0 | 0.0 | 100.0 |
| `dl_top` | numeric | argmax length bucket | 100.0 | 0.0 | 100.0 |
| `dl_p1` | numeric | P(answer < 50 tokens) | 100.0 | 0.0 | 100.0 |
| `dl_p2` | numeric | P(50-200 tokens) | 100.0 | 0.0 | 100.0 |
| `dl_p3` | numeric | P(200-500 tokens) | 100.0 | 0.0 | 100.0 |
| `dl_p4` | numeric | P(500-1500 tokens) | 100.0 | 0.0 | 100.0 |
| `dl_p5` | numeric | P(answer > 1500 tokens) | 100.0 | 0.0 | 100.0 |

### F. Prompt log-likelihood (v3, optional in v8, `lp_*`) — 9 features

| feature | type | description | D1 % | D2 % | D3 % |
|---|---|---|---|---|---|
| `lp_mean` | numeric | Mean per-token log-probability of the prompt under the model | 100.0 | 0.0 | 0.0 |
| `lp_p10` | numeric | 10th percentile of per-token log-probability | 100.0 | 0.0 | 0.0 |
| `lp_min` | numeric | Minimum per-token log-probability | 100.0 | 0.0 | 0.0 |
| `lp_std` | numeric | Standard deviation of per-token log-probability | 100.0 | 0.0 | 0.0 |
| `lp_frac_lt1` | numeric | Share of tokens with log-prob < -1 | 100.0 | 0.0 | 0.0 |
| `lp_frac_lt3` | numeric | Share of tokens with log-prob < -3 | 100.0 | 0.0 | 0.0 |
| `lp_worst10_mean` | numeric | Mean log-probability of the 10 worst tokens | 100.0 | 0.0 | 0.0 |
| `lp_ppl` | numeric | Prompt perplexity exp(-mean log-prob) | 100.0 | 0.0 | 0.0 |
| `se_tokens` | numeric | Tokens the self-estimate probe generated | 99.0 | 0.0 | 100.0 |

## 3. Deliberately excluded columns

These are present in the raw frames but never enter the model:

| excluded column | why |
|---|---|
| `censored_final` | post-hoc, reveals truncation |
| `completion_tokens` | the target as reported by the API |
| `error` | run status |
| `finish_reason` | post-hoc, reveals truncation |
| `id` | row identifier |
| `latency` | post-hoc, measured during generation |
| `log_y` | the target, transformed |
| `max_tokens` | mechanical cap set by the harness, not a task property |
| `n_messages` | post-hoc, agent loop shape |
| `n_tool_defs` | kept in NUM_COLS; listed here only for scripts that drop it |
| `ok` | run status |
| `out_len` | the target before de-censoring |
| `prompt` | raw text; only used through the derived `x_*` and TF-IDF features |
| `rendered_messages` | raw request payload, not a derived feature |
| `request_messages_chars` | post-hoc request bookkeeping |
| `request_params` | raw request payload, not a derived feature |
| `response_text` | post-hoc, the generated answer itself |
| `run_id` | row identifier |
| `t_request` | timestamp |
| `truncated` | post-hoc, reveals truncation |
| `wall_s` | post-hoc, measured during generation |
| `y` | the target |

`max_tokens` is excluded because it is a mechanical cap, not a property of the task — including it would let the model learn the harness configuration instead of the prompt.

## 4. Reproduce

```bash
python tools/model_feature_table.py        # feature inventory
python tools/visualize_feature_table.py    # figures + HTML table
```

## 5. Visual versions

![feature matrix](figs_features/feature_matrix.png)

![feature coverage](figs_features/feature_coverage.png)

![feature groups at a glance](figs_features/feature_table_overview.png)

Colour-coded HTML version: [`model_feature_table.html`](model_feature_table.html).
