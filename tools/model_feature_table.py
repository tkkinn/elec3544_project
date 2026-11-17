#!/usr/bin/env python3
"""Generate an English reference table of every feature the length models use.

The column lists are imported from the model modules themselves, so this table
cannot drift away from the code:

    model_length.CAT_COLS / NUM_COLS   v1-v2 design + text statistics
    model_length_v2.EXTRA              v2 structural `x_*` signals
    model_length_v7.PROBE_COLS         v7 sampled-probe `p_*` signals
    model_length_v8.DIFF_COLS / LEN_COLS / LP_COLS
                                       v8 self-assessment + log-likelihood

Coverage is measured per corpus: share of the *cleaned* rows (the rows the
models are actually fitted on) that carry a non-null value for the group.

Outputs
    reports/model_feature_table.md
    reports/model_feature_table.csv

Usage (from repo root):
    python tools/model_feature_table.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
os.chdir(ROOT / "runs" / "thinking_on_20261106")     # model modules use rel paths

import model_length as M                              # noqa: E402
import model_length_v2 as V                           # noqa: E402
import model_length_v7 as W7                          # noqa: E402
import model_length_v8 as W8                          # noqa: E402
from measure_noise_floor import resolve_jsonl         # noqa: E402

CORPORA = {
    "D1": "runs/thinking_on_20261106",
    "D2": "runs/mimo_v2_6_flash",
    "D3": "runs/qwen36_35b_main",
}

# --- partition M.NUM_COLS into readable subgroups (asserted below) ----------
NUM_SIZE = ["input_len_target", "input_chars", "input_words", "log_input_chars",
            "prompt_tokens", "log_prompt_tokens", "prompt_chars", "user_chars",
            "system_chars", "chars_per_token", "system_ratio", "n_tool_defs"]
NUM_CONTENT = ["zh_char_ratio", "n_digits", "digits_per_1k", "n_newlines",
               "newlines_per_1k", "n_questions", "mean_line_len",
               "unique_word_ratio", "has_code_fence", "has_table",
               "has_numbered_list"]
NUM_GEN = ["fewshot_k", "temperature", "top_p", "presence_penalty"]
assert sorted(NUM_SIZE + NUM_CONTENT + NUM_GEN) == sorted(M.NUM_COLS), \
    "NUM_* subgroups must partition model_length.NUM_COLS"

DESC = {
    # A. design knobs
    "task_type": "Task family from the prompt design (13 types in D1/D2, 20 bench tasks in D3)",
    "domain": "Output medium the prompt asks for (code / prose / math / list / table / ...)",
    "language": "Prompt language (en / zh / mixed)",
    "length_bucket": "Target length class the prompt was built for (tiny -> very_long)",
    "instruction_style": "How the request is phrased (imperative / question / implicit)",
    "constraint": "Output constraint (none / brief / detailed / json_schema / count_items / word_limit)",
    "thinking": "Whether the run had thinking enabled (main source of the bimodal length)",
    "system_style": "System-prompt variant in the design",
    "tools": "Whether tool schemas were placed in the prompt (decides if a tool-call turn can happen)",
    "goose_mode": "Goose run mode",
    # B1. input size
    "input_len_target": "Requested input size when the prompt was generated (0 = not applicable)",
    "input_chars": "Characters in the user prompt",
    "input_words": "English word tokens in the user prompt",
    "log_input_chars": "log1p(input_chars), compresses the long tail",
    "prompt_tokens": "Tokenised prompt length measured by the proxy (system + tools + user)",
    "log_prompt_tokens": "log1p(prompt_tokens)",
    "prompt_chars": "system_chars + user_chars",
    "user_chars": "Characters in the user message",
    "system_chars": "Characters in the system message (a proxy for tool-schema size)",
    "chars_per_token": "user_chars / prompt_tokens, proxy for en/zh mix",
    "system_ratio": "system_chars / prompt_chars, how much of the prompt is instruction",
    "n_tool_defs": "Number of tool definitions in the request",
    # B2. content signals
    "zh_char_ratio": "Share of CJK characters",
    "n_digits": "Count of digit characters",
    "digits_per_1k": "Digit density per 1k characters",
    "n_newlines": "Count of newlines",
    "newlines_per_1k": "Newline density per 1k characters",
    "n_questions": "Count of '?' and full-width question marks",
    "mean_line_len": "Mean line length in characters",
    "unique_word_ratio": "Type/token ratio of the prompt",
    "has_code_fence": "Contains a ``` fenced block",
    "has_table": "Contains a Markdown table (>= 6 pipes)",
    "has_numbered_list": "Contains a numbered list",
    # B3. generation settings
    "fewshot_k": "Number of few-shot examples",
    "temperature": "Sampling temperature",
    "top_p": "Nucleus-sampling threshold",
    "presence_penalty": "Presence penalty",
    # C. v2 structural
    "x_n_lines": "Line count",
    "x_code_lines": "Lines inside fenced code blocks",
    "x_n_bullets": "Count of bullet items",
    "x_n_sentences": "Count of sentence-final punctuation",
    "x_n_commas": "Comma count (ASCII + full-width)",
    "x_n_colons": "Colon count (ASCII + full-width)",
    "x_max_line_len": "Longest line length",
    "x_n_upper": "Count of upper-case characters",
    "x_has_example": "Contains 'Example input' / 'Example output'",
    "x_has_now": "Contains a 'Now handle ...' continuation instruction",
    "x_n_expr": "Count of inline arithmetic expressions",
    # D. v7 probe
    "p_tool_rate": "Share of 16-token probes whose prefix contains <tool_call>",
    "p_skip_rate": "Share of probes that emit an empty <think></think> block",
    "p_think_rate": "Share of probes that start a real reasoning trace",
    "p_direct_rate": "Share of probes that answer directly without thinking",
    "p_tokens_to_close": "Mean token position where </think> closes",
    # E1. difficulty distribution
    "d_ev": "Expected difficulty SUM(k*p_k) on the 1-5 scale",
    "d_entropy": "Entropy of the 1-5 distribution (how undecided the model is)",
    "d_margin": "Probability gap between the top-1 and top-2 rating",
    "d_top": "argmax difficulty rating",
    "d_mass": "Probability mass landing on digits 1-5 (format-validity check)",
    "d_n_found": "How many digit tokens appear in the top-20",
    "d_p1": "P(rating = 1, trivial)",
    "d_p2": "P(rating = 2)",
    "d_p3": "P(rating = 3)",
    "d_p4": "P(rating = 4)",
    "d_p5": "P(rating = 5, very hard)",
    # E2. rating consistency
    "d_free_mean": "Mean of the digit ratings parsed from 3 short samples",
    "d_free_std": "Standard deviation of those ratings",
    "d_free_agree": "Share of the 3 samples matching the mode",
    "d_free_parse": "Share of the 3 samples that parsed as a digit",
    # E3. self-rated length
    "dl_ev": "Expected answer-length bucket on the 1-5 scale",
    "dl_ev_log": "Bucket expectation mapped to log(tokens)",
    "dl_ev_tok": "Bucket expectation mapped back to tokens (geometric mean)",
    "dl_mass": "Probability mass on the five length buckets",
    "dl_top": "argmax length bucket",
    "dl_p1": "P(answer < 50 tokens)",
    "dl_p2": "P(50-200 tokens)",
    "dl_p3": "P(200-500 tokens)",
    "dl_p4": "P(500-1500 tokens)",
    "dl_p5": "P(answer > 1500 tokens)",
    # F. log-likelihood
    "lp_mean": "Mean per-token log-probability of the prompt under the model",
    "lp_p10": "10th percentile of per-token log-probability",
    "lp_min": "Minimum per-token log-probability",
    "lp_std": "Standard deviation of per-token log-probability",
    "lp_frac_lt1": "Share of tokens with log-prob < -1",
    "lp_frac_lt3": "Share of tokens with log-prob < -3",
    "lp_worst10_mean": "Mean log-probability of the 10 worst tokens",
    "lp_ppl": "Prompt perplexity exp(-mean log-prob)",
    "se_tokens": "Tokens the self-estimate probe generated",
}

GROUPS = [
    ("A. Design knobs (categorical, one-hot)", M.CAT_COLS, "design"),
    ("B1. Input size and shape", NUM_SIZE, "design"),
    ("B2. Content signals", NUM_CONTENT, "design"),
    ("B3. Generation settings", NUM_GEN, "design"),
    ("C. Structural text signals (v2, `x_*`)", V.EXTRA, "design"),
    ("D. Sampled-probe branch signals (v7, `p_*`)", W7.PROBE_COLS, "probe"),
    ("E1. Self-rated difficulty distribution (v8, `d_*`)", W8.RATE_COLS, "diff"),
    ("E2. Self-rated difficulty consistency (v8, `d_free_*`)", W8.FREE_COLS, "diff"),
    ("E3. Self-rated answer length (v8, `dl_*`)", W8.LEN_COLS, "diff"),
    ("F. Prompt log-likelihood (v3, optional in v8, `lp_*`)", W8.LP_COLS, "lp"),
]

SOURCES = {
    "probe": ("probe_features.jsonl", W7.PROBE_COLS),
    # `dl_*` length self-estimates live in the same file as the `d_*` ratings
    "diff": ("difficulty_features.jsonl", W8.DIFF_COLS + W8.LEN_COLS),
    "lp": ("prompt_features.jsonl", W8.LP_COLS),
}


# --------------------------------------------------------------------------- #
def clean_ids(run_rel: str) -> tuple[set, int]:
    """run_ids kept by the cleaning pipeline for one corpus."""
    run_dir = ROOT / run_rel
    design = resolve_jsonl(str(run_dir / "data" / "prompts.jsonl"))
    previous = Path.cwd()
    os.chdir(run_dir)
    try:
        df, _ = M.build_dataset(design_path=design)
    finally:
        os.chdir(previous)
    return set(df["run_id"]), len(df)


def group_coverage(run_rel: str, ids: set, kind: str) -> dict[str, float]:
    """Per-feature coverage: share of cleaned rows with a non-null value."""
    if kind == "design":
        return {}
    fname, cols = SOURCES[kind]
    path = ROOT / run_rel / "data" / fname
    if not path.exists() or not ids:
        return {c: 0.0 for c in cols}
    hit, seen = {c: 0 for c in cols}, set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = rec.get("run_id") or rec.get("id")
            if rid not in ids or rid in seen:
                continue
            seen.add(rid)
            for c in cols:
                v = rec.get(c)
                if v is None:
                    continue
                if isinstance(v, float) and np.isnan(v):
                    continue
                hit[c] += 1
    return {c: 100.0 * hit[c] / len(ids) for c in cols}


def md_table(df: pd.DataFrame, cols: list[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    ids, n_rows = {}, {}
    for key, rel in CORPORA.items():
        ids[key], n_rows[key] = clean_ids(rel)
        print(f"{key}: {n_rows[key]:,} cleaned rows", flush=True)

    rows = []
    for title, cols, kind in GROUPS:
        cov = {k: group_coverage(CORPORA[k], ids[k], kind) for k in CORPORA}
        default = 100.0 if kind == "design" else 0.0
        for c in cols:
            rows.append({
                "group": title,
                "feature": f"`{c}`",
                "type": "categorical" if c in M.CAT_COLS else "numeric",
                **{f"{k} %": round(cov[k].get(c, default), 1) for k in CORPORA},
            })
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "reports" / "model_feature_table.csv", index=False)

    # ---- model input sets --------------------------------------------------
    base = M.CAT_COLS + V.NUM_V2
    staged = [
        ("v1 / v2 baseline", base,
         "A + B1 + B2 + B3 + C"),
        ("v6 (gated)", base + ["P(y < 100) classifier output"],
         "same features, plus a two-class gate"),
        ("v7 (probe)", base + W7.PROBE_COLS, "+ D"),
        ("v8 (final)", base + W7.PROBE_COLS + W8.DIFF_COLS + W8.LEN_COLS,
         "+ D + E1 + E2 + E3"),
        ("v8 + log-likelihood", base + W7.PROBE_COLS + W8.DIFF_COLS
         + W8.LEN_COLS + W8.LP_COLS, "+ D + E + F"),
        ("+ text branch (optional)", None,
         "TF-IDF word 1-2gram (40k) + char_wb 2-4gram (40k) -> TruncatedSVD(128)"),
    ]
    stage_rows = []
    for name, cols, groups in staged:
        stage_rows.append({
            "model": name,
            "n input features": len(cols) if cols else "48 + 128",
            "groups": groups,
        })
    stages = pd.DataFrame(stage_rows)

    excluded = sorted(M.EXCLUDED)
    excl = pd.DataFrame({
        "excluded column": [f"`{c}`" for c in excluded],
        "why": [EXCLUDED_WHY.get(c, "post-hoc / identifier / raw text") for c in excluded],
    })

    # ---- write markdown ---------------------------------------------------
    lines = ["# Feature table — output-length prediction models", ""]
    lines += [
        "Every column below is read from the prompt *before* the measured "
        "generation starts, so none of them leaks the target. Column lists are "
        "imported from the model modules (`model_length`, `model_length_v2`, "
        "`model_length_v7`, `model_length_v8`), so this table cannot drift from "
        "the code.",
        "",
        "`D1 %`, `D2 %`, `D3 %` = share of that corpus's cleaned rows with a "
        f"non-null value for the group (cleaned n: D1 {n_rows['D1']:,}, "
        f"D2 {n_rows['D2']:,}, D3 {n_rows['D3']:,}).",
        "",
        "## 1. What each model version consumes",
        "",
        md_table(stages, ["model", "n input features", "groups"]),
        "",
        "The target is always `log1p(y)` with `y` = generated tokens excluding "
        "the prompt, fitted as a conditional median (HistGradientBoosting, "
        "`loss=quantile, quantile=0.5`).",
        "",
        "## 2. Feature groups",
        "",
    ]
    for title, cols, _kind in GROUPS:
        sub = table[table["group"] == title]
        lines += [f"### {title} — {len(cols)} features", ""]
        sub = sub.assign(description=[DESC.get(c.strip("`"), "") for c in sub["feature"]])
        lines += [md_table(sub, ["feature", "type", "description",
                                 "D1 %", "D2 %", "D3 %"]), ""]

    lines += [
        "## 3. Deliberately excluded columns",
        "",
        "These are present in the raw frames but never enter the model:",
        "",
        md_table(excl, ["excluded column", "why"]),
        "",
        "`max_tokens` is excluded because it is a mechanical cap, not a "
        "property of the task — including it would let the model learn the "
        "harness configuration instead of the prompt.",
        "",
        "## 4. Reproduce",
        "",
        "```bash",
        "python tools/model_feature_table.py        # feature inventory",
        "python tools/visualize_feature_table.py    # figures + HTML table",
        "```",
        "",
        "## 5. Visual versions",
        "",
        "![feature matrix](figs_features/feature_matrix.png)",
        "",
        "![feature coverage](figs_features/feature_coverage.png)",
        "",
        "![feature groups at a glance](figs_features/feature_table_overview.png)",
        "",
        "Colour-coded HTML version: [`model_feature_table.html`](model_feature_table.html).",
        "",
    ]
    (ROOT / "reports" / "model_feature_table.md").write_text(
        "\n".join(lines), encoding="utf-8")
    print(f"wrote reports/model_feature_table.md ({len(table)} feature rows)")


EXCLUDED_WHY = {
    "max_tokens": "mechanical cap set by the harness, not a task property",
    "run_id": "row identifier",
    "id": "row identifier",
    "y": "the target",
    "log_y": "the target, transformed",
    "out_len": "the target before de-censoring",
    "completion_tokens": "the target as reported by the API",
    "finish_reason": "post-hoc, reveals truncation",
    "truncated": "post-hoc, reveals truncation",
    "censored_final": "post-hoc, reveals truncation",
    "response_text": "post-hoc, the generated answer itself",
    "latency": "post-hoc, measured during generation",
    "wall_s": "post-hoc, measured during generation",
    "ok": "run status",
    "error": "run status",
    "n_messages": "post-hoc, agent loop shape",
    "request_messages_chars": "post-hoc request bookkeeping",
    "t_request": "timestamp",
    "rendered_messages": "raw request payload, not a derived feature",
    "request_params": "raw request payload, not a derived feature",
    "prompt": "raw text; only used through the derived `x_*` and TF-IDF features",
    "n_tool_defs": "kept in NUM_COLS; listed here only for scripts that drop it",
}


if __name__ == "__main__":
    main()
