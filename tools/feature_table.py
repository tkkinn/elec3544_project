#!/usr/bin/env python3
"""The exact feature set of the v2 model, as a printable table.

48 raw fields (10 categorical + 38 numeric) are what the model is given. One-hot
encoding expands the categoricals, so the matrix the learner actually sees is
83 columns on the goose corpora (D1/D2) and 69 on the bench-eval corpus (D3),
whose category set is coarser after `OneHotEncoder(min_frequency=10)` merges
rare levels.

Everything is read from `model_length.CAT_COLS`, `model_length.NUM_COLS`,
`model_length_v2.EXTRA` and the fitted preprocessor, so the table cannot drift
from the code.

Outputs
    reports/feature_table.csv
    reports/feature_table.md
    reports/figs_three_model/03_feature_table.png

Usage
    python tools/feature_table.py
    python tools/feature_table.py --run-dir runs/qwen36_35b_main
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

OUT_CSV = ROOT / "reports" / "feature_table.csv"
OUT_MD = ROOT / "reports" / "feature_table.md"
OUT_PNG = ROOT / "reports" / "figs_three_model" / "03_feature_table.png"

GROUP = {
    "task_type": "Design / task metadata", "domain": "Design / task metadata",
    "language": "Design / task metadata", "length_bucket": "Design / task metadata",
    "instruction_style": "Design / task metadata",
    "constraint": "Design / task metadata", "thinking": "Design / task metadata",
    "system_style": "Design / task metadata", "tools": "Design / task metadata",
    "goose_mode": "Design / task metadata",
    "input_len_target": "Prompt size and shape", "input_chars": "Prompt size and shape",
    "input_words": "Prompt size and shape", "log_input_chars": "Prompt size and shape",
    "prompt_tokens": "Prompt size and shape", "log_prompt_tokens": "Prompt size and shape",
    "prompt_chars": "Prompt size and shape", "user_chars": "Prompt size and shape",
    "system_chars": "Prompt size and shape", "chars_per_token": "Prompt size and shape",
    "system_ratio": "Prompt size and shape",
    "n_tool_defs": "Request configuration", "fewshot_k": "Request configuration",
    "temperature": "Request configuration", "top_p": "Request configuration",
    "presence_penalty": "Request configuration",
    "zh_char_ratio": "Lexical and script", "n_digits": "Lexical and script",
    "digits_per_1k": "Lexical and script", "n_newlines": "Lexical and script",
    "newlines_per_1k": "Lexical and script", "n_questions": "Lexical and script",
    "mean_line_len": "Lexical and script", "unique_word_ratio": "Lexical and script",
    "has_code_fence": "Lexical and script", "has_table": "Lexical and script",
    "has_numbered_list": "Lexical and script",
    "x_n_lines": "Content structure (v2)", "x_code_lines": "Content structure (v2)",
    "x_n_bullets": "Content structure (v2)", "x_n_sentences": "Content structure (v2)",
    "x_n_commas": "Content structure (v2)", "x_n_colons": "Content structure (v2)",
    "x_max_line_len": "Content structure (v2)", "x_n_upper": "Content structure (v2)",
    "x_has_example": "Content structure (v2)", "x_has_now": "Content structure (v2)",
    "x_n_expr": "Content structure (v2)",
}

DESC = {
    "task_type": "synthetic task family (13 levels)",
    "domain": "content domain of the input (7)",
    "language": "en / zh / mixed",
    "length_bucket": "requested input-length bucket (5)",
    "instruction_style": "imperative / question / implicit",
    "constraint": "output constraint: word limit, JSON schema, count items…",
    "thinking": "thinking mode on / off",
    "system_style": "system-prompt flavour: default / short / long",
    "tools": "tool availability on / off",
    "goose_mode": "agent mode: auto / chat",
    "input_len_target": "generator's target input length",
    "input_chars": "prompt characters",
    "input_words": "prompt words",
    "log_input_chars": "log(1 + prompt characters)",
    "prompt_tokens": "tokenizer length of the prompt",
    "log_prompt_tokens": "log(1 + prompt tokens)",
    "prompt_chars": "system + user characters",
    "user_chars": "user-message characters",
    "system_chars": "system-prompt characters",
    "chars_per_token": "tokenizer density of the user text",
    "system_ratio": "system share of the whole prompt",
    "n_tool_defs": "number of declared tool schemas",
    "fewshot_k": "number of few-shot examples",
    "temperature": "sampling temperature",
    "top_p": "nucleus sampling threshold",
    "presence_penalty": "presence penalty",
    "zh_char_ratio": "share of CJK characters",
    "n_digits": "digit count",
    "digits_per_1k": "digits per 1,000 characters",
    "n_newlines": "newline count",
    "newlines_per_1k": "newlines per 1,000 characters",
    "n_questions": "question marks",
    "mean_line_len": "mean line length",
    "unique_word_ratio": "type–token ratio of the prompt",
    "has_code_fence": "contains a fenced code block",
    "has_table": "contains a markdown table",
    "has_numbered_list": "contains a numbered list",
    "x_n_lines": "line count",
    "x_code_lines": "lines inside code fences",
    "x_n_bullets": "bullet items",
    "x_n_sentences": "sentence count",
    "x_n_commas": "comma count",
    "x_n_colons": "colon count",
    "x_max_line_len": "length of the longest line",
    "x_n_upper": "upper-case letters",
    "x_has_example": "contains an 'Example input' template",
    "x_has_now": "contains a temporal marker ('now')",
    "x_n_expr": "arithmetic expressions",
}


def collect(run_rel: str):
    from measure_noise_floor import resolve_jsonl
    import model_length as M
    import model_length_v2 as V

    run_dir = ROOT / run_rel
    design = resolve_jsonl(str(run_dir / "data" / "prompts.jsonl"))
    previous = os.getcwd()
    os.chdir(run_dir)
    try:
        df, _ = M.build_dataset(design_path=design)
    finally:
        os.chdir(previous)
    df = pd.concat([df.reset_index(drop=True),
                    pd.DataFrame([V.extra_feats(p) for p in df["prompt"]]).astype(float)],
                   axis=1)
    X = df[M.CAT_COLS + V.NUM_V2]
    pre = V.build_pre(V.NUM_V2, False).fit(X)
    encoded = list(pre.get_feature_names_out())

    rows = []
    for i, field in enumerate(M.CAT_COLS + V.NUM_V2, start=1):
        if field in M.CAT_COLS:
            width = sum(1 for e in encoded if e == field or e.startswith(field + "_"))
            kind = "one-hot"
        else:
            width = sum(1 for e in encoded if e == field)
            kind = "numeric"
        rows.append({"n": i, "field": field, "group": GROUP.get(field, "?"),
                     "encoded_as": kind, "cols": width,
                     "description": DESC.get(field, "")})
    table = pd.DataFrame(rows)
    return table, len(df), len(encoded)


def draw(table: pd.DataFrame, n_rows: int, n_cols: int, run_rel: str) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 170,
                         "figure.dpi": 170})
    per_block = (len(table) + 1) // 2
    blocks = [table.iloc[:per_block], table.iloc[per_block:]]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 0.34 * per_block + 1.9))
    for ax, block in zip(axes, blocks):
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.95, per_block + 0.62)
        for k, (_, r) in enumerate(block.iterrows()):
            y = per_block - 1 - k
            ax.add_patch(Rectangle((0.0, y - 0.5), 1.0, 1.0,
                                   facecolor="#f7f9fc" if k % 2 else "#eef2f8",
                                   edgecolor="none"))
            ax.text(0.005, y, f"{r['n']:>2}", fontsize=7.2, color="#8b9bb0",
                    va="center", ha="left")
            ax.text(0.045, y + 0.16, r["field"], fontsize=7.6, va="center",
                    color="#17365d", family="DejaVu Sans Mono")
            ax.text(0.045, y - 0.24, r["description"], fontsize=6.2,
                    va="center", color="#5a6b7f")
            right = (f"one-hot → {r['cols']}" if r["encoded_as"] == "one-hot"
                     else "1")
            ax.text(0.995, y, right, fontsize=6.4, va="center", ha="right",
                    color="#718096")
        ax.text(0.045, per_block + 0.42, "field · description", fontsize=7.2,
                fontweight="bold", color="#17365d", va="center")
        ax.text(0.995, per_block + 0.42, "columns", fontsize=7.2,
                fontweight="bold", color="#17365d", ha="right", va="center")
        ax.plot([0, 1], [per_block + 0.18, per_block + 0.18], color="#cbd5e0",
                lw=0.9)
        ax.text(0, -0.62,
                f"v2 feature set · {len(table)} raw fields → {n_cols} encoded "
                f"columns on {run_rel} ({n_rows:,} runs)",
                fontsize=7.4, color="#526579", va="center")

    fig.suptitle("Features given to the v2 predictor", x=0.012, ha="left",
                 fontsize=12, fontweight="bold", color="#17365d", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"-> {OUT_PNG}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/thinking_on_20261106")
    args = ap.parse_args()

    table, n_rows, n_cols = collect(args.run_dir)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_CSV, index=False)

    md = [f"# The feature set of the v2 predictor ({len(table)} raw fields)", "",
          f"Generated by `tools/feature_table.py` from `model_length.CAT_COLS`, "
          f"`NUM_COLS` and `model_length_v2.EXTRA` on {n_rows:,} cleaned runs "
          f"({args.run_dir}). One-hot encoding expands the categorical fields, so "
          f"the matrix the learner sees has **{n_cols} columns** here; the "
          f"bench-eval corpus (D3) yields 69 because "
          f"`OneHotEncoder(min_frequency=10)` merges rarer levels there.", "",
          table[["n", "field", "group", "encoded_as", "cols", "description"]]
          .to_markdown(index=False), ""]
    OUT_MD.write_text("\n".join(md), encoding="utf-8")

    draw(table, n_rows, n_cols, args.run_dir)
    print(f"{len(table)} raw fields -> {n_cols} encoded columns")
    print(f"-> {OUT_CSV}\n-> {OUT_MD}")


if __name__ == "__main__":
    main()
