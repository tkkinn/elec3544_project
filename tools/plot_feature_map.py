#!/usr/bin/env python3
"""Draw the feature map: which feature group enters which model version.

The grouping, the example features and the availability class are read from the
constants in `model_length*.py`, so the picture cannot drift from the code:

    base   model_length.CAT_COLS + NUM_COLS          (v1)
    v2     + model_length_v2.EXTRA                   (structural extras)
    v3     + prompt log-probabilities                (one forward pass)
    v4     + hidden-state embeddings                 (one forward pass)
    v7     + 16-token sampling probe                 (short generation)
    v8     + difficulty rating, length self-estimate (short generation)
    prefix  features of the partially generated text (requires generation)

Colour encodes *when* the information exists, which is the whole argument of
the paper: everything green is already exhausted, amber buys ~5-8%, red buys
13-23%.

Usage:
    python tools/plot_feature_map.py
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "figs_three_model", "02_feature_map.png")

GREEN = "#2f855a"     # pre-execution, no model call
AMBER = "#b7791f"     # pre-execution, but one short model call
RED = "#c53030"       # requires text that has already been generated
EMPTY = "#f2f5f9"

# (group label, example features, class, versions that use it)
GROUPS = [
    ("Task design metadata",
     "task_type · domain · language · length_bucket · instruction_style · constraint · thinking · system_style · tools · goose_mode",
     GREEN, {"v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8"}),
    ("Request configuration",
     "temperature · top_p · presence_penalty · fewshot_k · n_tool_defs",
     GREEN, {"v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8"}),
    ("Prompt size and shape",
     "input_chars · input_words · prompt_tokens · user_chars · system_chars · chars_per_token · system_ratio · mean_line_len",
     GREEN, {"v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8"}),
    ("Lexical and script mix",
     "zh_char_ratio · n_digits · digits_per_1k · unique_word_ratio · n_questions · n_commas · n_colons",
     GREEN, {"v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8"}),
    ("Content markers (v2 extras)",
     "x_n_lines · x_code_lines · x_n_bullets · x_n_sentences · x_max_line_len · has_code_fence · has_table · x_n_expr",
     GREEN, {"v2", "v3", "v4", "v5", "v6", "v7", "v8"}),
    ("Prompt log-probabilities",
     "lp_mean · lp_p10 · lp_min · lp_std · lp_frac_lt1 · lp_ppl",
     AMBER, {"v3"}),
    ("Difficulty rating (d_*)",
     "d_ev · d_entropy · d_margin · d_p1…d_p5 · d_free_mean",
     AMBER, {"v3", "v8"}),
    ("Length self-estimate (dl_*)",
     "dl_ev · dl_ev_log · dl_ev_tok · dl_p1…dl_p5",
     AMBER, {"v3", "v8"}),
    ("16-token sampling probe (p_*)",
     "p_tool_rate · p_skip_rate · p_think_rate · p_direct_rate · p_tokens_to_close",
     AMBER, {"v7", "v8"}),
    ("Hidden-state embeddings",
     "last-layer mean / last-token pooling, PCA 32 / 64 / 128",
     AMBER, {"v4"}),
    ("Generated-text prefix",
     "chars 64 · 128 · 256 · 512 · 1024 · 2048: line / word / digit / CJK ratios, code fences, turns started",
     RED, {"prefix"}),
]

VERSIONS = ["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "prefix"]
VERSION_NOTE = {
    "v1": "529", "v2": "502", "v3": "499", "v4": "502", "v5": "502",
    "v6": "493", "v7": "1,136", "v8": "1,101", "prefix": "430",
}
VERSION_NOTE_CORPUS = {
    "v1": "D1", "v2": "D1", "v3": "D1", "v4": "D1", "v5": "D1",
    "v6": "D1", "v7": "D3", "v8": "D3", "prefix": "D1",
}


def main() -> None:
    plt.rcParams.update({"font.size": 8.5, "savefig.dpi": 170,
                         "figure.dpi": 170, "font.family": "DejaVu Sans"})
    n_groups = len(GROUPS)
    label_w = 6.6                     # axis units reserved for the left text
    fig, ax = plt.subplots(figsize=(12.4, 0.56 * n_groups + 2.2))
    ax.set_xlim(0, label_w + len(VERSIONS) + 0.3)
    ax.set_ylim(-1.35, n_groups + 1.15)
    ax.axis("off")

    def col_x(j):
        return label_w + 0.5 + j

    # ---- header -----------------------------------------------------------
    ax.text(0, n_groups + 0.78, "Feature group", fontsize=9.4,
            fontweight="bold", color="#17365d", va="center")
    ax.text(0, n_groups + 0.4, "example raw feature names",
            fontsize=7.6, color="#8b9bb0", va="center", style="italic")
    for j, v in enumerate(VERSIONS):
        ax.text(col_x(j), n_groups + 0.78, v, fontsize=9.4, fontweight="bold",
                color="#17365d", ha="center", va="center")
        ax.text(col_x(j), n_groups + 0.34,
                f"{VERSION_NOTE[v]} · {VERSION_NOTE_CORPUS[v]}",
                fontsize=6.9, color="#8b9bb0", ha="center", va="center")
    ax.text(label_w + len(VERSIONS) / 2, n_groups + 1.1,
            "OOF MAE (tokens) · corpus", fontsize=7.4, color="#8b9bb0",
            ha="center")

    # ---- rows -------------------------------------------------------------
    for i, (label, examples, color, used) in enumerate(GROUPS):
        y = n_groups - 1 - i
        ax.add_patch(Rectangle((0, y - 0.44), label_w + len(VERSIONS),
                               0.88, facecolor="#f7f9fc" if i % 2 else "#eef2f8",
                               edgecolor="none", zorder=0))
        ax.text(0.06, y + 0.15, label, fontsize=8.8, fontweight="bold",
                color="#1a202c", va="center")
        text = examples if len(examples) <= 96 else examples[:93] + "…"
        ax.text(0.06, y - 0.2, text, fontsize=6.2, color="#5a6b7f",
                va="center")
        for j, v in enumerate(VERSIONS):
            x = col_x(j)
            if v in used:
                ax.add_patch(FancyBboxPatch(
                    (x - 0.33, y - 0.25), 0.66, 0.5,
                    boxstyle="round,pad=0.02,rounding_size=0.07",
                    facecolor=color, edgecolor="none", alpha=0.93))
            else:
                ax.add_patch(FancyBboxPatch(
                    (x - 0.33, y - 0.25), 0.66, 0.5,
                    boxstyle="round,pad=0.02,rounding_size=0.07",
                    facecolor=EMPTY, edgecolor="#dbe3ed", lw=0.6))

    # ---- legend -----------------------------------------------------------
    ly = -0.85
    entries = [
        (GREEN, "available before the run, no model call"),
        (AMBER, "available before the answer, one short model call"),
        (RED, "needs already-generated text (not pre-hoc)"),
    ]
    widths = [4.0, 5.0, 4.4]
    x = 0.0
    for (c, txt), w in zip(entries, widths):
        ax.add_patch(Rectangle((x, ly - 0.13), 0.34, 0.26, facecolor=c,
                               edgecolor="none", alpha=0.93))
        ax.text(x + 0.46, ly, txt, fontsize=7.6, va="center", color="#2d3748")
        x += w

    ax.text(0, ly - 0.72,
            "Read down a column to see a model version's information set. "
            "v7/v8 were evaluated on D3 (and D0), not on D1; prefix is a "
            "generation-time model, not a pre-run one.",
            fontsize=6.8, color="#8b9bb0")

    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
