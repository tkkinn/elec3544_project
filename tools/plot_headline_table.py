#!/usr/bin/env python3
"""Render the headline-accuracy table (Table 4.1) as a standalone PNG.

Same visual language as `plot_method_inventory.py`: navy header, alternating
row shading, the v8 block in the accent green, and the caveats printed under
the table rather than hidden in the caption.

Values
    v8 rows : recomputed by `tools/v8_headline_metrics.py` (same frame,
              columns, model and five-fold seed as `model_length_v8.py`)
    v2 rows : `tools/three_model_comparison.py`

D2 deliberately has no v8 row: the corpus has 0% coverage on both the
sampling probe and the self-assessed difficulty / graded-length fields that
v8 consumes, so a v8 number cannot be measured there. The 826 tokens quoted
in the text is a projection and is not in this table.

Usage
    python tools/plot_headline_table.py               # the real table
    python tools/plot_headline_table.py --simulated   # + fixture D2 v8 row

The `--simulated` render adds the synthetic D2 v8 row produced by
`tools/make_simulated_v8_features.py` so the plotting path can be exercised
on a complete table. It writes a DIFFERENT file, in a different colour, under
a SIMULATED TEST TABLE watermark, and must never be pasted into the report.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "figs_three_model", "05_headline_accuracy.png")
OUT_TEST = os.path.join(ROOT, "reports", "figs_three_model",
                        "05b_headline_accuracy_TEST.png")
SIM_JSON = os.path.join(ROOT, "reports", "d2_v8_SIMULATED.json")

NAVY = "#17365d"
MUTED = "#718096"
BEST = "#2f855a"
AMBER = "#b7791f"

COLUMNS = ["method", "corpus", "n", "y median", "MAE", "MedAE", "logMAE",
           "±2×", "R²(log)", "ρ", "MedAPE"]
WIDTHS = [0.068, 0.118, 0.072, 0.088, 0.088, 0.088, 0.088, 0.082, 0.090,
          0.066, 0.090]
CENTERED = set(COLUMNS[2:])

# (method, corpus, n, y median, MAE, MedAE, logMAE, ±2×, R²(log), ρ, MedAPE,
#  style) where style is one of "v8", "v2", "sim"
ROWS = [
    ("v8", "D1 Qwen-1.7B", "5,260", "675", "473.0", "247.5", "0.551",
     "76.9%", "0.463", "0.669", "33.0%", "v8"),
    ("v8", "D3 Qwen-35B", "5,442", "1,221", "1,102.2", "377.7", "0.437",
     "80.0%", "0.673", "0.808", "33.8%", "v8"),
    ("v2", "D1 Qwen-1.7B", "5,260", "675", "502.5", "276.7", "0.639",
     "71.5%", "0.342", "0.627", "38.3%", "v2"),
    ("v2", "D2 MiMo", "5,370", "848", "885.4", "330.4", "0.542",
     "70.7%", "0.582", "0.764", "39.7%", "v2"),
    ("v2", "D3 Qwen-35B", "5,442", "1,221", "1,166.6", "436.8", "0.501",
     "74.9%", "0.576", "0.743", "37.9%", "v2"),
]

NOTES = [
    "Generators: D1 = Qwen3-1.7B (all-thinking), D2 = MiMo-V2.6-Flash, "
    "D3 = Qwen3.6-35B-A3B. Bold green marks the v8 block, the better method "
    "on both corpora where it exists.",
    "D2 has no v8 row. v8 consumes a 16-token sampling probe and "
    "model-judged difficulty / graded-length self-estimates; D2 has 0% "
    "coverage on both, so no v8 number can be measured for that corpus. The "
    "826 tokens quoted in the discussion is a labelled projection, not a "
    "measurement, and is not part of this table.",
    "The D3 v8 row is the local re-run; the project's main-branch pipeline "
    "reports 1,100.9 for the same configuration, a 0.1% gap attributable to "
    "the scikit-learn build (Section 4.6).",
    "A synthetic fixture (tools/make_simulated_v8_features.py, seed 42) "
    "exercises the D2 v8 code path end to end. It produces no number in this "
    "table, in any other table, or in any figure of this report.",
]


def sim_row() -> tuple[str, ...]:
    """The fixture's D2 v8 row, read from the JSON the fixture wrote."""
    if not os.path.exists(SIM_JSON):
        raise SystemExit(f"missing {SIM_JSON}; run "
                         "tools/make_simulated_v8_features.py first")
    with open(SIM_JSON, encoding="utf-8") as fh:
        m = json.load(fh)["metrics"]
    return ("v8†", "D2 MiMo", "5,370", "848", f"{m['MAE']:.1f}",
            f"{m['MedAE']:.1f}", f"{m['logMAE']:.3f}",
            f"{m['within_2x'] * 100:.1f}%", f"{m['R2_log']:.3f}",
            f"{m['Spearman']:.3f}", f"{m['median_ape'] * 100:.1f}%", "sim")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulated", action="store_true",
                    help="add the fixture's D2 v8 row and render a TEST table")
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 180,
                         "savefig.dpi": 180})

    rows = list(ROWS)
    notes = list(NOTES)
    out = OUT
    if args.simulated:
        rows.insert(2, sim_row())          # keep the v8 block contiguous
        out = OUT_TEST
        notes = [
            "† SIMULATED ROW. This D2 v8 line was produced by synthetic "
            "features from tools/make_simulated_v8_features.py (seed 42), not "
            "by measuring MiMo. It exists only to exercise the plotting and "
            "table code on a complete six-row frame, and it must never be "
            "quoted, pasted into the report, or treated as a result.",
            *notes[:2],
            "Real D2 v8 remains unmeasured: the 826 tokens quoted in the "
            "discussion is a projection from the rule in Table 4.3, and the "
            "real table (05_headline_accuracy.png) carries no D2 v8 row.",
        ]

    n = len(rows)
    fig, ax = plt.subplots(figsize=(13.2, 0.46 * n + 3.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.95 - 0.62 * len(notes), n + 0.1)
    ax.axis("off")

    if args.simulated:
        fig.text(0.5, 0.3, "SIMULATED TEST TABLE — NOT A RESULT",
                 fontsize=34, color="#d69e2e", alpha=0.16, rotation=16,
                 ha="center", va="center", fontweight="bold")

    x = 0.0
    for name, w in zip(COLUMNS, WIDTHS):
        if name in CENTERED:
            ax.text(x + w / 2, n - 0.15, name, fontsize=9, fontweight="bold",
                    color=NAVY, ha="center", va="center")
        else:
            ax.text(x + 0.006, n - 0.15, name, fontsize=9, fontweight="bold",
                    color=NAVY, ha="left", va="center")
        x += w
    ax.plot([0, 1], [n - 0.42, n - 0.42], color="#cbd5e0", lw=1.0)

    for i, row in enumerate(rows):
        y = n - 1 - i
        style = row[-1]
        if style == "v8":
            face, ink, weight, italic = "#f0f7f2", BEST, "bold", "normal"
        elif style == "sim":
            face, ink, weight, italic = "#fff8e6", AMBER, "bold", "italic"
        else:
            face = "#ffffff" if i % 2 else "#f4f7fb"
            ink, weight, italic = "#1a202c", "normal", "normal"
        ax.add_patch(Rectangle((0, y - 0.46), 1.0, 0.92, facecolor=face,
                               edgecolor="none"))
        x = 0.0
        for j, cell in enumerate(row[:-1]):
            name = COLUMNS[j]
            colour = NAVY if (name == "method" and style != "sim") else ink
            if name == "method" and style == "sim":
                colour = AMBER
            if name in CENTERED:
                ax.text(x + WIDTHS[j] / 2, y, cell, fontsize=8.6,
                        fontweight=weight, color=colour, style=italic,
                        ha="center", va="center")
            else:
                ax.text(x + 0.006, y, cell, fontsize=8.6, fontweight=weight,
                        color=colour, style=italic, ha="left", va="center")
            x += WIDTHS[j]

    yy = -0.78
    for note in notes:
        ax.text(0, yy, note, fontsize=7.0, color=MUTED, wrap=True)
        yy -= 0.62

    title = ("PIPELINE TEST TABLE — contains a simulated row, not a result"
             if args.simulated else
             "Headline accuracy: five-fold OOF, same split for every row")
    fig.suptitle(title, x=0.008, ha="left", fontsize=12.5, fontweight="bold",
                 color=AMBER if args.simulated else NAVY, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
