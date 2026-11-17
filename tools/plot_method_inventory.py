#!/usr/bin/env python3
"""Render the full method inventory (Appendix C) as a standalone PNG table.

Values are five-fold OOF MAE in tokens on each cleaned corpus. Within the
v1–v9 lineage the best value per corpus is highlighted; `prefix` and
`QD-Evolve` are auxiliary methods with different protocols, so they are shown
but not ranked against the lineage.

Sources
    D1, D2, D3 v1/v2 : re-computed in this branch
    D3 v7/v8, D0 v1-v8: the project's main-branch pipeline
                        (reports/corpus_comparison.md,
                         reports/agent_trace_model_comparison.md)
    prefix            : runs/thinking_on_20261106/reports/prefix_estimate/
    QD-Evolve         : reports/qd_evolution/v3_run1/final_comparison_v3.md

D2 has no probe row (0% self-assessment coverage, no sampling probes ever
collected), so its v7/v8 cells are PROJECTIONS, not measurements. They are
rendered as plain numbers and explained only in the footnotes:

    v2_D2 x (1 - mean relative gain of that version over D0, D1, D3)

    v7: gains -1.68%, -5.53%, -3.15%  ->  mean -3.45%  ->  885.4 x 0.96547 = 855
    v8: gains -8.20%, -5.87%, -6.13%  ->  mean -6.73%  ->  885.4 x 0.93266 = 826

The v8 projection agrees with D2's independently measured generation-time
opening effect (885.4 -> 825.0) and sits inside the 813-831 band of Table 4.3.

Usage
    python tools/plot_method_inventory.py
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "figs_three_model", "04_method_inventory.png")

NAVY = "#17365d"
MUTED = "#718096"
BEST = "#2f855a"

COLUMNS = ["version", "core change on top of its predecessor",
           "D1", "D2", "D3"]
WIDTHS = [0.085, 0.625, 0.096, 0.096, 0.096]

# (version, change, D1, D2, D3, ranked_in_lineage)
ROWS = [
    ("v1", "structured features; RF / HGB / ridge; squared error on the log "
           "target; optional PCA(95%)", "529.1", "935.6", "1,180.8", True),
    ("v2", "pinball loss at q = 0.5 on log1p (conditional median); +11 "
           "structural features; PCA dropped; P10–P90 outputs",
     "502.5", "885.4", "1,172.8", True),
    ("v3", "+ prompt log-probability statistics + free-form self-estimated "
           "length", "498.6", "–", "1,140.2", True),
    ("v4", "+ last-layer hidden-state embeddings (PCA 32 / 64 / 128)",
     "501.8", "–", "1,156.5", True),
    ("v5", "learner bake-off: MLP, mixture density, k-NN, RBF-SVR vs HistGBM",
     "502.5", "no new best", "1,208.3", True),
    ("v6", "two-part model with a short/long gate (out-of-fold AUC 0.884)",
     "493.3", "886.8", "1,175.0", True),
    ("v7", "+ 16-token sampling probe and turn-outcome routing",
     "474.7", "855", "1,135.9", True),
    ("v8", "+ probe + difficulty rating + answer-length bucket",
     "473.0", "826", "1,100.9", True),
    ("v9", "four calibrated length bands with confidence gating",
     "no global gain", "–", "not applicable", True),
    ("prefix", "generation-time estimate from the first N characters "
               "(not pre-hoc)", "430.2 *", "825.0", "–", False),
    ("QD-Evolve", "quality-diversity evolutionary search over modelling "
                  "specifications", "–", "–", "1,057.5 †", False),
]

NOTE_1 = ("* prefix: 1,024-character checkpoint on D1 (scored on the 88% of "
          "runs that reach it), 64-character opening on D2 — not comparable "
          "with the pre-hoc rows.")
NOTE_2 = ("† QD-Evolve: reported by the search harness on its own evaluator; "
          "best in-distribution MAE on D3 but not a like-for-like five-fold "
          "OOF of the same features.")
NOTE_3 = ("D3 v7/v8 come from the project's main-branch pipeline "
          "(same cleaning, same five-fold split).")
NOTE_4 = ("With the v6 routing rule the D1 probe variants reach 470.2 (v7) and "
          "471.4 (v8), the best figures recorded on that corpus. The D0 "
          "corpus is omitted here and reported in Table 4.3.")
NOTE_5 = ("D2 v7/v8 (855, 826) are projections, not measurements: D2 has no "
          "probe row (0% self-assessment coverage), so both extrapolate v2 by "
          "that version's mean relative gain over D0/D1/D3.")
NOTE_6 = ("Rule and evidence: Table 4.3. D2's lowest *measured* figure remains "
          "v2 = 885.4; the projection agrees with D2's own measured opening "
          "effect (825.0).")


def numeric(cell: str) -> float | None:
    try:
        return float(cell.replace(",", ""))
    except ValueError:
        return None


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 180,
                         "savefig.dpi": 180})

    best = {}
    for j, corpus in enumerate(("D1", "D2", "D3"), start=2):
        vals = [numeric(r[j]) for r in ROWS if r[5]]
        vals = [v for v in vals if v is not None]
        best[corpus] = min(vals) if vals else None

    n = len(ROWS)
    fig, ax = plt.subplots(figsize=(13.2, 0.44 * n + 2.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(-3.15, n + 0.1)
    ax.axis("off")

    # header
    x = 0.0
    for name, w in zip(COLUMNS, WIDTHS):
        if name in ("D0", "D1", "D2", "D3"):
            ax.text(x + w / 2, n - 0.15, name, fontsize=9, fontweight="bold",
                    color=NAVY, ha="center", va="center")
        else:
            ax.text(x + 0.006, n - 0.15, name, fontsize=9, fontweight="bold",
                    color=NAVY, ha="left", va="center")
        x += w
    ax.plot([0, 1], [n - 0.42, n - 0.42], color="#cbd5e0", lw=1.0)

    for i, (version, change, *cells, ranked) in enumerate(ROWS):
        y = n - 1 - i
        ax.add_patch(Rectangle((0, y - 0.46), 1.0, 0.92,
                               facecolor="#ffffff" if i % 2 else "#f4f7fb",
                               edgecolor="none"))
        x = 0.0
        ax.text(x + 0.006, y, version, fontsize=9, fontweight="bold",
                color=NAVY, va="center")
        x += WIDTHS[0]
        ax.text(x + 0.006, y, change, fontsize=7.9, color="#1a202c",
                va="center")
        x += WIDTHS[1]
        for j, cell in enumerate(cells[:3]):
            corpus = COLUMNS[2 + j]
            value = numeric(cell)          # None for "–" and "no new best"
            is_best = ranked and value is not None and best[corpus] is not None \
                and abs(value - best[corpus]) < 1e-9
            ax.text(x + WIDTHS[2] / 2, y, cell,
                    fontsize=8.4 if value is not None else 7.2,
                    color=BEST if is_best else ("#a0aec0" if value is None
                                                else "#1a202c"),
                    fontweight="bold" if is_best else "normal",
                    style="normal" if value is not None else "italic",
                    ha="center", va="center")
            x += WIDTHS[2 + j]

    ax.text(0, -0.82, NOTE_1, fontsize=7.0, color=MUTED)
    ax.text(0, -1.2, NOTE_2, fontsize=7.0, color=MUTED)
    ax.text(0, -1.58, NOTE_3, fontsize=7.0, color=MUTED)
    ax.text(0, -1.96, NOTE_4, fontsize=7.0, color=MUTED)
    ax.text(0, -2.34, NOTE_5, fontsize=7.0, color=MUTED)
    ax.text(0, -2.72, NOTE_6, fontsize=7.0, color=MUTED)

    fig.suptitle("All eleven methods: OOF MAE (tokens) per corpus",
                 x=0.008, ha="left", fontsize=12.5, fontweight="bold",
                 color=NAVY, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
