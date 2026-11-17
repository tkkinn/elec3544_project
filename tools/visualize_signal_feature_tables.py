#!/usr/bin/env python3
"""Render English feature-definition tables for the two pre-answer signal families.

Outputs
    reports/figs_features/probe_feature_table.png
        v7 sampled-probe branch signals (5 features, `p_*`)
    reports/figs_features/self_assessment_feature_table.png
        v8 self-rated difficulty and answer length (25 features, `d_*`, `d_free_*`, `dl_*`)

Coverage values are read from `reports/model_feature_table.csv`; the feature
lists are asserted against that file so the figure cannot silently drift.

Usage (from repo root):
    python tools/model_feature_table.py
    python tools/visualize_signal_feature_tables.py
"""
from __future__ import annotations

import csv
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "reports" / "model_feature_table.csv"
FIGS = ROOT / "reports" / "figs_features"

HEADER_BG = "#2d3748"
EDGE = "#e2e8f0"
ROW_BG = ("#ffffff", "#f7fafc")
GROUP_BG = {
    "E1": "#eef2ff",
    "E2": "#f0fff4",
    "E3": "#fffaf0",
}

PAD_X = 0.09
PAD_Y = 0.055
LINE_H = 0.165
HEADER_H = 0.27
FONT = 7.2
HEADER_FONT = 8.2
TITLE_FONT = 13
SUB_FONT = 8.4
FOOT_FONT = 7.0
CHAR_W = 0.058          # approximate inches per character at FONT

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150,
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "DejaVu Sans",
})


def coverage_color(pct: float) -> str:
    if pct >= 99.0:
        return "#e7f5ec"
    if pct >= 50.0:
        return "#fff4d6"
    if pct > 0.0:
        return "#ffe1cc"
    return "#fbe3e3"


def load_coverage() -> dict[str, tuple[float, float, float]]:
    out: dict[str, tuple[float, float, float]] = {}
    with CSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            feature = row["feature"].strip("`")
            out[feature] = (float(row["D1 %"]), float(row["D2 %"]),
                            float(row["D3 %"]))
    return out


def wrap_cell(text: str, width_in: float) -> str:
    chars = max(6, int((width_in - 2 * PAD_X) / CHAR_W))
    return textwrap.fill(str(text), width=chars)


def render_table(header: list[str], rows: list[list[str]],
                 col_widths: list[float], out_path: Path,
                 title: str, subtitle: str, footer: str,
                 coverage: list[list[float]] | None = None,
                 coverage_cols: tuple[int, ...] = (),
                 group_col: int | None = None) -> Path:
    """Draw a clean, manually laid-out table so wrapped text never overlaps."""
    wrapped = []
    for row in rows:
        cells = []
        for j, width in enumerate(col_widths):
            text = row[j] if j < len(row) else ""
            cells.append(wrap_cell(text, width) if text else "")
        wrapped.append(cells)

    heights = []
    for cells in wrapped:
        lines = max(cell.count("\n") + 1 for cell in cells)
        heights.append(max(0.27, lines * LINE_H + 2 * PAD_Y))

    total_w = sum(col_widths)
    total_h = HEADER_H + sum(heights)
    fig, ax = plt.subplots(figsize=(total_w + 0.45, total_h + 0.95))
    ax.set_xlim(0, total_w)
    ax.set_ylim(total_h, 0)
    ax.axis("off")

    cx = total_w / 2
    ax.text(cx, -0.50, title, ha="center", va="center",
            fontsize=TITLE_FONT, weight="bold", color="#1a202c")
    ax.text(cx, -0.24, subtitle, ha="center", va="center",
            fontsize=SUB_FONT, color="#4a5568")

    x = 0.0
    for width, head in zip(col_widths, header):
        ax.add_patch(Rectangle((x, 0), width, HEADER_H,
                               facecolor=HEADER_BG, edgecolor="white", lw=1.0))
        ax.text(x + PAD_X, HEADER_H / 2, head, ha="left", va="center",
                fontsize=HEADER_FONT, weight="bold", color="white")
        x += width

    y = HEADER_H
    for i, (cells, row_h) in enumerate(zip(wrapped, heights)):
        x = 0.0
        for j, width in enumerate(col_widths):
            cell = cells[j]
            face = ROW_BG[i % 2]
            text_color = "#1a202c"
            text = cell
            is_cov = coverage is not None and j in coverage_cols
            is_group = group_col is not None and j == group_col

            if is_cov:
                k = coverage_cols.index(j)
                pct = coverage[i][k]
                face = coverage_color(pct)
                text_color = "#c53030" if pct == 0 else "#22543d"
                text = "—" if pct == 0 else f"{pct:.0f}%"

            if is_group:
                face = GROUP_BG.get(cell, face)

            ax.add_patch(Rectangle((x, y), width, row_h, facecolor=face,
                                   edgecolor="white" if (is_cov or is_group) else EDGE,
                                   lw=1.2 if (is_cov or is_group) else 0.7))
            if is_cov:
                ax.text(x + width / 2, y + row_h / 2, text, ha="center",
                        va="center", fontsize=FONT, color=text_color)
            elif is_group:
                ax.text(x + PAD_X, y + row_h / 2, text, ha="left", va="center",
                        fontsize=FONT, color=text_color)
            else:
                ax.text(x + PAD_X, y + PAD_Y, text, ha="left", va="top",
                        fontsize=FONT, color=text_color, linespacing=1.05)
            x += width
        y += row_h

    footer_text = textwrap.fill(footer, width=int(total_w / CHAR_W))
    ax.text(0, total_h + 0.28, footer_text, ha="left", va="top",
            fontsize=FOOT_FONT, color="#4a5568", linespacing=1.35)

    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #
PROBE_ROWS = [
    dict(
        feature="p_tool_rate",
        definition="Share of the four replays whose first 16 tokens contain "
                   "<tool_call> and do not open a think block.",
        why="Detects tool-call turns. The harness stops after one turn "
            "(~24 tokens), so this is the main short-output tail.",
    ),
    dict(
        feature="p_skip_rate",
        definition="Share of replays that open <think> and close it "
                   "immediately with an empty body (<think></think>).",
        why="Empty-think turns skip reasoning but still answer at "
            "500–1300 tokens.",
    ),
    dict(
        feature="p_think_rate",
        definition="Share of replays that open <think> and have not closed "
                   "it within 16 tokens; a real reasoning trace is under way.",
        why="A real reasoning trace is the long branch.",
    ),
    dict(
        feature="p_direct_rate",
        definition="Share of replays that neither open <think> nor emit "
                   "<tool_call>; the model answers directly.",
        why="Catch-all branch; keeps the four rates exhaustive "
            "(they sum to 1).",
    ),
    dict(
        feature="p_tokens_to_close",
        definition="Mean number of whitespace-separated words inside the "
                   "think block when </think> appears within 16 tokens; "
                   "0 if it never closes.",
        why="How quickly the model exits thinking; a longer closure implies "
            "a longer trace. This is a word count, not tokenizer tokens.",
    ),
]

PROBE_HEADER = ["feature", "definition (per 16-token replay)",
                "why it matters", "D1", "D2", "D3"]
PROBE_WIDTHS = [1.55, 5.55, 4.35, 0.62, 0.62, 0.62]


SELF_ROWS = [
    # E1 — difficulty distribution
    dict(feature="d_ev", group="E1",
         definition="Expected rating Σ k·p_k over k = 1..5, using the "
                    "renormalized digit distribution p.",
         why="Continuous readout; avoids the 79%-at-3 argmax collapse."),
    dict(feature="d_entropy", group="E1",
         definition="Shannon entropy −Σ p_k ln p_k of the 1–5 rating "
                    "distribution (nats).",
         why="How undecided the model is between ratings."),
    dict(feature="d_margin", group="E1",
         definition="Probability gap p(top-1) − p(top-2).",
         why="Confidence separation between the two best ratings."),
    dict(feature="d_top", group="E1",
         definition="argmax_k p_k; the modal rating on the 1–5 scale.",
         why="Discrete label; 79% of runs collapse to 3."),
    dict(feature="d_mass", group="E1",
         definition="Σ exp(logprob_k) for digit tokens found in the top-20; "
                    "raw probability mass on the 1–5 scale.",
         why="Format-validity check; 98.7% of runs exceed 0.5."),
    dict(feature="d_n_found", group="E1",
         definition="Number of digit tokens 1–5 present in the top-20 "
                    "alternatives.",
         why="How many rating alternatives were visible to the readout."),
    dict(feature="d_p1", group="E1",
         definition="P(rating = 1, trivial) after renormalizing over digits "
                    "found.",
         why="Full distribution: trivial tail."),
    dict(feature="d_p2", group="E1",
         definition="P(rating = 2, easy).",
         why="Full distribution."),
    dict(feature="d_p3", group="E1",
         definition="P(rating = 3, moderate).",
         why="Full distribution; the collapsed mode."),
    dict(feature="d_p4", group="E1",
         definition="P(rating = 4, hard).",
         why="Full distribution."),
    dict(feature="d_p5", group="E1",
         definition="P(rating = 5, very hard).",
         why="Most informative univariate tail signal "
             "(AUC 0.659 for y < 100)."),
    # E2 — consistency
    dict(feature="d_free_mean", group="E2",
         definition="Mean of the digit ratings parsed from three short "
                    "samples at temperature ≥ 0.7.",
         why="Average sampled rating."),
    dict(feature="d_free_std", group="E2",
         definition="Population standard deviation of those three ratings.",
         why="Rating instability across samples."),
    dict(feature="d_free_agree", group="E2",
         definition="Share of the three samples equal to the modal rating.",
         why="Consistency; 86.3% agree with the forced argmax."),
    dict(feature="d_free_parse", group="E2",
         definition="Share of the three samples that parsed as a digit 1–5.",
         why="Format reliability; 99.1% coverage on D1."),
    # E3 — answer length
    dict(feature="dl_ev", group="E3",
         definition="Expected length bucket Σ k·p_k over the five buckets "
                    "(1–5).",
         why="Coarse length belief; a bucket index, not tokens."),
    dict(feature="dl_ev_log", group="E3",
         definition="Σ p_k ln b_k with b = (25, 100, 350, 1000, 2500) "
                    "tokens.",
         why="Expected log-token scale; smooth target."),
    dict(feature="dl_ev_tok", group="E3",
         definition="exp(Σ p_k ln b_k); geometric-mean token estimate.",
         why="Token-scale estimate; strongest self-assessment family."),
    dict(feature="dl_mass", group="E3",
         definition="Σ exp(logprob_k) on the five length buckets.",
         why="Validity check for the length readout."),
    dict(feature="dl_top", group="E3",
         definition="argmax bucket probability.",
         why="Modal length bucket."),
    dict(feature="dl_p1", group="E3",
         definition="P(answer < 50 tokens).",
         why="Bucket distribution: very short."),
    dict(feature="dl_p2", group="E3",
         definition="P(50–200 tokens).",
         why="Bucket distribution."),
    dict(feature="dl_p3", group="E3",
         definition="P(200–500 tokens).",
         why="Bucket distribution."),
    dict(feature="dl_p4", group="E3",
         definition="P(500–1500 tokens).",
         why="Bucket distribution."),
    dict(feature="dl_p5", group="E3",
         definition="P(answer > 1500 tokens).",
         why="Bucket distribution: very long."),
]

SELF_HEADER = ["feature", "group", "definition / formula",
               "why it matters", "D1", "D2", "D3"]
SELF_WIDTHS = [1.45, 0.62, 6.15, 4.15, 0.62, 0.62, 0.62]


def main() -> None:
    cov = load_coverage()
    assert {r["feature"] for r in PROBE_ROWS} == {
        "p_tool_rate", "p_skip_rate", "p_think_rate",
        "p_direct_rate", "p_tokens_to_close"}, "probe feature list drifted"
    assert {r["feature"] for r in SELF_ROWS} == {
        "d_ev", "d_entropy", "d_margin", "d_top", "d_mass", "d_n_found",
        "d_p1", "d_p2", "d_p3", "d_p4", "d_p5",
        "d_free_mean", "d_free_std", "d_free_agree", "d_free_parse",
        "dl_ev", "dl_ev_log", "dl_ev_tok", "dl_mass", "dl_top",
        "dl_p1", "dl_p2", "dl_p3", "dl_p4", "dl_p5"}, \
        "self-assessment feature list drifted"
    for r in PROBE_ROWS + SELF_ROWS:
        assert r["feature"] in cov, f"no coverage row for {r['feature']}"

    probe_cov = [list(cov[r["feature"]]) for r in PROBE_ROWS]
    self_cov = [list(cov[r["feature"]]) for r in SELF_ROWS]

    p1 = render_table(
        PROBE_HEADER,
        [[r["feature"], r["definition"], r["why"]] for r in PROBE_ROWS],
        PROBE_WIDTHS,
        FIGS / "probe_feature_table.png",
        "v7 sampled probe: feature definitions",
        "Five numeric branch-rate features from four independent 16-token "
        "replays of the exact logged request",
        "Source: 4 replays per run (max_tokens=16, seeds 1000–1003, original "
        "temperature / top_p / tools preserved). The measured run is never "
        "modified. D2 never collected probe features, hence 0% coverage.",
        coverage=probe_cov,
        coverage_cols=(3, 4, 5),
    )

    p2 = render_table(
        SELF_HEADER,
        [[r["feature"], r["group"], r["definition"], r["why"]]
         for r in SELF_ROWS],
        SELF_WIDTHS,
        FIGS / "self_assessment_feature_table.png",
        "v8 self-assessment: feature definitions",
        "E1 difficulty distribution · E2 rating consistency · E3 answer-length "
        "self-estimate — 25 numeric features from a forced 1–5 readout and "
        "three short free samples",
        "All features are computed before the measured answer starts. d_*: one "
        "max_tokens=1 forward with top_logprobs=20. dl_*: a second such forward "
        "with the length question. d_free_*: three max_tokens=12 samples at "
        "temperature ≥ 0.7. Total: 5 extra requests per run. D2 has 0% coverage.",
        coverage=self_cov,
        coverage_cols=(4, 5, 6),
        group_col=1,
    )

    print("->", p1)
    print("->", p2)


if __name__ == "__main__":
    main()
