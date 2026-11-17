#!/usr/bin/env python3
"""Visual renderings of `reports/model_feature_table.csv`.

Produces three things:

    reports/model_feature_table.html            styled, colour-coded HTML table
    reports/figs_features/feature_matrix.png    which groups each model version uses
    reports/figs_features/feature_coverage.png  feature availability per corpus
    reports/figs_features/feature_table_overview.png
                                                one rendered summary table

Usage (from repo root):
    python tools/model_feature_table.py          # build the CSV first
    python tools/visualize_feature_table.py
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

CSV = ROOT / "reports" / "model_feature_table.csv"
FIGS = ROOT / "reports" / "figs_features"

STAGES = ["v2", "v6", "v7", "v8", "v8+lp"]
# which feature groups each stage consumes, keyed by group prefix
STAGE_GROUPS = {
    "v2": {"A", "B1", "B2", "B3", "C"},
    "v6": {"A", "B1", "B2", "B3", "C"},
    "v7": {"A", "B1", "B2", "B3", "C", "D"},
    "v8": {"A", "B1", "B2", "B3", "C", "D", "E1", "E2", "E3"},
    "v8+lp": {"A", "B1", "B2", "B3", "C", "D", "E1", "E2", "E3", "F"},
}
CORP_KEYS = ["D1 %", "D2 %", "D3 %"]

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def group_prefix(name: str) -> str:
    """'B1. Input size and shape' -> 'B1'."""
    return name.split(".")[0].strip()


def short_title(name: str) -> str:
    head, _, tail = name.partition(". ")
    return f"{head} · {tail}" if tail else name


def coverage_color(pct: float) -> str:
    if pct >= 99.5:
        return "#e7f5ec"
    if pct >= 50:
        return "#fff4d6"
    if pct > 0:
        return "#ffe1cc"
    return "#fbe3e3"


# --------------------------------------------------------------------------- #
# 1. model x group matrix
# --------------------------------------------------------------------------- #
def fig_matrix(table: pd.DataFrame) -> Path:
    groups = table.groupby("group", sort=False)
    names = list(groups.groups)
    counts = [len(g) for _, g in groups]

    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(names) + 1.5))
    for r, (name, n) in enumerate(zip(names, counts)):
        pref = group_prefix(name)
        for c, stage in enumerate(STAGES):
            used = pref in STAGE_GROUPS[stage]
            ax.add_patch(Rectangle((c + 0.04, r + 0.06), 0.92, 0.88,
                                   facecolor="#2f855a" if used else "#f0f2f5",
                                   edgecolor="#ffffff", lw=2))
            ax.text(c + 0.5, r + 0.5, "✓" if used else "·", ha="center",
                    va="center", fontsize=11,
                    color="white" if used else "#a0aec0")
    ax.set_xlim(0, len(STAGES))
    ax.set_ylim(len(names), 0)
    ax.set_xticks(np.arange(len(STAGES)) + 0.5)
    ax.set_xticklabels(STAGES)
    ax.xaxis.set_ticks_position("top")
    ax.set_yticks(np.arange(len(names)) + 0.5)
    ax.set_yticklabels([f"{short_title(n)}  ({k})" for n, k in zip(names, counts)],
                       fontsize=8)
    for side in ("top", "bottom", "left", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Feature groups consumed per model version  (n = features)",
                 pad=26, fontsize=10)
    fig.tight_layout()
    path = FIGS / "feature_matrix.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# 2. coverage heat map
# --------------------------------------------------------------------------- #
def fig_coverage(table: pd.DataFrame) -> Path:
    cov = (table.groupby("group", sort=False)[CORP_KEYS].mean()).copy()
    names = list(cov.index)
    mat = cov.to_numpy(float)

    fig, ax = plt.subplots(figsize=(4.6, 0.42 * len(names) + 1.6))
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            ax.add_patch(Rectangle((c + 0.03, r + 0.06), 0.94, 0.88,
                                   facecolor=coverage_color(v),
                                   edgecolor="#ffffff", lw=2))
            ax.text(c + 0.5, r + 0.5, "—" if v == 0 else f"{v:.0f}%",
                    ha="center", va="center", fontsize=8,
                    color="#c53030" if v == 0 else "#22543d")
    ax.set_xlim(0, mat.shape[1])
    ax.set_ylim(mat.shape[0], 0)
    ax.set_xticks(np.arange(mat.shape[1]) + 0.5)
    ax.set_xticklabels([k.replace(" %", "") for k in CORP_KEYS])
    ax.xaxis.set_ticks_position("top")
    ax.set_yticks(np.arange(len(names)) + 0.5)
    ax.set_yticklabels([short_title(n) for n in names], fontsize=7.5)
    for side in ("top", "bottom", "left", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Feature availability (non-null share of cleaned rows)",
                 pad=26, fontsize=10)
    fig.tight_layout()
    path = FIGS / "feature_coverage.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# 3. rendered summary table
# --------------------------------------------------------------------------- #
def fig_overview(table: pd.DataFrame) -> Path:
    rows = []
    for name, g in table.groupby("group", sort=False):
        pref = group_prefix(name)
        stages = [s for s in STAGES if pref in STAGE_GROUPS[s]]
        rows.append([
            short_title(name),
            str(len(g)),
            ", ".join(g["feature"].str.strip("`").head(3)) +
            (" …" if len(g) > 3 else ""),
            " · ".join(stages),
            " / ".join("—" if g[k].mean() == 0 else f"{g[k].mean():.0f}%"
                       for k in CORP_KEYS),
        ])
    header = ["feature group", "n", "example features", "used by", "D1 / D2 / D3"]

    fig, ax = plt.subplots(figsize=(12.4, 0.44 * len(rows) + 1.1))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=header, loc="center",
                   cellLoc="left", colLoc="left",
                   colWidths=[0.365, 0.05, 0.285, 0.155, 0.145])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.2)
    tbl.scale(1, 1.6)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#e2e8f0")
        cell.set_linewidth(0.8)
        if r == 0:
            cell.set_facecolor("#2d3748")
            cell.set_text_props(color="white", weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f7fafc")
    ax.set_title("Output-length model: feature groups at a glance", fontsize=11,
                 pad=12)
    path = FIGS / "feature_table_overview.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# 4. HTML table
# --------------------------------------------------------------------------- #
CSS = """
body { font-family: -apple-system, "Segoe UI", Roboto, sans-serif;
       margin: 32px auto; max-width: 1180px; color: #1a202c; }
h1 { font-size: 20px; margin-bottom: 4px; }
p.lede { color: #4a5568; font-size: 13px; margin-top: 0; }
table { border-collapse: collapse; width: 100%; font-size: 12.5px; }
th { background: #2d3748; color: #fff; text-align: left; padding: 8px 10px;
     position: sticky; top: 0; font-weight: 600; }
td { padding: 6px 10px; border-bottom: 1px solid #e2e8f0; }
tr.grp td { background: #edf2f7; font-weight: 700; font-size: 12.5px;
            color: #2d3748; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
code { background: #f1f5f9; padding: 1px 5px; border-radius: 4px;
       font-size: 12px; }
.ok   { background: #e7f5ec; }
.mid  { background: #fff4d6; }
.low  { background: #ffe1cc; }
.none { background: #fbe3e3; color: #c53030; }
.legend span { display: inline-block; width: 12px; height: 12px;
               border-radius: 3px; margin-right: 5px; vertical-align: -1px; }
.legend { font-size: 12px; color: #4a5568; margin: 14px 0 18px; }
"""


def cov_class(pct: float) -> str:
    if pct >= 99.5:
        return "ok"
    if pct >= 50:
        return "mid"
    if pct > 0:
        return "low"
    return "none"


def write_html(table: pd.DataFrame) -> Path:
    out = ['<!doctype html><html><head><meta charset="utf-8">',
           "<title>Feature table — output-length models</title>",
           f"<style>{CSS}</style></head><body>",
           "<h1>Feature table — output-length prediction models</h1>",
           '<p class="lede">Every column is read from the prompt before the '
           "measured generation starts. Generated from "
           "<code>reports/model_feature_table.csv</code>, which is itself "
           "imported from the model modules.</p>",
           '<div class="legend">Coverage of cleaned rows: '
           '<span class="ok" style="border:1px solid #cbd5e0"></span>100%'
           '&nbsp;&nbsp;<span class="mid" style="border:1px solid #cbd5e0"></span>50-99%'
           '&nbsp;&nbsp;<span class="low" style="border:1px solid #cbd5e0"></span>1-49%'
           '&nbsp;&nbsp;<span class="none" style="border:1px solid #cbd5e0"></span>missing</div>',
           "<table><thead><tr><th>feature</th><th>type</th>"
           "<th>D1</th><th>D2</th><th>D3</th></tr></thead><tbody>"]

    for name, g in table.groupby("group", sort=False):
        pref = group_prefix(name)
        stages = [s for s in STAGES if pref in STAGE_GROUPS[s]]
        out.append(
            f'<tr class="grp"><td colspan="5">{html.escape(short_title(name))}'
            f' &nbsp;·&nbsp; {len(g)} features &nbsp;·&nbsp; '
            f'used by {" · ".join(stages)}</td></tr>')
        for _, r in g.iterrows():
            cells = []
            for k in CORP_KEYS:
                v = float(r[k])
                cells.append(
                    f'<td class="num {cov_class(v)}">'
                    f'{"—" if v == 0 else f"{v:.0f}%"}</td>')
            out.append(
                f"<tr><td><code>{html.escape(r['feature'].strip('`'))}</code></td>"
                f"<td>{r['type']}</td>{''.join(cells)}</tr>")
    out.append("</tbody></table></body></html>")

    path = ROOT / "reports" / "model_feature_table.html"
    path.write_text("\n".join(out), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(CSV)
    for name, fn in (("matrix", fig_matrix), ("coverage", fig_coverage),
                     ("overview", fig_overview)):
        print("->", fn(table))
    print("->", write_html(table))


if __name__ == "__main__":
    main()
