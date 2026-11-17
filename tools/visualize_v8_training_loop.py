#!/usr/bin/env python3
"""Render a horizontal training-loop view of the v8 model.

The loop is the 5-fold out-of-fold protocol:
    training setup -> fit fold k -> predict fold k -> compare y_hat vs y
    -> next fold ... -> aggregate OOF -> final metrics

Outputs
    reports/figs_features/v8_training_loop.png
    reports/figs_features/v8_training_loop.svg
    reports/figs_features/v8_training_loop.dot
    reports/figs_features/v8_pred_vs_actual_panel.png   (cropped from the v8 figure)

Usage (from repo root):
    python tools/visualize_v8_training_loop.py
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "reports" / "figs_features"
SRC_FIG = (ROOT / "runs" / "thinking_on_20261106" / "reports" /
           "figs_model_v8" / "05_pred_vs_actual.png")
PANEL = FIGS / "v8_pred_vs_actual_panel.png"
DOT = FIGS / "v8_training_loop.dot"
PNG = FIGS / "v8_training_loop.png"
SVG = FIGS / "v8_training_loop.svg"


def prepare_panel() -> None:
    """Crop the right-hand (probe + difficulty + len) panel and shrink it."""
    if not SRC_FIG.exists():
        raise SystemExit(f"missing source figure: {SRC_FIG}")
    with Image.open(SRC_FIG) as image:
        panel = image.crop((755, 40, 1485, 570))
        width = 300
        height = round(panel.height * width / panel.width)
        panel = panel.resize((width, height), Image.LANCZOS)
        panel.save(PANEL)


DOT_SOURCE = r"""
digraph training_loop {
  graph [
    rankdir=LR,
    bgcolor="white",
    pad="0.20",
    nodesep="0.18",
    ranksep="0.24",
    fontname="Arial",
    fontsize=10,
    splines="spline",
    labelloc="t",
    labeljust="c",
    label=<
      <b><font point-size="18" face="Arial">v8 training loop: fit &#8594; predict &#8594; compare &#8594; next fold</font></b><br/>
      <font point-size="11" color="#4a5568" face="Arial">Five-fold out-of-fold protocol; each row is predicted only by a model that never saw it</font>
    >,
  ];
  node [
    shape=box,
    style="rounded,filled",
    fontname="Arial",
    fontsize=10,
    color="#cbd5e0",
    fillcolor="#f7fafc",
    penwidth=1.2,
    margin="0.13,0.08",
  ];
  edge [
    color="#4a5568",
    penwidth=1.3,
    arrowsize=0.7,
    fontname="Arial",
    fontsize=9,
    fontcolor="#4a5568",
  ];

  train [
    label=<
      <b>Training setup + fit fold k</b><br/>
      target z = log1p(y), y = generated tokens<br/>
      5-fold KFold, seed = 42<br/>
      HistGradientBoostingRegressor<br/>
      loss = quantile, q = 0.5<br/>
      max_iter = 400, lr = 0.06<br/>
      leaves = 31, l2 = 1.0<br/>
      <font point-size="9" color="#4a5568">fit on the four training folds</font>
    >,
    fillcolor="#faf5ff",
    color="#6b46c1",
    penwidth=1.8,
  ];

  pred [
    label=<
      <b>Predict fold k</b><br/>
      z_hat &#8594; expm1(z_hat)<br/>
      &#8594; clip at 0<br/>
      token-scale y_hat
    >,
    fillcolor="#ebf8ff",
    color="#2b6cb0",
  ];

  cmp [
    shape=plaintext,
    label=<
      <TABLE BORDER="1" CELLBORDER="0" CELLSPACING="0" CELLPADDING="7"
             COLOR="#2b6cb0" BGCOLOR="#ffffff">
        <TR><TD ALIGN="LEFT"><B>Compare predicted vs actual (held-out fold k)</B></TD></TR>
        <TR><TD><IMG SRC="v8_pred_vs_actual_panel.png"/></TD></TR>
        <TR><TD ALIGN="LEFT"><FONT POINT-SIZE="9">x = actual, y = predicted (log1p scale)</FONT></TD></TR>
        <TR><TD ALIGN="LEFT"><FONT POINT-SIZE="9">MAE 473.0 &#183; MedAE 247.5 &#183; within-2x 76.9%</FONT></TD></TR>
      </TABLE>
    >,
  ];

  decision [
    shape=diamond,
    label=<
      <b>k &lt; 5?</b><br/>
      <font point-size="9">another fold</font>
    >,
    fillcolor="#fffaf0",
    color="#c05621",
    margin="0.06,0.04",
  ];

  done [
    label=<
      <b>Aggregate OOF and evaluate</b><br/>
      concatenate 5 held-out folds<br/>
      MAE &#183; MedAE &#183; logMAE<br/>
      within-2x &#183; R^2(log) &#183; Spearman
    >,
    fillcolor="#f0fff4",
    color="#2f855a",
  ];

  train -> pred;
  pred -> cmp;
  cmp -> decision;
  decision -> done [label="no: all 5 folds done"];

  decision -> train [
    label="yes: next fold (k+1)",
    style=dashed,
    color="#c05621",
    fontcolor="#c05621",
    penwidth=1.5,
    constraint=false,
  ];
}
"""


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    prepare_panel()
    DOT.write_text(DOT_SOURCE, encoding="utf-8")
    # Run from FIGS so the relative IMG SRC in the DOT file resolves.
    subprocess.run(["dot", "-Tpng", "-Gdpi=200", DOT.name, "-o", PNG.name],
                   cwd=FIGS, check=True)
    subprocess.run(["dot", "-Tsvg", DOT.name, "-o", SVG.name],
                   cwd=FIGS, check=True)
    print("->", PANEL)
    print("->", DOT)
    print("->", PNG)
    print("->", SVG)


if __name__ == "__main__":
    main()
