#!/usr/bin/env python3
"""Render the v8 learning architecture as a Graphviz flowchart.

Outputs
    reports/figs_features/v8_learning_architecture.png
    reports/figs_features/v8_learning_architecture.svg

Usage (from repo root):
    python tools/visualize_v8_architecture.py
"""
from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "reports" / "figs_features"
DOT = FIGS / "v8_learning_architecture.dot"
PNG = FIGS / "v8_learning_architecture.png"
SVG = FIGS / "v8_learning_architecture.svg"

DOT_SOURCE = r"""
digraph v8_arch {
  graph [
    rankdir=TB,
    bgcolor="white",
    pad="0.22",
    nodesep="0.28",
    ranksep="0.38",
    fontname="Arial",
    fontsize=10,
    splines="spline",
    labelloc="t",
    labeljust="c",
    label=<
      <b><font point-size="18" face="Arial">v8 output-length model: learning architecture</font></b><br/>
      <font point-size="11" color="#4a5568" face="Arial">Pre-answer features &#8594; log-space quantile regression &#8594; token-scale out-of-fold predictions</font>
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
    margin="0.13,0.07",
  ];
  edge [
    color="#4a5568",
    penwidth=1.2,
    arrowsize=0.7,
    fontname="Arial",
    fontsize=9,
    fontcolor="#4a5568",
  ];

  src [
    label=<
      <b>Prompt + request</b><br/>
      <font point-size="9">available at t = 0, before the measured answer</font>
    >,
    fillcolor="#edf2f7",
    color="#4a5568",
  ];

  subgraph cluster_feat {
    label=<<b>1 &#183; Feature construction</b>>;
    labeljust="l";
    fontsize=11;
    fontcolor="#2d3748";
    style="rounded,dashed";
    color="#a0aec0";
    margin=16;

    base [
      label=<
        <b>Base features</b> <font color="#4a5568">(48)</font><br/>
        <font point-size="9">10 categorical design knobs</font><br/>
        <font point-size="9">27 input size / content / settings</font><br/>
        <font point-size="9">11 structural x_* signals</font><br/>
        <font point-size="9" color="#4a5568">prompt text only; no generated output</font>
      >,
      fillcolor="#ebf8ff",
      color="#2b6cb0",
    ];

    probe [
      label=<
        <b>v7 sampled probe</b> <font color="#4a5568">(5)</font><br/>
        <font point-size="9">4 independent replays, 16 tokens each</font><br/>
        <font point-size="9">p_tool_rate, p_skip_rate, p_think_rate</font><br/>
        <font point-size="9">p_direct_rate, p_tokens_to_close</font><br/>
        <font point-size="9" color="#4a5568">one short model call per replay</font>
      >,
      fillcolor="#ebf8ff",
      color="#2b6cb0",
    ];

    self [
      label=<
        <b>v8 self-assessment</b> <font color="#4a5568">(25)</font><br/>
        <font point-size="9">forced difficulty readout: 11 d_*</font><br/>
        <font point-size="9">forced length readout: 10 dl_*</font><br/>
        <font point-size="9">3 short free samples: 4 d_free_*</font><br/>
        <font point-size="9" color="#4a5568">top-20 logprobs at max_tokens = 1</font>
      >,
      fillcolor="#ebf8ff",
      color="#2b6cb0",
    ];

    { rank=same; base; probe; self; }
  }

  merge [
    label=<
      <b>Concatenate</b><br/>
      78 raw features = 48 base + 5 probe + 25 self-assessment
    >,
    fillcolor="#e6fffa",
    color="#2c7a7b",
  ];

  pre [
    label=<
      <b>Preprocessing</b> <font color="#4a5568">(fit on train fold only)</font><br/>
      10 categorical &#8594; one-hot <font point-size="9">(min_frequency = 10, unknown &#8594; ignore)</font><br/>
      68 numeric &#8594; StandardScaler
    >,
    fillcolor="#edf2f7",
    color="#4a5568",
  ];

  train [
    label=<
      <b>Training setup</b><br/>
      target z = log1p(y), where y = generated tokens (prompt excluded)<br/>
      5-fold KFold, shuffle = True, random_state = 42<br/>
      out-of-fold predictions: no row scored by a model that saw it
    >,
    fillcolor="#fffaf0",
    color="#c05621",
  ];

  model [
    label=<
      <b>HistGradientBoostingRegressor</b><br/>
      loss = quantile, quantile = 0.5<br/>
      max_iter = 400, learning_rate = 0.06<br/>
      max_leaf_nodes = 31, l2_regularization = 1.0<br/>
      random_state = 42
    >,
    fillcolor="#faf5ff",
    color="#6b46c1",
    penwidth=1.8,
  ];

  pred [
    label=<
      <b>Predict</b><br/>
      z_hat &#8594; expm1(z_hat) &#8594; clip at 0<br/>
      token-scale out-of-fold prediction
    >,
    fillcolor="#ebf8ff",
    color="#2b6cb0",
  ];

  eval [
    label=<
      <b>Evaluate out-of-fold predictions</b><br/>
      MAE &#183; MedAE &#183; logMAE &#183; within-2x &#183; R^2(log) &#183; Spearman
    >,
    fillcolor="#f0fff4",
    color="#2f855a",
  ];

  gate [
    label=<
      <b>Optional v6 gate</b><br/>
      HistGradientBoostingClassifier: P(y &lt; 100)<br/>
      p &gt; 0.80 &#8594; short-output regressor<br/>
      p &lt; 0.20 &#8594; long-output regressor<br/>
      otherwise &#8594; base prediction<br/>
      <font point-size="9" color="#4a5568">best v8 combo: probe + diff + len + gate (MAE 471.4)</font>
    >,
    fillcolor="#fffaf0",
    color="#c05621",
    style="rounded,dashed,filled",
  ];

  note [
    shape=plaintext,
    style="",
    fillcolor="white",
    color="white",
    label=<
      <font point-size="9" color="#4a5568">Note: p_*, d_*, dl_* and d_free_* require extra model calls before the measured answer.<br/>
      The 64-character prefix is a generation-time signal and is NOT part of v8.</font>
    >,
  ];

  src -> base;
  src -> probe;
  src -> self;

  base -> merge;
  probe -> merge;
  self -> merge;

  merge -> pre -> train -> model -> pred -> eval;

  model -> gate [style=dashed, label="optional"];
  gate -> eval [style=dashed, label="routed prediction"];

  eval -> note [style=invis];
}
"""


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    DOT.write_text(DOT_SOURCE, encoding="utf-8")
    subprocess.run(["dot", "-Tpng", "-Gdpi=200", str(DOT), "-o", str(PNG)],
                   check=True)
    subprocess.run(["dot", "-Tsvg", str(DOT), "-o", str(SVG)],
                   check=True)
    print("->", DOT)
    print("->", PNG)
    print("->", SVG)


if __name__ == "__main__":
    main()
