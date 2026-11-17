#!/usr/bin/env python3
"""Descriptive statistics + visual comparison of the three output-length corpora.

    D1  runs/thinking_on_20261106   Qwen3-1.7B        (all-thinking, synthetic tasks)
    D2  runs/mimo_v2_6_flash        MiMo-v2.6-Flash   (same prompts, other model)
    D3  runs/qwen36_35b_main        Qwen3.6-35B-A3B   (bench-eval agent traces)

D1 and D2 share the prompt design and are therefore paired on `run_id`; D3 has
its own prompt set, so every D3 number is marginal (unpaired) and flagged as such.

Outputs
    reports/dataset_stats.csv          one row per statistic per corpus
    reports/dataset_stats.json         machine-readable summary
    reports/figs_dataset_stats/*.png   figure panels
    reports/dataset_stats.md           English write-up with the tables inlined

Usage (from repo root):
    python tools/dataset_stats.py
    python tools/dataset_stats.py --corpora D1 D3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CORPUS_SPECS = {
    "D1": {
        "label": "Qwen3-1.7B (D1)",
        "run": "runs/thinking_on_20261106",
        "design": "runs/thinking_on_20261106/data/prompts.jsonl",
        "color": "#2b6cb0",
        "blurb": "Qwen3-1.7B, all-thinking, synthetic task design",
    },
    "D2": {
        "label": "MiMo-v2.6-Flash (D2)",
        "run": "runs/mimo_v2_6_flash",
        "design": "runs/mimo_v2_6_flash/data/prompts.jsonl",
        "color": "#c05621",
        "blurb": "MiMo-v2.6-Flash, same prompt design as D1",
    },
    "D3": {
        "label": "Qwen3.6-35B-A3B (D3)",
        "run": "runs/qwen36_35b_main",
        "design": "runs/qwen36_35b_main/data/prompts.jsonl",
        "color": "#2f855a",
        "blurb": "Qwen3.6-35B-A3B, bench-eval agent traces, own prompt set",
    },
}
# only D1/D2 share prompts -> only they can be paired
PAIR = ("D1", "D2")

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 140,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9,
    "axes.titlesize": 10,
    "figure.facecolor": "white",
})

FRAMES: dict[str, pd.DataFrame] = {}      # label -> clean frame
RAW: dict[str, pd.DataFrame] = {}         # label -> pre-cleaning frame
DESIGN: dict[str, pd.DataFrame] = {}      # label -> prompt design (never run)
FUNNELS: dict[str, pd.DataFrame] = {}     # label -> cleaning funnel
META: dict[str, dict] = {}                # label -> spec + load facts
COLORS: dict[str, str] = {}               # label -> hex


def load_design(design_path: str) -> pd.DataFrame:
    """The prompt design exactly as generated, before any model was called."""
    import json as _json

    rows = [_json.loads(line) for line in open(design_path, encoding="utf-8")]
    df = pd.DataFrame(rows)
    df["prompt_chars"] = df["prompt"].fillna("").str.len()
    return df


def label_of(key: str) -> str:
    return CORPUS_SPECS[key]["label"]


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def load_corpus(spec: dict):
    """Return (clean df, cleaning funnel, meta) for one corpus."""
    import model_length as M
    from measure_noise_floor import resolve_jsonl

    run_dir = ROOT / spec["run"]
    design = resolve_jsonl(str(ROOT / spec["design"]))
    previous = Path.cwd()
    os.chdir(run_dir)
    try:
        df, funnel = M.build_dataset(design_path=design)
    finally:
        os.chdir(previous)
    no_uncapped = bool(funnel["step"].str.contains("no uncapped", regex=False).any())
    return df, funnel, {"design": design, "no_uncapped": no_uncapped}


def load_raw(spec: dict, design: str) -> pd.DataFrame:
    """Rows exactly as recorded in `results/merged.jsonl` — no cleaning at all.

    Keeps duplicate retries, rows that are truncated at the request cap (no
    cap-relaxed substitution) and degenerate y < 2 answers, so it shows the
    state of the data before any of the pipeline's decisions.
    """
    import dataio

    run_dir = ROOT / spec["run"]
    previous = Path.cwd()
    os.chdir(run_dir)
    try:
        # design rows are only needed for the categorical columns
        df = dataio.load(design_path=design, results_path="results/merged.jsonl")
    finally:
        os.chdir(previous)
    df["y"] = df["out_len"].astype(float)
    return df


def stage_stats() -> pd.DataFrame:
    """Compact raw-vs-clean comparison, one block of rows per corpus."""
    rows = []
    for label in FRAMES:
        for stage, df in (("raw", RAW.get(label)), ("clean", FRAMES[label])):
            if df is None:
                continue
            d = describe(df["y"])
            trunc = (df["truncated"].astype(float) * 100
                     if "truncated" in df else pd.Series([np.nan]))
            if stage == "raw":
                rescued = np.nan
            else:
                # kept rows that hit the original cap but were re-measured
                # with a relaxed cap (censored_final == 0)
                rescued = (100 * float(((df["truncated"] == 1)
                                        & (df["censored_final"] == 0)).mean())
                           if {"truncated", "censored_final"} <= set(df.columns)
                           else np.nan)
            rows.append({
                "corpus": label,
                "stage": stage,
                "n": d["n"],
                "mean": d["mean"],
                "sd": d["sd"],
                "p50": d["p50"],
                "p90": d["p90"],
                "p99": d["p99"],
                "p99.9": float(np.quantile(df["y"].dropna(), 0.999)),
                "max": d["max"],
                "cv": d["cv"],
                "skew": d["skew"],
                "truncated at cap (%)": float(trunc.mean()),
                "rescued by re-run (%)": rescued,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)


def describe(series: pd.Series) -> dict:
    x = pd.to_numeric(series, errors="coerce").dropna().to_numpy(float)
    if x.size == 0:
        return {}
    out = {
        "n": int(x.size),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)) if x.size > 1 else float("nan"),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "cv": float(np.std(x, ddof=1) / np.mean(x)) if x.size > 1 and np.mean(x) else float("nan"),
        "skew": float(pd.Series(x).skew()),
        "kurtosis": float(pd.Series(x).kurtosis()),
        "iqr": float(np.quantile(x, 0.75) - np.quantile(x, 0.25)),
    }
    for q in QUANTILES:
        out[f"p{int(q * 100)}"] = float(np.quantile(x, q))
    return out


def build_stats_table() -> pd.DataFrame:
    specs = [
        ("output tokens (y)", "y"),
        ("output tokens, log1p", "log_y"),
        ("input chars (user prompt)", "input_chars"),
        ("prompt tokens", "prompt_tokens"),
        ("total prompt chars", "prompt_chars"),
        ("tool schema chars", "tool_schema_chars"),
        ("response chars", None),
    ]
    rows = []
    for label, df in FRAMES.items():
        for metric, col in specs:
            if col is None:
                if "response_text" not in df:
                    continue
                stat = describe(df["response_text"].fillna("").str.len())
            elif col not in df:
                continue
            else:
                stat = describe(df[col])
            if stat:
                rows.append({"corpus": label, "metric": metric, **stat})
    return pd.DataFrame(rows)


def share(name: str) -> pd.DataFrame:
    """Composition table (% of prompts) for one categorical column."""
    parts = []
    for label, frame in FRAMES.items():
        if name not in frame:
            continue
        vc = frame[name].astype(str).value_counts(normalize=True)
        parts.append(vc.rename(label))
    if not parts:
        return pd.DataFrame()
    table = pd.concat(parts, axis=1).fillna(0.0)
    return (table * 100).round(1).sort_values(table.columns[0], ascending=False)


def quality_flags() -> pd.DataFrame:
    """Cheap sanity signals that change how the numbers should be read."""
    rows = []
    for label, df in FRAMES.items():
        y = df["y"]
        top = y.value_counts(normalize=True).head(5)
        resp = (df["response_text"].fillna("").astype(str)
                if "response_text" in df else pd.Series([""] * len(df)))
        rows.append({
            "corpus": label,
            "n": int(len(df)),
            "y < 50 tokens (%)": 100 * float((y < 50).mean()),
            "y < 100 tokens (%)": 100 * float((y < 100).mean()),
            "empty <think> (%)": 100 * float(
                resp.str.contains(r"<think>\s*</think>", regex=True).mean()),
            "ends in tool_call (%)": 100 * float(
                resp.str.rstrip().str.endswith("</tool_call>").mean()),
            "distinct y values": int(y.nunique()),
            "top-5 lengths cover (%)": 100 * float(top.sum()),
            "top-5 lengths": ", ".join(str(int(v)) for v in top.index),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def fig_output_distributions(out: Path) -> Path:
    allmax = np.percentile(np.concatenate([d["y"].to_numpy(float)
                                           for d in FRAMES.values()]), 99.5)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.4))
    for label, df in FRAMES.items():
        y = df["y"].to_numpy(float)
        axes[0].hist(y, bins=np.linspace(0, allmax, 70), alpha=0.50,
                     label=label, color=COLORS[label])
        axes[0].axvline(np.median(y), color=COLORS[label], lw=1.4, ls="--")
        axes[1].hist(np.log10(y), bins=70, alpha=0.50, label=label,
                     color=COLORS[label])
        axes[1].axvline(np.log10(np.median(y)), color=COLORS[label], lw=1.4,
                        ls="--")
    axes[0].set(xlabel="output tokens", ylabel="prompts",
                title="(a) Output length (clipped at pooled p99.5)")
    axes[1].set(xlabel="log10(output tokens)", ylabel="prompts",
                title="(b) Log scale (dashed = median)")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = out / "fig1_output_length_distribution.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_ecdf(out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for label, df in FRAMES.items():
        y = np.sort(df["y"].to_numpy(float))
        ax.plot(y, np.arange(1, y.size + 1) / y.size, lw=1.6,
                label=label, color=COLORS[label])
    ax.set(xscale="log", xlabel="output tokens (log)", ylabel="cumulative share",
           title="ECDF of output length")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = out / "fig2_output_length_ecdf.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_input_vs_output(out: Path) -> Path:
    n = len(FRAMES)
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n + 0.6, 3.4), sharex=True,
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (label, df) in zip(axes, FRAMES.items()):
        x = df["input_chars"].to_numpy(float)
        y = df["y"].to_numpy(float)
        hb = ax.hexbin(np.log10(np.clip(x, 1, None)), np.log10(y), gridsize=45,
                       bins="log", cmap="Blues", mincnt=1)
        rho = pd.Series(x).corr(pd.Series(y), method="spearman")
        ax.set(title=f"{label}\nSpearman rho = {rho:.2f}",
               xlabel="log10(input chars)", ylabel="log10(output tokens)")
        fig.colorbar(hb, ax=ax, label="prompts (log)")
    fig.tight_layout()
    path = out / "fig3_input_vs_output.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_task_type(out: Path, top_k: int = 8, stage: str = "clean",
                  fname: str = "fig4_task_type_medians.png") -> Path | None:
    """Per-corpus top task types and their median length (the sets differ)."""
    src = RAW if stage == "raw" else FRAMES
    suffix = " · before cleaning" if stage == "raw" else ""
    usable = [(l, d) for l, d in src.items() if "task_type" in d]
    if not usable:
        return None
    fig, axes = plt.subplots(1, len(usable), figsize=(3.6 * len(usable), 3.7))
    axes = np.atleast_1d(axes)
    for ax, (label, df) in zip(axes, usable):
        tt = df["task_type"].astype(str)
        order = tt.value_counts().head(top_k).index[::-1]
        med = df.groupby(tt)["y"].median().reindex(order)
        cnt = tt.value_counts().reindex(order)
        ypos = np.arange(len(order))
        vals = med.to_numpy(float)
        ax.barh(ypos, vals, color=COLORS[label], alpha=0.88)
        for y0, m, c in zip(ypos, vals, cnt.to_numpy()):
            if np.isfinite(m):
                ax.annotate(f"{m:,.0f} (n={int(c):,})", (m, y0),
                            xytext=(3, 0), textcoords="offset points",
                            va="center", fontsize=6.4)
        ax.set_yticks(ypos)
        ax.set_yticklabels(order, fontsize=7)
        ax.set_xlabel("median output tokens")
        ax.set_xlim(0, np.nanmax(vals) * 1.5)
        ax.set_title(f"{label}{suffix}\n({tt.nunique()} task types)", fontsize=9)
    fig.suptitle("Median output length by task type (top 8 per corpus"
                 + (", raw merged runs)" if stage == "raw" else ", after cleaning)"),
                 fontsize=10)
    fig.tight_layout()
    path = out / fname
    fig.savefig(path)
    plt.close(fig)
    return path


def prompt_inventory() -> pd.DataFrame:
    """One row per corpus describing the prompt design (no model output)."""
    rows = []
    for label, d in DESIGN.items():
        def on_share(col):
            if col not in d:
                return np.nan
            return 100 * float((d[col].astype(str) == "on").mean())
        rows.append({
            "corpus": label,
            "prompts": int(len(d)),
            "task types": int(d["task_type"].nunique()) if "task_type" in d else 0,
            "domains": int(d["domain"].nunique()) if "domain" in d else 0,
            "languages": int(d["language"].nunique()) if "language" in d else 0,
            "tools on (%)": on_share("tools"),
            "thinking on (%)": on_share("thinking"),
            "median prompt chars": float(d["prompt_chars"].median()),
            "p95 prompt chars": float(d["prompt_chars"].quantile(0.95)),
            "median max_tokens": float(d["max_tokens"].median())
            if "max_tokens" in d else np.nan,
        })
    return pd.DataFrame(rows)


def fig_prompt_task_counts(out: Path) -> Path | None:
    """Prompt design only: how many prompts of each task type (before any run)."""
    usable = [(l, d) for l, d in DESIGN.items() if "task_type" in d]
    if not usable:
        return None
    fig, axes = plt.subplots(1, len(usable), figsize=(3.6 * len(usable), 4.4))
    axes = np.atleast_1d(axes)
    for ax, (label, d) in zip(axes, usable):
        vc = d["task_type"].astype(str).value_counts()
        order = vc.index[::-1]
        vals = vc.reindex(order).to_numpy(float)
        ypos = np.arange(len(order))
        ax.barh(ypos, vals, color=COLORS[label], alpha=0.9)
        total = vals.sum()
        for y0, v in zip(ypos, vals):
            ax.annotate(f"{int(v):,} ({100 * v / total:.1f}%)", (v, y0),
                        xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=6.4)
        ax.set_yticks(ypos)
        ax.set_yticklabels(order, fontsize=6.8)
        ax.set_xlabel("prompts in the design")
        ax.set_xlim(0, vals.max() * 1.45)
        ax.set_title(f"{label}\n{int(total):,} prompts, {len(order)} task types",
                     fontsize=9)
    fig.suptitle("Prompt design only (before any run): prompts per task type",
                 fontsize=10)
    fig.tight_layout()
    path = out / "fig0_prompt_task_counts.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_prompt_lengths_design(out: Path) -> Path | None:
    """Prompt design only: how long the prompts themselves are."""
    if not DESIGN:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.4))
    for label, d in DESIGN.items():
        x = np.clip(d["prompt_chars"].to_numpy(float), 1, None)
        axes[0].hist(np.log10(x), bins=60, alpha=0.50, label=label,
                     color=COLORS[label])
        axes[0].axvline(np.log10(np.median(x)), color=COLORS[label], lw=1.4,
                        ls="--")
        s = np.sort(x)
        axes[1].plot(s, np.arange(1, s.size + 1) / s.size, lw=1.6,
                     label=label, color=COLORS[label])
    axes[0].set(xlabel="log10(prompt chars)", ylabel="prompts",
                title="(a) Prompt length in the design (dashed = median)")
    axes[1].set(xscale="log", xlabel="prompt chars (log)",
                ylabel="cumulative share", title="(b) ECDF of prompt length")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Prompt design only (before any run): prompt length",
                 fontsize=10)
    fig.tight_layout()
    path = out / "fig0b_prompt_lengths_design.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def task_type_stage_table(top_k: int = 8) -> pd.DataFrame:
    """Top task types per corpus, median length before vs after cleaning."""
    rows = []
    for label, clean in FRAMES.items():
        raw = RAW.get(label)
        if raw is None or "task_type" not in clean:
            continue
        tt = clean["task_type"].astype(str)
        for name in tt.value_counts().head(top_k).index:
            r = raw.loc[raw["task_type"].astype(str) == name, "y"]
            c = clean.loc[tt == name, "y"]
            rows.append({
                "corpus": label,
                "task_type": name,
                "n_before": int(len(r)),
                "median_before": float(r.median()) if len(r) else np.nan,
                "n_after": int(len(c)),
                "median_after": float(c.median()) if len(c) else np.nan,
                "delta (%)": (100 * (c.median() / r.median() - 1)
                              if len(r) and len(c) and r.median() else np.nan),
            })
    return pd.DataFrame(rows)


def fig_composition(out: Path) -> Path | None:
    # task_type is covered by fig4 and its vocabulary differs across corpora
    cols = [c for c in ("thinking", "language", "length_bucket", "constraint",
                        "instruction_style", "tools")
            if any(c in d for d in FRAMES.values())]
    if not cols:
        return None
    fig, axes = plt.subplots(1, len(cols), figsize=(2.5 * len(cols), 3.7),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, col in zip(axes, cols):
        table = share(col)
        if table.empty:
            ax.axis("off")
            continue
        width = 0.8 / max(1, len(table.columns))
        for i, label in enumerate(table.columns):
            vals = table[label].to_numpy(float)
            pos = np.arange(len(table)) + (i - (len(table.columns) - 1) / 2) * width
            ax.bar(pos, vals, width=width * 0.9, label=label,
                   color=COLORS.get(label, None), alpha=0.9)
        ax.set_xticks(np.arange(len(table)))
        ax.set_xticklabels(table.index, rotation=45, ha="right", fontsize=6.5)
        ax.set_title(col, fontsize=9)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("share of prompts (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=len(FRAMES),
               loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Prompt-design composition per corpus (grouped)", fontsize=10)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    path = out / "fig5_composition.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def canon_step(step: str) -> str:
    """Map corpus-specific funnel step names onto a shared vocabulary."""
    if "censored" in step:
        return "drop censored"
    return step.replace(" \u2192 ", " -> ")


def fig_funnel(out: Path) -> Path:
    labels = list(FUNNELS)
    steps = [canon_step(s) for s in FUNNELS[labels[0]]["step"]]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    width = 0.8 / len(labels)
    for i, label in enumerate(labels):
        fun = FUNNELS[label].copy()
        fun["step"] = fun["step"].map(canon_step)
        fun = fun.set_index("step").reindex(steps)
        vals = fun["n"].to_numpy(float)
        pos = np.arange(len(steps)) + (i - (len(labels) - 1) / 2) * width
        ax.bar(pos, vals, width=width * 0.9, label=label,
               color=COLORS[label], alpha=0.88)
        for x, v in zip(pos, vals):
            if np.isfinite(v):
                ax.annotate(f"{int(v):,}", (x, v), xytext=(0, 2),
                            textcoords="offset points", ha="center",
                            fontsize=6.0, rotation=90)
    ax.set_xticks(np.arange(len(steps)))
    ax.set_xticklabels(steps, rotation=18, ha="right", fontsize=7.5)
    ax.set_ylim(0, np.nanmax([f["n"].max() for f in FUNNELS.values()]) * 1.14)
    ax.set(ylabel="rows retained", title="Cleaning funnel")
    ax.legend(frameon=False, fontsize=7.5, ncol=len(labels),
              loc="upper center", bbox_to_anchor=(0.5, -0.24))
    fig.tight_layout()
    path = out / "fig6_cleaning_funnel.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_raw_vs_clean(out: Path) -> Path | None:
    """Per corpus: ECDF of the raw recorded lengths vs the cleaned target."""
    usable = [l for l in FRAMES if l in RAW]
    if not usable:
        return None
    fig, axes = plt.subplots(1, len(usable), figsize=(3.6 * len(usable), 3.4),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, label in zip(axes, usable):
        for stage, df, ls, lw, alpha in (("raw", RAW[label], "--", 1.5, 1.0),
                                         ("clean", FRAMES[label], "-", 1.8, 1.0)):
            y = np.sort(df["y"].dropna().to_numpy(float))
            if y.size == 0:
                continue
            ax.plot(np.clip(y, 1, None), np.arange(1, y.size + 1) / y.size,
                    ls=ls, lw=lw, alpha=alpha, color=COLORS[label],
                    label=f"{stage} (n={y.size:,})")
        raw, clean = RAW[label], FRAMES[label]
        ax.set(xscale="log", xlabel="output tokens (log)",
               ylabel="cumulative share",
               title=f"{label}\nraw p50={raw['y'].median():,.0f} -> "
                     f"clean p50={clean['y'].median():,.0f}")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
        ax.annotate(f"truncated at cap: {100 * raw['truncated'].mean():.1f}%",
                    xy=(0.97, 0.06), xycoords="axes fraction", ha="right",
                    fontsize=7, color="#4a5568")
    fig.suptitle("Before vs after cleaning: ECDF of output length", fontsize=10)
    fig.tight_layout()
    path = out / "fig8_raw_vs_clean.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_paired(out: Path) -> Path | None:
    """Same prompt answered by both paired models: log-log scatter + ratio."""
    la, lb = (label_of(k) for k in PAIR)
    if la not in FRAMES or lb not in FRAMES:
        return None
    a = FRAMES[la].set_index("run_id")
    b = FRAMES[lb].set_index("run_id")
    idx = a.index.intersection(b.index)
    if len(idx) < 100:
        return None
    ya = a.loc[idx, "y"].to_numpy(float)
    yb = b.loc[idx, "y"].to_numpy(float)
    rho = pd.Series(ya).corr(pd.Series(yb), method="spearman")

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    axes[0].hexbin(np.log10(ya), np.log10(yb), gridsize=45, bins="log",
                   cmap="Purples", mincnt=1)
    lim = [0, np.log10(max(ya.max(), yb.max())) + 0.1]
    axes[0].plot(lim, lim, color="#444", lw=1, ls=":")
    axes[0].set(xlabel=f"log10(output tokens) — {la}",
                ylabel=f"log10(output tokens) — {lb}",
                title=f"Paired prompts (n={len(idx):,})\nSpearman rho = {rho:.2f}")
    ratio = np.log10(np.clip(yb, 1, None) / np.clip(ya, 1, None))
    axes[1].hist(ratio, bins=60, color="#6b46c1", alpha=0.8)
    axes[1].axvline(0, color="#444", lw=1, ls=":")
    axes[1].axvline(np.median(ratio), color="#c53030", lw=1.4, ls="--",
                    label=f"median = {10 ** np.median(ratio):.2f}x")
    axes[1].set(xlabel=f"log10({lb} / {la}) output tokens", ylabel="prompts",
                title="Paired length ratio per prompt")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = out / "fig7_paired_prompts.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# markdown
# --------------------------------------------------------------------------- #
def md_table(df: pd.DataFrame, floatfmt: str = "{:.1f}") -> str:
    if df.empty:
        return "_(no data)_"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            elif isinstance(v, (float, np.floating)):
                cells.append("—" if not np.isfinite(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def clean_only(stats: pd.DataFrame) -> pd.DataFrame:
    """Drop the pre-cleaning rows so single-stage tables stay unambiguous."""
    return stats[stats["stage"] == "clean"] if "stage" in stats else stats


def headline_table(stats: pd.DataFrame) -> pd.DataFrame:
    stats = clean_only(stats)
    picks = ["n", "mean", "sd", "p25", "p50", "p75", "p90", "p99", "max",
             "cv", "skew"]
    rows = []
    for label in stats["corpus"].unique():
        sub = stats[stats["corpus"] == label].set_index("metric")
        row = {"corpus": label}
        for metric, short in (("output tokens (y)", "y"),
                              ("input chars (user prompt)", "in_chars"),
                              ("prompt tokens", "prompt_tok")):
            if metric not in sub.index:
                continue
            for p in picks:
                row[f"{short}.{p}"] = sub.loc[metric, p]
        rows.append(row)
    return pd.DataFrame(rows)


def reading_notes(stats: pd.DataFrame, paired_meta, flags, stages=None) -> list[str]:
    """Short deterministic interpretation of the headline numbers."""
    def row(label, metric):
        sub = clean_only(stats)
        sub = sub[(sub["corpus"] == label) & (sub["metric"] == metric)]
        return sub.iloc[0] if len(sub) else None

    labels = list(FRAMES)
    yrows = {l: row(l, "output tokens (y)") for l in labels}
    notes: list[str] = []

    paired_labels = [label_of(k) for k in PAIR if label_of(k) in FRAMES]
    if len(paired_labels) == 2:
        a, b = yrows[paired_labels[0]], yrows[paired_labels[1]]
        notes.append(
            f"**{paired_labels[0]} vs {paired_labels[1]}: same task mix, "
            f"different length profile.** Median {a['p50']:,.0f} vs "
            f"{b['p50']:,.0f} tokens ({b['p50'] / a['p50']:.2f}x), mean "
            f"{a['mean']:,.0f} vs {b['mean']:,.0f} "
            f"({b['mean'] / a['mean']:.2f}x) — the mean gap comes from the "
            "upper tail.")
    for l in [x for x in labels if x not in paired_labels]:
        r, ref = yrows[l], yrows[paired_labels[0]] if paired_labels else None
        extra = (f" (mean {r['mean'] / ref['mean']:.2f}x D1)" if ref is not None
                 else "")
        notes.append(
            f"**{l} is a different population, not a re-run.** Its prompts are "
            "a distinct bench-eval agent-trace set, so it is unpaired with the "
            f"others: median {r['p50']:,.0f}, mean {r['mean']:,.0f}, p99 "
            f"{r['p99']:,.0f}, max {r['max']:,.0f} tokens{extra}.")
    notes.append(
        "**All corpora are strongly right-skewed** (CV "
        + " / ".join(f"{yrows[l]['cv']:.2f}" for l in labels)
        + "; skew " + " / ".join(f"{yrows[l]['skew']:.1f}" for l in labels)
        + ") — a log transform is the natural modelling target.")
    if paired_meta:
        notes.append(
            f"**Per-prompt agreement is weak.** On the "
            f"{paired_meta['n_shared']:,} prompts answered by both D1 and D2, "
            f"Spearman rho = {paired_meta['spearman']:.2f} (rho^2 ~ "
            f"{paired_meta['spearman'] ** 2:.2f}); the paired ratio has IQR "
            f"{paired_meta['q25_ratio']:.2f}–{paired_meta['q75_ratio']:.2f}x. "
            "Cross-model length transfers only weakly.")

    if flags is not None and not flags.empty:
        for _, r in flags.iterrows():
            if r.get("y < 50 tokens (%)", 0) > 2:
                notes.append(
                    f"**Degenerate short turns in {r['corpus']}.** "
                    f"{r['y < 50 tokens (%)']:.1f}% of rows are under 50 tokens "
                    f"({r['empty <think> (%)']:.1f}% carry an empty `<think>` "
                    "block), mostly tool-call-only turns. They anchor the low "
                    "end of the distribution and should be inspected before "
                    "modelling.")

    no_unc = [l for l in labels if META.get(l, {}).get("no_uncapped")]
    if no_unc:
        notes.append(
            "**Censoring caveat.** " + ", ".join(no_unc) + " has no "
            "cap-relaxed re-run, so right-censored rows were dropped instead of "
            "recovered: its upper-tail statistics (p90/p99/max) are biased "
            "downward relative to the corpora measured past the 8k cap and are "
            "not directly comparable.")

    if stages is not None and not stages.empty:
        parts = []
        for label in labels:
            sub = stages[stages["corpus"] == label].set_index("stage")
            if {"raw", "clean"} <= set(sub.index):
                r, c = sub.loc["raw"], sub.loc["clean"]
                parts.append(
                    f"{label.split(' (')[0]}: n {int(r['n']):,} -> "
                    f"{int(c['n']):,}, median {r['p50']:,.0f} -> "
                    f"{c['p50']:,.0f}, p99 {r['p99']:,.0f} -> "
                    f"{c['p99']:,.0f}, mean {r['mean']:,.0f} -> "
                    f"{c['mean']:,.0f}")
        if parts:
            notes.append(
                "**Cleaning moves the numbers, so always state the stage.** "
                + "; ".join(parts)
                + ". `raw` keeps cap-truncated lengths and duplicate retries; "
                "`clean` replaces truncated runs with a cap-relaxed re-run "
                "where one exists and drops the rest.")
    return notes


def write_markdown(stats, tables, funnel_rows, fig_paths, paired_meta, flags,
                   out_dir: Path, stages=None, tt_stage=None, inventory=None):
    lines = ["# Descriptive statistics — three output-length corpora", ""]
    lines += ["Corpora compared throughout:", ""]
    for key, spec in CORPUS_SPECS.items():
        if spec["label"] not in FRAMES:
            continue
        name = spec["label"].rsplit(" (", 1)[0]
        lines.append(f"* **{key}** — {name} (`{spec['run']}`): {spec['blurb']}.")
    lines += [
        "",
        "`D1` and `D2` share the prompt design and are paired on `run_id`; "
        "`D3` has its own prompt set, so its statistics are marginal only. "
        "Counts are post-cleaning (still-censored rows dropped, duplicate "
        "`run_id` collapsed, `y >= 2`). `y` is generated tokens excluding the "
        "prompt, measured after the cap-relaxed re-run where one exists.",
        "",
        "## 1. Prompt design only — the state before any run",
        "",
    ]
    if inventory is not None and not inventory.empty:
        lines += [md_table(inventory, "{:,.0f}"), ""]
        lines += [
            "`prompts` counts rows in `data/prompts.jsonl`: the design itself, "
            "with no model output involved. `median prompt chars` is the raw "
            "rendered prompt length.",
            "",
        ]
    lines += ["## 2. Headline comparison (after cleaning)", ""]
    if paired_meta:
        lines += [
            f"* Prompts shared by D1 and D2: **{paired_meta['n_shared']:,}** "
            f"(Jaccard on `run_id` = {paired_meta['jaccard']:.2f}).",
            f"* Paired Spearman rho of output length = "
            f"**{paired_meta['spearman']:.2f}**; paired length ratio (D2 / D1) "
            f"median **{paired_meta['median_ratio']:.2f}x**, IQR "
            f"{paired_meta['q25_ratio']:.2f}–{paired_meta['q75_ratio']:.2f}x.",
            f"* Prompts shared with D3: **{paired_meta['n_shared_d3']:,}** "
            "(different prompt family — no pairing possible).",
            "",
        ]
    head = headline_table(stats)
    keep = ["corpus", "y.n", "y.mean", "y.sd", "y.p25", "y.p50", "y.p75",
            "y.p90", "y.p99", "y.max", "y.cv", "y.skew",
            "in_chars.p50", "in_chars.p99", "prompt_tok.p50"]
    lines += [md_table(head[[c for c in keep if c in head]], "{:,.1f}"), ""]

    notes = reading_notes(stats, paired_meta, flags, stages)
    if notes:
        lines += ["### Reading notes", ""]
        lines += [f"* {n}" for n in notes]
        lines += [""]

    lines += ["Figures:", ""]
    for p in fig_paths:
        if p is None:
            continue
        lines += [f"![{Path(p).stem}]({Path(p).name})", ""]

    lines += ["## 3. Before vs after cleaning (output tokens)", ""]
    if stages is not None and not stages.empty:
        t = stages.copy()
        t["stage"] = t["stage"].map({"raw": "before (raw merged runs)",
                                      "clean": "after (cleaning pipeline)"})
        lines += [md_table(t, "{:,.1f}"), ""]
        caps = "; ".join(f"{l.split(' (')[0]} max {RAW[l]['y'].max():,.0f}"
                         for l in FRAMES if l in RAW)
        lines += [
            "`before` = `results/merged.jsonl` exactly as recorded: duplicate "
            "retries kept, lengths still bounded by the per-request "
            "`max_tokens` and no cap-relaxed substitution. `after` = the "
            "modelling target used everywhere else in this report.",
            f"Observed raw maxima — {caps} — so the `before` tail simply "
            "stops where each run's cap was.",
            "",
        ]
        if tt_stage is not None and not tt_stage.empty:
            lines += ["**Median output tokens per task type, before vs after "
                      "cleaning** (top 8 per corpus)", ""]
            for label, grp in tt_stage.groupby("corpus", sort=False):
                lines += [f"*{label}*", ""]
                lines += [md_table(grp.drop(columns=["corpus"]), "{:,.0f}"), ""]

    lines += ["## 4. Full quantile table — output tokens (after cleaning)", ""]
    ytab = (clean_only(stats)[clean_only(stats)["metric"] == "output tokens (y)"]
            .drop(columns=["metric"])
            .set_index("corpus").T.reset_index()
            .rename(columns={"index": "stat"}))
    lines += [md_table(ytab), ""]

    lines += ["## 5. Prompt-side statistics (input chars, after cleaning)", ""]
    pt = (clean_only(stats)[clean_only(stats)["metric"] == "input chars (user prompt)"]
          .drop(columns=["metric"]).set_index("corpus").T.reset_index()
          .rename(columns={"index": "stat"}))
    lines += [md_table(pt), ""]

    lines += ["## 6. Prompt-design composition (% of prompts, after cleaning)", ""]
    for name, table in tables.items():
        if table is None or table.empty:
            continue
        t = table.reset_index().rename(columns={table.index.name or "index": name})
        lines += [f"**{name}**", "", md_table(t, "{:.1f}"), ""]

    lines += ["## 7. Cleaning funnel", ""]
    lines += [md_table(funnel_rows), ""]

    if flags is not None and not flags.empty:
        lines += ["## 8. Data-quality flags (after cleaning)", ""]
        lines += [md_table(flags, "{:.1f}"), ""]

    lines += ["## 9. Reproduce", "",
              "```bash",
              "python tools/dataset_stats.py            # all three corpora",
              "python tools/dataset_stats.py --corpora D1 D2",
              "```", ""]
    (out_dir / "dataset_stats.md").write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "reports/figs_dataset_stats"))
    ap.add_argument("--reports-dir", default=str(ROOT / "reports"))
    ap.add_argument("--corpora", nargs="+", default=list(CORPUS_SPECS),
                    choices=list(CORPUS_SPECS), help="subset of corpora to run")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reports = Path(args.reports_dir)

    for key in args.corpora:
        spec = CORPUS_SPECS[key]
        df, fun, meta = load_corpus(spec)
        label = spec["label"]
        FRAMES[label] = df
        RAW[label] = load_raw(spec, meta["design"])
        DESIGN[label] = load_design(meta["design"])
        FUNNELS[label] = fun
        META[label] = {**spec, **meta}
        COLORS[label] = spec["color"]
        print(f"{label}: raw {len(RAW[label]):,} rows (median y = "
              f"{RAW[label]['y'].median():,.0f}) -> clean {len(df):,} rows "
              f"(median y = {df['y'].median():,.0f})"
              + ("  [no uncapped re-run]" if meta["no_uncapped"] else ""),
              flush=True)

    stats = build_stats_table()
    stats["stage"] = "clean"
    raw_stats = []
    for label, raw in RAW.items():
        for metric, col in (("output tokens (y)", "y"),
                            ("input chars (user prompt)", "input_chars"),
                            ("prompt tokens", "prompt_tokens")):
            if col in raw:
                d = describe(raw[col])
                if d:
                    raw_stats.append({"corpus": label, "metric": metric,
                                      **d, "stage": "raw"})
    stats = pd.concat([stats, pd.DataFrame(raw_stats)], ignore_index=True)
    stats.to_csv(reports / "dataset_stats.csv", index=False)

    stages = stage_stats()
    stages.to_csv(reports / "dataset_stats_raw_vs_clean.csv", index=False)

    tables = {c: share(c) for c in ("task_type", "thinking", "language",
                                    "length_bucket", "constraint",
                                    "instruction_style", "domain", "tools")}
    flags = quality_flags()

    funnel_rows = []
    for label, fun in FUNNELS.items():
        for _, r in fun.iterrows():
            funnel_rows.append({"corpus": label, "step": canon_step(r["step"]),
                                "rule": r["step"],
                                "n": int(r["n"]), "dropped": int(r["dropped"])})
    funnel_rows = pd.DataFrame(funnel_rows)

    fig_paths = [fig_prompt_task_counts(out), fig_prompt_lengths_design(out),
                 fig_output_distributions(out), fig_ecdf(out),
                 fig_input_vs_output(out),
                 fig_task_type(out),
                 fig_task_type(out, stage="raw",
                               fname="fig4b_task_type_medians_raw.png"),
                 fig_composition(out), fig_funnel(out), fig_paired(out),
                 fig_raw_vs_clean(out)]
    fig_paths = [p for p in fig_paths if p is not None]

    inventory = prompt_inventory()
    inventory.to_csv(reports / "dataset_prompt_inventory.csv", index=False)

    tt_stage = task_type_stage_table()
    tt_stage.to_csv(reports / "dataset_task_type_before_after.csv", index=False)

    # ---- paired D1/D2 summary (+ overlap check against D3) ------------------
    paired_meta = None
    la, lb = (label_of(k) for k in PAIR)
    if la in FRAMES and lb in FRAMES:
        a = FRAMES[la].set_index("run_id")
        b = FRAMES[lb].set_index("run_id")
        idx = a.index.intersection(b.index)
        if len(idx) > 100:
            ya = a.loc[idx, "y"].to_numpy(float)
            yb = b.loc[idx, "y"].to_numpy(float)
            ratio = yb / np.clip(ya, 1, None)
            union = a.index.union(b.index)
            d3_label = label_of("D3")
            d3_shared = (len(FRAMES[d3_label].set_index("run_id").index
                             .intersection(a.index))
                         if d3_label in FRAMES else 0)
            paired_meta = {
                "n_shared": int(len(idx)),
                "jaccard": float(len(idx) / len(union)),
                "spearman": float(pd.Series(ya).corr(pd.Series(yb),
                                                     method="spearman")),
                "median_ratio": float(np.median(ratio)),
                "q25_ratio": float(np.quantile(ratio, 0.25)),
                "q75_ratio": float(np.quantile(ratio, 0.75)),
                "n_shared_d3": int(d3_shared),
            }

    summary = {
        "corpora": {label: {
            "n_raw": int(len(RAW[label])) if label in RAW else None,
            "n_clean": int(len(df)),
            "median_y_raw": float(RAW[label]["y"].median()) if label in RAW else None,
            "median_y_clean": float(df["y"].median()),
            "mean_y_raw": float(RAW[label]["y"].mean()) if label in RAW else None,
            "mean_y_clean": float(df["y"].mean()),
            "cap_hit_share_raw": float(RAW[label]["truncated"].mean())
            if label in RAW and "truncated" in RAW[label] else None,
            "max_y_clean": float(df["y"].max()),
            "no_uncapped_run": bool(META[label]["no_uncapped"]),
        } for label, df in FRAMES.items()},
        "paired": paired_meta,
        "prompt_design": inventory.to_dict(orient="records"),
        "raw_vs_clean": stages.to_dict(orient="records"),
        "funnel": funnel_rows.to_dict(orient="records"),
        "quality_flags": flags.to_dict(orient="records"),
        "figures": [str(p.relative_to(ROOT)) for p in fig_paths],
    }
    (reports / "dataset_stats.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    write_markdown(stats, tables, funnel_rows, fig_paths, paired_meta, flags,
                   reports, stages, tt_stage, inventory)
    print(f"\nwrote {reports / 'dataset_stats.md'} and {len(fig_paths)} figures")


if __name__ == "__main__":
    main()
