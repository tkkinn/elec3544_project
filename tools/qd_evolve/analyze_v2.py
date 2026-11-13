#!/usr/bin/env python3
"""Analyse a v2 balanced multi-objective QD-Evolve run.

Reads reports/qd_evolution/<run>/ artifacts and produces:
  * analysis_v2.json with per-axis comparisons (in-distribution MAE/AUC,
    budget calibration, triage recall, LOBO transfer), lineage and archive
    statistics, and gains versus the best manual seed and the v1 best design;
  * figures: sub-score trajectory, LOBO-vs-in-distribution scatter,
    budget-vs-fitness scatter, axis comparison bars;
  * a Markdown table snippet for the report.

Optional input: v1_best_v2_metrics.json (the v1 best SPEC re-evaluated under the
v2 protocol, including full 4-fold LOBO) placed in the run directory.

Usage:
  python -m tools.qd_evolve.analyze_v2 --run-dir reports/qd_evolution/v2_run1
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analyze_qd import read_jsonl, summarise_candidate, FAMILIES, REGIMES

ROOT = Path(__file__).resolve().parents[2]


def axis_row(c):
    if c is None:
        return None
    return {
        "id": c.get("id"), "name": c.get("name"), "gen": c.get("gen"),
        "mode": c.get("mode"),
        "fitness_v2": c.get("fitness_v2"),
        "fitness_v1_style": c.get("fitness_v1_style"),
        "sub_scores": c.get("sub_scores"),
        "MAE": c.get("MAE"), "AUC": c.get("AUC"),
        "budget_agg_err_pct": c.get("budget_agg_err_pct"),
        "budget_coverage": c.get("budget_coverage"),
        "triage_recall": c.get("triage_recall"),
        "lobo_mape_pct": c.get("lobo_mape_pct"),
        "lobo_auc": c.get("lobo_auc"),
        "censor_include": c.get("censor_include"),
        "cell": c.get("cell"),
        "spec": c.get("spec"),
    }


def pct_delta(new, old, lower_is_better=False):
    if new is None or old is None:
        return None
    try:
        new = float(new); old = float(old)
    except (TypeError, ValueError):
        return None
    if old == 0:
        return None
    d = (new - old) / abs(old) * 100.0
    return -d if lower_is_better else d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="reports/qd_evolution/v2_run1")
    args = ap.parse_args(argv)
    run = ROOT / args.run_dir
    figs = run / "figs"
    figs.mkdir(parents=True, exist_ok=True)

    log = read_jsonl(run / "search_log.jsonl")
    lineage = read_jsonl(run / "lineage.jsonl")
    gens = read_jsonl(run / "generations.jsonl")
    archive = json.loads((run / "archive.json").read_text()) if (run / "archive.json").exists() else {}
    summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
    v1_path = run / "v1_best_v2_metrics.json"
    v1_best = json.loads(v1_path.read_text()) if v1_path.exists() else None

    cands = [summarise_candidate(r) for r in log]
    by_id = {c["id"]: c for c in cands}
    for edge in lineage:
        c = by_id.get(edge.get("child"))
        if c:
            c["parent_fitness"] = edge.get("parent_fitness")
            c["delta"] = edge.get("delta")
    ok = [c for c in cands if c["status"] == "ok" and c["fitness"] is not None]
    seeds = [c for c in ok if c["gen"] == 0]
    evolved = [c for c in ok if c["gen"] > 0]
    best_seed = max(seeds, key=lambda c: c["fitness"]) if seeds else None
    best_evolved = max(evolved, key=lambda c: c["fitness"]) if evolved else None
    best = max(ok, key=lambda c: c["fitness"]) if ok else None

    axes = ["reg", "clf", "budget", "triage", "lobo"]
    analysis = {
        "run_dir": str(run.relative_to(ROOT)),
        "n_candidates_logged": len(cands),
        "n_valid": len(ok),
        "n_evolved_valid": len(evolved),
        "archive_cells": len(archive),
        "archive_total_cells": len(FAMILIES) * len(REGIMES),
        "modes": dict(Counter(c["mode"] for c in cands)),
        "status": dict(Counter(c["status"] for c in cands)),
        "tokens_total": int(sum(c["tokens"] for c in cands)),
        "generations": gens,
        "summary": summary,
        "best_seed": axis_row(best_seed),
        "best_evolved": axis_row(best_evolved),
        "best_overall": axis_row(best),
        "top_candidates": [axis_row(c) for c in
                           sorted(ok, key=lambda c: c["fitness"], reverse=True)[:15]],
        "archive": {k: {"fitness": v["fitness"],
                        "name": v["spec"].get("name"),
                        "MAE": (v["metrics"].get("regression") or {}).get("MAE"),
                        "AUC": (v["metrics"].get("classification") or {}).get("roc_auc"),
                        "lobo_mape_pct": ((v["metrics"].get("lobo") or {}).get("median_lobo_mape_pct")
                                          if v["metrics"].get("lobo") else None),
                        "lobo_auc": ((v["metrics"].get("lobo") or {}).get("median_lobo_auc")
                                     if v["metrics"].get("lobo") else None)}
                    for k, v in archive.items()},
    }

    # per-axis gains versus the best manual seed
    gains = {}
    if best_seed and best_evolved:
        for key, lower in (("MAE", True), ("AUC", False),
                           ("budget_agg_err_pct", True),
                           ("budget_coverage", False),
                           ("triage_recall", False),
                           ("lobo_mape_pct", True), ("lobo_auc", False)):
            gains[key] = {
                "seed": best_seed.get(key),
                "evolved": best_evolved.get(key),
                "pct_change_improvement": pct_delta(best_evolved.get(key),
                                                    best_seed.get(key), lower),
            }
    analysis["axis_gains_vs_seed"] = gains
    if v1_best:
        analysis["v1_best_v2"] = axis_row({**v1_best,
                                           "id": "v1_best", "gen": "v1",
                                           "mode": "manual_v1"})
        analysis["axis_vs_v1_best"] = {
            key: {"v1": (v1_best.get("raw") or {}).get(key),
                  "evolved": best_evolved.get({"mae": "MAE", "auc": "AUC",
                                              "agg_err_calibrated_pct": "budget_agg_err_pct",
                                              "triage_recall": "triage_recall",
                                              "lobo_mape_pct": "lobo_mape_pct",
                                              "lobo_auc": "lobo_auc"}[key]) if best_evolved else None}
            for key in ("mae", "auc", "agg_err_calibrated_pct",
                        "triage_recall", "lobo_mape_pct", "lobo_auc")}

    # lineage / mode stats
    deltas = [c["delta"] for c in evolved if c["delta"] is not None]
    analysis["lineage_stats"] = {
        "n_edges": len(lineage),
        "frac_improved": float(len([d for d in deltas if d > 0]) / len(deltas)) if deltas else 0.0,
        "improvements_by_mode": dict(Counter(
            c["mode"] for c in evolved if c["delta"] is not None and c["delta"] > 0)),
    }
    (run / "analysis_v2.json").write_text(json.dumps(analysis, indent=2, default=str))

    # ------------------------------- figures ----------------------------- #
    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.25,
                         "font.size": 9})
    # 1. trajectory: best fitness and best sub-scores per generation
    if gens:
        gx = sorted(set(g["gen"] for g in gens))
        best_fit, best_axes = [], {a: [] for a in axes}
        for g in gx:
            gc = [c for c in ok if c["gen"] == g]
            best_fit.append(max((c["fitness"] for c in gc), default=float("nan")))
            for a in axes:
                vals = [(c.get("sub_scores") or {}).get(a) for c in gc]
                vals = [v for v in vals if v is not None]
                best_axes[a].append(max(vals) if vals else float("nan"))
        fig, ax = plt.subplots(figsize=(7.4, 4.2))
        ax.plot(gx, best_fit, "o-", color="#1a202c", label="best fitness_v2")
        colors = {"reg": "#2b6cb0", "clf": "#2f855a", "budget": "#d69e2e",
                  "triage": "#805ad5", "lobo": "#c53030"}
        for a in axes:
            ax.plot(gx, best_axes[a], "--", color=colors[a], label=a + " sub-score")
        ax.set_xlabel("generation"); ax.set_ylabel("score")
        ax.set_title("v2 balanced search: best fitness and per-axis sub-scores")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout(); fig.savefig(figs / "v2_trajectory.png"); plt.close(fig)

    # 2. LOBO transfer vs in-distribution MAE
    pts = [(c["MAE"], c["lobo_mape_pct"], c) for c in ok
           if c["MAE"] and c.get("lobo_mape_pct") and math.isfinite(c["lobo_mape_pct"])]
    if pts:
        fig, ax = plt.subplots(figsize=(7.0, 4.4))
        for mae, lobo, c in pts:
            color = "#cbd5e0" if c["gen"] == 0 else "#2b6cb0"
            ax.scatter(mae, lobo, s=26 if c["gen"] == 0 else 20, color=color,
                       alpha=0.75, edgecolor="k", linewidth=0.3)
        if best_seed:
            ax.scatter(best_seed["MAE"], best_seed.get("lobo_mape_pct"), marker="*",
                       s=220, color="#c53030", label="best manual seed", zorder=5)
        if best_evolved:
            ax.scatter(best_evolved["MAE"], best_evolved.get("lobo_mape_pct"),
                       marker="P", s=140, color="#2f855a", label="best evolved", zorder=5)
        ax.set_xlabel("in-distribution OOF MAE (lower better)")
        ax.set_ylabel("LOBO transfer MAPE % (lower better)")
        ax.set_title("Transfer-aware search: in-distribution fit vs unseen-benchmark MAPE")
        ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(figs / "v2_lobo_scatter.png"); plt.close(fig)

    # 3. budget calibration vs fitness
    pts = [(c["budget_agg_err_pct"], c["fitness"], c) for c in ok
           if c.get("budget_agg_err_pct") is not None]
    if pts:
        fig, ax = plt.subplots(figsize=(6.6, 3.8))
        for err, fit, c in pts:
            color = "#cbd5e0" if c["gen"] == 0 else "#2f855a"
            ax.scatter(err, fit, s=26 if c["gen"] == 0 else 20, color=color,
                       alpha=0.75, edgecolor="k", linewidth=0.3)
        ax.set_xlabel("calibrated aggregate workload error % (lower better)")
        ax.set_ylabel("fitness_v2")
        ax.set_title("Budget calibration vs balanced fitness")
        fig.tight_layout(); fig.savefig(figs / "v2_budget_scatter.png"); plt.close(fig)

    # 4. axis comparison bars (best seed vs best evolved vs v1 best if available)
    if best_seed and best_evolved:
        rows = [("best manual seed", best_seed), ("best evolved", best_evolved)]
        if v1_best:
            rows.append(("v1 best (v2 protocol)", {"MAE": (v1_best.get("raw") or {}).get("mae"),
                                                   "AUC": (v1_best.get("raw") or {}).get("auc"),
                                                   "budget_agg_err_pct": (v1_best.get("raw") or {}).get("agg_err_calibrated_pct"),
                                                   "triage_recall": (v1_best.get("raw") or {}).get("triage_recall"),
                                                   "lobo_mape_pct": (v1_best.get("raw") or {}).get("lobo_mape_pct"),
                                                   "lobo_auc": (v1_best.get("raw") or {}).get("lobo_auc")}))
        metrics = ["MAE", "lobo_mape_pct", "budget_agg_err_pct"]
        labels = ["MAE tokens", "LOBO MAPE %", "budget agg err %"]
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        width = 0.8 / len(rows)
        for i, (name, r) in enumerate(rows):
            vals = [r.get(m) if r.get(m) is not None else 0 for m in metrics]
            xs = np.arange(len(metrics)) + i * width
            ax.bar(xs, vals, width=width, label=name)
        ax.set_xticks(np.arange(len(metrics)) + width * (len(rows) - 1) / 2)
        ax.set_xticklabels(labels)
        ax.set_ylabel("value (lower better)")
        ax.set_title("Cost/transfer/budget axes: manual baseline vs evolved designs")
        ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(figs / "v2_axis_comparison.png"); plt.close(fig)

    # Markdown table
    lines = ["| design | fitness_v2 | in-dist MAE | failure AUC | budget agg err % | triage recall@prec0.8 | LOBO MAPE % | LOBO AUC |",
             "|---|---|---|---|---|---|---|---|"]
    for name, r in ([("best manual seed", best_seed), ("best evolved", best_evolved)] +
                    ([("v1 best (v2 protocol)", {"MAE": (v1_best.get("raw") or {}).get("mae"),
                                                 "AUC": (v1_best.get("raw") or {}).get("auc"),
                                                 "budget_agg_err_pct": (v1_best.get("raw") or {}).get("agg_err_calibrated_pct"),
                                                 "triage_recall": (v1_best.get("raw") or {}).get("triage_recall"),
                                                 "lobo_mape_pct": (v1_best.get("raw") or {}).get("lobo_mape_pct"),
                                                 "lobo_auc": (v1_best.get("raw") or {}).get("lobo_auc"),
                                                 "fitness_v2": None})] if v1_best else [])):
        if r is None:
            continue
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            name,
            "%.4f" % r["fitness_v2"] if r.get("fitness_v2") is not None else "-",
            "%.1f" % r["MAE"] if r.get("MAE") is not None else "-",
            "%.4f" % r["AUC"] if r.get("AUC") is not None else "-",
            "%.2f" % r["budget_agg_err_pct"] if r.get("budget_agg_err_pct") is not None else "-",
            "%.3f" % r["triage_recall"] if r.get("triage_recall") is not None else "-",
            "%.1f" % r["lobo_mape_pct"] if r.get("lobo_mape_pct") is not None else "-",
            "%.3f" % r["lobo_auc"] if r.get("lobo_auc") is not None else "-"))
    (run / "axis_table.md").write_text("\n".join(lines) + "\n")

    print("analysis_v2 written to", run / "analysis_v2.json")
    if best_evolved:
        print("best evolved:", best_evolved["name"], "fitness_v2", round(best_evolved["fitness_v2"], 4),
              "MAE", round(best_evolved["MAE"], 1) if best_evolved["MAE"] else None,
              "LOBO MAPE", best_evolved.get("lobo_mape_pct"),
              "LOBO AUC", best_evolved.get("lobo_auc"))
    if gains:
        print("gains vs seed:", json.dumps({k: v["pct_change_improvement"]
                                           for k, v in gains.items()}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
