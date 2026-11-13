#!/usr/bin/env python3
"""Analyse a QD-Evolve run: quality-diversity statistics, lineage, figures.

Reads reports/qd_evolution/<run>/ (search_log.jsonl, lineage.jsonl,
generations.jsonl, summary.json, archive.json) and writes analysis.json plus
figures into <run>/figs/.

Usage:
  python -m tools.qd_evolve.analyze_qd --run-dir reports/qd_evolution/run1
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

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ["boosting", "forest", "linear", "tree", "kernel", "nn", "other"]
REGIMES = ["structural", "config", "text", "meta", "tfidf", "embeddings",
           "extra", "other"]


def read_jsonl(path):
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _first(*vals):
    for v in vals:
        if v is not None:
            return v
    return None


def summarise_candidate(rec):
    m = rec.get("metrics") or {}
    reg = m.get("regression") or {}
    clf = m.get("classification") or {}
    beh = m.get("behavior") or {}
    budget = m.get("budget") or {}
    triage = m.get("triage") or {}
    lobo = m.get("lobo") or {}
    raw = m.get("raw") or {}
    spec = rec.get("spec") or {}
    sub = rec.get("sub_scores") or m.get("sub_scores") or {}
    return {
        "id": rec.get("id"), "gen": rec.get("gen"), "island": rec.get("island"),
        "mode": rec.get("mode"), "status": rec.get("status"),
        "name": spec.get("name"), "fitness": rec.get("fitness"),
        "MAE": reg.get("MAE"), "AUC": clf.get("roc_auc"),
        "MAPE_pct": reg.get("MAPE_pct"), "agg_err_pct": reg.get("agg_err_pct"),
        "f1_tuned": clf.get("f1_tuned"),
        "reg_family": beh.get("reg_family"),
        "feature_regime": beh.get("feature_regime"),
        "cell": rec.get("archive_cell"),
        "parent_id": rec.get("parent_id"),
        "parent_fitness": None,
        "delta": None,
        "tokens": int((rec.get("usage") or {}).get("total_tokens") or 0),
        "latency_s": rec.get("latency_s"),
        "n_features": beh.get("n_features"),
        "rationale": rec.get("rationale"),
        "spec": spec,
        # v2 axes (present only for v2 runs / v2-evaluated records)
        "fitness_v2": _first(rec.get("fitness"), m.get("fitness_v2")),
        "fitness_v1_style": _first(rec.get("fitness_v1_style"),
                                   m.get("fitness_v1_style")),
        "sub_scores": sub,
        "lobo_mape_pct": _first(lobo.get("median_lobo_mape_pct"),
                                raw.get("lobo_mape_pct")),
        "lobo_auc": _first(lobo.get("median_lobo_auc"), raw.get("lobo_auc")),
        "budget_agg_err_pct": _first(budget.get("agg_err_calibrated_pct"),
                                     raw.get("agg_err_calibrated_pct")),
        "budget_coverage": budget.get("upper_bound_coverage"),
        "triage_recall": _first(triage.get("mean_recall_at_prec80"),
                                raw.get("triage_recall")),
        "censor_include": beh.get("censor_include"),
        "model": rec.get("model"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="reports/qd_evolution/run1")
    args = ap.parse_args(argv)
    run = ROOT / args.run_dir
    figs = run / "figs"
    figs.mkdir(parents=True, exist_ok=True)

    log = read_jsonl(run / "search_log.jsonl")
    lineage = read_jsonl(run / "lineage.jsonl")
    gens = read_jsonl(run / "generations.jsonl")
    summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
    archive = json.loads((run / "archive.json").read_text()) if (run / "archive.json").exists() else {}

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

    analysis = {
        "run_dir": str(run.relative_to(ROOT)),
        "n_candidates_logged": len(cands),
        "n_valid": len(ok),
        "n_invalid_or_error": len(cands) - len(ok),
        "n_evolved_valid": len(evolved),
        "best_seed": best_seed,
        "best_evolved": best_evolved,
        "best_overall": best,
        "archive_cells": len(archive),
        "archive_total_cells": len(FAMILIES) * len(REGIMES),
        "modes": dict(Counter(c["mode"] for c in cands)),
        "status": dict(Counter(c["status"] for c in cands)),
        "tokens_total": int(sum(c["tokens"] for c in cands)),
        "tokens_per_candidate_mean": float(np.mean([c["tokens"] for c in cands])) if cands else 0,
        "generations": gens,
        "summary": summary,
        "top_candidates": sorted(ok, key=lambda c: c["fitness"], reverse=True)[:15],
        "pareto": [],
        "lineage_stats": {},
    }

    # Pareto front over (MAE low, AUC high)
    pts = sorted([(c["MAE"], -c["AUC"], c) for c in ok if c["MAE"] and c["AUC"]],
                 key=lambda t: (t[0], t[1]))
    pareto = []
    best_auc = -1.0
    for mae, neg_auc, c in pts:
        if -neg_auc > best_auc:
            best_auc = -neg_auc
            pareto.append({"id": c["id"], "name": c["name"], "gen": c["gen"],
                           "fitness": c["fitness"], "MAE": mae, "AUC": -neg_auc,
                           "cell": c["cell"]})
    analysis["pareto"] = pareto

    # lineage statistics
    deltas = [c["delta"] for c in evolved if c["delta"] is not None]
    improved = [d for d in deltas if d > 0]
    analysis["lineage_stats"] = {
        "n_edges": len(lineage),
        "mean_delta": float(np.mean(deltas)) if deltas else 0.0,
        "frac_improved": float(len(improved) / len(deltas)) if deltas else 0.0,
        "best_delta": float(max(deltas)) if deltas else 0.0,
        "improvements_by_mode": dict(Counter(
            c["mode"] for c in evolved if c["delta"] is not None and c["delta"] > 0)),
        "attempt_repairs": int(sum(len(c.get("attempts") or []) - 1
                                   for c in cands if c.get("attempts"))),
    }

    # archive cell coverage
    occ = defaultdict(list)
    for cell, rec in archive.items():
        occ[cell].append(rec)
    analysis["archive_cells_detail"] = {
        cell: {"n": len(v), "best_fitness": max(r["fitness"] for r in v)}
        for cell, v in occ.items()
    }

    (run / "analysis.json").write_text(json.dumps(analysis, indent=2, default=str))

    # ------------------------------- figures ----------------------------- #
    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.25,
                         "font.size": 9})

    # 1. fitness / archive trajectory
    if gens:
        gx = [g["gen"] for g in gens]
        bf = [g["best_fitness"] for g in gens]
        ac = [g["archive_cells"] for g in gens]
        tk = [g.get("tokens_this_gen", 0) for g in gens]
        fig, ax1 = plt.subplots(figsize=(7.2, 4.0))
        ax1.plot(gx, bf, "o-", color="#2b6cb0", label="best fitness")
        if best_seed:
            ax1.axhline(best_seed["fitness"], ls="--", color="#c53030",
                        label=f"best manual seed ({best_seed['fitness']:.3f})")
        ax1.set_xlabel("generation"); ax1.set_ylabel("best fitness")
        ax1.legend(loc="upper left", fontsize=7)
        ax2 = ax1.twinx()
        ax2.plot(gx, ac, "s--", color="#2f855a", label="archive cells")
        ax2.set_ylabel("archive cells")
        ax2.legend(loc="lower right", fontsize=7)
        ax1.set_title("QD-Evolve trajectory: quality and archive coverage")
        fig.tight_layout(); fig.savefig(figs / "fitness_trajectory.png"); plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        ax.bar([str(g) for g in gx], tk, color="#805ad5", alpha=0.85)
        ax.set_xlabel("generation"); ax.set_ylabel("LLM tokens")
        ax.set_title("Mutation tokens per generation")
        fig.tight_layout(); fig.savefig(figs / "tokens_per_gen.png"); plt.close(fig)

    # 2. quality-diversity scatter: MAE vs AUC
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    for c in cands:
        if c["status"] != "ok" or not c["MAE"]:
            continue
        color = "#cbd5e0" if c["gen"] == 0 else "#2b6cb0"
        ax.scatter(c["MAE"], c["AUC"], s=28 if c["gen"] == 0 else 22,
                   color=color, alpha=0.75, edgecolor="k", linewidth=0.3)
    if best_seed:
        ax.scatter(best_seed["MAE"], best_seed["AUC"], marker="*", s=220,
                   color="#c53030", label="best manual seed", zorder=5)
    if best_evolved:
        ax.scatter(best_evolved["MAE"], best_evolved["AUC"], marker="P", s=140,
                   color="#2f855a", label="best evolved", zorder=5)
    if pareto:
        px = [p["MAE"] for p in pareto]; py = [p["AUC"] for p in pareto]
        ax.plot(px, py, "--", color="#2f855a", lw=1, label="Pareto front")
    ax.set_xlabel("OOF MAE (tokens, lower is better)")
    ax.set_ylabel("failure ROC-AUC (higher is better)")
    ax.set_title("Quality-diversity cloud of evaluated candidates")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(figs / "qd_scatter.png"); plt.close(fig)

    # 3. archive heatmap (best fitness per family x regime)
    grid = np.full((len(FAMILIES), len(REGIMES)), np.nan)
    for cell, rec in archive.items():
        fam, reg = cell.split("/", 1)
        if fam in FAMILIES and reg in REGIMES:
            grid[FAMILIES.index(fam), REGIMES.index(reg)] = rec["fitness"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    im = ax.imshow(grid, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(REGIMES))); ax.set_xticklabels(REGIMES, rotation=40, ha="right", fontsize=7)
    ax.set_yticks(range(len(FAMILIES))); ax.set_yticklabels(FAMILIES, fontsize=7)
    for i in range(len(FAMILIES)):
        for j in range(len(REGIMES)):
            if not math.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center",
                        fontsize=6, color="white")
    ax.set_title("MAP-Elites archive: best fitness per (reg family, feature regime)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="fitness")
    fig.tight_layout(); fig.savefig(figs / "archive_heatmap.png"); plt.close(fig)

    # 4. mutation outcomes by mode
    modes = [m for m in ["exploit", "feature", "model", "combine", "refine", "seed"]]
    deltas_by_mode = defaultdict(list)
    for c in evolved:
        if c["delta"] is not None:
            deltas_by_mode[c["mode"]].append(c["delta"])
    if deltas_by_mode:
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        xs = [m for m in modes if m in deltas_by_mode]
        vals = [deltas_by_mode[m] for m in xs]
        ax.boxplot(vals)
        ax.set_xticks(range(1, len(xs) + 1))
        ax.set_xticklabels(xs)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel("fitness delta vs parent")
        ax.set_title("Mutation outcome by search mode")
        fig.tight_layout(); fig.savefig(figs / "delta_by_mode.png"); plt.close(fig)

    print("analysis written to", run / "analysis.json")
    if best:
        print("best:", best["name"], "fitness", round(best["fitness"], 4),
              "MAE", round(best["MAE"], 1), "AUC", round(best["AUC"], 4),
              "cell", best["cell"])
    if best_seed and best_evolved:
        print("improvement over best seed: %+.4f" % (best_evolved["fitness"] - best_seed["fitness"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
