#!/usr/bin/env python3
"""Analyze a v3 Pareto-dominance QD-Evolve run.

Produces the run-level analysis used by reports/qd_evolution/report_v3.md:
  * candidate/lineage statistics (per mode, per model, per generation);
  * the archive composition and behaviour-cell coverage;
  * a Pareto comparison of the finalists against the prior-best frontier from
    the v1/v2 runs, including a full 4-fold LOBO re-check of the v3 finalists;
  * figures (fitness/dominance trajectories, Pareto scatters, mode
    effectiveness, archive coverage, feature-group usage).

Usage:
  ../.venv/bin/python -m tools.qd_evolve.analyze_v3 --run-dir reports/qd_evolution/v3_run1
  ../.venv/bin/python -m tools.qd_evolve.analyze_v3 --run-dir ... --no-full-lobo
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:  # noqa: BLE001
    HAS_MPL = False

try:
    from . import evaluator_v2 as V2
    from . import evaluator_v3 as V3
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.qd_evolve import evaluator_v2 as V2
    from tools.qd_evolve import evaluator_v3 as V3

ROOT = Path(__file__).resolve().parents[2]
PRIOR_V2_DIR = ROOT / "reports" / "qd_evolution" / "v2_run1"
PRIOR_V1_DIR = ROOT / "reports" / "qd_evolution" / "run1"

plt_rc = {
    "figure.dpi": 130, "savefig.dpi": 130, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
}
C_MAIN, C_ACC, C_OK, C_MUTED = "#2b6cb0", "#c53030", "#2f855a", "#a0aec0"


def _load_jsonl(path):
    out = []
    if not path.exists():
        return out
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def load_run(run_dir):
    run_dir = Path(run_dir)
    summary = {}
    p = run_dir / "summary.json"
    if p.exists():
        summary = json.loads(p.read_text())
    archive = {}
    pa = run_dir / "archive.json"
    if pa.exists():
        archive = json.loads(pa.read_text())
    ckpt = {}
    pc = run_dir / "checkpoint.json"
    if pc.exists():
        ckpt = json.loads(pc.read_text())
        if not summary:
            summary = {"tokens_total": ckpt.get("tokens_total"),
                       "elapsed_s": ckpt.get("elapsed_s")}
        if not archive:
            archive = ckpt.get("archive") or {}
    return {
        "dir": run_dir,
        "summary": summary,
        "log": _load_jsonl(run_dir / "search_log.jsonl"),
        "lineage": _load_jsonl(run_dir / "lineage.jsonl"),
        "generations": _load_jsonl(run_dir / "generations.jsonl"),
        "best": json.loads((run_dir / "best_spec.json").read_text())
        if (run_dir / "best_spec.json").exists() else None,
        "archive": archive,
    }


def prior_designs():
    """Prior-best designs and their full-protocol metrics (v2 final comparison)."""
    out = {}
    p = PRIOR_V2_DIR / "final_comparison.json"
    if p.exists():
        rows = json.loads(p.read_text())
        for r in rows:
            out[r["name"]] = r
    return out


def run_stats(run):
    log = run["log"]
    ok = [r for r in log if r.get("status") == "ok" and r.get("metrics")]
    modes = defaultdict(lambda: {"n": 0, "improved": 0, "deltas": [],
                                 "archive": 0, "tokens": 0})
    models = defaultdict(lambda: {"n": 0, "improved": 0, "tokens": 0,
                                  "fitness": []})
    for r in ok:
        m = modes[r.get("mode", "?")]
        m["n"] += 1
        m["tokens"] += int((r.get("usage") or {}).get("total_tokens") or 0)
        if r.get("archive_cell"):
            m["archive"] += 1
        if r.get("parent_id") and r.get("fitness") is not None:
            parent = next((x for x in log if x.get("id") == r["parent_id"]), None)
            if parent is not None and parent.get("fitness") is not None:
                d = float(r["fitness"]) - float(parent["fitness"])
                m["deltas"].append(d)
                if d > 0:
                    m["improved"] += 1
        mdl = r.get("model") or "seed/none"
        mm = models[mdl]
        mm["n"] += 1
        mm["tokens"] += int((r.get("usage") or {}).get("total_tokens") or 0)
        mm["fitness"].append(float(r.get("fitness") or float("nan")))
        if r.get("parent_id") and r.get("fitness") is not None:
            parent = next((x for x in log if x.get("id") == r["parent_id"]), None)
            if parent is not None and parent.get("fitness") is not None:
                if float(r["fitness"]) > float(parent["fitness"]):
                    mm["improved"] += 1
    for m in modes.values():
        m["mean_delta"] = float(np.mean(m["deltas"])) if m["deltas"] else None
        m["median_delta"] = float(np.median(m["deltas"])) if m["deltas"] else None
        m["improve_rate"] = (m["improved"] / m["n"]) if m["n"] else 0.0
    stats = {
        "candidates_logged": len(log),
        "evaluated_ok": len(ok),
        "invalid": sum(1 for r in log if r.get("status") == "invalid"),
        "eval_error": sum(1 for r in log if r.get("status") == "eval_error"),
        "modes": {k: v for k, v in sorted(modes.items())},
        "models": {k: {"n": v["n"], "improved": v["improved"],
                       "tokens": v["tokens"],
                       "mean_fitness": float(np.nanmean(v["fitness"])) if v["fitness"] else None}
                   for k, v in sorted(models.items())},
        "lineage_edges": len(run["lineage"]),
        "improved_children": sum(1 for e in run["lineage"] if e.get("improved")),
        "archive_cells": len(run["archive"]),
        "tokens_total": int(run["summary"].get("tokens_total") or 0),
        "elapsed_s": run["summary"].get("elapsed_s"),
        "generations": len(run["generations"]),
    }
    return stats


def pick_finalists(run):
    """Select finalists from the evaluated candidates."""
    ok = [r for r in run["log"] if r.get("status") == "ok" and r.get("metrics")]
    if not ok:
        return []
    def raw(r):
        return r["metrics"].get("raw") or {}
    picks = {}
    def add(name, rec):
        if rec is not None and rec["id"] not in {x["id"] for x in picks.values()}:
            picks[name] = rec
    add("v3_best_dominance", max(ok, key=lambda r: (r["metrics"].get("dominance") or 0,
                                                    r.get("fitness") or -1)))
    add("v3_best_fitness", max(ok, key=lambda r: r.get("fitness") or -1))
    add("v3_best_mae", min(ok, key=lambda r: raw(r).get("mae") or 1e18))
    add("v3_best_lobo", min(ok, key=lambda r: raw(r).get("lobo_mape_pct") or 1e18))
    add("v3_best_auc", max(ok, key=lambda r: raw(r).get("auc") or -1))
    return [{"name": k, "record": v} for k, v in picks.items()]


def full_lobo_check(finalists, folds=None):
    """Re-evaluate finalists' LOBO with the full 4-fold set."""
    folds = folds or V2.LOBO_FOLDS_FULL
    out = []
    for f in finalists:
        t0 = time.time()
        res = V2.lobo_eval(f["record"]["spec"], folds=folds)
        res["runtime_s"] = round(time.time() - t0, 1)
        out.append({"name": f["name"], "id": f["record"]["id"],
                    "spec_name": f["record"]["spec"].get("name"), "lobo": res})
        print("[full-lobo] %-22s median MAPE %.1f AUC %.3f (%.0fs)"
              % (f["name"], res["median_lobo_mape_pct"],
                 res["median_lobo_auc"], res["runtime_s"]), flush=True)
    return out


def comparison_table(run, finalists, full_lobo):
    """Build the final comparison rows (prior designs + v3 finalists)."""
    prior = prior_designs()
    rows = []
    for name, r in prior.items():
        rows.append({
            "design": name,
            "source": "prior",
            "in_dist_MAE": r.get("mae"),
            "failure_AUC": r.get("auc"),
            "LOBO_MAPE_pct": r.get("lobo_mape"),
            "LOBO_AUC": r.get("lobo_auc"),
            "budget_agg_err_pct": r.get("budget_agg_err"),
            "P90_coverage": r.get("budget_coverage"),
            "triage_recall_P80": r.get("triage_recall"),
        })
    lobo_by_name = {x["name"]: x["lobo"] for x in full_lobo}
    for f in finalists:
        m = f["record"]["metrics"]
        lob = lobo_by_name.get(f["name"]) or {}
        raw = m.get("raw") or {}
        rows.append({
            "design": f["name"],
            "spec_name": f["record"]["spec"].get("name"),
            "source": "v3",
            "in_dist_MAE": raw.get("mae"),
            "failure_AUC": raw.get("auc"),
            "LOBO_MAPE_pct": lob.get("median_lobo_mape_pct", raw.get("lobo_mape_pct")),
            "LOBO_AUC": lob.get("median_lobo_auc", raw.get("lobo_auc")),
            "budget_agg_err_pct": raw.get("agg_err_calibrated_pct"),
            "P90_coverage": raw.get("budget_coverage"),
            "triage_recall_P80": raw.get("triage_recall"),
            "fitness_v3": m.get("fitness_v3"),
            "dominance": m.get("dominance"),
            "frontier_criteria": m.get("frontier_criteria"),
        })
    return rows


def frontier_flags(row):
    a = V3.ANCHORS
    return {
        "mae": row.get("in_dist_MAE") is not None and row["in_dist_MAE"] <= a["mae"],
        "auc": row.get("failure_AUC") is not None and row["failure_AUC"] >= a["auc"],
        "lobo_mape": row.get("LOBO_MAPE_pct") is not None and row["LOBO_MAPE_pct"] <= a["lobo_mape_pct"],
        "lobo_auc": row.get("LOBO_AUC") is not None and row["LOBO_AUC"] >= a["lobo_auc"],
    }


def plot_all(run, stats, finalists, comparison, outdir):
    if not HAS_MPL:
        print("[plot] matplotlib unavailable, skipping figures", flush=True)
        return []
    plt.rcParams.update(plt_rc)
    outdir.mkdir(parents=True, exist_ok=True)
    figs = []

    def save(fig, name):
        path = outdir / name
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        figs.append(str(path))
        print("[plot] ->", path, flush=True)

    gens = run["generations"]
    if gens:
        g = [r["gen"] for r in gens]
        best = [r.get("best_fitness") for r in gens]
        fig, ax = plt.subplots(figsize=(6.2, 3.4))
        ax.plot(g, best, marker="o", color=C_MAIN, lw=1.6)
        ax.set_xlabel("generation")
        ax.set_ylabel("best fitness_v3")
        ax.set_title("v3 search: best Pareto fitness over generations")
        save(fig, "best_fitness_v3.png")

    ok = [r for r in run["log"] if r.get("status") == "ok" and r.get("metrics")]
    if ok:
        xs, ys, cs = [], [], []
        for r in ok:
            raw = r["metrics"].get("raw") or {}
            if raw.get("mae") and raw.get("lobo_mape_pct"):
                xs.append(raw["mae"])
                ys.append(raw["lobo_mape_pct"])
                cs.append(r["metrics"].get("dominance") or 0)
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        sc = ax.scatter(xs, ys, c=cs, cmap="viridis", s=26, alpha=0.8)
        cb = fig.colorbar(sc, ax=ax)
        cb.set_label("dominance")
        ax.axvline(V3.ANCHORS["mae"], color=C_ACC, ls="--", lw=1)
        ax.axhline(V3.ANCHORS["lobo_mape_pct"], color=C_ACC, ls="--", lw=1)
        ax.set_xlabel("in-distribution MAE (tokens)")
        ax.set_ylabel("LOBO regression MAPE (%)")
        ax.set_title("Pareto trade-off: cost accuracy vs unseen-benchmark transfer")
        save(fig, "pareto_mae_vs_lobo.png")

    modes = stats.get("modes") or {}
    if modes:
        names = [k for k in modes if modes[k]["n"] > 0]
        rates = [modes[k]["improve_rate"] for k in names]
        fig, ax = plt.subplots(figsize=(6.0, 3.2))
        ax.bar(names, rates, color=C_MAIN, alpha=0.85)
        ax.set_ylabel("improvement rate")
        ax.set_title("Mutation mode effectiveness (improved on parent)")
        ax.set_ylim(0, 1.05)
        for i, r in enumerate(rates):
            ax.text(i, r + 0.02, "%.2f" % r, ha="center", fontsize=8)
        save(fig, "mode_effectiveness.png")

    if gens:
        fig, ax = plt.subplots(figsize=(6.2, 3.4))
        cells = [r.get("archive_cells") for r in gens]
        ax.plot([r["gen"] for r in gens], cells, marker="s", color=C_OK, lw=1.6)
        ax.set_xlabel("generation")
        ax.set_ylabel("MAP-Elites cells filled")
        ax.set_title("Archive coverage over generations")
        save(fig, "archive_coverage.png")

    group_counts = Counter()
    for r in ok:
        beh = r["metrics"].get("behavior") or {}
        for gname in beh.get("feature_groups") or []:
            group_counts[gname] += 1
    if group_counts:
        names, vals = zip(*sorted(group_counts.items(), key=lambda kv: -kv[1]))
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        ax.bar(names, vals, color=C_MUTED, alpha=0.9)
        ax.set_ylabel("candidates")
        ax.set_title("Feature groups used by evaluated candidates")
        ax.tick_params(axis="x", rotation=20)
        save(fig, "feature_group_usage.png")
    return figs


def build_markdown(run, stats, finalists, comparison, figs, full_lobo):
    lines = []
    lines.append("# v3 QD-Evolve run analysis (Pareto-dominance search)")
    lines.append("")
    lines.append("Run directory: `%s`" % run["dir"].name)
    lines.append("")
    lines.append("## Search statistics")
    lines.append("")
    lines.append("- candidates logged: %d (evaluated OK: %d, invalid: %d, eval errors: %d)"
                 % (stats["candidates_logged"], stats["evaluated_ok"],
                    stats["invalid"], stats["eval_error"]))
    lines.append("- generations completed: %d; archive cells filled: %d"
                 % (stats["generations"], stats["archive_cells"]))
    lines.append("- lineage edges: %d; improved children: %d"
                 % (stats["lineage_edges"], stats["improved_children"]))
    lines.append("- LLM tokens: %d; wall time: %ss"
                 % (stats["tokens_total"], stats["elapsed_s"]))
    lines.append("")
    lines.append("### Mutation mode effectiveness")
    lines.append("")
    lines.append("| mode | evaluated | improved | improve rate | mean delta | archive entries |")
    lines.append("|---|---|---|---|---|---|")
    for mode, m in (stats.get("modes") or {}).items():
        lines.append("| %s | %d | %d | %.2f | %s | %d |"
                     % (mode, m["n"], m["improved"], m["improve_rate"],
                        ("%.4f" % m["mean_delta"]) if m["mean_delta"] is not None else "-",
                        m["archive"]))
    lines.append("")
    lines.append("### Model attribution")
    lines.append("")
    lines.append("| model | proposals | improved | tokens |")
    lines.append("|---|---|---|---|")
    for mdl, m in (stats.get("models") or {}).items():
        lines.append("| %s | %d | %d | %d |" % (mdl, m["n"], m["improved"], m["tokens"]))
    lines.append("")
    lines.append("## Finalist comparison (full 4-fold LOBO re-check)")
    lines.append("")
    lines.append("| design | source | in-dist MAE | failure AUC | LOBO MAPE % | LOBO AUC | budget agg err % | P90 cov | triage recall@P0.80 | frontier flags |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in comparison:
        flags = frontier_flags(r)
        flag_str = "/".join("%s:%s" % (k, "Y" if v else "N") for k, v in flags.items())
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                     % (r["design"], r.get("source"),
                        _fmt(r.get("in_dist_MAE")), _fmt(r.get("failure_AUC"), 4),
                        _fmt(r.get("LOBO_MAPE_pct")), _fmt(r.get("LOBO_AUC"), 4),
                        _fmt(r.get("budget_agg_err_pct"), 4),
                        _fmt(r.get("P90_coverage"), 4),
                        _fmt(r.get("triage_recall_P80"), 3), flag_str))
    lines.append("")
    lines.append("Prior-best frontier anchors: " + json.dumps(V3.ANCHORS))
    lines.append("")
    if figs:
        lines.append("## Figures")
        lines.append("")
        for f in figs:
            lines.append("- `%s`" % Path(f).name)
    lines.append("")
    return "\n".join(lines)


def _fmt(x, nd=1):
    if x is None:
        return "-"
    try:
        return ("%." + str(nd) + "f") % float(x)
    except (TypeError, ValueError):
        return str(x)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--no-full-lobo", action="store_true")
    ap.add_argument("--no-figs", action="store_true")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)
    run = load_run(args.run_dir)
    if not run["log"]:
        print("[error] no search_log.jsonl records yet", flush=True)
        return 1
    outdir = Path(args.out_dir) if args.out_dir else run["dir"]
    stats = run_stats(run)
    finalists = pick_finalists(run)
    full_lobo = [] if args.no_full_lobo else full_lobo_check(finalists)
    comparison = comparison_table(run, finalists, full_lobo)
    figs = [] if args.no_figs else plot_all(run, stats, finalists, comparison,
                                            outdir / "figs_v3")
    (outdir / "analysis_v3.json").write_text(json.dumps({
        "stats": stats,
        "finalists": [{"name": f["name"], "id": f["record"]["id"],
                       "spec_name": f["record"]["spec"].get("name"),
                       "spec": f["record"]["spec"],
                       "metrics": f["record"]["metrics"]} for f in finalists],
        "full_lobo": full_lobo,
        "comparison": comparison,
        "anchors": V3.ANCHORS,
        "figures": figs,
    }, indent=2, default=str))
    md = build_markdown(run, stats, finalists, comparison, figs, full_lobo)
    (outdir / "analysis_v3.md").write_text(md + "\n")
    (outdir / "final_comparison_v3.md").write_text(md + "\n")
    print("[done] wrote analysis_v3.json / analysis_v3.md in", outdir, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
