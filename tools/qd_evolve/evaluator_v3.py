#!/usr/bin/env python3
"""v3 evaluator: Pareto-dominance objective against the previous best designs.

v2 improved unseen-benchmark transfer but paid a small in-distribution cost, so
the best v2 design did not dominate the best manual design. v3 makes the
headline target explicit: find a design on the Pareto frontier that matches or
beats every previous best on every reported axis. The objective is normalised
against a FIXED prior-best frontier measured under the same protocol:

  * in-distribution MAE      1,088.58 tokens  (v1 best design, v2 protocol)
  * failure ROC-AUC          0.86036          (v1 best design)
  * LOBO regression MAPE     51.88%           (v2 best design, full 4-fold)
  * LOBO failure AUC         0.630            (v2 best design, full 4-fold)
  * budget score             0.9888           (best manual seed)
  * triage recall@P0.80      0.739            (v1 best design)

fitness_v3 = 0.26*reg_ratio + 0.20*clf_ratio + 0.08*budget_ratio
           + 0.06*triage_ratio + 0.24*lobo_ratio + 0.16*dominance

where every ratio is prior_best/candidate (or candidate/prior_best for the
higher-is-better axes), capped at 1.5, and dominance is the fraction of the four
frontier criteria met (MAE <= 1088.58, AUC >= 0.86036, LOBO MAPE <= 51.88,
LOBO AUC >= 0.630). A candidate with dominance = 1.0 is the target of the run:
it is at least as good as every prior best design on every headline axis.

The v3 search additionally extends the evolvable space with the pre-run LLM
probe feature groups (probes / difficulty / selfest) and the bench_id switch
(see features.py), which the manual and v2 designs could not use.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import evaluator_v2 as V2

# Fixed prior-best frontier (all values measured under the v2 evaluator protocol
# and recorded in reports/qd_evolution/v2_run1/final_comparison.json and
# reports/qd_evolution/v2/validation_results.json).
ANCHORS = {
    "mae": 1088.5762526291899,
    "auc": 0.860360128072021,
    "lobo_mape_pct": 51.875647963697304,
    "lobo_auc": 0.629692697327843,
    "budget_score": 0.9887652613309843,
    "triage_recall": 0.739,
}
WEIGHTS = {"reg": 0.26, "clf": 0.20, "budget": 0.08, "triage": 0.06,
           "lobo": 0.24, "dominance": 0.16}
SUBSCORE_CAP = 1.5
DOMINANCE_CRITERIA = ("mae", "auc", "lobo_mape_pct", "lobo_auc")


def _finite(v):
    try:
        return v is not None and np.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def frontier_criteria(raw):
    """Which of the four headline frontier criteria the candidate meets."""
    crit = {}
    if _finite(raw.get("mae")):
        crit["mae"] = bool(raw["mae"] <= ANCHORS["mae"])
    if _finite(raw.get("auc")):
        crit["auc"] = bool(raw["auc"] >= ANCHORS["auc"])
    if _finite(raw.get("lobo_mape_pct")):
        crit["lobo_mape_pct"] = bool(raw["lobo_mape_pct"] <= ANCHORS["lobo_mape_pct"])
    if _finite(raw.get("lobo_auc")):
        crit["lobo_auc"] = bool(raw["lobo_auc"] >= ANCHORS["lobo_auc"])
    return crit


def score_v3(metrics):
    """Return fitness_v3, sub-scores, dominance and the frontier-criteria flags."""
    raw = metrics.get("raw") or {}
    rel = {}
    if _finite(raw.get("mae")) and raw["mae"] > 0:
        rel["reg"] = ANCHORS["mae"] / raw["mae"]
    if _finite(raw.get("auc")):
        rel["clf"] = raw["auc"] / ANCHORS["auc"]
    if _finite(raw.get("budget_score")) and ANCHORS["budget_score"] > 0:
        rel["budget"] = raw["budget_score"] / ANCHORS["budget_score"]
    if _finite(raw.get("triage_recall")):
        rel["triage"] = raw["triage_recall"] / ANCHORS["triage_recall"]
    lobo_terms = []
    if _finite(raw.get("lobo_mape_pct")) and raw["lobo_mape_pct"] > 0:
        lobo_terms.append(ANCHORS["lobo_mape_pct"] / raw["lobo_mape_pct"])
    if _finite(raw.get("lobo_auc")):
        lobo_terms.append(raw["lobo_auc"] / ANCHORS["lobo_auc"])
    if lobo_terms:
        rel["lobo"] = float(np.mean(lobo_terms))
    crit = frontier_criteria(raw)
    n_met = sum(1 for k in DOMINANCE_CRITERIA if crit.get(k))
    dominance = float(n_met) / len(DOMINANCE_CRITERIA)
    rel["dominance"] = dominance
    for k in rel:
        rel[k] = float(np.clip(rel[k], 0.0, SUBSCORE_CAP))
    total = 0.0
    weight_sum = 0.0
    for k, w in WEIGHTS.items():
        if k in rel:
            total += w * rel[k]
            weight_sum += w
    fitness = float(total / weight_sum) if weight_sum > 0 else None
    return {
        "fitness_v3": fitness,
        "sub_scores": rel,
        "dominance": dominance,
        "frontier_criteria": crit,
        "dominates_prior_frontier": bool(dominance >= 1.0),
        "anchors": dict(ANCHORS),
        "weights": dict(WEIGHTS),
    }


def evaluate_spec_v3(spec, with_lobo=True):
    """Full v3 evaluation: v2 raw metrics + Pareto-dominance fitness."""
    metrics = V2.evaluate_spec_v2(spec, with_lobo=with_lobo)
    scored = score_v3(metrics)
    metrics["fitness_v3"] = scored["fitness_v3"]
    metrics["sub_scores"] = scored["sub_scores"]
    metrics["dominance"] = scored["dominance"]
    metrics["frontier_criteria"] = scored["frontier_criteria"]
    metrics["dominates_prior_frontier"] = scored["dominates_prior_frontier"]
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--no-lobo", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    spec = json.loads(open(args.spec).read())
    if "spec" in spec and "features" not in spec:
        spec = spec["spec"]
    res = evaluate_spec_v3(spec, with_lobo=not args.no_lobo)
    out = json.dumps(res, indent=2, default=str)
    if args.out:
        open(args.out, "w").write(out + "\n")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
