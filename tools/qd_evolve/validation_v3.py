#!/usr/bin/env python3
"""Validation v3: ablations, protocol checks, significance and decision value.

Independent checks for the v3 Pareto-dominance study:
  TASK A  Probe-group ablation on the v3 best design: remove / add the pre-run
          LLM probe groups (difficulty, probes, selfest) and measure the effect
          on in-distribution MAE/AUC, LOBO transfer, budget and triage.
  TASK B  bench_id ablation: does dropping benchmark identity improve transfer?
  TASK C  Per-fold TF-IDF/SVD refit protocol check (reuses validation_v2.run_task1)
          on the v3 best design.
  TASK D  Paired bootstrap significance of the v3 best design versus the v1 and
          v2 prior-best designs (OOF absolute errors and failure AUC).
  TASK E  Decision-value simulation: failure-review triage at fixed review
          capacity (risk-only, expected-waste and cost-only ranking) compared
          with random and benchmark-prior baselines.

Outputs:
  reports/qd_evolution/v3/validation_v3.json
  reports/qd_evolution/v3/validation_v3.md

Run from the project root after a v3 run exists:
  ../.venv/bin/python -m tools.qd_evolve.validation_v3
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:  # noqa: BLE001
    HAS_MPL = False

try:
    from . import evaluator as E
    from . import evaluator_v2 as V2
    from . import evaluator_v3 as V3
    from . import features as F
    from . import validation_v2 as VV2
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.qd_evolve import evaluator as E
    from tools.qd_evolve import evaluator_v2 as V2
    from tools.qd_evolve import evaluator_v3 as V3
    from tools.qd_evolve import features as F
    from tools.qd_evolve import validation_v2 as VV2

ROOT = Path(__file__).resolve().parents[2]
RNG = 42
PROBE_GROUPS = ("probes", "difficulty", "selfest")
REVIEW_CAPACITIES = (0.05, 0.10, 0.20, 0.30)


def _log(msg):
    print(msg, flush=True)


def load_v3_best(run_dir):
    run_dir = Path(run_dir)
    analysis = run_dir / "analysis_v3.json"
    if analysis.exists():
        data = json.loads(analysis.read_text())
        for f in data.get("finalists", []):
            if f["name"] == "v3_best_dominance":
                return f["spec"], f.get("metrics")
    best = run_dir / "best_spec.json"
    if best.exists():
        payload = json.loads(best.read_text())
        return payload["spec"], payload.get("metrics")
    raise SystemExit("no v3 best spec found in " + str(run_dir))


def load_prior_specs():
    out = {}
    p1 = ROOT / "reports" / "qd_evolution" / "run1" / "best_spec.json"
    if p1.exists():
        out["v1_best"] = json.loads(p1.read_text())["spec"]
    p2 = ROOT / "reports" / "qd_evolution" / "v2_run1" / "best_spec.json"
    if p2.exists():
        out["v2_best"] = json.loads(p2.read_text())["spec"]
    return out


def _variant(spec, name, groups=None, bench_id=None):
    s = copy.deepcopy(spec)
    s["name"] = name
    if groups is not None:
        s["features"]["groups"] = groups
    if bench_id is not None:
        s["features"]["bench_id"] = bench_id
    return s


def eval_variant(spec, label):
    """Evaluate one SPEC under the v2/v3 protocol and return a compact record."""
    t0 = time.time()
    m = V2.evaluate_spec_v2(spec, with_lobo=True)
    scored = V3.score_v3(m)
    raw = m.get("raw") or {}
    return {
        "label": label,
        "spec_name": spec.get("name"),
        "feature_groups": list(spec["features"]["groups"]),
        "bench_id": spec["features"].get("bench_id", True),
        "MAE": raw.get("mae"),
        "AUC": raw.get("auc"),
        "LOBO_MAPE_pct": raw.get("lobo_mape_pct"),
        "LOBO_AUC": raw.get("lobo_auc"),
        "budget_agg_err_pct": raw.get("agg_err_calibrated_pct"),
        "P90_coverage": raw.get("budget_coverage"),
        "triage_recall_P80": raw.get("triage_recall"),
        "fitness_v3": scored["fitness_v3"],
        "dominance": scored["dominance"],
        "frontier_criteria": scored["frontier_criteria"],
        "runtime_s": round(time.time() - t0, 1),
    }


def task_a_probe_ablation(v3_spec):
    _log("[task A] probe-group ablation on the v3 best design")
    groups = list(v3_spec["features"]["groups"])
    base = [g for g in groups if g not in PROBE_GROUPS]
    rows = []
    rows.append(eval_variant(_variant(v3_spec, "v3_best_reference"), "v3_best_reference"))
    variants = [
        ("base_no_probes", base, None),
        ("plus_difficulty", base + ["difficulty"], None),
        ("plus_probes", base + ["probes"], None),
        ("plus_selfest", base + ["selfest"], None),
        ("plus_difficulty_selfest", base + ["difficulty", "selfest"], None),
        ("plus_all_probes", base + ["difficulty", "probes", "selfest"], None),
        ("plus_all_probes_no_bench", base + ["difficulty", "probes", "selfest"], False),
    ]
    for label, g, bid in variants:
        rows.append(eval_variant(_variant(v3_spec, "abl_" + label, g, bid), label))
        _log("  %-26s MAE %.1f AUC %.4f LOBO %.1f/%.3f"
             % (label, rows[-1]["MAE"] or float("nan"), rows[-1]["AUC"] or float("nan"),
                rows[-1]["LOBO_MAPE_pct"] or float("nan"),
                rows[-1]["LOBO_AUC"] or float("nan")))
    return rows


def task_b_bench_ablation(v3_spec):
    _log("[task B] bench_id ablation on the v3 best design")
    if "structural" not in v3_spec["features"]["groups"]:
        return []
    rows = []
    rows.append(eval_variant(_variant(v3_spec, "bench_id_true", None, True), "bench_id_true"))
    rows.append(eval_variant(_variant(v3_spec, "bench_id_false", None, False), "bench_id_false"))
    for r in rows:
        _log("  %-14s MAE %.1f AUC %.4f LOBO %.1f/%.3f"
             % (r["label"], r["MAE"] or float("nan"), r["AUC"] or float("nan"),
                r["LOBO_MAPE_pct"] or float("nan"), r["LOBO_AUC"] or float("nan")))
    return rows


def task_c_protocol_check(v3_spec, v3_metrics):
    _log("[task C] per-fold TF-IDF/SVD protocol check on the v3 best design")
    df = F.load_table()
    payload = {"spec": v3_spec, "metrics": v3_metrics}
    res = VV2.run_task1(payload, df, E.N_FOLDS)
    return res


_OOF_CACHE = {}


def _spec_key(spec):
    return json.dumps(spec, sort_keys=True)


def oof_predictions(spec):
    """OOF predictions for regression (non-censored) and failure classification."""
    key = _spec_key(spec)
    if key in _OOF_CACHE:
        return _OOF_CACHE[key]
    df = F.load_table()
    X, cat_cols, num_cols, _ = F.build_matrix(spec)
    reg, _, p_reg, y_reg, fold_ids, _ = V2._regression_oof_v2(
        df, X, cat_cols, num_cols, spec)
    clf, _, p_clf, y_clf, bench, _ = V2._classification_oof_v2(
        df, X, cat_cols, num_cols, spec)
    out = {"df": df, "p_reg": p_reg, "y_reg": y_reg, "p_clf": p_clf,
           "y_clf": y_clf, "bench": bench}
    _OOF_CACHE[key] = out
    return out


def _bootstrap_ci(deltas, alpha=0.05):
    deltas = np.asarray(deltas, float)
    lo = float(np.quantile(deltas, alpha / 2))
    hi = float(np.quantile(deltas, 1 - alpha / 2))
    # one-sided p-value for "candidate better" (delta < 0 for errors)
    p = float(np.mean(deltas >= 0))
    return {"mean": float(np.mean(deltas)), "ci95": [lo, hi],
            "p_one_sided": p, "n_boot": int(len(deltas))}


def task_d_significance(v3_spec, prior_specs):
    _log("[task D] paired bootstrap significance vs prior designs")
    preds = {"v3_best": oof_predictions(v3_spec)}
    for name, spec in prior_specs.items():
        preds[name] = oof_predictions(spec)
    rng = np.random.default_rng(RNG)
    out = {"regression": {}, "classification": {}}
    v3 = preds["v3_best"]
    ae3 = np.abs(v3["p_reg"] - v3["y_reg"])
    for name in prior_specs:
        other = preds[name]
        ae = np.abs(other["p_reg"] - other["y_reg"])
        n = len(ae3)
        deltas = []
        for _ in range(1000):
            idx = rng.integers(0, n, n)
            deltas.append(float(ae3[idx].mean() - ae[idx].mean()))
        out["regression"][name] = _bootstrap_ci(deltas)
        # AUC bootstrap on the classification rows
        deltas_auc = []
        yc = v3["y_clf"]
        n_c = len(yc)
        for _ in range(1000):
            idx = rng.integers(0, n_c, n_c)
            if len(set(yc[idx])) < 2:
                continue
            auc3 = roc_auc_score(yc[idx], v3["p_clf"][idx])
            aucO = roc_auc_score(yc[idx], other["p_clf"][idx])
            deltas_auc.append(float(auc3 - aucO))
        # for AUC, "candidate better" means delta > 0; flip sign for the helper
        out["classification"][name] = _bootstrap_ci([-d for d in deltas_auc])
        _log("  vs %-8s dMAE %.2f [%.2f, %.2f] p=%.3f | dAUC %.4f"
             % (name, out["regression"][name]["mean"],
                out["regression"][name]["ci95"][0], out["regression"][name]["ci95"][1],
                out["regression"][name]["p_one_sided"],
                -out["classification"][name]["mean"]))
    return out


def task_e_decision_value(v3_spec, prior_specs):
    """Failure-review triage value at fixed review capacity."""
    _log("[task E] decision-value simulation (triage at fixed review capacity)")
    preds = {"v3_best": oof_predictions(v3_spec)}
    for name, spec in prior_specs.items():
        preds[name] = oof_predictions(spec)
    df = preds["v3_best"]["df"]
    nonc = df.index[df["any_length"] == 0]
    y_cost = df.loc[nonc, "y_tokens"].to_numpy(float)
    y_fail = preds["v3_best"]["y_clf"]
    bench = np.asarray(preds["v3_best"]["bench"])
    # map the regression OOF predictions (non-censored order) onto df positions
    df_pos = {idx: i for i, idx in enumerate(df.index)}
    reg_to_df = np.array([df_pos[idx] for idx in nonc])
    y_fail_nc = y_fail[reg_to_df]
    bench_nc = bench[reg_to_df]
    results = {}
    for name, p in preds.items():
        p_cost = p["p_reg"]
        p_fail_nc = p["p_clf"][reg_rows]
        p_cost_cal = np.clip(p_cost, 0, None)
        # calibrated aggregate factor (leave-one-fold-out style global factor)
        factor = float(y_cost.sum() / max(1e-9, p_cost_cal.sum()))
        p_cost_cal = p_cost_cal * factor
        policies = {
            "risk_only": p_fail_nc,
            "expected_waste": p_fail_nc * p_cost_cal,
            "cost_only": p_cost_cal,
        }
        rng = np.random.default_rng(RNG)
        random_scores = rng.random(len(y_cost))
        bench_fail = np.array([float(y_fail_nc[bench_nc == b].mean()) for b in bench_nc])
        policies["random"] = random_scores
        policies["bench_prior"] = bench_fail
        rows = []
        n = len(y_cost)
        for cap in REVIEW_CAPACITIES:
            k = max(1, int(round(cap * n)))
            for pol, score in policies.items():
                order = np.argsort(-score, kind="stable")[:k]
                flagged_fail = y_fail_nc[order] == 1
                recall = float(flagged_fail.sum() / max(1, y_fail_nc.sum()))
                precision = float(flagged_fail.mean())
                wasted_caught = float(y_cost[order][flagged_fail].sum())
                review_cost = float(y_cost[order].sum())
                rows.append({
                    "capacity": cap, "policy": pol, "flagged": int(k),
                    "failure_recall": recall, "precision": precision,
                    "wasted_tokens_caught": wasted_caught,
                    "review_tokens": review_cost,
                    "wasted_per_review_token": float(wasted_caught / max(1.0, review_cost)),
                })
        results[name] = rows
        _log("  %-8s at 20%% capacity: risk recall %.3f, expected-waste recall %.3f"
             % (name,
                next(r["failure_recall"] for r in rows if r["capacity"] == 0.20 and r["policy"] == "risk_only"),
                next(r["failure_recall"] for r in rows if r["capacity"] == 0.20 and r["policy"] == "expected_waste")))
    return {"total_runs": int(len(y_cost)), "total_wasted_tokens": float(y_cost[y_fail_nc == 1].sum()),
            "results": results}


def task_f_per_benchmark(v3_spec, prior_specs):
    """Per-benchmark error/AUC comparison and predicted-cost risk coupling."""
    _log("[task F] per-benchmark breakdown and risk coupling")
    preds = {"v3_best": oof_predictions(v3_spec)}
    for name, spec in prior_specs.items():
        preds[name] = oof_predictions(spec)
    df = preds["v3_best"]["df"]
    nonc = df.index[df["any_length"] == 0]
    df_pos = {idx: i for i, idx in enumerate(df.index)}
    reg_to_df = np.array([df_pos[idx] for idx in nonc])
    bench_all = np.asarray(preds["v3_best"]["bench"])
    out = {"regression": {}, "classification": {}, "risk_coupling": {}}
    for name, p in preds.items():
        y_cost = df.loc[nonc, "y_tokens"].to_numpy(float)
        ae = np.abs(np.clip(p["p_reg"], 0, None) - y_cost)
        bench_nc = bench_all[reg_to_df]
        rows = []
        for b in sorted(set(bench_nc.tolist())):
            mask = bench_nc == b
            if mask.sum() < 15:
                continue
            rows.append({"bench": b, "n": int(mask.sum()),
                         "MAE": float(ae[mask].mean())})
        out["regression"][name] = rows
        yf = p["y_clf"]
        pf = p["p_clf"]
        crow = []
        for b in sorted(set(bench_all.tolist())):
            mask = bench_all == b
            if mask.sum() < 30 or len(set(yf[mask].tolist())) < 2:
                continue
            crow.append({"bench": b, "n": int(mask.sum()),
                         "auc": float(roc_auc_score(yf[mask], pf[mask])),
                         "fail_rate": float(yf[mask].mean())})
        out["classification"][name] = crow
    # risk coupling for the v3 design: failure rate by predicted-cost quintile
    v3 = preds["v3_best"]
    y_cost = df.loc[nonc, "y_tokens"].to_numpy(float)
    pc = np.clip(v3["p_reg"], 0, None)
    yf_nc = v3["y_clf"][reg_to_df]
    order = np.argsort(pc)
    q = np.array_split(order, 5)
    out["risk_coupling"] = [{"quintile": i + 1, "n": int(len(ix)),
                             "mean_pred_cost": float(pc[ix].mean()),
                             "observed_fail_rate": float(yf_nc[ix].mean())}
                            for i, ix in enumerate(q)]
    return out


def plot_validation(out, outdir):
    if not HAS_MPL:
        return []
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 130, "axes.grid": True,
                         "grid.alpha": 0.25, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 9})
    figs = []

    def save(fig, name):
        path = outdir / name
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        figs.append(str(path))

    rows = out.get("probe_ablation") or []
    if rows:
        labels = [r["label"] for r in rows]
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))
        axes[0].bar(range(len(rows)), [r["MAE"] or 0 for r in rows], color="#2b6cb0")
        axes[0].set_title("in-distribution MAE (tokens)")
        axes[1].bar(range(len(rows)), [r["AUC"] or 0 for r in rows], color="#2f855a")
        axes[1].set_title("failure ROC-AUC")
        axes[1].set_ylim(0.82, 0.88)
        axes[2].bar(range(len(rows)), [r["LOBO_MAPE_pct"] or 0 for r in rows], color="#c53030")
        axes[2].set_title("LOBO regression MAPE (%)")
        for ax in axes:
            ax.set_xticks(range(len(rows)))
            ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
        fig.suptitle("Probe-group ablation on the v3 best design", y=1.02)
        save(fig, "probe_ablation.png")

    dv = out.get("decision_value") or {}
    if dv.get("results"):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
        styles = {"v3_best": ("#2b6cb0", "-", "o"), "v1_best": ("#c53030", "--", "s"),
                  "v2_best": ("#2f855a", ":", "^")}
        for name, rows in dv["results"].items():
            color, ls, mk = styles.get(name, ("#718096", "-.", "d"))
            for pol, alpha in (("risk_only", 1.0), ("expected_waste", 0.55)):
                sub = [r for r in rows if r["policy"] == pol]
                if not sub:
                    continue
                axes[0].plot([100 * r["capacity"] for r in sub],
                             [r["failure_recall"] for r in sub],
                             color=color, ls=ls, marker=mk, alpha=alpha,
                             label=name + " / " + pol)
                axes[1].plot([100 * r["capacity"] for r in sub],
                             [r["wasted_per_review_token"] for r in sub],
                             color=color, ls=ls, marker=mk, alpha=alpha)
        axes[0].set_xlabel("review capacity (%)")
        axes[0].set_ylabel("failure recall")
        axes[0].set_title("Failures caught at fixed review capacity")
        axes[0].legend(fontsize=6)
        axes[1].set_xlabel("review capacity (%)")
        axes[1].set_ylabel("wasted tokens caught / reviewed token")
        axes[1].set_title("Waste avoided per reviewed token")
        save(fig, "decision_value.png")
    return figs


def _fmt(x, nd=1):
    if x is None:
        return "-"
    try:
        return ("%." + str(nd) + "f") % float(x)
    except (TypeError, ValueError):
        return str(x)


def build_markdown(out):
    lines = ["# v3 validation: ablations, protocol, significance, decision value", ""]
    if "probe_ablation" in out:
        lines += ["## A. Probe-group ablation on the v3 best design", "",
                  "| variant | MAE | AUC | LOBO MAPE % | LOBO AUC | budget err % | P90 cov | triage recall | fitness_v3 | dominance |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in out["probe_ablation"]:
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                         % (r["label"], _fmt(r["MAE"]), _fmt(r["AUC"], 4),
                            _fmt(r["LOBO_MAPE_pct"]), _fmt(r["LOBO_AUC"], 4),
                            _fmt(r["budget_agg_err_pct"], 4), _fmt(r["P90_coverage"], 4),
                            _fmt(r["triage_recall_P80"], 3), _fmt(r["fitness_v3"], 4),
                            _fmt(r["dominance"], 2)))
        lines.append("")
    if "bench_ablation" in out and out["bench_ablation"]:
        lines += ["## B. bench_id ablation", "",
                  "| variant | MAE | AUC | LOBO MAPE % | LOBO AUC |", "|---|---|---|---|---|"]
        for r in out["bench_ablation"]:
            lines.append("| %s | %s | %s | %s | %s |"
                         % (r["label"], _fmt(r["MAE"]), _fmt(r["AUC"], 4),
                            _fmt(r["LOBO_MAPE_pct"]), _fmt(r["LOBO_AUC"], 4)))
        lines.append("")
    if "protocol_check" in out:
        lines += ["## C. Per-fold TF-IDF/SVD protocol check", ""]
        for s in out["protocol_check"].get("specs", []):
            lines.append("- %s: global MAE %s -> train-fold-only MAE %s (delta %+.1f, %+.2f%%); AUC delta %+.4f"
                         % (s["label"], _fmt((s.get("global") or {}).get("MAE")),
                            _fmt((s["perfold_svd"].get("regression") or {}).get("MAE")),
                            s["delta"]["MAE"], s["delta"]["MAE_pct"], s["delta"]["AUC"]))
        lines.append("")
    if "significance" in out:
        lines += ["## D. Paired bootstrap significance (v3 best vs prior best designs)", "",
                  "Negative delta MAE = v3 better; positive delta AUC = v3 better. CI is the 95% bootstrap interval, p is the one-sided bootstrap probability of no improvement.", "",
                  "| comparison | delta MAE | 95% CI | p (one-sided) | delta AUC |", "|---|---|---|---|---|"]
        for name, r in out["significance"]["regression"].items():
            a = out["significance"]["classification"][name]
            lines.append("| v3 vs %s | %.2f | [%.2f, %.2f] | %.3f | %.4f |"
                         % (name, r["mean"], r["ci95"][0], r["ci95"][1],
                            r["p_one_sided"], -a["mean"]))
        lines.append("")
    if "decision_value" in out:
        dv = out["decision_value"]
        lines += ["## E. Decision value: failure-review triage", "",
                  "Total non-censored runs: %d; total realised cost of failing runs: %.0f tokens." % (dv["total_runs"], dv["total_wasted_tokens"]), "",
                  "| model | capacity | policy | failure recall | precision | wasted tokens caught | wasted/review token |",
                  "|---|---|---|---|---|---|---|"]
        for name, rows in dv["results"].items():
            for r in rows:
                if r["policy"] in ("risk_only", "expected_waste", "bench_prior") and r["capacity"] in (0.10, 0.20):
                    lines.append("| %s | %.0f%% | %s | %.3f | %.3f | %.0f | %.3f |"
                                 % (name, 100 * r["capacity"], r["policy"],
                                    r["failure_recall"], r["precision"],
                                    r["wasted_tokens_caught"], r["wasted_per_review_token"]))
        lines.append("")
    if "per_benchmark" in out:
        pb = out["per_benchmark"]
        lines += ["## F. Per-benchmark breakdown and risk coupling", ""]
        if pb.get("risk_coupling"):
            lines += ["| predicted-cost quintile | mean predicted cost | observed failure rate |",
                      "|---|---|---|"]
            for r in pb["risk_coupling"]:
                lines.append("| %d | %.0f | %.3f |"
                             % (r["quintile"], r["mean_pred_cost"], r["observed_fail_rate"]))
            lines.append("")
        v3_reg = {r["bench"]: r for r in pb["regression"].get("v3_best", [])}
        v1_reg = {r["bench"]: r for r in pb["regression"].get("v1_best", [])}
        lines += ["| benchmark | n | v3 MAE | v1 MAE | delta |", "|---|---|---|---|---|"]
        for b in sorted(set(v3_reg) | set(v1_reg)):
            a = v3_reg.get(b, {}).get("MAE")
            c = v1_reg.get(b, {}).get("MAE")
            d = (a - c) if (a is not None and c is not None) else None
            lines.append("| %s | %s | %s | %s | %s |"
                         % (b, (v3_reg.get(b) or v1_reg.get(b) or {}).get("n", "-"),
                            _fmt(a), _fmt(c), ("%+.1f" % d) if d is not None else "-"))
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(ROOT / "reports" / "qd_evolution" / "v3_run1"))
    ap.add_argument("--tasks", default="A,B,C,D,E,F")
    ap.add_argument("--out-json", default=str(ROOT / "reports" / "qd_evolution" / "v3" / "validation_v3.json"))
    ap.add_argument("--out-md", default=str(ROOT / "reports" / "qd_evolution" / "v3" / "validation_v3.md"))
    args = ap.parse_args(argv)
    tasks = [t.strip().upper() for t in args.tasks.split(",") if t.strip()]
    v3_spec, v3_metrics = load_v3_best(args.run_dir)
    prior = load_prior_specs()
    _log("[load] v3 best spec: " + str(v3_spec.get("name")) + "; prior designs: " + str(list(prior)))
    out = {"v3_spec_name": v3_spec.get("name"),
           "prior_designs": list(prior),
           "anchors": V3.ANCHORS,
           "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    t0 = time.time()
    if "A" in tasks:
        out["probe_ablation"] = task_a_probe_ablation(v3_spec)
    if "B" in tasks:
        out["bench_ablation"] = task_b_bench_ablation(v3_spec)
    if "C" in tasks:
        out["protocol_check"] = task_c_protocol_check(v3_spec, v3_metrics or {})
    if "D" in tasks:
        out["significance"] = task_d_significance(v3_spec, prior)
    if "E" in tasks:
        out["decision_value"] = task_e_decision_value(v3_spec, prior)
    if "F" in tasks:
        out["per_benchmark"] = task_f_per_benchmark(v3_spec, prior)
    out["runtime_s"] = round(time.time() - t0, 1)
    out["figures"] = plot_validation(out, Path(args.out_md).parent / "figs_v3_validation")
    outp = Path(args.out_json)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2, default=str))
    Path(args.out_md).write_text(build_markdown(out) + "\n")
    _log("[done] wrote " + str(outp) + " and " + str(args.out_md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
