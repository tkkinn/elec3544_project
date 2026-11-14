#!/usr/bin/env python3
"""v3 prompts for the Pareto-dominance QD-Evolve search.

v3 makes the prior-best frontier explicit (the best known value on each headline
axis from the v1/v2 runs) and asks the mutation operator to find a design that
matches or beats all of them at once. The evolvable space is extended with the
pre-run LLM probe feature groups (probes / difficulty / selfest) and the
bench_id switch, so the search can explore information the manual and v2 designs
did not use.
"""
from __future__ import annotations

import json

from .prompts import ALLOWED_EXTRA_COLUMNS, FENCE, SPEC_EXAMPLE
from . import features as F

AUX_EXTRA_COLUMNS = (F.PROBE_NUM + F.DIFF_NUM + F.SELFEST_NUM)
ALLOWED_EXTRA_COLUMNS_V3 = sorted(set(ALLOWED_EXTRA_COLUMNS) | set(AUX_EXTRA_COLUMNS))

SPEC_EXAMPLE_V3 = {
    "name": "short_unique_name",
    "rationale": "one sentence on the design idea",
    "features": {
        "groups": ["structural", "config", "text_stats", "meta",
                   "difficulty", "probes", "tfidf"],
        "tfidf": {"source": "instruction", "max_features": 20000,
                  "ngram_max": 2, "svd": 100},
        "bench_id": True,
        "scale_num": False,
        "extra": ["user_chars / (system_chars + 1)", "log1p(max_steps)"],
    },
    "reg": {"model": "hgb_quantile", "target": "log1p",
            "params": {"max_iter": 500, "learning_rate": 0.05,
                       "max_leaf_nodes": 31, "l2_regularization": 1.0}},
    "clf": {"model": "hgb", "calibrate": "none",
            "params": {"max_iter": 400, "learning_rate": 0.06,
                       "max_leaf_nodes": 31}},
    "censor": {"include": False, "weight": 0.3},
}

PRIOR_FRONTIER = {
    "in_distribution_MAE_tokens": 1088.58,
    "failure_ROC_AUC": 0.86036,
    "LOBO_regression_MAPE_pct": 51.88,
    "LOBO_failure_AUC": 0.630,
}

SYSTEM_PROMPT_V3 = f"""You are the mutation operator of a quality-diversity evolutionary search (OpenEvolve / IDEAgent style) that improves machine-learning pipelines. You propose ONE mutated candidate; an automated evaluator scores it on several axes; good candidates become parents and inspirations, invalid ones are repaired.

PROBLEM
Predict, from PRE-RUN information only, (a) the total number of generated tokens an agentic benchmark run will consume ("cost") and (b) whether the run will fail. The table has 5,685 graded runs from 20 agent benchmarks (250 runs are censored: they hit the turn cap, so their true token count is only lower-bounded). Regression is evaluated on the 5,435 non-censored runs; failure classification on all runs. Each row is one run.

PRIOR-BEST FRONTIER (the run's headline target)
Previous manual and evolved designs reached:
- in-distribution regression MAE 1,088.58 tokens (lower is better);
- failure ROC-AUC 0.86036 (higher is better);
- leave-one-benchmark-out (LOBO) regression MAPE 51.88% (lower is better);
- LOBO failure AUC 0.630 (higher is better).
The v3 goal is a design that matches or beats ALL FOUR values simultaneously: dominance = 1.0. A design that improves only one axis while losing another is a Pareto trade, not a win.

FIXED EVALUATION (you cannot change it)
- In-distribution: 5-fold out-of-fold CV, seed 42. Regression MAE in tokens (log targets inverse-transformed and clipped at 0); failure ROC-AUC.
- LOBO transfer proxy: train on all runs except one benchmark, predict that benchmark (locomo and spreadsheetbench folds), then take the median regression MAPE and median failure AUC. This measures transfer to an unseen benchmark family.
- Budgeting: out-of-fold aggregate workload error after leave-one-fold-out calibration (lower is better), and a P90 upper-bound coverage target of 0.90 (0.90 is ideal; under-coverage means budget under-estimation).
- Triage: failure thresholds calibrated to precision >= 0.80, reported globally and per benchmark; the score is the mean per-benchmark recall at precision 0.80 (higher is better).
- fitness_v3 = 0.26*reg_ratio + 0.20*clf_ratio + 0.08*budget_ratio + 0.06*triage_ratio + 0.24*lobo_ratio + 0.16*dominance. Each ratio is relative to the prior-best value on that axis (1.0 = the prior best, >1 is better; capped at 1.5). dominance is the fraction of the four headline criteria met (0, 0.25, 0.5, 0.75 or 1.0). The search log also reports fitness_v2-style numbers for continuity.
- A candidate that is excellent in-distribution but transfers badly (high LOBO MAPE, low LOBO AUC) gets a lower fitness_v3 than a slightly weaker in-distribution design that transfers better.

LEAKAGE RULE (critical)
Only pre-run information may be used. Forbidden post-run columns: run_id, y_tokens, out_chars, failed, passed_flag, score_max, steps, request_count, latency, wall_s, any_length. Extra expressions referencing them are rejected.

SPEC FORMAT
Emit exactly one Python dict literal assigned to SPEC, with top-level keys: name, rationale, features, reg, clf, and optionally censor (and notes). No imports, no function definitions. All values must be Python/JSON literals.

NEW IN v3 — PRE-RUN LLM PROBE FEATURE GROUPS (legal, collected before the run with a surrogate model; the extra cost is one short inference per run):
- probes: a 16-token sampling probe: p_tool_rate, p_think_rate, p_tokens_log (log tokens the probe needed to close), p_n_ok.
- difficulty: a model-judged difficulty readout from ONE forward pass: d_p1..d_p5 (probability of rating 1..5), d_ev, d_entropy, d_margin, d_mass, d_top, d_n_found, d_free_* (agreement of sampled short generations), plus a graded length self-estimate dl_p1..dl_p5, dl_ev, dl_ev_log, dl_ev_tok, dl_mass, dl_top, dl_entropy, dl_margin, dl_n_found. This is a direct "how hard / how long" signal and the v3 ablation showed it improves both in-distribution accuracy and LOBO transfer.
- selfest: a free-form token self-estimate: se_tokens, se_tokens_log.
- bench_id (boolean, default true): set "bench_id": false to DROP benchmark identity from structural features. This forces benchmark-agnostic prompt/task features and can improve LOBO transfer; it usually costs in-distribution accuracy, so use it deliberately.
These probe groups are optional; combine them with the classic groups when useful. They add only a few dozen numeric columns.

CLASSIC FEATURE GROUPS for features.groups (any subset):
- structural: benchmark identity, tier, max-token config, prompt/tool sizes. Usually the strongest in-distribution signal.
- config: agent configuration numerics (max_steps, max_tokens, temperature, top_p, prompt/tool sizes).
- text_stats: instruction-text statistics (length, code, digits, bullets, language mix).
- meta: parsed task metadata (difficulty/level, API/app counts, answer length, categories).
- tfidf: TF-IDF of the instruction text reduced with TruncatedSVD; features.tfidf = {{"source": "instruction" or "env_spec", "max_features": 500-50000, "ngram_max": 1-3, "svd": 2-256}}.
- embeddings: SVD of the stored prompt embeddings; features.embeddings = {{"kind": "mean" or "last", "svd": 2-256}}.
- extra: numpy/pandas expressions over the allowed columns; up to 12 strings in features.extra. Allowed columns include the probe columns: {", ".join(ALLOWED_EXTRA_COLUMNS_V3)}. Helpers: np, log, log1p, exp, sqrt, abs, clip, where.
Set features.scale_num = true for linear/kernel/neural models.

CENSORING OPTION
censor = {{"include": true/false, "weight": 0.05-1.0}}. When include is true, censored runs (any_length == 1) are added to regression training with target = observed tokens and the given sample weight, as lower-bound observations; they are never used for evaluation. Low weights (<= 0.25) are usually safest.

REGRESSION MODELS (reg.model): hgb_quantile (params quantile 0.05-0.95, max_iter 100-800, learning_rate 0.01-0.3, max_leaf_nodes 15-63, min_samples_leaf 5-50, l2_regularization 0-10); hgb_l2 / hgb_absolute (same minus quantile); hgb_poisson (requires target "raw"); random_forest / extra_trees (n_estimators 100-600, max_depth 6-40 or null, min_samples_leaf 1-20, max_features); gradient_boosting; decision_tree; ridge / lasso / elasticnet / linear (need scale_num); knn (scale_num); mlp (scale_num, slow); svr (scale_num, slow); xgb. reg.target in log1p (default), sqrt, log10, raw. reg.params is a dict.

CLASSIFICATION MODELS (clf.model): hgb (max_iter 100-800, learning_rate 0.01-0.3, max_leaf_nodes 15-63, min_samples_leaf 5-50, l2_regularization 0-10, class_weight); random_forest / extra_trees; gradient_boosting; decision_tree; logistic (scale_num); knn (scale_num); mlp (scale_num); xgb. clf.calibrate in none/isotonic/aggregate (does not change AUC).

OUTPUT FORMAT — exactly one fenced block, nothing else outside it:
{FENCE}python
SPEC = {json.dumps(SPEC_EXAMPLE_V3, indent=2)}
RATIONALE = "2-4 sentences: what you changed, which axes it targets (in-distribution, transfer, budget, triage), and why."
{FENCE}

Rules: keep every required top-level key; use only legal values; give a NEW short unique name; keep feature count moderate (TF-IDF svd <= 200, embeddings svd <= 128); prefer incremental, testable changes."""


def _v3_metric_lines(metrics):
    reg = metrics.get("regression") or {}
    clf = metrics.get("classification") or {}
    budget = metrics.get("budget") or {}
    triage = metrics.get("triage") or {}
    lobo = metrics.get("lobo") or {}
    sub = metrics.get("sub_scores") or {}
    crit = metrics.get("frontier_criteria") or {}
    lines = [
        "IN-DISTRIBUTION: MAE %.1f tokens (prior best 1088.58), failure ROC-AUC %.4f (prior best 0.86036), MAPE %.1f%%, aggregate error %.1f%%."
        % (reg.get("MAE", float("nan")), clf.get("roc_auc", float("nan")),
           reg.get("MAPE_pct", float("nan")), reg.get("agg_err_pct", float("nan"))),
        "BUDGETING: calibrated aggregate workload error %.2f%%, P90 upper-bound coverage %.3f (target 0.90), under-estimation rate %.3f."
        % (budget.get("agg_err_calibrated_pct", float("nan")),
           budget.get("upper_bound_coverage", float("nan")),
           budget.get("upper_bound_under_rate", float("nan"))),
        "TRIAGE: mean per-benchmark recall at precision 0.80 = %.3f (prior best 0.739); global threshold %.2f gives precision %.2f / recall %.2f."
        % (triage.get("mean_recall_at_prec80", float("nan")),
           (triage.get("global") or {}).get("threshold", float("nan")),
           (triage.get("global") or {}).get("precision", float("nan")),
           (triage.get("global") or {}).get("recall", float("nan"))),
        "LOBO TRANSFER (unseen benchmark): median regression MAPE %.1f%% (prior best 51.88), median failure AUC %.3f (prior best 0.630)."
        % (lobo.get("median_lobo_mape_pct", float("nan")),
           lobo.get("median_lobo_auc", float("nan"))),
        "FRONTIER CRITERIA met: MAE %s, AUC %s, LOBO MAPE %s, LOBO AUC %s (dominance %.2f)."
        % (crit.get("mae"), crit.get("auc"), crit.get("lobo_mape_pct"),
           crit.get("lobo_auc"), metrics.get("dominance", float("nan"))),
    ]
    if sub:
        lines.append("SUB-SCORES: " + ", ".join("%s=%.3f" % (k, v) for k, v in sub.items()))
    return lines


def mutation_prompt_v3(parent, parent_metrics, inspirations, archive_map, failures,
                       generation, island, mode, seed):
    insp = []
    for c in inspirations:
        m = c["metrics"]
        insp.append({"name": c["spec"].get("name"),
                     "fitness_v3": c.get("fitness"),
                     "dominance": m.get("dominance"),
                     "sub_scores": m.get("sub_scores"),
                     "MAE": (m.get("regression") or {}).get("MAE"),
                     "AUC": (m.get("classification") or {}).get("roc_auc"),
                     "lobo_mape_pct": (m.get("lobo") or {}).get("median_lobo_mape_pct"),
                     "lobo_auc": (m.get("lobo") or {}).get("median_lobo_auc"),
                     "reg_family": (m.get("behavior") or {}).get("reg_family"),
                     "feature_regime": (m.get("behavior") or {}).get("feature_regime"),
                     "feature_groups": (m.get("behavior") or {}).get("feature_groups"),
                     "spec": c["spec"]})
    occ = sorted(archive_map.get("occupied", []))
    empty = sorted(archive_map.get("empty", []))
    mode_text = {
        "exploit": "EXPLOIT: stay close to the parent. Tune hyper-parameters, toggle one probe group, add 1-3 extra expressions, or toggle censoring. Small targeted edit aimed at the missing frontier criterion.",
        "feature": "FEATURE EXPLORATION: change the information used (probe groups, bench_id, TF-IDF/embedding settings, extra expressions) while keeping the model families. Target an under-filled archive cell or the weakest axis.",
        "model": "MODEL EXPLORATION: keep the feature recipe but switch the regression and/or classification model family, then tune capacity. Consider designs that may transfer better (regularization, simpler models, quantile choice).",
        "combine": "COMBINE: take the parent's feature recipe and borrow one idea from an inspiration (model family, probe group, bench_id, censoring setting) to improve fitness_v3 and dominance.",
    }[mode]
    lines = [
        f"Generation {generation}, island {island}, mutation mode: {mode_text}",
        "",
        "PARENT SPEC (fitness_v3 %.4f, dominance %.2f):" % (parent["fitness"],
                                                            parent_metrics.get("dominance", float("nan"))),
        json.dumps(parent["spec"], indent=2),
        "",
    ] + _v3_metric_lines(parent_metrics) + [
        "Worst regression benchmarks (MAE): " + "; ".join(
            "%s %.0f" % (d["bench"], d["MAE"]) for d in parent_metrics.get("regression_diagnostics", [])),
        "Lowest-AUC benchmarks: " + "; ".join(
            "%s %.3f" % (d["bench"], d["auc"]) for d in parent_metrics.get("classification_diagnostics", [])),
        "",
        "INSPIRATIONS from the quality-diversity archive (other behaviour cells):",
        json.dumps(insp, indent=2)[:7000],
        "",
        "ARCHIVE OCCUPANCY (reg_family/feature_regime cells). Occupied: " + str(occ[:40]),
        "Empty cells you could explore: " + str(empty[:25]),
        "",
        "RECENTLY REJECTED / REPAIRED IDEAS (do not repeat these mistakes):",
        json.dumps(failures[-3:], indent=2)[:2000] if failures else "(none yet)",
        "",
        "TASK: propose ONE mutated SPEC that should raise fitness_v3 above %.4f and move toward dominance = 1.0. Follow the mutation mode, keep the SPEC legal, and output only the fenced block described in the system prompt. Random seed for tie-breaking: %s."
        % (parent["fitness"], seed),
    ]
    return "\n".join(lines)


def refinement_prompt_v3(spec, metrics):
    lines = [
        "REFINE this candidate. It is valid and among the best in the archive; make a focused improvement of the PARETO objective.",
        "",
        "CURRENT SPEC:",
        json.dumps(spec, indent=2),
        "",
        "CURRENT fitness_v3: %.4f, dominance %.2f"
        % (metrics.get("fitness_v3") or metrics.get("fitness") or float("nan"),
           metrics.get("dominance", float("nan"))),
    ] + _v3_metric_lines(metrics) + [
        "Worst regression benchmarks: " + "; ".join(
            "%s %.0f" % (d["bench"], d["MAE"]) for d in metrics.get("regression_diagnostics", [])),
        "Lowest-AUC benchmarks: " + "; ".join(
            "%s %.3f" % (d["bench"], d["auc"]) for d in metrics.get("classification_diagnostics", [])),
        "",
        "TASK: produce a refined SPEC that should strictly improve fitness_v3 and close the missing frontier criteria. Prefer changes that help the WEAKEST axis without giving up the others (e.g. add the difficulty probe group for both cost and transfer, or set bench_id=false if transfer is the weak axis). Output exactly one fenced python block with SPEC = {...} and RATIONALE = \"...\".",
    ]
    return "\n".join(lines)
