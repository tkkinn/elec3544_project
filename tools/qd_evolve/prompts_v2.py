#!/usr/bin/env python3
"""v2 prompts for the balanced multi-objective QD-Evolve search.

The v2 objective adds leave-one-benchmark-out (LOBO) transfer, workload
calibration, failure-triage calibration and an optional censoring-aware training
mode to the original in-distribution MAE / AUC objective. Every sub-score is
normalised to the best manual seed on that axis, so the LLM sees an interpretable
fitness and explicit diagnostics for each axis.
"""
from __future__ import annotations

import json

from .prompts import ALLOWED_EXTRA_COLUMNS, FENCE, SPEC_EXAMPLE

SPEC_EXAMPLE_V2 = dict(SPEC_EXAMPLE)
SPEC_EXAMPLE_V2["censor"] = {"include": True, "weight": 0.3}

SYSTEM_PROMPT_V2 = f"""You are the mutation operator of a quality-diversity evolutionary search (OpenEvolve / IDEAgent style) that improves machine-learning pipelines. You propose ONE mutated candidate; an automated evaluator scores it on several axes; good candidates become parents and inspirations, invalid ones are repaired.

PROBLEM
Predict, from PRE-RUN information only, (a) the total number of generated tokens an agentic benchmark run will consume ("cost") and (b) whether the run will fail. The table has 5,685 graded runs from 20 agent benchmarks (250 runs are censored: they hit the turn cap, so their true token count is only lower-bounded). Regression is evaluated on the 5,435 non-censored runs; failure classification on all runs. Each row is one run.

FIXED EVALUATION (you cannot change it)
- In-distribution: 5-fold out-of-fold CV, seed 42. Regression MAE in tokens (log targets inverse-transformed and clipped at 0); failure ROC-AUC.
- LOBO transfer proxy: train on all runs except one benchmark, predict that benchmark (locomo and spreadsheetbench folds), then take the median regression MAPE and median failure AUC. This measures whether the design transfers to an unseen benchmark family; lower MAPE and higher AUC are better.
- Budgeting: out-of-fold aggregate workload error after leave-one-fold-out calibration (lower is better), and a P90 upper-bound coverage target of 0.90 (0.90 is ideal; under-coverage means budget under-estimation).
- Triage: failure thresholds calibrated to precision >= 0.80, reported globally and per benchmark; the score is the mean per-benchmark recall at precision 0.80 (higher is better).
- fitness_v2 = 0.30*reg_ratio + 0.20*clf_ratio + 0.15*budget_ratio + 0.15*triage_ratio + 0.20*lobo_ratio. Each ratio is relative to the best manual seed on that axis (1.0 = best manual seed value, >1 is better; values are capped at 1.5). fitness_v1_style = 0.5*(seed_best_MAE/MAE) + 0.5*(AUC/seed_best_AUC) is also reported.
- A candidate that is excellent in-distribution but transfers badly (high LOBO MAPE, low LOBO AUC) will have a lower fitness_v2 than a slightly weaker in-distribution design that transfers better.

LEAKAGE RULE (critical)
Only pre-run information may be used. Forbidden post-run columns: run_id, y_tokens, out_chars, failed, passed_flag, score_max, steps, request_count, latency, wall_s, any_length. Extra expressions referencing them are rejected.

SPEC FORMAT
Emit exactly one Python dict literal assigned to SPEC, with top-level keys: name, rationale, features, reg, clf, and optionally censor (and notes). No imports, no function definitions. All values must be Python/JSON literals.

CENSORING OPTION (new)
censor = {{"include": true/false, "weight": 0.05-1.0}}. When include is true, censored runs (any_length == 1) are added to regression training with target = observed tokens and the given sample weight, as lower-bound observations; they are never used for evaluation. This can reduce the selection bias from dropping 250 capped runs, but a high weight may bias predictions low.

FEATURE GROUPS for features.groups (any subset):
- structural: benchmark identity, tier, max-token config, prompt/tool sizes. Usually the strongest signal.
- config: agent configuration numerics (max_steps, max_tokens, temperature, top_p, prompt/tool sizes).
- text_stats: instruction-text statistics (length, code, digits, bullets, language mix).
- meta: parsed task metadata (difficulty/level, API/app counts, answer length, categories).
- tfidf: TF-IDF of the instruction text reduced with TruncatedSVD; features.tfidf = {{"source": "instruction" or "env_spec", "max_features": 500-50000, "ngram_max": 1-3, "svd": 2-256}}.
- embeddings: SVD of the stored prompt embeddings; features.embeddings = {{"kind": "mean" or "last", "svd": 2-256}}.
- extra: numpy/pandas expressions over the allowed columns; up to 12 strings in features.extra. Allowed columns: {", ".join(ALLOWED_EXTRA_COLUMNS)}. Helpers: np, log, log1p, exp, sqrt, abs, clip, where.
Set features.scale_num = true for linear/kernel/neural models.

REGRESSION MODELS (reg.model): hgb_quantile (params quantile 0.05-0.95, max_iter 100-800, learning_rate 0.01-0.3, max_leaf_nodes 15-63, min_samples_leaf 5-50, l2_regularization 0-10); hgb_l2 / hgb_absolute (same minus quantile); hgb_poisson (requires target "raw"); random_forest / extra_trees (n_estimators 100-600, max_depth 6-40 or null, min_samples_leaf 1-20, max_features); gradient_boosting; decision_tree; ridge / lasso / elasticnet / linear (need scale_num); knn (scale_num); mlp (scale_num, slow); svr (scale_num, slow); xgb. reg.target in log1p (default), sqrt, log10, raw. reg.params is a dict.

CLASSIFICATION MODELS (clf.model): hgb (max_iter 100-800, learning_rate 0.01-0.3, max_leaf_nodes 15-63, min_samples_leaf 5-50, l2_regularization 0-10, class_weight); random_forest / extra_trees; gradient_boosting; decision_tree; logistic (scale_num); knn (scale_num); mlp (scale_num); xgb. clf.calibrate in none/isotonic/aggregate (does not change AUC).

OUTPUT FORMAT — exactly one fenced block, nothing else outside it:
{FENCE}python
SPEC = {json.dumps(SPEC_EXAMPLE_V2, indent=2)}
RATIONALE = "2-4 sentences: what you changed, which axes it targets (in-distribution, transfer, budget, triage), and why."
{FENCE}

Rules: keep every required top-level key; use only legal values; give a NEW short unique name; keep feature count moderate (TF-IDF svd <= 200, embeddings svd <= 128); prefer incremental, testable changes."""


def _v2_metric_lines(metrics):
    reg = metrics.get("regression") or {}
    clf = metrics.get("classification") or {}
    budget = metrics.get("budget") or {}
    triage = metrics.get("triage") or {}
    lobo = metrics.get("lobo") or {}
    sub = metrics.get("sub_scores") or {}
    lines = [
        "IN-DISTRIBUTION: MAE %.1f tokens, failure ROC-AUC %.4f, MAPE %.1f%%, aggregate error %.1f%%."
        % (reg.get("MAE", float("nan")), clf.get("roc_auc", float("nan")),
           reg.get("MAPE_pct", float("nan")), reg.get("agg_err_pct", float("nan"))),
        "BUDGETING: calibrated aggregate workload error %.2f%%, P90 upper-bound coverage %.3f (target 0.90), under-estimation rate %.3f."
        % (budget.get("agg_err_calibrated_pct", float("nan")),
           budget.get("upper_bound_coverage", float("nan")),
           budget.get("upper_bound_under_rate", float("nan"))),
        "TRIAGE: mean per-benchmark recall at precision 0.80 = %.3f; global threshold %.2f gives precision %.2f / recall %.2f."
        % (triage.get("mean_recall_at_prec80", float("nan")),
           (triage.get("global") or {}).get("threshold", float("nan")),
           (triage.get("global") or {}).get("precision", float("nan")),
           (triage.get("global") or {}).get("recall", float("nan"))),
        "LOBO TRANSFER (unseen benchmark): median regression MAPE %.1f%%, median failure AUC %.3f."
        % (lobo.get("median_lobo_mape_pct", float("nan")),
           lobo.get("median_lobo_auc", float("nan"))),
    ]
    if sub:
        lines.append("SUB-SCORES: " + ", ".join("%s=%.3f" % (k, v) for k, v in sub.items()))
    return lines


def mutation_prompt_v2(parent, parent_metrics, inspirations, archive_map, failures,
                       generation, island, mode, seed):
    insp = []
    for c in inspirations:
        m = c["metrics"]
        insp.append({"name": c["spec"].get("name"),
                     "fitness_v2": c.get("fitness"),
                     "sub_scores": m.get("sub_scores"),
                     "MAE": (m.get("regression") or {}).get("MAE"),
                     "AUC": (m.get("classification") or {}).get("roc_auc"),
                     "lobo_mape_pct": (m.get("lobo") or {}).get("median_lobo_mape_pct"),
                     "lobo_auc": (m.get("lobo") or {}).get("median_lobo_auc"),
                     "reg_family": (m.get("behavior") or {}).get("reg_family"),
                     "feature_regime": (m.get("behavior") or {}).get("feature_regime"),
                     "spec": c["spec"]})
    occ = sorted(archive_map.get("occupied", []))
    empty = sorted(archive_map.get("empty", []))
    mode_text = {
        "exploit": "EXPLOIT: stay close to the parent. Tune hyper-parameters, drop weak feature groups, add 1-3 extra expressions, or toggle censoring. Small targeted edit.",
        "feature": "FEATURE EXPLORATION: change the information used (feature groups, TF-IDF/embedding settings, extra expressions) while keeping the model families. Target an under-filled archive cell or a weak axis.",
        "model": "MODEL EXPLORATION: keep the feature recipe but switch the regression and/or classification model family, then tune capacity. Consider designs that may transfer better (regularization, simpler models).",
        "combine": "COMBINE: take the parent's feature recipe and borrow one idea from an inspiration (model family, censoring setting, or feature setting) to improve the balanced fitness.",
    }[mode]
    lines = [
        f"Generation {generation}, island {island}, mutation mode: {mode_text}",
        "",
        "PARENT SPEC (fitness_v2 %.4f):" % parent["fitness"],
        json.dumps(parent["spec"], indent=2),
        "",
    ] + _v2_metric_lines(parent_metrics) + [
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
        "TASK: propose ONE mutated SPEC that should raise fitness_v2 above %.4f. Follow the mutation mode, keep the SPEC legal, and output only the fenced block described in the system prompt. Random seed for tie-breaking: %s."
        % (parent["fitness"], seed),
    ]
    return "\n".join(lines)


def refinement_prompt_v2(spec, metrics):
    lines = [
        "REFINE this candidate. It is valid and among the best in the archive; make a focused improvement of the BALANCED objective.",
        "",
        "CURRENT SPEC:",
        json.dumps(spec, indent=2),
        "",
        "CURRENT fitness_v2: %.4f" % (metrics.get("fitness_v2") or metrics.get("fitness") or float("nan")),
    ] + _v2_metric_lines(metrics) + [
        "Worst regression benchmarks: " + "; ".join(
            "%s %.0f" % (d["bench"], d["MAE"]) for d in metrics.get("regression_diagnostics", [])),
        "Lowest-AUC benchmarks: " + "; ".join(
            "%s %.3f" % (d["bench"], d["auc"]) for d in metrics.get("classification_diagnostics", [])),
        "",
        "TASK: produce a refined SPEC that should strictly improve fitness_v2. Do not trade away more than one axis to gain another; prefer changes that help transfer (LOBO) and budget calibration without hurting in-distribution accuracy. Output exactly one fenced python block with SPEC = {...} and RATIONALE = \"...\".",
    ]
    return "\n".join(lines)
