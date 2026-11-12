#!/usr/bin/env python3
"""Prompt construction for the QD-Evolve mutation / repair / refinement agents.

The system prompt is deliberately explicit about the evaluation protocol, the
leakage rule and the SPEC schema: the evaluator is the ground truth, so the LLM
must only produce legal SPECs. The mutation prompt carries the lineage context
required by the two systems we model:

  * OpenEvolve: parent program + archive inspirations + evaluator artifacts.
  * IDEAgent: lineage, explicit comparison against completed ideas and rejected
    proposals, and a diversity instruction against the accepted memory.
"""
from __future__ import annotations

import json

TICK = chr(96)
FENCE = TICK * 3

ALLOWED_EXTRA_COLUMNS = [
    "max_steps", "max_tokens", "env_spec_chars", "env_spec_keys",
    "first_prompt_tokens", "n_tool_defs", "tool_schema_chars", "system_chars",
    "user_chars", "request_messages_chars", "temperature", "top_p",
    "log_prompt_tokens", "chars_per_token", "system_ratio",
    "t_in_chars", "t_in_words", "t_in_lines", "t_in_digits", "t_in_questions",
    "t_in_code_fences", "t_in_code_lines", "t_in_bullets", "t_in_commas",
    "t_in_colons", "t_in_upper", "t_zh_ratio", "t_unique_word_ratio",
    "t_mean_line_len", "t_has_numbered_list",
    "x_must", "x_exactly", "x_numbers", "x_imperatives", "x_parens",
    "meta_n_keys", "meta_n_links", "meta_n_eval", "meta_answer_len",
    "meta_level", "meta_difficulty", "meta_num_apis", "meta_num_apps",
]

SPEC_EXAMPLE = {
    "name": "short_unique_name",
    "rationale": "one sentence on the design idea",
    "features": {
        "groups": ["structural", "config", "text_stats", "meta", "tfidf"],
        "tfidf": {"source": "instruction", "max_features": 20000,
                  "ngram_max": 2, "svd": 100},
        "scale_num": False,
        "extra": ["user_chars / (system_chars + 1)", "log1p(max_steps)"],
    },
    "reg": {"model": "hgb_quantile", "target": "log1p",
            "params": {"max_iter": 500, "learning_rate": 0.05,
                       "max_leaf_nodes": 31, "l2_regularization": 1.0}},
    "clf": {"model": "hgb", "calibrate": "none",
            "params": {"max_iter": 400, "learning_rate": 0.06,
                       "max_leaf_nodes": 31}},
}

SYSTEM_PROMPT = f"""You are the mutation operator of a quality-diversity evolutionary search (in the style of OpenEvolve and IDEAgent) that improves machine-learning pipelines. You propose ONE mutated candidate at a time; an automated evaluator scores it; good candidates become parents and inspirations, invalid ones are repaired.

PROBLEM
Predict, from PRE-RUN information only, (a) the total number of generated tokens an agentic benchmark run will consume ("cost") and (b) whether the run will fail. The table has 5,692 graded runs from 20 agent benchmarks. Regression is evaluated on the 5,442 non-censored runs (any_length == 0); failure classification is evaluated on all 5,692 runs. Each row is one run.

FIXED EVALUATION (you cannot change it)
- 5-fold out-of-fold CV with seed 42. Regression metric: MAE in tokens of the OOF predictions; log-target pipelines are inverse-transformed and clipped at 0. Classification metric: ROC-AUC of OOF failure probabilities.
- fitness = 0.5 * (1265.49 / MAE) + 0.5 * (AUC / 0.8636). Higher is better. fitness = 1.0 corresponds to the naive per-task-type-median cost baseline and the best manual classifier. MAE 1000 tokens with AUC 0.87 would be fitness ~1.14.
- Aggregate-workload error and MAPE are reported but do not enter fitness.

LEAKAGE RULE (critical)
Only pre-run information may be used. Forbidden post-run columns: run_id, y_tokens, out_chars, failed, passed_flag, score_max, steps, request_count, latency, wall_s, any_length. Any extra expression referencing them is rejected.

SPEC FORMAT
Emit exactly one Python dict literal assigned to SPEC, with these top-level keys: name, rationale, features, reg, clf (notes is optional). No imports, no function definitions, no comments required. All values must be Python/JSON literals (strings, numbers, booleans, lists, dicts, null/None).

FEATURE GROUPS for features.groups (any subset):
- structural: benchmark identity, tier, max-token config, prompt/tool sizes. Usually the strongest signal.
- config: agent configuration numerics (max_steps, max_tokens, temperature, top_p, prompt/tool sizes).
- text_stats: instruction-text statistics (length, code, digits, bullets, language mix).
- meta: parsed task metadata (difficulty/level, API/app counts, answer length, categories).
- tfidf: TF-IDF of the instruction text reduced with TruncatedSVD; set features.tfidf = {{"source": "instruction" or "env_spec", "max_features": 500-50000, "ngram_max": 1-3, "svd": 2-256}}. Fitting is global and unsupervised (documented leakage-safe choice).
- embeddings: SVD of the stored prompt embeddings; set features.embeddings = {{"kind": "mean" or "last", "svd": 2-256}}.
- extra: your own numpy/pandas expressions over the allowed columns; up to 12 strings in features.extra. Allowed columns: {", ".join(ALLOWED_EXTRA_COLUMNS)}. Available helpers in expressions: np, log, log1p, exp, sqrt, abs, clip, where. Example: "user_chars / (system_chars + 1)".
Set features.scale_num = true when using linear/kernel/neural models (it standard-scales numeric columns).

REGRESSION MODELS (reg.model) and useful params:
- hgb_quantile (HistGradientBoosting quantile loss; strong baseline): params quantile 0.05-0.95 (default 0.5), max_iter 100-800, learning_rate 0.01-0.3, max_leaf_nodes 15-63, min_samples_leaf 5-50, l2_regularization 0-10.
- hgb_l2 / hgb_absolute: same params (no quantile). hgb_poisson requires reg.target "raw".
- random_forest: n_estimators 100-600, max_depth 6-40 or null, min_samples_leaf 1-20, max_features "sqrt"/"log2"/0.3/0.5.
- extra_trees: same params as random_forest.
- gradient_boosting: n_estimators 100-600, learning_rate 0.01-0.3, max_depth 2-10, subsample 0.5-1.0.
- decision_tree: max_depth 6-30, min_samples_leaf 2-30.
- ridge / lasso / elasticnet / linear (needs scale_num): alpha 0.001-100, l1_ratio 0-1.
- knn (needs scale_num): n_neighbors 5-60, weights "uniform"/"distance".
- mlp (needs scale_num, slow): hidden_layer_sizes e.g. [64,32], alpha 0.0001-0.1, max_iter 300-800.
- svr (needs scale_num, slow): C 0.1-100, epsilon 0.01-1, gamma "scale" or 0.001-1.
- xgb: n_estimators 100-600, learning_rate 0.01-0.3, max_depth 3-10, subsample 0.5-1.0, reg_lambda 0-10.
reg.target must be one of log1p (default), sqrt, log10, raw. reg.params is a dict (may be empty).

CLASSIFICATION MODELS (clf.model):
- hgb: max_iter 100-800, learning_rate 0.01-0.3, max_leaf_nodes 15-63, min_samples_leaf 5-50, l2_regularization 0-10, class_weight null/"balanced".
- random_forest / extra_trees: n_estimators 100-600, max_depth 6-40 or null, min_samples_leaf 1-20, class_weight null/"balanced".
- gradient_boosting: n_estimators 100-600, learning_rate 0.01-0.3, max_depth 2-10, subsample 0.5-1.0.
- decision_tree: max_depth 4-30, min_samples_leaf 2-30, class_weight null/"balanced".
- logistic (needs scale_num): C 0.01-10, penalty "l2"/"l1"/"none", class_weight null/"balanced".
- knn (needs scale_num): n_neighbors 5-60.
- mlp (needs scale_num, slow): hidden_layer_sizes [64,32], alpha 0.0001-0.1, max_iter 300-800.
- xgb: n_estimators 100-600, learning_rate 0.01-0.3, max_depth 3-10.
clf.calibrate is "none", "isotonic" or "aggregate"; it does not change AUC, only reported Brier/F1.

OUTPUT FORMAT — exactly one fenced block, nothing else outside it:
{FENCE}python
SPEC = {json.dumps(SPEC_EXAMPLE, indent=2)}
RATIONALE = "2-4 sentences: what you changed, why it should raise fitness, and what behaviour cell it targets."
{FENCE}

Rules: keep every top-level key; use only values from the lists above; give the candidate a NEW short unique name; keep the total feature count moderate (TF-IDF svd <= 200, embeddings svd <= 128) so evaluation stays fast; prefer incremental, testable changes over rewrites."""


def mutation_prompt(parent, parent_metrics, inspirations, archive_map, failures,
                    generation, island, mode, seed):
    """Build the user message for one mutation."""
    insp = []
    for c in inspirations:
        insp.append({"name": c["spec"].get("name"), "fitness": c.get("fitness"),
                     "MAE": c["metrics"]["regression"]["MAE"],
                     "AUC": c["metrics"]["classification"]["roc_auc"],
                     "reg_family": c["metrics"]["behavior"]["reg_family"],
                     "feature_regime": c["metrics"]["behavior"]["feature_regime"],
                     "spec": c["spec"]})
    occ = sorted(archive_map.get("occupied", []))
    empty = sorted(archive_map.get("empty", []))
    mode_text = {
        "exploit": "EXPLOIT: stay close to the parent. Tune hyper-parameters, drop weak feature groups, or add 1-3 extra feature expressions. Small targeted edit.",
        "feature": "FEATURE EXPLORATION: change the information used (feature groups, TF-IDF settings, embedding components, or extra expressions) while keeping the model families. Target an under-filled archive cell.",
        "model": "MODEL EXPLORATION: keep the feature recipe but switch the regression and/or classification model family (or its capacity), then tune its parameters.",
        "combine": "COMBINE: take the parent's feature recipe and borrow one idea from an inspiration (model family or a feature setting), aiming for a better quality-diversity trade-off.",
    }[mode]
    lines = [
        f"Generation {generation}, island {island}, mutation mode: {mode_text}",
        "",
        "PARENT SPEC (current fitness %.4f):" % parent["fitness"],
        json.dumps(parent["spec"], indent=2),
        "",
        "PARENT METRICS: MAE %.1f tokens, failure ROC-AUC %.4f, MAPE %.1f%%, aggregate workload error %.1f%%, feature regime %s, reg family %s."
        % (parent_metrics["regression"]["MAE"], parent_metrics["classification"]["roc_auc"],
           parent_metrics["regression"]["MAPE_pct"], parent_metrics["regression"]["agg_err_pct"],
           parent_metrics["behavior"]["feature_regime"], parent_metrics["behavior"]["reg_family"]),
        "Worst regression benchmarks (MAE): " + "; ".join(
            "%s %.0f" % (d["bench"], d["MAE"]) for d in parent_metrics["regression_diagnostics"]),
        "Lowest-AUC benchmarks: " + "; ".join(
            "%s %.3f" % (d["bench"], d["auc"]) for d in parent_metrics["classification_diagnostics"]),
        "",
        "INSPIRATIONS from the quality-diversity archive (other behaviour cells; borrow ideas, do not copy blindly):",
        json.dumps(insp, indent=2)[:6000],
        "",
        "ARCHIVE OCCUPANCY (reg_family/feature_regime cells). Occupied: " + str(occ[:40]),
        "Empty cells you could explore: " + str(empty[:25]),
        "",
        "RECENTLY REJECTED / REPAIRED IDEAS (do not repeat these mistakes):",
        json.dumps(failures[-3:], indent=2)[:2000] if failures else "(none yet)",
        "",
        "TASK: propose ONE mutated SPEC that should beat the parent's fitness (%.4f). Follow the mutation mode, keep the SPEC legal, and output only the fenced block described in the system prompt. Random seed for tie-breaking: %s." % (parent["fitness"], seed),
    ]
    return "\n".join(lines)


def repair_prompt(invalid_text, error, spec_hint=None):
    """Build the user message for a repair attempt."""
    lines = [
        "Your previous answer was invalid and must be repaired.",
        "",
        "ERROR: " + str(error),
        "",
        "YOUR PREVIOUS ANSWER:",
        invalid_text[-6000:] if invalid_text else "(empty)",
        "",
    ]
    if spec_hint is not None:
        lines += ["PARENT SPEC you were mutating:",
                  json.dumps(spec_hint, indent=2)[:5000], ""]
    lines += [
        "TASK: return a corrected answer. Keep the intended design if possible, fix only what is illegal, and output exactly one fenced python block containing SPEC = {...} and RATIONALE = \"...\". Do not add prose outside the block.",
    ]
    return "\n".join(lines)


def refinement_prompt(spec, metrics, parent_spec=None):
    """Build the user message for a refinement attempt (IDEAgent-style)."""
    lines = [
        "REFINE this candidate. It is already valid and is one of the best in the archive; make a focused improvement.",
        "",
        "CURRENT SPEC:",
        json.dumps(spec, indent=2),
        "",
        "CURRENT METRICS: fitness %.4f, MAE %.1f tokens, failure ROC-AUC %.4f, MAPE %.1f%%, aggregate workload error %.1f%%, reg family %s, feature regime %s."
        % (metrics["fitness"], metrics["regression"]["MAE"],
           metrics["classification"]["roc_auc"], metrics["regression"]["MAPE_pct"],
           metrics["regression"]["agg_err_pct"], metrics["behavior"]["reg_family"],
           metrics["behavior"]["feature_regime"]),
        "Worst regression benchmarks: " + "; ".join(
            "%s %.0f" % (d["bench"], d["MAE"]) for d in metrics["regression_diagnostics"]),
        "Lowest-AUC benchmarks: " + "; ".join(
            "%s %.3f" % (d["bench"], d["auc"]) for d in metrics["classification_diagnostics"]),
        "",
        "TASK: produce a refined SPEC that should strictly improve fitness. Prefer changes that address the worst benchmarks and the weakest model half; do not regress the other half. Output exactly one fenced python block with SPEC = {...} and RATIONALE = \"...\".",
    ]
    return "\n".join(lines)
