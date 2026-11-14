#!/usr/bin/env python3
"""Test existing pre-generation difficulty signals on the paired Qwen/MiMo set.

The Qwen-only feature cache is joined to both targets by prompt ID. For MiMo,
an optional Qwen length prediction is generated with nested cross-fitting so
no row's Qwen target leaks into its own feature. All model selection happens
inside the training split; the shared 20% holdout is evaluated only once.

Run:
    .venv/bin/python tools/compare_pregen_signals.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "Qwen3-1.7B": ROOT / "runs/thinking_on_20261106",
    "MiMo-v2.6-Flash": ROOT / "runs/mimo_v2_6_flash",
}
SOURCE = RUNS["Qwen3-1.7B"]
OUT = RUNS["MiMo-v2.6-Flash"] / "reports"
RNG = 42
EMBED_COMPONENTS = 32
STACK_COL = "qwen_crossfit_log_length"
TOKENIZER_COLS = {"prompt_tokens", "log_prompt_tokens", "chars_per_token"}

sys.path.insert(0, str(ROOT / "tools"))
import model_length as M  # noqa: E402
import model_length_v2 as V  # noqa: E402

BASE_NUM_COLS = [
    col for col in M.NUM_COLS if col not in TOKENIZER_COLS
] + V.EXTRA

LP_COLS = [
    "lp_n", "lp_mean", "lp_median", "lp_p10", "lp_min", "lp_std",
    "lp_frac_lt1", "lp_frac_lt3", "lp_worst10_mean", "lp_ppl", "lp_sum",
    "se_tokens",
]
DIFF_COLS = [
    "d_ev", "d_entropy", "d_margin", "d_top", "d_mass", "d_n_found",
    "d_p1", "d_p2", "d_p3", "d_p4", "d_p5", "d_free_mean", "d_free_std",
    "d_free_agree", "d_free_parse", "dl_ev", "dl_ev_log", "dl_ev_tok",
    "dl_entropy", "dl_margin", "dl_mass", "dl_top", "dl_p1", "dl_p2",
    "dl_p3", "dl_p4", "dl_p5",
]
PROBE_COLS = [
    "p_tool_rate", "p_skip_rate", "p_think_rate", "p_direct_rate",
    "p_tokens_to_close", "p_n_ok",
]
MODEL_SIGNAL_COLS = LP_COLS + DIFF_COLS + PROBE_COLS
EMBED_FAMILIES = ("mean", "last")


def load_run(run_dir: Path) -> pd.DataFrame:
    previous = Path.cwd()
    os.chdir(run_dir)
    try:
        frame, _ = M.build_dataset()
    finally:
        os.chdir(previous)
    extra = pd.DataFrame(
        [V.extra_feats(prompt) for prompt in frame["prompt"]]
    ).astype(float)
    return pd.concat([frame.reset_index(drop=True), extra], axis=1).set_index(
        "run_id"
    )


def load_features(shared_ids: list[str]) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    data = SOURCE / "data"
    features = pd.DataFrame(index=pd.Index(shared_ids, name="run_id"))

    prompt = pd.read_json(data / "prompt_features.jsonl", lines=True)
    prompt = prompt.drop_duplicates("id").set_index("id")
    difficulty = pd.read_json(data / "difficulty_features.jsonl", lines=True)
    difficulty = difficulty.drop_duplicates("run_id").set_index("run_id")
    probe = pd.read_json(data / "probe_features.jsonl", lines=True)
    probe = probe.drop_duplicates("run_id").set_index("run_id")
    for frame, cols in (
        (prompt, LP_COLS),
        (difficulty, DIFF_COLS),
        (probe, PROBE_COLS),
    ):
        missing = sorted(set(cols) - set(frame.columns))
        if missing:
            raise ValueError(f"Feature cache is missing columns: {missing}")
        features = features.join(frame[cols], how="left")

    embeddings = np.load(data / "prompt_emb.npz")
    emb_ids = pd.Index(embeddings["ids"].astype(str))
    emb_positions = emb_ids.get_indexer(shared_ids)
    if (emb_positions < 0).any():
        raise ValueError("Prompt embeddings do not cover the paired prompt IDs")
    vectors = {
        family: np.asarray(embeddings[family][emb_positions], dtype=np.float32)
        for family in EMBED_FAMILIES
    }

    coverage = features[MODEL_SIGNAL_COLS].notna().all(axis=1).mean()
    if coverage < 0.95:
        raise ValueError(f"Only {coverage:.1%} complete model-signal coverage")
    return features, vectors


def variants(include_stack: bool) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {
        "base": {"signals": [], "embedding": False, "stack": False},
        "+qwen difficulty/self-estimate": {
            "signals": LP_COLS + DIFF_COLS,
            "embedding": False, "stack": False,
        },
        "+qwen 16-token probe": {
            "signals": PROBE_COLS, "embedding": False, "stack": False,
        },
        "+all qwen pre-generation signals": {
            "signals": MODEL_SIGNAL_COLS, "embedding": False, "stack": False,
        },
        "+qwen prompt embeddings": {
            "signals": [], "embedding": True, "stack": False,
        },
        "+all signals and embeddings": {
            "signals": MODEL_SIGNAL_COLS, "embedding": True, "stack": False,
        },
    }
    if include_stack:
        result["+cross-fitted Qwen length"] = {
            "signals": [], "embedding": False, "stack": True,
        }
        result["+all signals, embeddings, Qwen length"] = {
            "signals": MODEL_SIGNAL_COLS, "embedding": True, "stack": True,
        }
        result["+Qwen residual correction"] = {
            "signals": [], "embedding": False, "stack": False,
            "residual": True,
        }
        result["+all signals, Qwen residual"] = {
            "signals": MODEL_SIGNAL_COLS, "embedding": True, "stack": False,
            "residual": True,
        }
    return result


def prepare_matrix(frame: pd.DataFrame, numeric_cols: list[str],
                   train_pos: np.ndarray, test_pos: np.ndarray,
                   embedding_vectors: dict[str, np.ndarray],
                   use_embeddings: bool) -> tuple[np.ndarray, np.ndarray]:
    cols = M.CAT_COLS + numeric_cols
    x_train = frame.iloc[train_pos][cols].replace([np.inf, -np.inf], np.nan)
    x_test = frame.iloc[test_pos][cols].replace([np.inf, -np.inf], np.nan)
    pre = V.build_pre(numeric_cols, False).fit(x_train)
    train_matrix = pre.transform(x_train)
    test_matrix = pre.transform(x_test)

    if use_embeddings:
        components = min(EMBED_COMPONENTS, len(train_pos) - 1)
        projected_train, projected_test = [], []
        for family in EMBED_FAMILIES:
            pca = PCA(n_components=components, svd_solver="randomized",
                      random_state=RNG)
            projected_train.append(
                pca.fit_transform(embedding_vectors[family][train_pos])
            )
            projected_test.append(
                pca.transform(embedding_vectors[family][test_pos])
            )
        train_matrix = np.hstack([train_matrix, *projected_train])
        test_matrix = np.hstack([test_matrix, *projected_test])
    return train_matrix, test_matrix


def fit_log_q50(frame: pd.DataFrame, numeric_cols: list[str], y: np.ndarray,
                train_pos: np.ndarray, test_pos: np.ndarray,
                embedding_vectors: dict[str, np.ndarray],
                use_embeddings: bool) -> np.ndarray:
    train_matrix, test_matrix = prepare_matrix(
        frame, numeric_cols, train_pos, test_pos, embedding_vectors,
        use_embeddings,
    )
    return V.hgb_quantile(0.5).fit(
        train_matrix, np.log1p(y[train_pos])
    ).predict(test_matrix)


def qwen_source_oof(frame: pd.DataFrame, y: np.ndarray,
                    train_pos: np.ndarray,
                    embedding_vectors: dict[str, np.ndarray]) -> np.ndarray:
    """Cross-fit the baseline Qwen predictor over a target-training partition."""
    prediction = np.zeros(len(train_pos), dtype=float)
    for inner_train, inner_valid in KFold(
            n_splits=5, shuffle=True, random_state=RNG).split(train_pos):
        prediction[inner_valid] = fit_log_q50(
            frame, BASE_NUM_COLS, y, train_pos[inner_train],
            train_pos[inner_valid], embedding_vectors, False,
        )
    return prediction


def fit_variant(frame: pd.DataFrame, numeric_base: list[str], y: np.ndarray,
                train_pos: np.ndarray, test_pos: np.ndarray,
                embedding_vectors: dict[str, np.ndarray],
                config: dict[str, object],
                stack_train: np.ndarray | None = None,
                stack_test: np.ndarray | None = None) -> np.ndarray:
    numeric = numeric_base + list(config["signals"])
    data = frame
    if config["stack"]:
        if stack_train is None or stack_test is None:
            raise ValueError("Cross-fitted source predictions are required")
        data = frame.copy()
        data[STACK_COL] = np.nan
        data.iloc[train_pos, data.columns.get_loc(STACK_COL)] = stack_train
        data.iloc[test_pos, data.columns.get_loc(STACK_COL)] = stack_test
        numeric.append(STACK_COL)
    return fit_log_q50(
        data, numeric, y, train_pos, test_pos, embedding_vectors,
        bool(config["embedding"]),
    )


def fit_residual_variant(frame: pd.DataFrame, y: np.ndarray,
                         train_pos: np.ndarray, test_pos: np.ndarray,
                         embedding_vectors: dict[str, np.ndarray],
                         config: dict[str, object],
                         source_train: np.ndarray,
                         source_test: np.ndarray) -> np.ndarray:
    """Correct Qwen's length prediction using cross-fitted MiMo/Qwen deltas."""
    data = frame.copy()
    data[STACK_COL] = np.nan
    data.iloc[train_pos, data.columns.get_loc(STACK_COL)] = source_train
    data.iloc[test_pos, data.columns.get_loc(STACK_COL)] = source_test
    numeric = BASE_NUM_COLS + list(config["signals"]) + [STACK_COL]
    train_matrix, test_matrix = prepare_matrix(
        data, numeric, train_pos, test_pos, embedding_vectors,
        bool(config["embedding"]),
    )
    residual = np.log1p(y[train_pos]) - source_train
    correction = V.hgb_quantile(0.5).fit(train_matrix, residual).predict(
        test_matrix
    )
    return source_test + correction


def fit_candidate(frame: pd.DataFrame, y: np.ndarray,
                  train_pos: np.ndarray, test_pos: np.ndarray,
                  embedding_vectors: dict[str, np.ndarray],
                  config: dict[str, object],
                  source_train: np.ndarray | None = None,
                  source_test: np.ndarray | None = None) -> np.ndarray:
    if config.get("residual"):
        if source_train is None or source_test is None:
            raise ValueError("Cross-fitted source predictions are required")
        return fit_residual_variant(
            frame, y, train_pos, test_pos, embedding_vectors, config,
            source_train, source_test,
        )
    return fit_variant(
        frame, BASE_NUM_COLS, y, train_pos, test_pos, embedding_vectors,
        config, source_train if config["stack"] else None,
        source_test if config["stack"] else None,
    )


def metrics(y: np.ndarray, log_prediction: np.ndarray) -> dict[str, float]:
    prediction = np.clip(np.expm1(log_prediction), 0, None)
    return V.point_metrics(y, prediction)


def bootstrap_delta(y: np.ndarray, base_log: np.ndarray,
                    candidate_log: np.ndarray, draws: int = 5000) -> dict:
    base = np.clip(np.expm1(base_log), 0, None)
    candidate = np.clip(np.expm1(candidate_log), 0, None)
    base_ae = np.abs(y - base)
    candidate_ae = np.abs(y - candidate)
    ratio_base = base / np.clip(y, 1, None)
    ratio_candidate = candidate / np.clip(y, 1, None)
    base_hit = (ratio_base > 0.5) & (ratio_base < 2)
    candidate_hit = (ratio_candidate > 0.5) & (ratio_candidate < 2)
    base_log_ae = np.abs(np.log1p(base) - np.log1p(y))
    candidate_log_ae = np.abs(np.log1p(candidate) - np.log1p(y))
    rng = np.random.default_rng(RNG)
    indices = rng.integers(0, len(y), size=(draws, len(y)))
    output = {}
    for name, delta in (
        ("mae_gain", base_ae - candidate_ae),
        ("logmae_gain", base_log_ae - candidate_log_ae),
        ("within2x_gain", candidate_hit.astype(float) -
         base_hit.astype(float)),
    ):
        sampled = delta[indices].mean(axis=1)
        output[name] = float(delta.mean())
        output[f"{name}_ci_low"] = float(np.quantile(sampled, 0.025))
        output[f"{name}_ci_high"] = float(np.quantile(sampled, 0.975))
    return output


def main() -> None:
    os.makedirs(OUT, exist_ok=True)

    frames = {name: load_run(path) for name, path in RUNS.items()}
    shared_ids = sorted(set.intersection(*(set(df.index) for df in frames.values())))
    if len(shared_ids) < 1000:
        raise RuntimeError(f"Too few common prompt IDs: {len(shared_ids)}")
    frames = {name: df.loc[shared_ids].reset_index() for name, df in frames.items()}
    features, embedding_vectors = load_features(shared_ids)
    train_pos, test_pos = train_test_split(
        np.arange(len(shared_ids)), test_size=0.2, random_state=RNG,
    )
    train_pos = np.asarray(train_pos)
    test_pos = np.asarray(test_pos)
    results = []
    saved_predictions = {}
    selected = {}

    for name, target in frames.items():
        target = target.merge(features, left_on="run_id", right_index=True,
                              how="left", validate="one_to_one")
        y = target["y"].to_numpy(dtype=float)
        is_mimo = name == "MiMo-v2.6-Flash"
        choices = variants(include_stack=is_mimo)
        oof = {key: np.zeros(len(train_pos), dtype=float) for key in choices}
        folds = KFold(n_splits=5, shuffle=True, random_state=RNG)
        for fold, (local_train, local_valid) in enumerate(
                folds.split(train_pos), start=1):
            outer_train = train_pos[local_train]
            outer_valid = train_pos[local_valid]
            source_train = source_valid = None
            if is_mimo:
                qwen_y = frames["Qwen3-1.7B"]["y"].to_numpy(dtype=float)
                source_train = qwen_source_oof(
                    frames["Qwen3-1.7B"], qwen_y, outer_train,
                    embedding_vectors,
                )
                source_valid = fit_log_q50(
                    frames["Qwen3-1.7B"], BASE_NUM_COLS, qwen_y,
                    outer_train, outer_valid, embedding_vectors, False,
                )
            for key, config in choices.items():
                oof[key][local_valid] = fit_candidate(
                    target, y, outer_train, outer_valid, embedding_vectors,
                    config, source_train, source_valid,
                )
            print(f"{name}: training fold {fold}/5 complete", flush=True)

        cv_scores = {key: metrics(y[train_pos], pred)
                     for key, pred in oof.items()}
        winner = min(cv_scores, key=lambda key: cv_scores[key]["MAE"])
        selected[name] = winner

        source_train = source_test = None
        if is_mimo:
            qwen_y = frames["Qwen3-1.7B"]["y"].to_numpy(dtype=float)
            source_train = qwen_source_oof(
                frames["Qwen3-1.7B"], qwen_y, train_pos, embedding_vectors,
            )
            source_test = fit_log_q50(
                frames["Qwen3-1.7B"], BASE_NUM_COLS, qwen_y, train_pos,
                test_pos, embedding_vectors, False,
            )

        base_test_pred = None
        for key, config in choices.items():
            test_pred = fit_candidate(
                target, y, train_pos, test_pos, embedding_vectors, config,
                source_train, source_test,
            )
            saved_predictions[(name, key)] = test_pred
            if key == "base":
                base_test_pred = test_pred
            results.append({
                "target": name, "split": "training_5fold_oof",
                "feature_set": key, "selected_by_cv": key == winner,
                **cv_scores[key],
            })
            holdout_row = {
                "target": name, "split": "locked_holdout",
                "feature_set": key, "selected_by_cv": key == winner,
                **metrics(y[test_pos], test_pred),
            }
            if base_test_pred is None:
                raise RuntimeError("Base holdout prediction was not fitted first")
            holdout_row.update(bootstrap_delta(
                y[test_pos], base_test_pred, test_pred,
            ))
            results.append(holdout_row)

        delta = next(
            row for row in results
            if row["target"] == name and row["split"] == "locked_holdout"
            and row["feature_set"] == winner
        )
        print(f"{name}: CV winner={winner}; locked baseline MAE="
              f"{metrics(y[test_pos], saved_predictions[(name, 'base')])['MAE']:.1f}; "
              f"winner MAE={metrics(y[test_pos], saved_predictions[(name, winner)])['MAE']:.1f}; "
              f"paired gain={delta['mae_gain']:.1f} "
              f"[{delta['mae_gain_ci_low']:.1f}, {delta['mae_gain_ci_high']:.1f}]",
              flush=True)

        for local_index, global_index in enumerate(train_pos):
            saved_predictions.setdefault(("oof", name), []).append({
                "target": name, "split": "training_5fold_oof",
                "run_id": shared_ids[global_index], "y": y[global_index],
                **{f"pred_{key}": np.expm1(pred[local_index])
                   for key, pred in oof.items()},
            })
        for local_index, global_index in enumerate(test_pos):
            saved_predictions.setdefault(("holdout", name), []).append({
                "target": name, "split": "locked_holdout",
                "run_id": shared_ids[global_index], "y": y[global_index],
                **{f"pred_{key}": np.expm1(saved_predictions[(name, key)][local_index])
                   for key in choices},
            })

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUT / "pre_generation_signal_ablation.csv", index=False)
    prediction_rows = []
    for key in (("oof", "Qwen3-1.7B"), ("holdout", "Qwen3-1.7B"),
                ("oof", "MiMo-v2.6-Flash"), ("holdout", "MiMo-v2.6-Flash")):
        prediction_rows.extend(saved_predictions[key])
    pd.DataFrame(prediction_rows).to_csv(
        OUT / "pre_generation_signal_predictions.csv", index=False,
    )
    build_report(
        results_df, selected, len(shared_ids), len(train_pos), len(test_pos),
        features,
    )


def build_report(results: pd.DataFrame, selected: dict[str, str],
                 n_shared: int, n_train: int, n_test: int,
                 features: pd.DataFrame) -> None:
    holdout = results[results["split"] == "locked_holdout"].copy()
    oof = results[results["split"] == "training_5fold_oof"].copy()
    index = ["target", "feature_set"]
    holdout_table = holdout.set_index(index)[
        ["MAE", "MedAE", "logMAE", "within_2x", "Spearman"]
    ].round(3)
    delta_table = holdout.set_index(index)[
        ["mae_gain", "mae_gain_ci_low", "mae_gain_ci_high",
         "logmae_gain", "logmae_gain_ci_low", "logmae_gain_ci_high",
         "within2x_gain", "within2x_gain_ci_low", "within2x_gain_ci_high"]
    ].round(4)
    oof_table = oof.set_index(index)[["MAE", "logMAE", "within_2x"]].round(3)
    lines = [
        "# Pre-generation signal ablation on paired prompts", "",
        f"- Paired clean prompts: **{n_shared}**; split seed **{RNG}**, "
        f"{n_train} train / {n_test} locked holdout.",
        "- Feature/model selection uses only 5-fold OOF predictions within "
        "the training split; the holdout was not used for selection.",
        f"- Qwen probe/difficulty/self-estimate feature coverage: "
        f"{features[MODEL_SIGNAL_COLS].notna().all(axis=1).mean():.1%}.",
        f"- Qwen prompt embeddings available for all paired prompts; each "
        f"embedding view is compressed to {EMBED_COMPONENTS} PCA components "
        "fit separately inside each training fold.",
        "- The design matrix remains tokenizer-agnostic. The Qwen-specific "
        "feature families are treated as optional pre-generation auxiliary "
        "signals for both targets. For MiMo, both the Qwen-length feature and "
        "the Qwen-to-MiMo residual correction use cross-fitted Qwen predictions "
        "to prevent target leakage.",
        "",
        "## Training-fold OOF", "",
        oof_table.to_markdown(), "",
        "## Locked holdout", "",
        holdout_table.to_markdown(), "",
        "## Paired holdout deltas vs baseline", "",
        "Positive MAE/logMAE gain means lower error than the base feature set; "
        "positive within-2x gain means a higher hit rate. Intervals are paired "
        "bootstrap 95% CIs.",
        "",
        delta_table.to_markdown(), "",
        "## CV-selected candidate and paired holdout delta vs baseline", "",
    ]
    for target, winner in selected.items():
        row = holdout[(holdout["target"] == target) &
                      (holdout["feature_set"] == winner)].iloc[0]
        training_mae = oof[
            (oof["target"] == target) & (oof["feature_set"] == winner)
        ]["MAE"].iloc[0]
        lines.append(
            f"- **{target}** selected `{winner}` (training OOF MAE "
            f"{training_mae:.1f}); "
            f"holdout MAE {row['MAE']:.1f}, logMAE {row['logMAE']:.3f}, "
            f"within-2x {row['within_2x']:.1%}. Paired MAE gain "
            f"(baseline minus selected) {row['mae_gain']:.1f} "
            f"[95% CI {row['mae_gain_ci_low']:.1f}, "
            f"{row['mae_gain_ci_high']:.1f}]; within-2x gain "
            f"{row['within2x_gain'] * 100:.2f} pp "
            f"[{row['within2x_gain_ci_low'] * 100:.2f}, "
            f"{row['within2x_gain_ci_high'] * 100:.2f}]."
        )
    lines += [
        "",
        "## Interpretation and limits", "",
        "The Qwen probe, explicit difficulty rating, graded length estimate, "
        "and hidden-state embeddings are all available before the target "
        "answer, but they are **Qwen-derived signals**, not MiMo-native "
        "self-assessments. The cross-fitted Qwen length estimate is an "
        "auxiliary-model feature and requires a Qwen prediction at inference. "
        "The residual-correction candidates learn the paired log-length "
        "difference between MiMo and the cross-fitted Qwen estimate.",
        "MiMo's existing `d_inline_*` fields have no usable coverage in this "
        "paired clean cohort, so they cannot be evaluated as MiMo-native "
        "difficulty features here. The report therefore distinguishes "
        "measured gains from unavailable MiMo-specific evidence.",
        "A gain is credible only if the locked-holdout paired confidence "
        "interval excludes zero and the CV-selected model improves the "
        "relevant metric. Otherwise, the next data collection should be a "
        "MiMo-native pre-answer probe (difficulty distribution, constrained "
        "length bucket, or short sampled continuation) on the same prompt IDs.",
        "",
        "OOF and holdout row-level predictions are in "
        "`pre_generation_signal_predictions.csv`; full scores and paired "
        "bootstrap intervals are in `pre_generation_signal_ablation.csv`.",
    ]
    report_path = OUT / "pre_generation_signal_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {report_path}", flush=True)


if __name__ == "__main__":
    main()
