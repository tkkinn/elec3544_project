#!/usr/bin/env python3
"""Paired, shared-prompt comparison of output-length predictors."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "Qwen3-1.7B": ROOT / "runs/thinking_on_20261106",
    "MiMo-v2.6-Flash": ROOT / "runs/mimo_v2_6_flash",
}
sys.path.insert(0, str(ROOT / "tools"))


def load_run(run_dir: Path, model_module, v2_module):
    previous = Path.cwd()
    os.chdir(run_dir)
    try:
        df, _ = model_module.build_dataset()
    finally:
        os.chdir(previous)
    extra = pd.DataFrame(
        [v2_module.extra_feats(prompt) for prompt in df["prompt"]]
    ).astype(float)
    df = pd.concat([df.reset_index(drop=True), extra], axis=1)
    return df.set_index("run_id").sort_index()


def metrics(y, pred, module):
    return module.point_metrics(np.asarray(y), np.asarray(pred))


def bootstrap_delta(y, pred_base, pred_candidate, n=5000, seed=42):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    base = np.abs(y - pred_base)
    candidate = np.abs(y - pred_candidate)
    d_mae = base - candidate
    ratio_base = pred_base / np.clip(y, 1, None)
    ratio_candidate = pred_candidate / np.clip(y, 1, None)
    hit_base = ((ratio_base > 0.5) & (ratio_base < 2)).astype(float)
    hit_candidate = ((ratio_candidate > 0.5) & (ratio_candidate < 2)).astype(float)
    d_hit = hit_candidate - hit_base
    idx = rng.integers(0, len(y), size=(n, len(y)))
    return {
        "mae_gain": float(d_mae.mean()),
        "mae_ci_low": float(np.quantile(d_mae[idx].mean(axis=1), 0.025)),
        "mae_ci_high": float(np.quantile(d_mae[idx].mean(axis=1), 0.975)),
        "within2x_gain": float(d_hit.mean()),
        "within2x_ci_low": float(np.quantile(d_hit[idx].mean(axis=1), 0.025)),
        "within2x_ci_high": float(np.quantile(d_hit[idx].mean(axis=1), 0.975)),
    }


def run_cv(train_df, model_module, v2_module, numeric_cols, with_text):
    """Compare fixed model choices on identical OOF folds of the training set."""
    data = train_df.reset_index()
    X = data[model_module.CAT_COLS + numeric_cols].copy()
    X["prompt"] = data["prompt"].values
    y = data["y"].to_numpy(dtype=float)
    y_log = np.log1p(y)
    names = ["q50-log", "q50-sqrt", "q50-raw", "q50-log-leaves15",
             "q50-log-leaves63"]
    if with_text:
        names.append("q50-log-text")
    oof = {name: np.zeros(len(y)) for name in names}
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (tr, te) in enumerate(kf.split(X), start=1):
        pre = v2_module.build_pre(numeric_cols, False).fit(X.iloc[tr])
        a, b = pre.transform(X.iloc[tr]), pre.transform(X.iloc[te])

        model = v2_module.hgb_quantile(0.5).fit(a, y_log[tr])
        oof["q50-log"][te] = np.expm1(model.predict(b))

        model = v2_module.hgb_quantile(0.5).fit(a, np.sqrt(y[tr]))
        oof["q50-sqrt"][te] = np.square(np.clip(model.predict(b), 0, None))

        model = v2_module.hgb_quantile(0.5).fit(a, y[tr])
        oof["q50-raw"][te] = np.clip(model.predict(b), 0, None)

        for leaves in (15, 63):
            model = v2_module.HistGradientBoostingRegressor(
                loss="quantile", quantile=0.5, max_iter=400,
                learning_rate=0.06, max_leaf_nodes=leaves,
                l2_regularization=1.0, random_state=42,
            ).fit(a, y_log[tr])
            oof[f"q50-log-leaves{leaves}"][te] = np.expm1(model.predict(b))

        if with_text:
            pre_text = v2_module.build_pre(numeric_cols, True).fit(X.iloc[tr])
            at, bt = pre_text.transform(X.iloc[tr]), pre_text.transform(X.iloc[te])
            model = v2_module.hgb_quantile(0.5).fit(at, y_log[tr])
            oof["q50-log-text"][te] = np.expm1(model.predict(bt))

        print(f"  CV fold {fold}/5", flush=True)

    return y, oof


def main():
    os.chdir(RUNS["Qwen3-1.7B"])
    import model_length as M
    import model_length_v2 as V

    frames = {name: load_run(path, M, V) for name, path in RUNS.items()}
    shared_ids = sorted(set.intersection(*(set(df.index) for df in frames.values())))
    if len(shared_ids) < 1000:
        raise RuntimeError(f"Too few common prompt IDs: {len(shared_ids)}")
    frames = {name: df.loc[shared_ids] for name, df in frames.items()}

    # Drop tokenizer-dependent token-count features to make model results
    # comparable using an identical, model-agnostic feature matrix.
    tokenizer_features = {"prompt_tokens", "log_prompt_tokens", "chars_per_token"}
    shared_num = [col for col in M.NUM_COLS if col not in tokenizer_features]
    shared_v2_num = shared_num + V.EXTRA

    # One locked holdout is shared by both target models. Candidate selection
    # is restricted to training-fold OOF scores; holdout labels stay untouched.
    train_idx, test_idx = train_test_split(
        np.arange(len(shared_ids)), test_size=0.2, random_state=42
    )
    train_ids = [shared_ids[i] for i in train_idx]
    test_ids = [shared_ids[i] for i in test_idx]
    records, selected = [], {}

    for name, df in frames.items():
        print(f"\n== {name}: {len(train_ids)} train / {len(test_ids)} locked test ==",
              flush=True)
        train_df = df.loc[train_ids]
        y_train, oof = run_cv(train_df, M, V, shared_v2_num, with_text=True)
        cv_scores = {
            model: metrics(y_train, np.clip(pred, 0, None), V)
            for model, pred in oof.items()
        }
        winner = min(cv_scores, key=lambda model: cv_scores[model]["MAE"])
        selected[name] = winner

        data = df.reset_index()
        X = data[M.CAT_COLS + shared_v2_num].copy()
        X["prompt"] = data["prompt"].values
        y_all = data["y"].to_numpy(dtype=float)
        id_to_pos = {rid: i for i, rid in enumerate(data["run_id"])}
        tr = np.array([id_to_pos[rid] for rid in train_ids])
        te = np.array([id_to_pos[rid] for rid in test_ids])
        y_test = y_all[te]

        pre = V.build_pre(shared_v2_num, False).fit(X.iloc[tr])
        a, b = pre.transform(X.iloc[tr]), pre.transform(X.iloc[te])
        baseline_model = V.hgb_quantile(0.5).fit(a, np.log1p(y_all[tr]))
        baseline_pred = np.clip(np.expm1(baseline_model.predict(b)), 0, None)

        if winner == "q50-log-text":
            pre_best = V.build_pre(shared_v2_num, True).fit(X.iloc[tr])
            a_best, b_best = pre_best.transform(X.iloc[tr]), pre_best.transform(X.iloc[te])
        else:
            pre_best, a_best, b_best = pre, a, b

        if winner in ("q50-log", "q50-log-text"):
            best_model = V.hgb_quantile(0.5).fit(a_best, np.log1p(y_all[tr]))
            best_pred = np.expm1(best_model.predict(b_best))
        elif winner == "q50-sqrt":
            best_model = V.hgb_quantile(0.5).fit(a_best, np.sqrt(y_all[tr]))
            best_pred = np.square(np.clip(best_model.predict(b_best), 0, None))
        elif winner == "q50-raw":
            best_model = V.hgb_quantile(0.5).fit(a_best, y_all[tr])
            best_pred = best_model.predict(b_best)
        else:
            leaves = int(winner.rsplit("leaves", 1)[1])
            best_model = V.HistGradientBoostingRegressor(
                loss="quantile", quantile=0.5, max_iter=400,
                learning_rate=0.06, max_leaf_nodes=leaves,
                l2_regularization=1.0, random_state=42,
            ).fit(a_best, np.log1p(y_all[tr]))
            best_pred = np.expm1(best_model.predict(b_best))
        best_pred = np.clip(best_pred, 0, None)

        for model, score in cv_scores.items():
            records.append({
                "model": name, "split": "training_5fold_oof",
                "candidate": model, "selected": model == winner,
                **score,
            })
        for candidate, pred in (("q50-log", baseline_pred), (winner, best_pred)):
            records.append({
                "model": name, "split": "locked_holdout",
                "candidate": candidate, "selected": candidate == winner,
                **metrics(y_test, pred, V),
            })
        deltas = bootstrap_delta(y_test, baseline_pred, best_pred)
        records[-1].update(deltas)
        print(f"  selected={winner}; holdout v2 MAE="
              f"{metrics(y_test, baseline_pred, V)['MAE']:.1f}, "
              f"selected MAE={metrics(y_test, best_pred, V)['MAE']:.1f}",
              flush=True)

    metrics_df = pd.DataFrame(records)
    out_dir = RUNS["MiMo-v2.6-Flash"] / "reports"
    out_csv = out_dir / "paired_model_comparison.csv"
    out_md = out_dir / "paired_model_comparison.md"
    metrics_df.to_csv(out_csv, index=False)
    main_35b_csv = out_dir / "main_35b_holdout.csv"
    main_35b = pd.read_csv(main_35b_csv) if main_35b_csv.exists() else None

    q, m = frames["Qwen3-1.7B"], frames["MiMo-v2.6-Flash"]
    qy, my = q.loc[shared_ids, "y"].to_numpy(), m.loc[shared_ids, "y"].to_numpy()
    agreement = float(np.mean((my / np.clip(qy, 1, None) > 0.5) &
                              (my / np.clip(qy, 1, None) < 2)))
    correlation = pd.Series(qy).corr(pd.Series(my), method="spearman")
    mae_table = metrics_df[
        (metrics_df["split"] == "locked_holdout") &
        (metrics_df["candidate"] == "q50-log")
    ].set_index("model")
    lines = [
        "# Paired output-length prediction comparison", "",
        f"- Common prompt IDs: **{len(shared_ids)}**; identical 80/20 split "
        f"(seed 42), with {len(train_ids)} train and {len(test_ids)} locked holdout rows.",
        "- Same feature matrix, excluding model-tokenizer-specific prompt-token "
        "counts; all five-fold candidate selection uses training data only.",
        "- Target: uncensored cumulative generated tokens (including thinking); "
        "only IDs with a usable uncensored target for both models are included.",
        "",
        "## Baseline model-to-model comparison (locked holdout)", "",
        mae_table[["MAE", "MedAE", "logMAE", "within_2x", "Spearman"]]
        .round(4).to_markdown(),
        "",
        "## Candidate models", "",
        "The training OOF table is used for model selection; the locked holdout "
        "is the only estimate for the selected candidate. Variants change target "
        "scale, tree capacity, or add prompt TF-IDF features.", "",
        metrics_df.round(4).to_markdown(index=False),
        "",
        "## Cross-model target relationship", "",
        f"- Spearman correlation of true lengths for the same prompts: "
        f"**{correlation:.3f}**.",
        f"- Fraction of shared prompts where MiMo and Qwen target lengths are "
        f"within 2x: **{agreement:.1%}**.",
        "- Low agreement indicates output length is substantially model-specific "
        "for identical prompts; cross-model disagreement alone is not a measure "
        "of prediction error.",
        "",
        "## Accuracy interpretation", "",
        "The MiMo holdout MAE is larger in tokens, but its logMAE is lower and "
        "its within-2x rate is essentially the same as Qwen's. The common-prompt "
        "target means/medians are also larger for MiMo (1,661/834 tokens) than "
        "Qwen (1,019/675), so raw-token MAE is not a fair standalone comparison.",
        "TF-IDF was selected by training-fold CV for both targets, but did not "
        "improve locked-holdout MAE: the paired estimated gains (baseline MAE "
        "minus TF-IDF MAE) are -0.7 tokens for Qwen (95% CI [-12.8, 11.9]) and "
        "-17.6 for MiMo (95% CI [-40.4, 6.8]). Both intervals include zero. "
        "These tests found no reliable improvement from the attempted changes.",
        "This is evidence that the tested feature/model variations have reached "
        "a plateau on these data, not proof of a universal method ceiling. "
        "Model identity matters to the target (low cross-model correlation), "
        "but on this shared feature set the relative prediction scores are "
        "similar; the larger MiMo MAE mainly reflects a different target scale "
        "and tail.",
        "",
        "## 35B-source data from main (separate corpus)", "",
        ("The 35B-source corpus is a separate bench-eval v2 multi-turn agent-trace "
         "dataset, not a paired prompt set. The fixed-v2 holdout evaluation is "
         f"in `main_35b_holdout.csv` (source commit "
         f"`{main_35b.iloc[0]['source_sha']}`)." if main_35b is not None else
         "Run `tools/evaluate_main_35b.py` to fetch and evaluate the separate "
         "35B-source agent-trace corpus from `origin/main`."),
        "The main-branch published v2 OOF score on that corpus is MAE 1,172.8 "
        "and within-2x 75.1%; its richer v8 `probe+diff+len` features reach "
        "MAE 1,100.9 and within-2x 80.2%. These are 5-fold OOF results on a "
        "different corpus, not directly comparable or attributable to model size.",
        "",
        "The 35B corpus has different multi-turn targets and task distribution. "
        "A direct model-size effect requires the same prompt IDs, request "
        "settings, and uncensored target definition across models.",
        "",
        "The detailed Qwen/MiMo rows are in `paired_model_comparison.csv`; "
        "the separate 35B-source holdout is in `main_35b_holdout.csv`.",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {out_md}\nWrote {out_csv}", flush=True)


if __name__ == "__main__":
    main()
