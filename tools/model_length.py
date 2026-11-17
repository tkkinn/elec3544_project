#!/usr/bin/env python3
"""Predict LLM output length from input features.

Pipeline
--------
1. Cleaning      : dedupe -> de-censor (merge the max_tokens=8192 re-runs)
                   -> drop still-censored / degenerate answers
2. Features      : categorical design vars (one-hot) + quantitative input
                   statistics measured during the run (prompt_tokens, chars ...)
3. Reduction     : StandardScaler + PCA retaining 95% of the variance
4. Regression    : Ridge / RandomForest / HistGradientBoosting, K-fold CV
5. Visualisation : reports/figs_model/*.png + reports/model_report.md

Target: log1p(total generated tokens across agent requests), where each request's
prompt tokens are excluded. Thinking tokens are included; metrics are in original
token units.

Usage:
    .venv/bin/python tools/model_length.py
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.inspection import permutation_importance

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataio  # noqa: E402

warnings.filterwarnings("ignore")

RNG = 42
OUT = "reports"
MODEL_DIR = os.path.join(OUT, "model")
FIGS = os.path.join(OUT, "figs_model")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 130,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9,
})
C_MAIN = "#2b6cb0"
C_ACC = "#c53030"


# --------------------------------------------------------------------------- #
# 1. data cleaning
# --------------------------------------------------------------------------- #
def build_dataset(main_results_path="results/merged.jsonl",
                  uncapped_results_path="results/uncapped.jsonl",
                  design_path="data/prompts.jsonl"
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (cleaned df, cleaning funnel table)."""
    main = dataio.load(design_path=design_path, results_path=main_results_path)
    unc, has_uncapped_data = load_uncapped(uncapped_results_path)

    # the re-run file can contain failed/duplicated attempts -> keep one good row
    unc = (unc.sort_values("out_len", ascending=False)
              .drop_duplicates("run_id", keep="first"))

    funnel = [{"step": "raw merged runs", "n": len(main), "dropped": 0}]
    df = main.copy()

    # de-censor: replace capped observations with the 8192-cap re-run value
    corr_len = dict(zip(unc["run_id"], unc["out_len"]))
    corr_trunc = dict(zip(unc["run_id"], unc["truncated"]))
    df["y"] = [corr_len.get(i, o) for i, o in zip(df["run_id"], df["out_len"])]
    df["censored_final"] = [
        corr_trunc.get(i, t) for i, t in zip(df["run_id"], df["truncated"])
    ]

    n0 = len(df)
    df = df.drop_duplicates("run_id", keep="last")
    funnel.append({"step": "dedupe run_id", "n": len(df), "dropped": n0 - len(df)})

    n0 = len(df)
    df = df[df["censored_final"] == 0]
    censor_step = ("drop still censored @8192" if has_uncapped_data else
                   "drop censored (no uncapped reruns)")
    funnel.append({"step": censor_step,
                   "n": len(df), "dropped": n0 - len(df)})

    n0 = len(df)
    df = df[df["y"] >= 2]                       # empty / one-token answers
    funnel.append({"step": "drop y < 2 tokens", "n": len(df), "dropped": n0 - len(df)})

    df = df.reset_index(drop=True)

    # ---- derived input features (all computed from the request, no leakage) --
    df["log_input_chars"] = np.log1p(df["input_chars"])
    df["log_prompt_tokens"] = np.log1p(df["prompt_tokens"])
    df["prompt_chars"] = df["system_chars"] + df["user_chars"]
    df["chars_per_token"] = df["user_chars"] / df["prompt_tokens"].clip(lower=1)
    df["digits_per_1k"] = df["n_digits"] / df["input_chars"].clip(lower=1) * 1000
    df["newlines_per_1k"] = df["n_newlines"] / df["input_chars"].clip(lower=1) * 1000
    df["system_ratio"] = df["system_chars"] / df["prompt_chars"].clip(lower=1)
    df["log_y"] = np.log1p(df["y"])
    return df, pd.DataFrame(funnel)


def load_uncapped(results_path="results/uncapped.jsonl"):
    prompts_path = "data/prompts_uncapped.jsonl"
    if not (os.path.isfile(prompts_path) and os.path.isfile(results_path)):
        warnings.warn(
            "Uncapped rerun data is unavailable; censored main-run rows will "
            "be excluded from training.",
            RuntimeWarning,
        )
        return pd.DataFrame(columns=["run_id", "out_len", "truncated"]), False
    return dataio.load(prompts_path, results_path), True


CAT_COLS = [
    "task_type", "domain", "language", "length_bucket", "instruction_style",
    "constraint", "thinking", "system_style", "tools", "goose_mode",
]

NUM_COLS = [
    # input size / shape
    "input_len_target", "input_chars", "input_words", "log_input_chars",
    "prompt_tokens", "log_prompt_tokens", "prompt_chars", "user_chars",
    "system_chars", "chars_per_token", "system_ratio", "n_tool_defs",
    # content signals
    "zh_char_ratio", "n_digits", "digits_per_1k", "n_newlines",
    "newlines_per_1k", "n_questions", "mean_line_len", "unique_word_ratio",
    "has_code_fence", "has_table", "has_numbered_list",
    # generation settings (max_tokens deliberately excluded: mechanical cap)
    "fewshot_k", "temperature", "top_p", "presence_penalty",
]

# columns never used as predictors (cap / post-hoc / identifiers / label)
EXCLUDED = {
    "max_tokens", "run_id", "id", "y", "log_y", "out_len", "completion_tokens",
    "finish_reason", "truncated", "censored_final", "response_text", "latency",
    "wall_s", "ok", "error", "n_messages", "request_messages_chars",
    "t_request", "rendered_messages", "request_params", "prompt", "n_tool_defs",
}


def make_preprocessor(scale_onehot: bool = False) -> ColumnTransformer:
    """One-hot categoricals + standardised numerics."""
    num_pipe = Pipeline([("sc", StandardScaler())])
    cat_pipe = Pipeline([
        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                             min_frequency=10)),
    ])
    return ColumnTransformer(
        [("cat", cat_pipe, CAT_COLS), ("num", num_pipe, NUM_COLS)],
        remainder="drop", verbose_feature_names_out=False,
    )


# --------------------------------------------------------------------------- #
# 3. models
# --------------------------------------------------------------------------- #
def build_models() -> dict[str, Pipeline]:
    pca = PCA(n_components=0.95, svd_solver="full", random_state=RNG)

    def pipe(model, use_pca=True):
        steps = [("pre", make_preprocessor())]
        steps.append(("pca", PCA(n_components=0.95, svd_solver="full",
                                 random_state=RNG) if use_pca else "passthrough"))
        steps.append(("ttr", TransformedTargetRegressor(
            regressor=model, func=np.log1p, inverse_func=np.expm1,
            check_inverse=False)))
        return Pipeline(steps)

    models = {
        "Baseline (median)": pipe(DummyRegressor(strategy="median"), use_pca=False),
        "Ridge (PCA95)": pipe(RidgeCV(alphas=np.logspace(-2, 3, 12))),
        "Ridge (no PCA)": pipe(RidgeCV(alphas=np.logspace(-2, 3, 12)), use_pca=False),
        "RandomForest (PCA95)": pipe(RandomForestRegressor(
            n_estimators=400, min_samples_leaf=2, max_features=0.5,
            n_jobs=-1, random_state=RNG)),
        "RandomForest (no PCA)": pipe(RandomForestRegressor(
            n_estimators=400, min_samples_leaf=1, max_features=0.4,
            n_jobs=-1, random_state=RNG), use_pca=False),
        "HistGBM (PCA95)": pipe(HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
            l2_regularization=1.0, early_stopping=True, random_state=RNG)),
        "HistGBM (no PCA)": pipe(HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
            l2_regularization=1.0, early_stopping=True, random_state=RNG),
            use_pca=False),
    }
    return models


def metrics(y_true, y_pred) -> dict:
    y_pred = np.clip(y_pred, 0, None)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
        "R2_log": r2_score(np.log1p(y_true), np.log1p(y_pred)),
        "Spearman": float(spearmanr(y_true, y_pred).correlation),
        "MedAE": float(np.median(np.abs(y_true - y_pred))),
        "MAPE%": float(np.mean(np.abs(y_true - y_pred) / np.clip(y_true, 1, None)) * 100),
    }


def cross_validate_models(X, y, models, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RNG)
    rows, oof_preds = [], {}
    for name, pipe in models.items():
        oof = np.zeros(len(X))
        for tr, te in kf.split(X):
            pipe.fit(X.iloc[tr], y[tr])
            oof[te] = np.clip(pipe.predict(X.iloc[te]), 0, None)
        m = metrics(y, oof)
        m["model"] = name
        rows.append(m)
        oof_preds[name] = oof
        print(f"  {name:<24} MAE={m['MAE']:7.1f}  R2={m['R2']:.3f}  "
              f"R2log={m['R2_log']:.3f}  rho={m['Spearman']:.3f}")
    cv = pd.DataFrame(rows).set_index("model")
    order = ["MAE", "RMSE", "R2", "R2_log", "Spearman", "MedAE", "MAPE%"]
    return cv[order].sort_values("MAE"), oof_preds


# --------------------------------------------------------------------------- #
# 5. figures
# --------------------------------------------------------------------------- #
def save(fig, name):
    path = os.path.join(FIGS, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  fig ->", path)


def fig_cleaning(raw, df, funnel):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4))

    ax = axes[0, 0]
    ax.hist(np.log1p(raw["out_len"]), bins=70, color="#a0aec0")
    ax.set_title(f"raw target (n={len(raw)}) - capped at max_tokens")
    ax.set_xlabel("log1p(output tokens)"); ax.set_ylabel("count")

    ax = axes[0, 1]
    ax.hist(df["log_y"], bins=70, color=C_MAIN)
    ax.set_title(f"cleaned + de-censored target (n={len(df)})")
    ax.set_xlabel("log1p(output tokens)"); ax.set_ylabel("count")
    ax.axvline(df["log_y"].median(), color=C_ACC, ls="--",
               label=f"median={df['y'].median():.0f}")
    ax.legend()

    ax = axes[1, 0]
    ax.barh(funnel["step"][::-1], funnel["n"][::-1], color=C_MAIN)
    for i, (s, n, d) in enumerate(zip(funnel["step"][::-1],
                                      funnel["n"][::-1], funnel["dropped"][::-1])):
        ax.text(n, i, f" {n}" + (f"  (-{d})" if d else ""), va="center", fontsize=8)
    ax.set_xlim(0, funnel["n"].max() * 1.25)
    ax.set_title("cleaning funnel"); ax.set_xlabel("rows kept")

    ax = axes[1, 1]
    raw_plot = raw.copy()
    raw_plot["cap"] = raw_plot["request_params"].apply(
        lambda d: ((d.get("max_tokens")
                    if d.get("max_tokens") is not None
                    else d.get("max_completion_tokens"))
                   if isinstance(d, dict) else np.nan))
    cap_groups = list(raw_plot.groupby("cap"))
    data = [s["out_len"].values for _, s in cap_groups]
    labels = [f"{int(k)}" for k, _ in cap_groups]
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False)
    for p in bp["boxes"]:
        p.set_facecolor("#bee3f8")
    ax.set_title("cumulative generated tokens; any request may be capped")
    ax.set_xlabel("per-request max_tokens"); ax.set_ylabel("generated tokens")

    save(fig, "01_cleaning.png")


def fig_pca_variance(pipe, name="02_pca_variance.png"):
    pca = pipe.named_steps["pca"]
    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)
    k95 = int(np.searchsorted(cum, 0.95) + 1)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.bar(np.arange(1, len(evr) + 1), evr, color=C_MAIN, alpha=0.85,
           label="individual")
    ax.set_xlabel("principal component")
    ax.set_ylabel("explained variance ratio", color=C_MAIN)
    ax.set_xlim(0, len(evr) + 1.5)
    ax2 = ax.twinx()
    ax2.plot(np.arange(1, len(evr) + 1), cum, color=C_ACC, marker="o", ms=3,
             label="cumulative")
    ax2.axhline(0.95, color="k", ls=":", lw=1)
    ax2.axvline(k95, color="k", ls=":", lw=1)
    ax2.set_ylabel("cumulative explained variance", color=C_ACC, labelpad=8)
    ax2.set_ylim(0, 1.02)
    ax2.grid(False)
    ax.set_title(f"PCA: {len(evr)} components keep 95% variance "
                 f"(from {pca.n_features_in_} encoded features)")
    ax2.annotate(f"k = {k95}", xy=(k95, 0.95), xytext=(k95 * 0.62, 0.62),
                 fontsize=10, arrowprops=dict(arrowstyle="->", lw=1))
    save(fig, name)
    return pd.DataFrame({"component": np.arange(1, len(evr) + 1),
                         "explained_variance_ratio": evr,
                         "cumulative": cum})


def fig_pca_scatter(Z, df, pipe):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, sharey=True)

    ax = axes[0]
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=df["y"], s=5, alpha=0.45,
                    cmap="viridis", norm=matplotlib.colors.LogNorm(
                        vmin=max(1, df["y"].quantile(0.01)),
                        vmax=df["y"].quantile(0.99)))
    cb = fig.colorbar(sc, ax=ax); cb.set_label("output tokens")
    ax.set_title("PC1-PC2 coloured by output length")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")

    ax = axes[1]
    for i, val in enumerate(pd.unique(df["thinking"])):
        col = {"off": "#a0aec0", "on": C_ACC}.get(
            val, plt.get_cmap("tab10")(i))
        m = df["thinking"] == val
        ax.scatter(Z[m, 0], Z[m, 1], s=4, alpha=0.4, color=col,
                   label=f"thinking={val} (n={int(m.sum())})")
    ax.legend(markerscale=3, loc="best")
    ax.set_title("PC1-PC2 coloured by thinking mode")
    ax.set_xlabel("PC1")

    save(fig, "03_pca_scatter.png")


def fig_pca_loadings(pipe, top=12):
    pca = pipe.named_steps["pca"]
    pre = pipe.named_steps["pre"]
    names = np.asarray(pre.get_feature_names_out())
    names = np.array([n.split("__")[-1] for n in names])
    comp = pca.components_

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, ax in enumerate(axes):
        w = pd.Series(comp[i], index=names)
        w = w.reindex(w.abs().sort_values(ascending=False).index[:top])[::-1]
        ax.barh(w.index, w.values,
                color=[C_ACC if v < 0 else C_MAIN for v in w.values])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"PC{i + 1} loadings (top {top} by |weight|)")
        ax.set_xlabel("loading")
        ax.tick_params(axis="y", labelsize=7.5)
    save(fig, "04_pca_loadings.png")


def fig_cv_metrics(cv):
    mets = ["MAE", "R2_log", "Spearman"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, met in zip(axes, mets):
        s = cv[met].sort_values(ascending=(met != "MAE"))
        colors = [C_ACC if i == 0 else C_MAIN for i in range(len(s))]
        if met == "MAE":
            colors = [C_MAIN if i == 0 else "#a0aec0" for i in range(len(s))]
        ax.barh(s.index[::-1], s.values[::-1],
                color=[C_MAIN if n == cv["MAE"].idxmin() else "#a0aec0"
                       for n in s.index[::-1]])
        ax.set_title(met)
        for i, v in enumerate(s.values[::-1]):
            ax.text(v, i, f" {v:.3f}" if met != "MAE" else f" {v:.0f}",
                    va="center", fontsize=7.5)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.margins(x=0.18)
    fig.suptitle("5-fold cross-validation (out-of-fold, original token scale)",
                 y=1.02)
    save(fig, "05_cv_metrics.png")


def fig_pred_vs_actual(y_true, y_pred, name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    hb = ax.hexbin(np.log1p(y_true), np.log1p(y_pred), gridsize=45,
                   cmap="Blues", mincnt=1, bins="log")
    lim = [0, np.log1p(max(y_true.max(), y_pred.max())) * 1.02]
    ax.plot(lim, lim, "r--", lw=1.2, label="y = x")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("log1p(actual tokens)"); ax.set_ylabel("log1p(predicted tokens)")
    ax.set_title("prediction vs actual (holdout)")
    fig.colorbar(hb, ax=ax, label="count (log)")
    ax.legend(loc="upper left")

    ax = axes[1]
    lo, hi = np.percentile(y_true, [1, 99])
    ax.scatter(y_true, y_pred, s=6, alpha=0.35, color=C_MAIN)
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("actual tokens"); ax.set_ylabel("predicted tokens")
    ax.set_title(f"{name}: original scale")
    save(fig, "06_pred_vs_actual.png")


def fig_residuals(y_true, y_pred):
    res = np.log1p(y_pred) - np.log1p(y_true)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    ax.hist(res, bins=70, color=C_MAIN)
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.set_title(f"residual (log space)  mean={res.mean():+.3f}  "
                 f"sd={res.std():.3f}")
    ax.set_xlabel("log1p(pred) - log1p(actual)"); ax.set_ylabel("count")

    ax = axes[1]
    ax.scatter(np.log1p(y_true), res, s=5, alpha=0.35, color=C_MAIN)
    ax.axhline(0, color="k", ls="--", lw=1)
    # binned mean residual -> systematic bias
    bins = pd.qcut(np.log1p(y_true), 15, duplicates="drop")
    bm = pd.DataFrame({"b": bins, "r": res}).groupby("b", observed=True)["r"].mean()
    ax.plot([b.mid for b in bm.index], bm.values, color=C_ACC, marker="o", lw=1.5,
            label="binned mean")
    ax.legend()
    ax.set_xlabel("log1p(actual tokens)"); ax.set_ylabel("residual")
    ax.set_title("binned mean residual: over-predicts short, under-predicts long")
    save(fig, "07_residuals.png")


def fig_importance(pipe, X_test, y_test, top=18):
    r = permutation_importance(pipe, X_test, y_test, n_repeats=5,
                               random_state=RNG, scoring="neg_mean_absolute_error",
                               n_jobs=-1)
    imp = pd.DataFrame({"feature": X_test.columns,
                        "importance": r.importances_mean,
                        "std": r.importances_std}).sort_values(
                            "importance", ascending=False)
    imp.to_csv(os.path.join(MODEL_DIR, "permutation_importance.csv"), index=False)

    s = imp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.barh(s["feature"], s["importance"], xerr=s["std"], color=C_MAIN,
            error_kw=dict(lw=0.8, capsize=2))
    ax.set_xlabel("increase in MAE when shuffled (tokens)")
    ax.set_title("permutation importance on raw input columns (holdout)")
    save(fig, "08_permutation_importance.png")
    return imp


def fig_error_by_task(X_test, y_true, y_pred):
    d = X_test[["task_type"]].copy()
    d["ae"] = np.abs(y_true - y_pred)
    d["relerr"] = d["ae"] / np.clip(y_true, 1, None) * 100
    g = d.groupby("task_type").agg(n=("ae", "size"), MAE=("ae", "mean"),
                                   MedAE=("ae", "median"),
                                   MAPE=("relerr", "mean")).sort_values("MAE")
    g.round(2).to_csv(os.path.join(MODEL_DIR, "error_by_task.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax = axes[0]
    ax.barh(g.index, g["MAE"], color=C_MAIN, label="mean")
    ax.plot(g["MedAE"], g.index, "o", color=C_ACC, label="median")
    ax.set_xlabel("absolute error (tokens)"); ax.set_title("error by task type")
    ax.legend(); ax.tick_params(axis="y", labelsize=8)

    ax = axes[1]
    ax.barh(g.index, g["MAPE"], color="#805ad5")
    ax.set_xlabel("mean absolute % error"); ax.set_title("relative error by task")
    ax.tick_params(axis="y", labelsize=8)
    save(fig, "09_error_by_task.png")
    return g


def fig_quantile_band(y_train, oof_train, y_test, pred_test):
    """Calibrated prediction band.

    Residual quantiles are taken from the *out-of-fold* predictions of the
    training set (log space) and applied multiplicatively to the test
    predictions, so the band keeps its nominal coverage without a second
    model.
    """
    res = np.log1p(oof_train) - np.log1p(y_train)
    bands = {}
    for nominal in (0.80, 0.90):
        a = (1 - nominal) / 2
        q_lo, q_hi = np.quantile(res, [a, 1 - a])
        lo = np.expm1(np.log1p(pred_test) + q_lo)
        hi = np.expm1(np.log1p(pred_test) + q_hi)
        cov = float(np.mean((y_test >= lo) & (y_test <= hi)))
        bands[nominal] = dict(lo=np.clip(lo, 0, None),
                              hi=np.clip(hi, 0, None),
                              cov=cov,
                              width=float(np.mean(hi - lo)),
                              f_lo=float(np.exp(q_lo)), f_hi=float(np.exp(q_hi)))

    tbl = pd.DataFrame([
        {"nominal_coverage": k,
         "empirical_coverage": v["cov"],
         "mean_interval_width": v["width"],
         "low_multiplier": v["f_lo"],
         "high_multiplier": v["f_hi"]}
        for k, v in bands.items()])
    tbl.round(4).to_csv(os.path.join(MODEL_DIR, "interval_coverage.csv"),
                        index=False)

    order = np.argsort(np.log1p(y_test))
    fig, ax = plt.subplots(figsize=(10, 4.4))
    xs = np.arange(len(order))
    b80, b90 = bands[0.80], bands[0.90]
    ax.fill_between(xs, b90["lo"][order], b90["hi"][order], color="#bee3f8",
                    alpha=0.55, label=f"90% band (cov={b90['cov']:.1%})")
    ax.fill_between(xs, b80["lo"][order], b80["hi"][order], color="#90cdf4",
                    alpha=0.75, label=f"80% band (cov={b80['cov']:.1%})")
    ax.plot(xs, y_test[order], color=C_MAIN, lw=1, label="actual")
    ax.set_yscale("log")
    ax.set_xlabel("holdout samples sorted by actual length")
    ax.set_ylabel("tokens"); ax.legend()
    ax.set_title("calibrated prediction intervals (OOF residual quantiles)")
    save(fig, "10_prediction_interval.png")
    return bands[0.80]["cov"], bands[0.80]["width"]


def fig_learning_curve(pipe, X, y, name):
    sizes, tr, te = learning_curve(
        pipe, X, y, train_sizes=np.linspace(0.15, 1.0, 6), cv=3,
        scoring="neg_mean_absolute_error", n_jobs=-1, random_state=RNG)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(sizes, -tr.mean(1), "o-", color=C_MAIN, label="train MAE")
    ax.fill_between(sizes, -tr.mean(1) - tr.std(1), -tr.mean(1) + tr.std(1),
                    color=C_MAIN, alpha=0.15)
    ax.plot(sizes, -te.mean(1), "o-", color=C_ACC, label="cv MAE")
    ax.fill_between(sizes, -te.mean(1) - te.std(1), -te.mean(1) + te.std(1),
                    color=C_ACC, alpha=0.15)
    ax.set_xlabel("training rows"); ax.set_ylabel("MAE (tokens)")
    ax.set_title(f"learning curve - {name}"); ax.legend()
    save(fig, "11_learning_curve.png")
    return pd.DataFrame({"train_size": sizes, "train_mae": -tr.mean(1),
                         "cv_mae": -te.mean(1)})


# --------------------------------------------------------------------------- #
def main():
    print("== 1. loading & cleaning ==")
    raw = dataio.load()
    df, funnel = build_dataset()
    print(funnel.to_string(index=False))
    funnel.to_csv(os.path.join(MODEL_DIR, "cleaning_funnel.csv"), index=False)
    print(f"final n={len(df)}  mean={df.y.mean():.0f}  median={df.y.median():.0f}")

    X = df[CAT_COLS + NUM_COLS].copy()
    y = df["y"].astype(float).values
    assert not X.isna().any().any(), X.isna().sum()[X.isna().any()].to_dict()

    fig_cleaning(raw, df, funnel)

    idx_tr, idx_te = train_test_split(np.arange(len(X)), test_size=0.2,
                                      random_state=RNG)
    X_train, X_test = X.iloc[idx_tr], X.iloc[idx_te]
    y_train, y_test = y[idx_tr], y[idx_te]

    print("\n== 2. PCA(95%) ==")
    diag = Pipeline([("pre", make_preprocessor()),
                     ("pca", PCA(n_components=0.95, svd_solver="full",
                                 random_state=RNG))])
    diag.fit(X_train)
    pca_df = fig_pca_variance(diag)
    pca_df.round(5).to_csv(os.path.join(MODEL_DIR, "pca_variance.csv"), index=False)
    Z = diag.transform(X_test)
    print(f"encoded features={diag.named_steps['pca'].n_features_in_} -> "
          f"{Z.shape[1]} PCs ({pca_df.cumulative.iloc[-1]:.4f} of variance)")
    fig_pca_scatter(Z, X_test.assign(y=y_test), diag)
    fig_pca_loadings(diag)

    print("\n== 3. cross-validation ==")
    models = build_models()
    cv, oof = cross_validate_models(X, y, models)
    cv.round(4).to_csv(os.path.join(MODEL_DIR, "cv_metrics.csv"))
    print(cv.round(3).to_string())
    fig_cv_metrics(cv)

    best_name = cv["MAE"].idxmin()
    best = models[best_name]
    print(f"\nbest by CV MAE: {best_name}")

    print("\n== 4. holdout evaluation ==")
    best.fit(X_train, y_train)
    pred = np.clip(best.predict(X_test), 0, None)
    hold = pd.DataFrame([{**metrics(y_test, pred), "model": best_name}])
    hold.round(4).to_csv(os.path.join(MODEL_DIR, "test_metrics.csv"), index=False)
    print(hold.round(3).to_string(index=False))

    fig_pred_vs_actual(y_test, pred, best_name)
    fig_residuals(y_test, pred)
    imp = fig_importance(best, X_test, y_test)
    err = fig_error_by_task(X_test, y_test, pred)
    cov, width = fig_quantile_band(y_train, oof[best_name][idx_tr], y_test, pred)
    lc = fig_learning_curve(best, X, y, best_name)
    lc.round(2).to_csv(os.path.join(MODEL_DIR, "learning_curve.csv"), index=False)

    # ---- report -----------------------------------------------------------
    pca_meta = diag.named_steps["pca"]
    cov_tbl = cv.round(3).to_markdown()
    hold_tbl = hold.round(3).to_markdown(index=False)
    unc, has_uncapped_data = load_uncapped()
    censor_drops = funnel.loc[
        funnel["step"].str.contains("censored", regex=False), "dropped"]
    still_censored = int(censor_drops.iloc[0])
    thinking_values = set(df["thinking"].dropna().unique())
    thinking_note = (
        "本轮数据统一使用 thinking=on，无法从该数据估计 on/off 配置差异。"
        if len(thinking_values) < 2 else
        "按 thinking 分组的指标见 `metrics_per_thinking.csv`。"
    )
    lines = [
        "# 输出长度预测模型：数据清洗 / PCA 降维 / 回归 / 可视化", "",
        f"自动生成自 `tools/model_length.py`（随机种子 {RNG}）。", "",
        "## 1. 目标与数据清洗", "",
        "- 预测目标：每条 Agent 任务所有请求的 **累计 `total_tokens - prompt_tokens`**"
        "（包含 thinking token）；建模时取 `log1p`，指标换算回原始 token 尺度。",
        (f"- 截断处理：主实验中 {int(raw['truncated'].sum())} 条任务有请求命中"
         f"`max_tokens`，使用 {len(unc)} 条逐级提高输出上限的重跑结果修正；"
         f"最高上限后仍被截断的 {still_censored} 条直接剔除。"
         if has_uncapped_data else
         f"- 截断处理：主实验中 {int(raw['truncated'].sum())} 条任务有请求命中"
         f"`max_tokens`；没有匹配的 uncapped 重跑数据，故排除这 "
         f"{still_censored} 条截断样本，只用未截断观测训练。"),
        "- `max_tokens` **不作为特征**（它是机械上限，不是内容驱动因素），"
        "避免模型学到“输出=上限”的捷径。", "",
        funnel.to_markdown(index=False), "",
        f"清洗后样本量 **n = {len(df)}**，均值 {df.y.mean():.0f}、"
        f"中位数 {df.y.median():.0f} token。", "",
        "### 特征", "",
        f"- 类别特征（one-hot，{len(CAT_COLS)} 列）：`{'`, `'.join(CAT_COLS)}`",
        f"- 数值特征（标准化，{len(NUM_COLS)} 列）：输入规模、"
        "实测 `prompt_tokens`、中英比例、代码块/表格/编号列表标志、数字密度、"
        "换行密度、词重复率、temperature / top_p / presence_penalty / fewshot_k 等。",
        "- 排除：`latency`、`wall_s`、`response_text`、`finish_reason` 等"
        "事后或标签相关字段（防泄漏）。", "",
        "## 2. PCA 降维", "",
        f"- 编码后共 **{pca_meta.n_features_in_}** 维，"
        f"保留 **95%** 方差需要 **{pca_meta.n_components_}** 个主成分"
        f"（压缩到 {pca_meta.n_components_ / pca_meta.n_features_in_:.0%}）。",
        "- 由于 one-hot 特征方差低、信息分散，PCA 对本数据的压缩率有限，"
        "主成分的主要方向见 `04_pca_loadings.png`。", "",
        "## 3. 交叉验证结果（5 折，OOF，原始 token 尺度）", "",
        cov_tbl, "",
        "## 4. 留出集（20%）", "",
        hold_tbl, "",
        f"- 80% 分位区间实际覆盖率 **{cov:.1%}**，平均宽度 **{width:.0f}** token。",
        "",
        f"## 5. Top 15 置换重要度（{best_name}，留出集）", "",
        imp.head(15).round(3).to_markdown(index=False), "",
        "## 6. 分任务误差", "",
        err.round(2).to_markdown(), "",
        "## 7. 图表", "",
        "| 文件 | 内容 |", "|---|---|",
        "| `01_cleaning.png` | 原始/去截断后目标分布、清洗漏斗、截断效应 |",
        "| `02_pca_variance.png` | 各主成分解释方差与累计曲线（95% 线） |",
        "| `03_pca_scatter.png` | PC1-PC2 散点，按输出长度 / thinking 着色 |",
        "| `04_pca_loadings.png` | PC1、PC2 的原始特征载荷 |",
        f"| `05_cv_metrics.png` | {len(models)} 个模型的 CV MAE / R²(log) / Spearman |",
        "| `06_pred_vs_actual.png` | 留出集预测 vs 实际（log 与原始尺度） |",
        "| `07_residuals.png` | 残差分布与分箱漂移 |",
        "| `08_permutation_importance.png` | 原始列置换重要度 |",
        "| `09_error_by_task.png` | 各任务类型 MAE / 相对误差 |",
        "| `10_prediction_interval.png` | 经 OOF 残差校准的 80% / 90% 预测区间 |",
        "| `11_learning_curve.png` | 学习曲线（是否缺数据） |",
        "",
        "## 8. 结论", "",
        f"- 最佳模型 **{best_name}** 在留出集上 "
        f"MAE ≈ {hold.MAE.iloc[0]:.0f} token（中位 {hold.MedAE.iloc[0]:.0f}）、"
        f"log 空间 R² = {hold.R2_log.iloc[0]:.3f}、Spearman = "
        f"{hold.Spearman.iloc[0]:.3f}。",
        f"- {thinking_note}",
        "- 任务类型、输入内容特征与生成设置的相对贡献见本次交叉验证和置换重要度结果。",
        "- PCA 95% 在本数据上并未显著提升精度（见 Ridge PCA vs no-PCA），"
        "它的价值在于可解释的二维投影；若只追求精度，直接使用原始特征更好。",
        "- 若目标是「可用的长度预算」，建议采用**分位数/区间输出**；"
        "由于本轮全部为 thinking=on，无法比较按 thinking 开关分组建模。",
        "",
        "数据文件：`reports/model/*.csv`；图表：`reports/figs_model/`。",
    ]
    path = os.path.join(OUT, "model_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n-> {path}")
    print(f"-> {MODEL_DIR}/*.csv, {FIGS}/*.png")


if __name__ == "__main__":
    main()
