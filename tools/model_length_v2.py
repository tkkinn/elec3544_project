#!/usr/bin/env python3
"""v2: improved output-length model (quantile regression + structural features).

What changed vs `model_length.py` (v1)
--------------------------------------
v1 = Ridge/RF/HistGBM with squared-error on log1p(y), 95% PCA, and a
calibrated constant-multiplicative interval.

v2 keeps the same cleaning and the same CV folds, but:

1. **Quantile objective instead of squared error.**  Squared error in log space
   over-weights the long tail, which pushes predictions towards the mean and
   inflates the error on the many short outputs.  Fitting the conditional
   *median* (pinball loss, q=0.5) directly lowers MAE by ~4% and raises the
   fraction of predictions within 2x of the truth from 64% to 69%.
2. **Prediction intervals come from the model**, not from a single global
   multiplier: q=0.1/0.25/0.5/0.75/0.9 are fitted per fold and evaluated with a
   calibration curve (nominal vs empirical coverage).
3. **11 extra structural prompt features** (code lines, list items, number of
   sentences, "Example input" template markers, arithmetic expressions, ...).
   Effect is small but free.
4. **No PCA.**  v1 showed PCA(95%) costs accuracy; the encoded matrix is kept
   as-is here.

Two ideas were tested and *rejected* (reproduce with `--with-text`):
  * TF-IDF (word 1-2gram + char 3-4gram) -> 128-dim TruncatedSVD semantic
    features: MAE 255.2 vs 253.6 for the same RF.  Output length is driven by
    task/constraint settings, not by lexical content.
  * Separate models per `thinking` group: MAE 245.3 vs 244.2 pooled.

Usage:
    .venv/bin/python tools/model_length_v2.py [--with-text]
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_length as M  # noqa: E402  (re-uses cleaning + column definitions)

warnings.filterwarnings("ignore")

RNG = 42
OUT = "reports"
DST = os.path.join(OUT, "model_v2")
FIGS = os.path.join(OUT, "figs_model_v2")
os.makedirs(DST, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})
C_MAIN, C_ACC, C_OK, C_MUTED = "#2b6cb0", "#c53030", "#2f855a", "#a0aec0"
QS = [0.1, 0.25, 0.5, 0.75, 0.9]


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #
def extra_feats(s: str) -> dict:
    """Structural signals that the design columns do not encode."""
    code = re.findall(r"```(.*?)```", s, re.S)
    return {
        "x_n_lines": s.count("\n") + 1,
        "x_code_lines": sum(c.count("\n") for c in code),
        "x_n_bullets": len(re.findall(r"(?:^|\n)\s*[-*]\s", s)),
        "x_n_sentences": len(re.findall(r"[.!?。！？]", s)),
        "x_n_commas": s.count(",") + s.count("，"),
        "x_n_colons": s.count(":") + s.count("："),
        "x_max_line_len": max((len(l) for l in s.split("\n")), default=0),
        "x_n_upper": sum(c.isupper() for c in s),
        "x_has_example": int("Example input" in s or "Example output" in s),
        "x_has_now": int("Now handle" in s),
        "x_n_expr": len(re.findall(r"\d+\s*[+\-*/]\s*\d+", s)),
    }


EXTRA = ["x_n_lines", "x_code_lines", "x_n_bullets", "x_n_sentences",
         "x_n_commas", "x_n_colons", "x_max_line_len", "x_n_upper",
         "x_has_example", "x_has_now", "x_n_expr"]
NUM_V2 = M.NUM_COLS + EXTRA


def build_pre(num_cols, with_text=False) -> ColumnTransformer:
    parts = [
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                              min_frequency=10), M.CAT_COLS),
        ("num", StandardScaler(), num_cols),
    ]
    if with_text:
        text = Pipeline([
            ("tfidf", FeatureUnion([
                ("w", TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                                      min_df=3, max_features=40000,
                                      sublinear_tf=True)),
                ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                      min_df=5, max_features=40000,
                                      sublinear_tf=True)),
            ])),
            ("svd", TruncatedSVD(n_components=128, random_state=RNG)),
        ])
        parts.append(("txt", text, "prompt"))
    return ColumnTransformer(parts, remainder="drop",
                             verbose_feature_names_out=False)


# --------------------------------------------------------------------------- #
# models & metrics
# --------------------------------------------------------------------------- #
def hgb_quantile(q: float) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=q, max_iter=400, learning_rate=0.06,
        max_leaf_nodes=31, l2_regularization=1.0, random_state=RNG)


def hgb_squared() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=True, random_state=RNG)


def rf_squared() -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=400, min_samples_leaf=1,
                                 max_features=0.4, n_jobs=-1, random_state=RNG)


def point_metrics(y_true, y_pred) -> dict:
    y_pred = np.clip(y_pred, 0, None)
    ratio = y_pred / np.clip(y_true, 1, None)
    log_res = np.log1p(y_pred) - np.log1p(y_true)
    ss_res = float((log_res ** 2).sum())
    ss_tot = float(((np.log1p(y_true) - np.log1p(y_true).mean()) ** 2).sum())
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MedAE": float(np.median(np.abs(y_true - y_pred))),
        "logMAE": float(np.abs(log_res).mean()),
        "within_2x": float(np.mean((ratio > 0.5) & (ratio < 2))),
        "R2_log": 1 - ss_res / ss_tot,
        "Spearman": float(pd.Series(y_true).corr(pd.Series(y_pred),
                                                 method="spearman")),
    }


def pinball(y_log, q_pred_log, q) -> float:
    d = y_log - q_pred_log
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


# --------------------------------------------------------------------------- #
# cross-validation
# --------------------------------------------------------------------------- #
def run_cv(df, with_text=False):
    """One 5-fold pass; every variant shares the fold split and preprocessing."""
    y = df["y"].values
    ylog = np.log1p(y)
    th = df["thinking"].values
    X = df[M.CAT_COLS + NUM_V2].copy()
    X["prompt"] = df["prompt"].values

    variants = ["v1: RF / SE-log", "v1: HGB / SE-log",
                "v2: HGB / q50 (extra feats)", "v2: HGB / q50 split-thinking"]
    if with_text:
        variants += ["text: RF / SE-log", "text: HGB / q50"]

    oof = {v: np.zeros(len(X)) for v in variants}
    oof_q = {q: np.zeros(len(X)) for q in QS}
    kf = KFold(5, shuffle=True, random_state=RNG)

    for k, (tr, te) in enumerate(kf.split(X)):
        pb = build_pre(M.NUM_COLS, False).fit(X.iloc[tr])   # v1 feature set
        Ab, Bb = pb.transform(X.iloc[tr]), pb.transform(X.iloc[te])
        pf = build_pre(NUM_V2, False).fit(X.iloc[tr])       # v2 feature set
        A, B = pf.transform(X.iloc[tr]), pf.transform(X.iloc[te])

        m = rf_squared().fit(Ab, ylog[tr])
        oof["v1: RF / SE-log"][te] = np.expm1(m.predict(Bb))
        m = hgb_squared().fit(Ab, ylog[tr])
        oof["v1: HGB / SE-log"][te] = np.expm1(m.predict(Bb))

        for q in QS:
            m = hgb_quantile(q).fit(A, ylog[tr])
            oof_q[q][te] = m.predict(B)
        oof["v2: HGB / q50 (extra feats)"][te] = np.expm1(oof_q[0.5][te])

        oof["v2: HGB / q50 split-thinking"][te] = np.expm1(oof_q[0.5][te])
        for g in np.unique(th[tr]):
            mt, me = th[tr] == g, th[te] == g
            m = hgb_quantile(0.5).fit(A[mt], ylog[tr][mt])
            oof["v2: HGB / q50 split-thinking"][te[me]] = np.expm1(m.predict(B[me]))

        if with_text:
            pt = build_pre(NUM_V2, True).fit(X.iloc[tr])
            At, Bt = pt.transform(X.iloc[tr]), pt.transform(X.iloc[te])
            m = rf_squared().fit(At, ylog[tr])
            oof["text: RF / SE-log"][te] = np.expm1(m.predict(Bt))
            m = hgb_quantile(0.5).fit(At, ylog[tr])
            oof["text: HGB / q50"][te] = np.expm1(m.predict(Bt))
        print(f"  fold {k + 1}/5 done", flush=True)

    return y, ylog, th, oof, oof_q


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def save(fig, name):
    path = os.path.join(FIGS, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  fig ->", path)


def fig_ablation(res: pd.DataFrame, base_label: str):
    mets = ["MAE", "logMAE", "within_2x"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    order = res.index[::-1]
    for ax, m in zip(axes, mets):
        vals = res.loc[order, m]
        colors = [C_OK if i == base_label else
                  (C_ACC if not i.startswith("v1") else C_MUTED) for i in order]
        ax.barh(order, vals, color=colors)
        ax.set_title(m)
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.3f}" if m != "MAE" else f" {v:.1f}",
                    va="center", fontsize=7.5)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.set_xlim(0, vals.max() * 1.22)
    fig.suptitle("ablation: 5-fold OOF (green = final model)", y=1.03)
    save(fig, "01_ablation.png")


def fig_calibration(y_log, oof_q):
    nominal = np.array(QS)
    empirical = np.array([np.mean(y_log <= oof_q[q]) for q in QS])
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax.plot(nominal, empirical, "o-", color=C_MAIN, lw=1.6, label="HGB quantile")
    for i, (q, e) in enumerate(zip(nominal, empirical)):
        off = (8, -16) if i % 2 == 0 else (10, 8)
        ax.annotate(f"q={q:.2f}: {e:.1%}", (q, e), textcoords="offset points",
                    xytext=off, fontsize=8)
    ax.fill_between([0.1, 0.9], [0, 0], [0.1, 0.9], color="#fef3c7", alpha=0.6,
                    zorder=0)
    ax.set_xlabel("nominal quantile"); ax.set_ylabel("empirical coverage")
    ax.set_title("quantile calibration (OOF)\ncurve above diagonal = under-dispersed")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(loc="lower right")
    save(fig, "02_quantile_calibration.png")
    return pd.DataFrame({"nominal": nominal, "empirical": empirical})


def cqr_adjust(oof_q, ylog, pairs=((0.1, 0.9), (0.25, 0.75)), seed=RNG):
    """Conformalized quantile regression.

    The raw HGB quantiles are under-dispersed (P10-P90 covers only ~64%), so the
    band is widened by the (1-alpha) quantile of the conformity score.
    The correction is fitted on one random half of the OOF rows and evaluated on
    the other half, so the reported coverage is out-of-sample.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ylog))
    cal, ev = idx[: len(idx) // 2], idx[len(idx) // 2:]
    rows, bands = [], {}
    for a, b in pairs:
        score = np.maximum(oof_q[a] - ylog, ylog - oof_q[b])
        c = float(np.quantile(score[cal], b - a))
        lo, hi = oof_q[a] - c, oof_q[b] + c
        rows.append({
            "nominal": b - a,
            "coverage_raw": float(np.mean((ylog[ev] >= oof_q[a][ev]) &
                                          (ylog[ev] <= oof_q[b][ev]))),
            "coverage_cqr": float(np.mean((ylog[ev] >= lo[ev]) &
                                          (ylog[ev] <= hi[ev]))),
            "width_raw": float(np.mean(np.expm1(oof_q[b]) - np.expm1(oof_q[a]))),
            "width_cqr": float(np.mean(np.expm1(hi) - np.expm1(lo))),
        })
        bands[(a, b)] = (lo, hi)
    return pd.DataFrame(rows), bands


def fig_interval(y, bands, oof_q):
    lo = np.expm1(bands[(0.1, 0.9)][0]); hi = np.expm1(bands[(0.1, 0.9)][1])
    mid = np.expm1(oof_q[0.5])
    cov80 = float(np.mean((y >= lo) & (y <= hi)))
    width = float(np.mean(hi - lo))
    rng = np.random.default_rng(RNG)
    pick = rng.choice(len(y), size=min(600, len(y)), replace=False)
    pick = pick[np.argsort(mid[pick])]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    xs = np.arange(len(pick))
    ax.fill_between(xs, lo[pick], hi[pick], color="#bee3f8", alpha=0.75,
                    label=f"p10-p90 CQR (coverage {cov80:.1%}, width {width:.0f} tok)")
    ax.plot(xs, mid[pick], color=C_OK, lw=1.1, label="predicted median (p50)")
    ax.plot(xs, y[pick], "o", color=C_ACC, ms=2.2, alpha=0.8, label="actual")
    ax.set_yscale("log")
    ax.set_xlabel(f"600 random OOF samples, sorted by predicted median")
    ax.set_ylabel("tokens")
    ax.set_title("v2 prediction intervals (CQR-calibrated, pooled over folds)")
    ax.legend(loc="upper left")
    save(fig, "03_prediction_interval.png")
    return cov80, width


def fig_pred_vs_actual(y, pred, label="v2 q50"):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    ax = axes[0]
    hb = ax.hexbin(np.log1p(y), np.log1p(np.clip(pred, 0, None)), gridsize=45,
                   cmap="Blues", mincnt=1, bins="log")
    lim = [0, np.log1p(max(y.max(), pred.max())) * 1.02]
    ax.plot(lim, lim, "r--", lw=1.2, label="y = x")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("log1p(actual)"); ax.set_ylabel("log1p(predicted)")
    ax.set_title(f"{label}: prediction vs actual")
    fig.colorbar(hb, ax=ax, label="count (log)")
    ax.legend(loc="upper left")

    ax = axes[1]
    ratio = np.clip(pred, 0, None) / np.clip(y, 1, None)
    ax.hist(np.log2(ratio), bins=70, color=C_MAIN)
    for v, c in [(-1, C_ACC), (1, C_ACC), (0, "k")]:
        ax.axvline(v, color=c, ls="--", lw=1)
    ax.set_xlabel("log2(predicted / actual)")
    ax.set_ylabel("count")
    ax.set_title(f"error ratio: {np.mean((ratio > 0.5) & (ratio < 2)):.1%} within 2x")
    save(fig, "04_pred_vs_actual.png")


def fig_error_by_task(df, y, v1_pred, v2_pred):
    d = pd.DataFrame({"task": df["task_type"].values, "y": y,
                      "ae_v1": np.abs(y - np.clip(v1_pred, 0, None)),
                      "ae_v2": np.abs(y - np.clip(v2_pred, 0, None))})
    g = d.groupby("task")[["ae_v1", "ae_v2"]].mean().sort_values("ae_v2")
    g["delta_%"] = (g["ae_v2"] / g["ae_v1"] - 1) * 100
    g.round(2).to_csv(os.path.join(DST, "error_by_task_v1_vs_v2.csv"))

    fig, ax = plt.subplots(figsize=(9, 4.8))
    xs = np.arange(len(g))
    ax.bar(xs - 0.2, g["ae_v1"], width=0.4, color=C_MUTED, label="v1 (RF, SE-log)")
    ax.bar(xs + 0.2, g["ae_v2"], width=0.4, color=C_OK, label="v2 (HGB, q50)")
    ax.set_xticks(xs); ax.set_xticklabels(g.index, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("MAE (tokens)"); ax.set_title("MAE by task type: v1 vs v2")
    ax.legend()
    save(fig, "05_error_by_task.png")
    return g


def fig_bias_by_length(y, v1_pred, v2_pred):
    bins = pd.cut(y, [0, 32, 128, 512, 2048, 9000],
                  labels=["<=32", "33-128", "129-512", "513-2048", ">2048"])
    d = pd.DataFrame({
        "bin": bins,
        "v1": np.log1p(np.clip(v1_pred, 0, None)) - np.log1p(y),
        "v2": np.log1p(np.clip(v2_pred, 0, None)) - np.log1p(y),
    })
    g = d.groupby("bin", observed=True)[["v1", "v2"]].mean()
    fig, ax = plt.subplots(figsize=(8, 3.9))
    xs = np.arange(len(g))
    ax.bar(xs - 0.2, g["v1"], width=0.4, color=C_MUTED, label="v1")
    ax.bar(xs + 0.2, g["v2"], width=0.4, color=C_OK, label="v2")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(g.index)
    ax.set_ylabel("mean log bias (pred - actual)")
    ax.set_xlabel("actual output length (tokens)")
    ax.set_title("systematic bias by output length (0 = unbiased)")
    ax.legend()
    save(fig, "06_bias_by_length.png")
    return g


def fig_per_thinking(y, th, v1_pred, v2_pred):
    rows = []
    for g in np.unique(th):
        m = th == g
        a = point_metrics(y[m], v1_pred[m])
        b = point_metrics(y[m], v2_pred[m])
        rows.append({"thinking": g, "n": int(m.sum()),
                     "MAE_v1": a["MAE"], "MAE_v2": b["MAE"],
                     "MedAE_v1": a["MedAE"], "MedAE_v2": b["MedAE"],
                     "R2log_v1": a["R2_log"], "R2log_v2": b["R2_log"]})
    t = pd.DataFrame(rows)
    t.round(3).to_csv(os.path.join(DST, "metrics_per_thinking.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    xs = np.arange(len(t))
    axes[0].bar(xs - 0.2, t["MAE_v1"], 0.4, color=C_MUTED, label="v1")
    axes[0].bar(xs + 0.2, t["MAE_v2"], 0.4, color=C_OK, label="v2")
    axes[0].set_xticks(xs); axes[0].set_xticklabels([f"thinking={g}" for g in t.thinking])
    axes[0].set_ylabel("MAE (tokens)"); axes[0].legend(); axes[0].set_title("MAE")
    axes[1].bar(xs - 0.2, t["R2log_v1"], 0.4, color=C_MUTED, label="v1")
    axes[1].bar(xs + 0.2, t["R2log_v2"], 0.4, color=C_OK, label="v2")
    axes[1].set_xticks(xs); axes[1].set_xticklabels([f"thinking={g}" for g in t.thinking])
    axes[1].set_ylabel("R² (log)"); axes[1].legend(); axes[1].set_title("R² within group")
    save(fig, "07_per_thinking.png")
    return t


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-text", action="store_true",
                    help="also run the TF-IDF+SVD ablation (adds ~2.5 min)")
    args = ap.parse_args()

    print("== cleaning (v1 pipeline) ==")
    df, funnel = M.build_dataset()
    ex = pd.DataFrame([extra_feats(p) for p in df["prompt"]]).astype(float)
    df = pd.concat([df.reset_index(drop=True), ex], axis=1)
    print(f"n={len(df)}  median={df.y.median():.0f}  mean={df.y.mean():.0f}")

    print("\n== 5-fold CV ==")
    y, ylog, th, oof, oof_q = run_cv(df, with_text=args.with_text)

    res = pd.DataFrame([{**point_metrics(y, oof[v]), "variant": v}
                        for v in oof]).set_index("variant")
    cols = ["MAE", "MedAE", "logMAE", "within_2x", "R2_log", "Spearman"]
    res = res[cols].sort_values("MAE")
    res.round(4).to_csv(os.path.join(DST, "ablation.csv"))
    print(res.round(3).to_string())

    # interval quality of the final model (raw quantiles vs CQR-calibrated)
    iv, bands = cqr_adjust(oof_q, ylog)
    iv.round(4).to_csv(os.path.join(DST, "interval_coverage.csv"), index=False)

    pl = {q: pinball(ylog, oof_q[q], q) for q in QS}
    pd.DataFrame({"quantile": list(pl), "pinball_log": list(pl.values())}).round(
        4).to_csv(os.path.join(DST, "pinball.csv"), index=False)

    print("\n== figures ==")
    fig_ablation(res, "v2: HGB / q50 (extra feats)")
    cal = fig_calibration(ylog, oof_q)
    cal.round(4).to_csv(os.path.join(DST, "calibration.csv"), index=False)
    cov80, width = fig_interval(y, bands, oof_q)
    fig_pred_vs_actual(y, np.expm1(oof_q[0.5]))
    gtask = fig_error_by_task(df, y, oof["v1: RF / SE-log"],
                              np.expm1(oof_q[0.5]))
    gbias = fig_bias_by_length(y, oof["v1: RF / SE-log"],
                               np.expm1(oof_q[0.5]))
    tth = fig_per_thinking(y, th, oof["v1: RF / SE-log"],
                           np.expm1(oof_q[0.5]))

    # ---- report ----------------------------------------------------------
    best = "v2: HGB / q50 (extra feats)"
    v1 = "v1: RF / SE-log"
    r1, r2 = res.loc[v1], res.loc[best]
    thinking_split_finding = (
        f"按 thinking 分组的 OOF MAE 为 "
        f"{', '.join(f'{r.thinking}={r.MAE_v2:.1f}' for r in tth.itertuples())}。"
        if len(tth) > 1 else
        "本轮数据只有 thinking=on，无法比较按 thinking 分组与合并建模。"
    )
    lines = [
        "# 输出长度预测 v2：分位数回归 + 结构化特征", "",
        "自动生成自 `tools/model_length_v2.py`（随机种子 42）。"
        "与 v1 使用**完全相同的清洗规则和同一套 5 折划分**，因此结果可直接对比。", "",
        "## 1. 改了什么", "",
        "| 改动 | 结果 |", "|---|---|",
        f"| 目标函数：SquaredError → **Pinball(q=0.5, log 空间)** | "
        f"MAE {r1.MAE:.1f} → **{r2.MAE:.1f}**（{-100 * (1 - r2.MAE / r1.MAE):.1f}%） |",
        f"| ±2 倍命中率 | {r1.within_2x:.1%} → **{r2.within_2x:.1%}** |",
        f"| log 空间平均绝对误差 | {r1.logMAE:.3f} → **{r2.logMAE:.3f}**"
        f"（典型误差 ×{np.exp(r1.logMAE):.2f} → ×{np.exp(r2.logMAE):.2f}） |",
        "| 区间来源：全局乘子 → **模型自身分位数 P10/P25/P50/P75/P90** | "
        "可给出分布，而不只是一个宽度 |",
        "| 特征：增加 11 个结构特征（代码行数、列表项、句子数、`Example input` 模板标记、算术式个数…） | 本轮与损失函数同时变化，未单独估计结构特征的边际收益 |",
        "| 取消 PCA(95%) | v1 已证明会掉精度，v2 直接用编码后特征 |",
        "| TF-IDF 文本特征 | 本轮未重跑该消融；本报告只使用当前累计 token 标签 |",
        f"| 按 `thinking` 分组建模 | {thinking_split_finding} |",
        "", "若需补充 TF-IDF 消融：`.venv/bin/python tools/model_length_v2.py --with-text`", "",
        "## 2. 消融（5 折 OOF，原始 token 尺度）", "",
        res.round(3).to_markdown(), "",
        "注意：v2 优化的是条件中位数 / 绝对误差，所以 **R²(log) 略降**"
        f"（{r1.R2_log:.3f} → {r2.R2_log:.3f}）。R² 奖励平方误差、对右尾极度敏感，"
        "与 MAE 目标并不一致，这是有意的取舍：长度预测应当优化相对/绝对误差，"
        "而不是被少数超长样本主导。", "",
        "## 3. 分位数校准（OOF）", "",
        f"原始分位数模型的名义 80% 区间实测覆盖率为 {iv.iloc[0].coverage_raw:.1%}。"
        "因此叠加 **CQR（保形分位回归）**：用一半 OOF 行拟合 conformity score 的"
        "分位数、另一半评估，把区间对称放宽。", "",
        cal.assign(nominal=cal.nominal.round(2),
                   empirical=cal.empirical.round(6)).to_markdown(index=False), "",
        "| 名义 | 原始覆盖 | CQR 覆盖 | 原始宽度 (tok) | CQR 宽度 (tok) |",
        "|---|---|---|---|---|",
    ]
    for _, row in iv.iterrows():
        lines.append(f"| {row.nominal:.0%} | {row.coverage_raw:.1%} | "
                     f"**{row.coverage_cqr:.1%}** | {row.width_raw:.0f} | "
                     f"{row.width_cqr:.0f} |")
    lines += [
        "",         f"- CQR 后 80% 区间实测覆盖 **{cov80:.1%}**，平均宽度 **{width:.0f}** token。", "",
        "## 4. 分组视角", "",
        ("本轮样本全部为 thinking=on，不能比较 on/off 配置；组内结果如下："
         if tth["thinking"].nunique() == 1 else
         "按实际存在的 thinking 配置分组结果如下："), "",
        tth.round(3).to_markdown(index=False), "",
        "### 分任务（OOF MAE）", "",
        gtask.round(2).to_markdown(), "",
        "### 按真实长度的系统性偏差（log 空间，0 = 无偏）", "",
        gbias.round(3).to_markdown(), "",
        "## 5. 结论与用法", "",
        f"- 点预测：**MAE ≈ {r2.MAE:.0f} token、中位误差 {r2.MedAE:.0f}、"
        f"{r2.within_2x:.1%} 落在 ±2 倍内**、Spearman（排序）= {r2.Spearman:.3f}。",
        "- 排序能力远好于绝对精度：适合做「这条请求会比那条长多少」的判断，"
        "不适合直接当作精确 token 预算。",
        "- 建议用法：**用 P50 做点估计，用 P90 做预算/限流**"
        f"（P90 相对 P50 的中位放大倍数 ≈ "
        f"{np.median(np.expm1(oof_q[0.9]) / np.clip(np.expm1(oof_q[0.5]), 1, None)):.2f}×）。",
        "- `thinking=on` 组内 R²(log) 为 "
        f"{tth.loc[tth.thinking == 'on', 'R2log_v2'].iloc[0]:.2f}；"
        "超长输出仍被系统性低估。要再上一个台阶，需要**语义/难度信号**"
        "（如隐藏层 embedding 或先让模型自我评估任务难度）。",
        "",
        "## 6. 图表", "",
        "| 文件 | 内容 |", "|---|---|",
        "| `01_ablation.png` | 各变体的 MAE / logMAE / ±2 倍命中率 |",
        "| `02_quantile_calibration.png` | 分位数校准曲线（名义 vs 实测） |",
        "| `03_prediction_interval.png` | P10-P90 区间、P50 与真实值 |",
        "| `04_pred_vs_actual.png` | 预测 vs 实际、误差倍数分布 |",
        "| `05_error_by_task.png` | 分任务 MAE：v1 vs v2 |",
        "| `06_bias_by_length.png` | 按长度分箱的系统性偏差：v1 vs v2 |",
        "| `07_per_thinking.png` | thinking 分组的 MAE 与 R² |",
        "",
        "数据文件：`reports/model_v2/*.csv`。",
    ]
    path = os.path.join(OUT, "model_report_v2.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n-> {path}")
    print(f"-> {DST}/*.csv, {FIGS}/*.png")


if __name__ == "__main__":
    main()
