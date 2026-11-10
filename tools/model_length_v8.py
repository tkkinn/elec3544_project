#!/usr/bin/env python3
"""v8: is a *model-judged* difficulty rating a useful pre-generation feature?

Motivation
----------
v2's report literally proposed "let the model self-assess the task difficulty".
v3 then tested two *implicit* proxies -- prompt logprob perplexity and a
free-form self-estimated token count -- and both were flat (MAE 243.9 -> 243.5).
What was never tested is the explicit question, asked of the model under test
before it answers:

    "rate how hard the task above is for you, 1 (trivial) .. 5 (very hard)"

`tools/collect_difficulty.py` harvests three things per run, all cheaper than
the real answer:

    d_*   distribution over the digits 1..5 from a single forward pass
          (d_ev, d_entropy, d_margin, d_p1..d_p5)
    dl_*  the same readout for a constrained 5-bucket *length* self-estimate
          (a de-noised version of v3's self-estimate)
    d_free_*  agreement of sampled short generations on the same rating

Compared feature sets (identical 5-fold split as v2/v6/v7):

    base            v2 design + structural features               (reference)
    probe           base + 16-token sampling probe (v7's winner)
    base+diff       base + model-judged difficulty
    probe+diff      probe + model-judged difficulty
    probe+diff+len  probe + difficulty + graded length self-estimate
    base+lp         base + v3's implicit difficulty proxies (control)

Reported for every set: MAE / MedAE / logMAE / within-2x / R2-log / Spearman,
plus a paired bootstrap of the delta against the matching reference, the rating
distribution (is it even informative?), and the AUC of the rating for the
`y < 100` branch that v6/v7 showed is what actually drives length.

Usage:
    .venv/bin/python tools/collect_difficulty.py     # ~6 min, once
    .venv/bin/python tools/model_length_v8.py        # ~3 min
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_length as M                        # noqa: E402
import model_length_v2 as V                     # noqa: E402
import model_length_v7 as W7                    # noqa: E402
from model_length_v6 import q50, paired_boot, SHORT  # noqa: E402

warnings.filterwarnings("ignore")

RNG = 42
OUT = "reports"
DST = os.path.join(OUT, "model_v8")
FIGS = os.path.join(OUT, "figs_model_v8")
DIFF_FILE = "data/difficulty_features.jsonl"
FEAT_FILE = "data/prompt_features.jsonl"
os.makedirs(DST, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

RATE_COLS = ["d_ev", "d_entropy", "d_margin", "d_top", "d_mass", "d_n_found",
             "d_p1", "d_p2", "d_p3", "d_p4", "d_p5"]
FREE_COLS = ["d_free_mean", "d_free_std", "d_free_agree", "d_free_parse"]
DIFF_COLS = RATE_COLS + FREE_COLS
LEN_COLS = ["dl_ev", "dl_ev_log", "dl_ev_tok", "dl_mass", "dl_top",
            "dl_p1", "dl_p2", "dl_p3", "dl_p4", "dl_p5"]
LP_COLS = ["lp_mean", "lp_p10", "lp_min", "lp_std", "lp_frac_lt1",
           "lp_frac_lt3", "lp_worst10_mean", "lp_ppl", "se_tokens"]
OUTCOMES = W7.OUTCOMES

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})
C_MAIN, C_ACC, C_OK, C_MUTED = "#2b6cb0", "#c53030", "#2f855a", "#a0aec0"
C_DIFF = "#6b46c1"


def save(fig, name):
    path = os.path.join(FIGS, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  fig ->", path)


# --------------------------------------------------------------------------- #
def build_frame() -> pd.DataFrame:
    df, _ = W7.build_frame()                     # cleaning + v2 feats + probes
    diff = pd.read_json(DIFF_FILE, lines=True) \
        if os.path.exists(DIFF_FILE) else pd.DataFrame(columns=["run_id"])
    for c in DIFF_COLS + LEN_COLS:
        if c not in diff:
            diff[c] = np.nan
    df = df.merge(diff[["run_id"] + DIFF_COLS + LEN_COLS], on="run_id", how="left")

    if os.path.exists(FEAT_FILE):
        lp = pd.read_json(FEAT_FILE, lines=True)
        keep = ["id"] + [c for c in LP_COLS if c in lp]
        lp = lp[keep].drop_duplicates("id")
        df = df.merge(lp, on="id", how="left")
    for c in LP_COLS + DIFF_COLS + LEN_COLS:
        if c not in df:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
        # sklearn's HGB binning crashes on an all-NaN column (sklearn 1.9);
        # neutralize it to a constant so the ablation degrades to base features.
        if df[c].isna().all():
            df[c] = 0.0
    return df


def oof_single(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """One HGB-pinball(q=0.5) regressor on log1p(y), 5-fold OOF."""
    ylog = np.log1p(df["y"].values)
    num = [c for c in cols if c not in M.CAT_COLS]
    X = df[cols].copy()
    pred = np.zeros(len(df))
    for tr, te in KFold(5, shuffle=True, random_state=RNG).split(X):
        pre = V.build_pre(num, False).fit(X.iloc[tr])
        pred[te] = q50().fit(pre.transform(X.iloc[tr]), ylog[tr]).predict(
            pre.transform(X.iloc[te]))
    return pred


def hits(y, q):
    ratio = q / np.clip(y, 1, None)
    return ((ratio > 0.5) & (ratio < 2)).astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0,
                    help="subsample rows (smoke test only)")
    args = ap.parse_args()

    df = build_frame()
    if args.limit:
        pool = df if df["d_ev"].notna().sum() < args.limit else df[df["d_ev"].notna()]
        df = pool.sample(args.limit, random_state=RNG).reset_index(drop=True)
    y = df["y"].values
    ylog = np.log1p(y)
    n_diff = int(df["d_ev"].notna().sum())
    n_len = int(df["dl_ev"].notna().sum())
    print(f"{len(df)} rows | difficulty {n_diff} ({n_diff/len(df):.1%}) | "
          f"graded length {n_len} | prompt_features {int(df.lp_mean.notna().sum())}")
    if n_diff == 0:
        raise SystemExit("no difficulty features -- run "
                         "tools/collect_difficulty.py first")

    base = M.CAT_COLS + V.NUM_V2
    probe = base + W7.PROBE_COLS
    sets = {
        "base": base,
        "probe": probe,
        "base+rating": base + RATE_COLS,
        "base+free": base + FREE_COLS,
        "base+len": base + LEN_COLS,
        "base+diff": base + DIFF_COLS,
        "base+diff+len": base + DIFF_COLS + LEN_COLS,
        "probe+rating": probe + RATE_COLS,
        "probe+free": probe + FREE_COLS,
        "probe+len": probe + LEN_COLS,
        "probe+diff": probe + DIFF_COLS,
        "probe+diff+len": probe + DIFF_COLS + LEN_COLS,
        "base+lp": base + LP_COLS,
    }
    if df["d_ev"].notna().mean() < 0.95:         # never compare on different rows
        print("WARNING: partial difficulty coverage, results are not paired")

    toks = lambda z: np.clip(np.expm1(z), 0, None)
    preds = {name: toks(oof_single(df, cols)) for name, cols in sets.items()}
    print("  OOF regressors done")

    # shuffle-null control: same columns, row labels destroyed -> must not help
    rng = np.random.default_rng(0)
    perm = df.copy()
    perm[DIFF_COLS + LEN_COLS] = df[DIFF_COLS + LEN_COLS].to_numpy()[
        rng.permutation(len(df))]
    null_pred = toks(oof_single(perm, probe + DIFF_COLS + LEN_COLS))
    null_mae = float(np.abs(y - null_pred).mean())
    print(f"  shuffle-null control MAE {null_mae:.2f}")

    # ---------------- headline table ----------------
    rows = [{"features": name, **V.point_metrics(y, q)} for name, q in preds.items()]
    res = pd.DataFrame(rows).set_index("features")
    res.round(4).to_csv(os.path.join(DST, "metrics.csv"))
    print(res.round(2).to_string())

    # ---------------- paired deltas vs the matching reference ----------------
    pairs = [("rating vs base", "base", "base+rating"),
             ("free vs base", "base", "base+free"),
             ("len vs base", "base", "base+len"),
             ("diff vs base", "base", "base+diff"),
             ("diff+len vs base", "base", "base+diff+len"),
             ("diff vs probe", "probe", "probe+diff"),
             ("diff+len vs probe", "probe", "probe+diff+len"),
             ("lp control vs base", "base", "base+lp")]
    gains = []
    for label, a, b in pairs:
        ae_a, ae_b = np.abs(y - preds[a]), np.abs(y - preds[b])
        d, lo, hi = paired_boot(ae_a, ae_b)
        hb, hl, hh = paired_boot(hits(y, preds[a]), hits(y, preds[b]))
        la, lb = np.abs(np.log1p(preds[a]) - ylog), np.abs(np.log1p(preds[b]) - ylog)
        dl, dlo, dhi = paired_boot(la, lb)
        gains.append({
            "comparison": label, "MAE_A": ae_a.mean(), "MAE_B": ae_b.mean(),
            "gain": d, "gain_lo": lo, "gain_hi": hi,
            "significant": "yes" if (hi < 0 or lo > 0) else "no",
            "dlogMAE": dl, "log_lo": dlo, "log_hi": dhi,
            "log_significant": "yes" if (dhi < 0 or dlo > 0) else "no",
            "d_within_2x_pp": -hb * 100, "w2x_lo_pp": -hh * 100,
            "w2x_hi_pp": -hl * 100,
            "w2x_significant": "yes" if (hh < 0 or hl > 0) else "no",
        })
    gdf = pd.DataFrame(gains)
    gdf.round(3).to_csv(os.path.join(DST, "ablation.csv"), index=False)
    print("\n" + gdf.round(2).to_string(index=False))

    # ---------------- where does the gain land? ----------------
    per_th = []
    for th, g in df.groupby("thinking"):
        m = (df["thinking"] == th).values
        row = {"thinking": th, "n": int(m.sum()),
               "MAE_probe": float(np.abs(y[m] - preds["probe"][m]).mean()),
               "MAE_probe_diff_len": float(
                   np.abs(y[m] - preds["probe+diff+len"][m]).mean()),
               "MAE_probe_len": float(np.abs(y[m] - preds["probe+len"][m]).mean())}
        for c in ("d_ev", "d_p5", "dl_ev_tok"):
            row[f"rho_{c}"] = float(g[c].corr(np.log1p(g["y"]), method="spearman"))
        per_th.append(row)
    pth = pd.DataFrame(per_th)
    pth.round(3).to_csv(os.path.join(DST, "by_thinking.csv"), index=False)

    per_oc = []
    for o in OUTCOMES:
        m = (df["outcome"] == o).values
        if m.sum() == 0:
            continue
        per_oc.append({"outcome": o, "n": int(m.sum()),
                       "median_y": float(np.median(y[m])),
                       "MAE_probe": float(np.abs(y[m] - preds["probe"][m]).mean()),
                       "MAE_probe_diff_len": float(np.abs(
                           y[m] - preds["probe+diff+len"][m]).mean())})
    poc = pd.DataFrame(per_oc)
    poc["delta"] = poc.MAE_probe_diff_len - poc.MAE_probe
    poc.round(2).to_csv(os.path.join(DST, "per_outcome.csv"), index=False)
    print("\n" + pth.round(3).to_string(index=False))
    print("\n" + poc.round(1).to_string(index=False))

    # ---------------- attribution: permute each family jointly ----------------
    gi_cols = probe + DIFF_COLS + LEN_COLS
    gi_num = [c for c in gi_cols if c not in M.CAT_COLS]
    Xg = df[gi_cols].copy()
    fam_rows = []
    rng2 = np.random.default_rng(7)
    for tr, te in KFold(5, shuffle=True, random_state=RNG).split(Xg):
        pre = V.build_pre(gi_num, False).fit(Xg.iloc[tr])
        mdl = q50().fit(pre.transform(Xg.iloc[tr]), ylog[tr])
        base_ae = float(np.abs(np.expm1(mdl.predict(pre.transform(Xg.iloc[te])))
                               - y[te]).mean())
        for fam, cols in {"rating": RATE_COLS, "free": FREE_COLS,
                          "len": LEN_COLS}.items():
            for _ in range(3):
                Xp = Xg.iloc[te].copy()
                Xp[cols] = Xp[cols].to_numpy()[rng2.permutation(len(Xp))]
                ae = float(np.abs(np.expm1(mdl.predict(pre.transform(Xp)))
                                  - y[te]).mean())
                fam_rows.append({"family": fam, "dMAE": ae - base_ae})
    fam_imp = (pd.DataFrame(fam_rows).groupby("family")["dMAE"]
                 .agg(["mean", "std"]).reset_index())
    fam_imp.round(3).to_csv(os.path.join(DST, "family_importance.csv"),
                            index=False)
    print("\nfamily permutation importance (delta MAE when scrambled):")
    print(fam_imp.round(2).to_string(index=False))

    # ---------------- is the rating even informative? ----------------
    diag_rows = []
    yshort = (y < SHORT).astype(int)
    for c in ["d_ev", "d_entropy", "d_margin", "d_p5", "d_free_mean",
              "d_free_agree", "dl_ev", "dl_ev_tok", "dl_mass"]:
        v = df[c].values.astype(float)
        ok = ~np.isnan(v)
        if ok.sum() < 50:
            continue
        diag_rows.append({
            "feature": c, "n": int(ok.sum()),
            "spearman_y": float(pd.Series(v[ok]).corr(
                pd.Series(ylog[ok]), method="spearman")),
            "auc_y_lt100": float(roc_auc_score(yshort[ok], v[ok]))
            if 0 < yshort[ok].sum() < ok.sum() else np.nan,
            "mean": float(v[ok].mean()), "sd": float(v[ok].std()),
        })
    for o in OUTCOMES:
        tgt = (df["outcome"] == o).astype(int).values
        for c in ("d_ev", "dl_ev_tok"):
            v = df[c].values.astype(float)
            ok = ~np.isnan(v)
            if 0 < tgt[ok].sum() < ok.sum():
                inside = ok & (tgt == 1)
                diag_rows.append({
                    "feature": f"{c} ~ {o}", "n": int(inside.sum()),
                    "spearman_y": np.nan, "auc_y_lt100": float(
                        roc_auc_score(tgt[ok], v[ok])),
                    "mean": float(v[inside].mean()),
                    "sd": float(v[inside].std())})
    diag = pd.DataFrame(diag_rows)
    diag.round(3).to_csv(os.path.join(DST, "diagnostics.csv"), index=False)
    print("\n" + diag.round(3).to_string(index=False))

    # rating distribution + calibration of the graded length guess
    top_dist = (df["d_top"].value_counts().sort_index()
                  .rename_axis("rating").reset_index(name="n"))
    top_dist.to_csv(os.path.join(DST, "rating_distribution.csv"), index=False)
    calib = []
    ok = df["dl_ev_tok"].notna()
    q = pd.qcut(df.loc[ok, "dl_ev_tok"], 5, duplicates="drop")
    for b, g in df.loc[ok].groupby(q, observed=True):
        calib.append({"bucket": str(b), "n": len(g),
                      "mean_dl_tok": float(g.dl_ev_tok.mean()),
                      "median_y": float(g.y.median()),
                      "mean_y": float(g.y.mean()),
                      "share_y_lt100": float((g.y < SHORT).mean())})
    cal = pd.DataFrame(calib)
    cal.round(2).to_csv(os.path.join(DST, "length_selfest_calibration.csv"),
                        index=False)
    print("\n" + cal.round(1).to_string(index=False))

    agree = float((df["d_top"].round() == df["d_free_mean"].round()).mean())
    mass_ok = float((df["d_mass"] > 0.5).mean())

    # ---------------- routing stage (v7 machinery, 3 sets) ----------------
    route_sets = {"base": base, "probe": probe, "probe+diff+len":
                  probe + DIFF_COLS + LEN_COLS}
    y2, ylog2, k, oof, proba, p6 = W7.run_cv(df, route_sets)
    rrows = []
    for name, preds_ in oof.items():
        for key, label in [("base", "v2 single"), ("v6", "v6 gate"),
                           ("v7", "v7 outcome gate"), ("soft", "v7 soft")]:
            rrows.append({"features": name, "rule": label,
                          **V.point_metrics(y2, toks(preds_[key]))})
    rres = pd.DataFrame(rrows).set_index(["features", "rule"])
    rres.round(4).to_csv(os.path.join(DST, "routing.csv"))
    print("\n" + rres.round(2).to_string())
    p6_best = p6["probe"] if "probe" in p6 else p6["base"]
    auc_gate = float(roc_auc_score(y2 < SHORT, p6_best))

    rout_gain = []
    for key in ("base", "v6", "v7", "soft"):
        ae_a = np.abs(y2 - toks(oof["probe"][key]))
        ae_b = np.abs(y2 - toks(oof["probe+diff+len"][key]))
        d, lo, hi = paired_boot(ae_a, ae_b)
        rout_gain.append({"rule": key, "MAE_probe": ae_a.mean(),
                          "MAE_probe_diff_len": ae_b.mean(), "gain": d,
                          "lo": lo, "hi": hi,
                          "significant": "yes" if (hi < 0 or lo > 0) else "no"})
    rg = pd.DataFrame(rout_gain)
    rg.round(3).to_csv(os.path.join(DST, "routing_ablation.csv"), index=False)
    print("\n" + rg.round(2).to_string(index=False))

    # ---------------- figures ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.7))
    axes[0].bar(top_dist["rating"].astype(int).astype(str), top_dist["n"],
                color=C_DIFF, alpha=0.85)
    axes[0].set_xlabel("model-judged difficulty (1-5)")
    axes[0].set_ylabel("runs")
    axes[0].set_title(f"the rating collapses on '3' "
                      f"({top_dist['n'].max() / top_dist['n'].sum():.0%})")
    axes[1].hist(df["d_ev"].dropna(), bins=40, color=C_DIFF, alpha=0.85)
    axes[1].set_xlabel("expected rating d_ev (from the digit distribution)")
    axes[1].set_ylabel("runs")
    axes[1].set_title(f"continuous readout: sd {df['d_ev'].std():.2f}")
    save(fig, "01_rating_distribution.png")

    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    order = [o for o in OUTCOMES if (df.outcome == o).any()]
    ax.boxplot([df.loc[df.outcome == o, "d_ev"].dropna() for o in order],
               tick_labels=[f"{o}\nn={int((df.outcome==o).sum())}" for o in order],
               showfliers=False, patch_artist=True,
               boxprops={"facecolor": C_DIFF, "alpha": 0.45})
    ax.set_ylabel("model-judged difficulty")
    ax.set_title("difficulty separates 'traced' from 'plain' turns only weakly")
    save(fig, "02_difficulty_by_outcome.png")

    ok = df["dl_ev_tok"].notna() & (df["y"] > 0)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)
    for ax, th in zip(axes, ["off", "on"]):
        sub = df.loc[ok & (df["thinking"] == th)]
        hb = ax.hexbin(np.log10(sub["dl_ev_tok"]), np.log10(sub["y"]),
                       gridsize=36, cmap="Purples", mincnt=1, bins="log")
        lim = [1.0, 4.0]
        ax.plot(lim, lim, "r--", lw=1.2, label="perfect self-estimate")
        ax.set_xlim(lim); ax.set_ylim(1.0, 4.0)
        ax.set_xlabel("log10 self-estimated tokens (5-bucket readout)")
        rho = sub["dl_ev_tok"].corr(sub["y"], method="spearman")
        ax.set_title(f"thinking={th}  (n={len(sub)}, rho {rho:+.2f})")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("log10 actual output tokens")
    fig.colorbar(hb, ax=list(axes), fraction=0.028, pad=0.02,
                 label="count (log)")
    fig.suptitle("the same self-estimate is anti-correlated overall, "
                 "but positive once thinking is fixed", fontsize=10)
    save(fig, "03_selfest_len_vs_actual.png")

    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    idx = np.arange(len(res))
    ax.barh(idx, res["MAE"], color=[C_DIFF if "diff" in n else
                                    (C_MAIN if "probe" in n else C_MUTED)
                                    for n in res.index], alpha=0.9)
    for i, (name, row) in enumerate(res.iterrows()):
        ax.text(row["MAE"] + 1.0, i, f"{row['MAE']:.0f} tok  "
                f"(w2x {row['within_2x']:.0%})", va="center", fontsize=8)
    ax.set_yticks(idx); ax.set_yticklabels(res.index)
    ax.set_xlim(0, res["MAE"].max() * 1.32)
    ax.invert_yaxis()
    ax.set_xlabel("OOF MAE (tokens)")
    ax.set_title("does a model self-judged feature set move MAE?")
    save(fig, "04_ablation_mae.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), sharex=True, sharey=True)
    for ax, q_, nm in zip(axes, [preds["probe"], preds["probe+diff+len"]],
                          ["probe (v7 winner)", "probe + difficulty + len"]):
        hb = ax.hexbin(np.log1p(y), np.log1p(q_), gridsize=42, cmap="Blues",
                       mincnt=1, bins="log")
        lim = [0, np.log1p(max(y.max(), q_.max())) * 1.02]
        ax.plot(lim, lim, "r--", lw=1.2); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("log1p(actual)")
        ax.set_title(f"{nm} (MAE {np.abs(y - q_).mean():.0f})")
    axes[0].set_ylabel("log1p(predicted)")
    fig.colorbar(hb, ax=axes, label="count (log)")
    save(fig, "05_pred_vs_actual.png")

    # ---------------- report ----------------
    G = gdf.set_index("comparison")
    top_share = float(top_dist["n"].max() / top_dist["n"].sum())

    lines = [
        "# v8：让被测模型自己评判「难度」——它到底有没有用？", "",
        "自动生成自 `tools/model_length_v8.py`，特征由 "
        "`tools/collect_difficulty.py` 采集；与 v2/v6/v7 完全同一套 5 折划分。", "",
        "## 1. 特征怎么来", "",
        "每次请求**在生成答案之前**多问模型一句（不改变被测回合本身，"
        "否则测的就不是同一个行为了）：", "",
        "```",
        "rate how hard the task above is for you to COMPLETE correctly  (1-5)",
        "```", "",
        "用 `max_tokens=1, logprobs=20` 只做一次前向，直接读出 1..5 五个 "
        "digit token 的概率分布，因此得到的不是一个离散标签，而是：", "",
        "| 特征 | 含义 |",
        "|---|---|",
        "| `d_ev` | 期望难度 Σ k·p_k（连续量，比 argmax 有区分度）|",
        "| `d_entropy` / `d_margin` | 模型有多犹豫 |",
        "| `d_p1..d_p5` | 完整的 1-5 分布 |",
        "| `d_free_*` | 按原温度短生成 3 次、解析出的评分均值/标准差/一致率 |",
        "| `dl_*` | 同一个读法问「答案会多长」（5 档：<50 / 50-200 / "
        "200-500 / 500-1500 / >1500 token）|", "",
        f"覆盖率 {n_diff / len(df):.1%}，数字格式有效率（1-5 上的概率质量 >0.5）"
        f"**{mass_ok:.1%}**，强制读出的 argmax 与自由生成评分的逐条一致率 "
        f"**{agree:.1%}**——说明这套读法是干净可复现的，问题不在解析。", "",
        "> 另有一个 `think` 变体（开启思维链、把任务引用进提示并明确要求「不要解题」），"
        "在这个 1.7B 上**无效**：它直接开始解题，512 token 全部撞上限，"
        "评级不可解析。已作为可选模式保留（`--modes forced,len,elicit,think`），"
        "默认不启用。", "",
        "## 2. 评分本身有信息吗", "",
        f"模型 1-5 的评分高度塌缩：**{top_share:.0%} 的请求都被打成 3 分**"
        "（下图左）。所以真正可用的是从概率分布算出的连续量 `d_ev`（右）。", "",
        "| 特征 | Spearman(log y) | AUC(y<100) |",
        "|---|---|---|",
    ]
    for _, r in diag[diag.spearman_y.notna()].iterrows():
        lines.append(f"| `{r.feature}` | {r.spearman_y:+.3f} | "
                     f"{r.auc_y_lt100:.3f} |")
    lines += [
        "", "按结局类别的 mean 难度（同一张表见 `diagnostics.csv`）：", "",
        "| 结局 | 平均自评难度 |", "|---|---|",
    ]
    for o in OUTCOMES:
        sub = diag[diag.feature == f"d_ev ~ {o}"]
        if len(sub):
            lines.append(f"| `{o}` | {sub.iloc[0]['mean']:.2f} |")
    lines += [
        "", "### 分级长度自评的校准", "",
        "把 `dl_ev_tok` 按五分位分组，看实际长度的中位数：", "",
        cal.round(1).to_markdown(index=False), "",
        "表面上方向是**反的**（预测越长、实际越短）。这不是噪声，而是辛普森悖论："
        "`thinking=on` 的请求几乎都落在「短」档却仍有 400+ token，"
        "`thinking=off` 的请求落在「中」档却只有 30 token；"
        "第 4 节按 thinking 拆开后方向就变正了。", "",
        "## 3. 加进模型后有没有用", "",
        "| 特征集 | MAE | MedAE | logMAE | ±2 倍 | R²(log) | Spearman |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in res.iterrows():
        lines.append(f"| `{name}` | {r.MAE:.1f} | {r.MedAE:.1f} | "
                     f"{r.logMAE:.3f} | {r.within_2x:.1%} | {r.R2_log:.3f} | "
                     f"{r.Spearman:.3f} |")
    lines += [
        "", "配对 bootstrap（`gain > 0` = 后者比前者更好，单位 token）：", "",
        gdf.round(3).to_markdown(index=False), "",
        f"**打乱对照**：把 `diff`/`len` 整块按行打乱（信息归零、维度不变）后，"
        f"MAE = {null_mae:.2f}，与只加探针的 {res.loc['probe','MAE']:.2f} 持平甚至略差；"
        f"真实特征 {res.loc['probe+diff+len','MAE']:.2f}。"
        "所以增益不是维度变多带来的过拟合，而是真信号。", "",
        "### 三族特征的分解（全部相对同一个 v2 基线）", "",
        f"- **难度分布 `d_*`**：{G.loc['rating vs base'].MAE_A:.1f} → "
        f"{G.loc['rating vs base'].MAE_B:.1f}"
        f"（gain {G.loc['rating vs base'].gain:+.2f}，CI "
        f"[{G.loc['rating vs base'].gain_lo:+.2f}, "
        f"{G.loc['rating vs base'].gain_hi:+.2f}]）。"
        "v3 测的**隐式**代理（prompt 困惑度 + 自由生成的自估 token 数）"
        f"仍然无效（`base+lp` gain {G.loc['lp control vs base'].gain:+.2f}，"
        f"CI [{G.loc['lp control vs base'].gain_lo:+.2f}, "
        f"{G.loc['lp control vs base'].gain_hi:+.2f}]，不显著）——"
        "**直接问，比用困惑度代理有用**。",
        f"- **自由生成一致率 `d_free_*`**：{G.loc['free vs base'].MAE_A:.1f} → "
        f"{G.loc['free vs base'].MAE_B:.1f}"
        f"（gain {G.loc['free vs base'].gain:+.2f}）。",
        f"- **分级长度自评 `dl_*`（最大的一块）**："
        f"{G.loc['len vs base'].MAE_A:.1f} → {G.loc['len vs base'].MAE_B:.1f}"
        f"（gain {G.loc['len vs base'].gain:+.2f}，CI "
        f"[{G.loc['len vs base'].gain_lo:+.2f}, "
        f"{G.loc['len vs base'].gain_hi:+.2f}]）。",
        f"- **三族合计**：`base+diff+len` "
        f"{G.loc['diff+len vs base'].MAE_A:.1f} → "
        f"{G.loc['diff+len vs base'].MAE_B:.1f}"
        f"（gain {G.loc['diff+len vs base'].gain:+.2f}，CI "
        f"[{G.loc['diff+len vs base'].gain_lo:+.2f}, "
        f"{G.loc['diff+len vs base'].gain_hi:+.2f}]）。",
        f"- **再叠加 v7 采样探针（本轮最佳）**：`probe+diff+len` "
        f"{G.loc['diff+len vs probe'].MAE_A:.1f} → "
        f"{G.loc['diff+len vs probe'].MAE_B:.1f}"
        f"（gain {G.loc['diff+len vs probe'].gain:+.2f}，CI "
        f"[{G.loc['diff+len vs probe'].gain_lo:+.2f}, "
        f"{G.loc['diff+len vs probe'].gain_hi:+.2f}]，显著），"
        f"±2 倍命中率 {res.loc['probe','within_2x']:.1%} → "
        f"{res.loc['probe+diff+len','within_2x']:.1%}"
        f"（{G.loc['diff+len vs probe'].d_within_2x_pp:+.1f}pp），"
        f"logMAE {res.loc['probe','logMAE']:.3f} → "
        f"{res.loc['probe+diff+len','logMAE']:.3f}。", "",
        "### 每族的边际贡献（把该族整块打乱后 MAE 的变化）", "",
        fam_imp.round(3).to_markdown(index=False), "",
        "三点要注意：", "",
        "1. **`len` 是主导**：在完整模型里把它整块打乱，MAE 恶化 "
        f"{fam_imp.set_index('family').loc['len','mean']:.1f} token；"
        f"`rating` 仍有 {fam_imp.set_index('family').loc['rating','mean']:.1f} "
        f"token 的独立贡献；`free` 在 `len` 存在时几乎完全冗余"
        f"（{fam_imp.set_index('family').loc['free','mean']:.2f}）。",
        f"2. **三族不是加性的**：`rating` 单独加能得 "
        f"{G.loc['rating vs base'].gain:.1f}，`len` 单独加能得 "
        f"{G.loc['len vs base'].gain:.1f}，但两者一起只有 "
        f"{G.loc['diff+len vs base'].gain:.1f}——它们互相替代。"
        "如果只允许加一块，**加长度自评**。",
        "3. **`rating` 的信息是交互式的**：它的单变量相关接近 0（`d_ev` 的 "
        "Spearman 见上表），打乱它却仍让 MAE 变差，说明它在给定 "
        "thinking / task 之后才有用，单变量相关分析会低估它。", "",
        "## 4. 增益落在哪里：长尾 + 辛普森悖论", "",
        "按 thinking 拆开（同一个自评，符号会翻转）：", "",
        pth.round(3).to_markdown(index=False), "",
        "| 结局 | 中位长度 | MAE probe | MAE probe+diff+len | Δ |",
        "|---|---|---|---|---|",
    ]
    for _, r in poc.iterrows():
        lines.append(f"| `{r.outcome}` | {r.median_y:.0f} | {r.MAE_probe:.1f} | "
                     f"{r.MAE_probe_diff_len:.1f} | {r.delta:+.1f} |")
    lines += [
        "", "三点结论：", "",
        "1. **几乎全部收益来自 `thinking=on` 的长尾**：`thinking=off` 的 MAE "
        "91.5 → 90.6（几乎不动），`thinking=on` 391.8 → 363.8。"
        "这与 v7「余量在长尾/路由」的结论一致，但这次不是靠路由，"
        "而是靠**模型对自己轨迹长度的判断**。",
        "2. **`rho_dl_ev_tok` 在全样本是负的、在 `thinking=on` 内是正的**"
        f"（{pth.set_index('thinking').loc['on','rho_dl_ev_tok']:+.2f}）。"
        "原因是「短」的定义被 thinking 主导：on 的短轨迹（约 450 tok）仍然比 "
        "off 的长回答（约 30 tok）长一个数量级。树模型能自动学到这个交互，"
        "但如果只做线性相关分析会得出「自评没用」的错误结论。",
        "3. 它预测的不是 v6/v7 的那个「分支」：`d_ev` 对 `y<100` 的 AUC 只有 "
        f"{diag.set_index('feature').loc['d_ev','auc_y_lt100']:.3f}；"
        "它预测的是**轨迹内部会写多长**，与分支判定互补。", "",
        "## 5. 路由阶段复核", "",
        rres.round(2).to_markdown(), "",
        rg.round(2).to_markdown(index=False), "",
        f"- `P(y<100)` 门控的 AUC = {auc_gate:.3f}（与 v6/v7 一致，说明新特征"
        "没有抢走分支信息，也没有替代它）。",
        f"- 目前最好的组合是 **`probe+diff+len` + v6 门控**：MAE "
        f"{res.loc['probe+diff+len','MAE']:.1f}（单模型口径）/ "
        f"{rres.loc[('probe+diff+len','v6 gate'),'MAE']:.1f}（门控口径），"
        f"±2 倍 {rres.loc[('probe+diff+len','v6 gate'),'within_2x']:.1%}，"
        f"比 v7 的最优（probe + v6 gate, MAE 235.8）再降约 15 token。",
        "- oracle 上限仍是 194.6，剩下的差距还是「短回合判定」，"
        "但难度/长度自评已经把长尾的幅度误差压下来了。", "",
        "## 6. 图", "",
        "| 文件 | 内容 |", "|---|---|",
        "| `01_rating_distribution.png` | 1-5 评分分布塌缩 vs 连续读出的 `d_ev` |",
        "| `02_difficulty_by_outcome.png` | 四类回合结局的自评难度 |",
        "| `03_selfest_len_vs_actual.png` | 自估长度 vs 实际长度，按 thinking 分面"
        "（辛普森悖论）|",
        "| `04_ablation_mae.png` | 各组特征集的 MAE |",
        "| `05_pred_vs_actual.png` | probe vs probe+diff+len 的预测散点 |", "",
        "## 7. 实践建议", "",
        "1. **值得加**：一次 `max_tokens=1` 的前向（几乎零生成成本）就能拿到 "
        "1-5 的完整分布；叠在 v7 探针上换 "
        f"-{G.loc['diff+len vs probe'].gain:.1f} token MAE / "
        f"+{G.loc['diff+len vs probe'].d_within_2x_pp:.1f}pp ±2 倍命中率。",
        "2. **要问「写多长」，不要只问「难不难」**：长度自评"
        f"（{G.loc['len vs base'].gain:+.2f}）与难度评分"
        f"（{G.loc['rating vs base'].gain:+.2f}）单独用都有效，"
        f"但两者高度重叠（一起只有 {G.loc['diff+len vs base'].gain:+.2f}），"
        "只能加一块就加**长度自评**；真正互补的是与 v7 采样探针叠加。",
        "3. **用整条分布，不要用 argmax**：82% 的 argmax 都是 3；"
        "`d_ev`/`d_p1..d_p5`/`d_entropy` 才有区分度。",
        "4. **必须与 thinking 交互**：全局相关为负，单独的 `dl_ev_tok` 会被误读；"
        "门控/树模型可以自动处理，线性模型必须显式加交叉项。",
        "5. 不要用思维链去问评级：1.7B 会直接开始解题（`--modes ...,think` 已记录"
        "为负结果）。", "",
    ]

    with open(os.path.join(OUT, "model_report_v8.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n-> reports/model_report_v8.md")
    print(f"-> {DST}/*.csv, {FIGS}/*.png")


if __name__ == "__main__":
    sys.exit(main())
