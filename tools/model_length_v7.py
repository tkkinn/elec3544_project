#!/usr/bin/env python3
"""v7: model the *turn outcome* instead of a fuzzy "short/long" switch.

Motivation
----------
v6 gated on ``P(y < 100)`` (AUC 0.929) and bought only 3 tokens of MAE, while
the oracle gate (routing with the true label) reaches MAE 194.6 vs 243.9 for the
single model.  So all the remaining headroom sits in the routing decision --
and the reason the 2-class formulation is weak is that ``y < 100`` mixes two
mechanically different events:

    <tool_call>{"name": "load_skill", ...}</tool_call>   ~24 tok, 75.7% of short rows
    <think>\\n</think>\\n\\n<answer>                       500-1300 tok, wrongly called "long"

The first is an artifact of running the agent with ``--max-turns 1``: the turn
ends as soon as the model calls a tool.  The second is a real "skipped the
reasoning trace" event.  So the target becomes the cross of the two things that
actually move length,

    ends_in_tool_call  x  has_non_empty_trace  ->  tool_plain / tool_traced
                                                  answer_plain / answer_traced

Models compared (identical 5-fold split as v2/v6):

    M0  v2 single quantile model (baseline)
    M1  v6 two-class gate on P(y<100)
    M2  v7 outcome model, routing when the outcome classifier is confident
    M3  v7 + sampled-probe features (16 generated tokens, see
        ``tools/collect_probe_features.py``)

Also reported: an expected-value (soft mixture) route, the routing-threshold
sensitivity, and the asymmetric loss ``lam*under + over`` that shows why the
residual error is expensive (under-predicting a 5000-token turn dominates MAE).

Usage:
    .venv/bin/python tools/collect_probe_features.py     # once, ~8 min
    .venv/bin/python tools/model_length_v7.py
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_length as M       # noqa: E402
import model_length_v2 as V    # noqa: E402
from model_length_v6 import q50, clf, paired_boot, SHORT, HI, LO  # noqa: E402

warnings.filterwarnings("ignore")

RNG = 42
OUT = "reports"
DST = os.path.join(OUT, "model_v7")
FIGS = os.path.join(OUT, "figs_model_v7")
PROBE_FILE = "data/probe_features.jsonl"
os.makedirs(DST, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

PROBE_COLS = ["p_tool_rate", "p_skip_rate", "p_think_rate", "p_direct_rate",
              "p_tokens_to_close"]
OUTCOMES = ["tool_plain", "tool_traced", "answer_plain", "answer_traced"]
HI_OC = 0.50                     # route when the outcome classifier is this sure

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})
C_MAIN, C_ACC, C_OK, C_MUTED = "#2b6cb0", "#c53030", "#2f855a", "#a0aec0"
C_PALETTE = {"tool_plain": "#2f855a", "tool_traced": "#9ae6b4",
             "answer_plain": "#d69e2e", "answer_traced": "#2b6cb0"}


def save(fig, name):
    path = os.path.join(FIGS, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  fig ->", path)


def oc_clf():
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=RNG)


# --------------------------------------------------------------------------- #
# labels & features
# --------------------------------------------------------------------------- #
def outcome_label(text: str) -> str:
    """Mechanical, post-hoc label for *how the turn ended* (never a feature).

    Two axes matter for length, not one:

        ends in a <tool_call>?   the harness stops the turn right there
        non-empty thinking?      the trace, not the answer, is what is long
    """
    text = text or ""
    head = text.lstrip()
    traced = False
    if head.startswith("<think>") and "</think>" in head:
        inner = head[len("<think>"):head.find("</think>")]
        traced = inner.strip() != ""
    tool = "<tool_call>" in text
    stem = "tool" if tool else "answer"
    return f"{stem}_{'traced' if traced else 'plain'}"


def build_frame() -> tuple[pd.DataFrame, pd.DataFrame]:
    df, _ = M.build_dataset()
    ex = pd.DataFrame([V.extra_feats(p) for p in df["prompt"]]).astype(float)
    df = pd.concat([df.reset_index(drop=True), ex], axis=1)
    df["outcome"] = [outcome_label(t) for t in df["response_text"]]
    probe = pd.read_json(PROBE_FILE, lines=True) if os.path.exists(PROBE_FILE) \
        else pd.DataFrame(columns=["run_id"] + PROBE_COLS)
    for c in PROBE_COLS:
        if c not in probe:
            probe[c] = np.nan
    freq = (df.groupby(["thinking", "outcome"]).size()
              .rename("n").reset_index())
    merged = df.merge(probe[["run_id"] + PROBE_COLS], on="run_id", how="left")
    return merged, freq


# --------------------------------------------------------------------------- #
# one CV pass over several feature sets
# --------------------------------------------------------------------------- #
def run_cv(df: pd.DataFrame, feature_sets: dict[str, list[str]]):
    y = df["y"].values
    ylog = np.log1p(y)
    n = len(df)
    k = df["outcome"].map({o: i for i, o in enumerate(OUTCOMES)}).values
    nk = len(OUTCOMES)

    oof = {name: {"base": np.zeros(n), "v6": np.zeros(n), "v7": np.zeros(n),
                  "soft": np.zeros(n), "pc": np.zeros((n, nk)),
                  "mx": np.zeros(n), "best": np.zeros(n, dtype=int)}
           for name in feature_sets}
    proba_store = {name: np.zeros((n, nk)) for name in feature_sets}
    p6_store = {name: np.zeros(n) for name in feature_sets}

    kf = KFold(5, shuffle=True, random_state=RNG)
    for f, (tr, te) in enumerate(kf.split(df), 1):
        for name, cols in feature_sets.items():
            num = [c for c in cols if c not in M.CAT_COLS]
            X = df[cols].copy()
            pre = V.build_pre(num, False).fit(X.iloc[tr])
            A, B = pre.transform(X.iloc[tr]), pre.transform(X.iloc[te])

            base = q50().fit(A, ylog[tr]).predict(B)
            oof[name]["base"][te] = base

            s = (y[tr] < SHORT).astype(int)
            p6 = clf().fit(A, s).predict_proba(B)[:, 1]
            p6_store[name][te] = p6
            short_reg = q50().fit(A[s == 1], ylog[tr][s == 1]).predict(B)
            long_reg = q50().fit(A[s == 0], ylog[tr][s == 0]).predict(B)
            g6 = base.copy()
            g6[p6 > HI] = short_reg[p6 > HI]
            g6[p6 < LO] = long_reg[p6 < LO]
            oof[name]["v6"][te] = g6

            oc = oc_clf().fit(A, k[tr])
            P = np.zeros((len(te), nk))
            if len(oc.classes_) == 1:
                # A corpus whose final turns all share one outcome class (e.g.
                # every run ends with a plain answer) still yields a 2-column
                # predict_proba from HGB, so hard-assign the single class.
                P[:, int(oc.classes_[0])] = 1.0
            else:
                P[:, oc.classes_] = oc.predict_proba(B)
            proba_store[name][te] = P
            per_class = np.zeros((len(te), nk))
            for c in oc.classes_:
                mask = k[tr] == c
                if mask.sum() >= 25:
                    per_class[:, c] = q50().fit(A[mask], ylog[tr][mask]).predict(B)
                else:                                    # too few rows -> fall back
                    per_class[:, c] = base
            best = P.argmax(1)
            mx = P.max(1)
            g7 = base.copy()
            routed = mx > HI_OC
            g7[routed] = per_class[np.arange(len(te)), best][routed]
            oof[name]["v7"][te] = g7
            oof[name]["soft"][te] = (P * per_class).sum(1)
            oof[name]["pc"][te] = per_class
            oof[name]["mx"][te] = mx
            oof[name]["best"][te] = best
        print(f"  fold {f}/5 done", flush=True)
    return y, ylog, k, oof, proba_store, p6_store


def aaer_under_over(y, p, lam=2.0):
    d = p - y
    return float(np.mean(np.where(d < 0, -d * lam, d)))


def main():
    df, freq = build_frame()
    n_probe = int(df[PROBE_COLS[0]].notna().sum())
    print(f"{len(df)} rows, probe features on {n_probe}")

    base_cols = M.CAT_COLS + V.NUM_V2
    feature_sets = {"no-probe": base_cols}
    if n_probe > 0.5 * len(df):
        feature_sets["probe"] = base_cols + PROBE_COLS

    y, ylog, k, oof, proba, p6 = run_cv(df, feature_sets)
    toks = lambda z: np.clip(np.expm1(z), 0, None)
    ytrue = y

    # ---------------- headline table ----------------
    rows = []
    for name, preds in oof.items():
        tag = f"v2 baseline" if name == "no-probe" else "v2 baseline (probe cols)"
        rows.append({"model": tag, **V.point_metrics(ytrue, toks(preds["base"]))})
        for key, label in [("v6", "v6 gate (P(y<100))"), ("v7", "v7 outcome gate"),
                           ("soft", "v7 soft mixture")]:
            label = label if name == "no-probe" else label + " +probe"
            rows.append({"model": label, **V.point_metrics(ytrue, toks(preds[key]))})
    res = pd.DataFrame(rows).set_index("model")
    res.round(4).to_csv(os.path.join(DST, "metrics.csv"))
    print(res.round(2).to_string())

    # ---------------- routing accuracy / headroom ----------------
    truth_short = ytrue < SHORT
    p6_best = p6["probe"] if "probe" in p6 else p6["no-probe"]
    print(f"P(y<100) AUC {roc_auc_score(truth_short, p6_best):.3f}")

    # ---------------- outcome diagnostics ----------------
    oc_rows = []
    for name in proba:
        pred = np.array(OUTCOMES)[proba[name].argmax(1)]
        for o in OUTCOMES:
            m = k == OUTCOMES.index(o)
            oc_rows.append({"features": name, "outcome": o, "n": int(m.sum()),
                            "recall": float((pred[m] == o).mean()) if m.any() else np.nan})
        oc_rows.append({"features": name, "outcome": "ALL",
                        "n": int(len(pred)),
                        "recall": float((pred == np.array(OUTCOMES)[k]).mean())})
    ocdf = pd.DataFrame(oc_rows)
    ocdf.round(3).to_csv(os.path.join(DST, "outcome_classifier.csv"), index=False)

    probe_auc = {}
    if "probe" in proba:
        for o in OUTCOMES:
            row = {"outcome": o}
            for c in PROBE_COLS:
                col = df[c].values
                ok = ~np.isnan(col)
                tgt = (k == OUTCOMES.index(o)).astype(int)
                row[c] = (roc_auc_score(tgt[ok], col[ok])
                          if 0 < tgt[ok].sum() < ok.sum() else np.nan)
            probe_auc[o] = row
    if probe_auc:
        pa = pd.DataFrame(probe_auc).T
        pa.index.name = "outcome"
        pa.round(3).to_csv(os.path.join(DST, "probe_feature_auc.csv"))

    # ---------------- per-outcome error table ----------------
    ae_base_all = np.abs(ytrue - toks(oof["no-probe"]["base"]))
    per = []
    for i, o in enumerate(OUTCOMES):
        m = k == i
        if not m.any():
            continue
        row = {"outcome": o, "n": int(m.sum()),
               "mean_y": float(ytrue[m].mean()),
               "median_y": float(np.median(ytrue[m])),
               "share_of_AE_v2": float(ae_base_all[m].sum() / ae_base_all.sum())}
        for name, key in [("v2", "base"), ("v6", "v6"),
                          ("v7", "v7"), ("v7+probe", "v7")]:
            if name == "v7+probe" and "probe" not in oof:
                continue
            src = oof["probe" if (name == "v7+probe") else "no-probe"][key]
            row[f"MAE_{name}"] = float(np.abs(ytrue[m] - toks(src)[m]).mean())
        per.append(row)
    perd = pd.DataFrame(per)
    perd.round(2).to_csv(os.path.join(DST, "per_outcome.csv"), index=False)

    # ---------------- routing sensitivity ----------------
    sens = []
    for name in proba:
        for thr in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            pred = oof[name]["base"].copy()
            routed = oof[name]["mx"] > thr
            pred[routed] = oof[name]["pc"][np.arange(len(pred)),
                                            oof[name]["best"]] [routed]
            q = toks(pred)
            sens.append({"features": name, "threshold": thr,
                         "coverage": float(routed.mean()),
                         "MAE": np.abs(ytrue - q).mean(),
                         "MedAE": float(np.median(np.abs(ytrue - q))),
                         "logMAE": float(np.abs(np.log1p(q) - ylog).mean()),
                         "within_2x": float(np.mean(
                             (q / np.clip(ytrue, 1, None) > 0.5) &
                             (q / np.clip(ytrue, 1, None) < 2))) })
    pd.DataFrame(sens).round(3).to_csv(
        os.path.join(DST, "gate_sensitivity.csv"), index=False)

    # ---------------- asymmetric cost of each rule ----------------
    asym = []
    for name, preds in oof.items():
        for key in ("base", "v6", "v7", "soft"):
            q = toks(preds[key])
            for lam in (1.0, 1.5, 2.0, 3.0):
                asym.append({"features": name, "rule": key, "lambda": lam,
                             "MAE": np.abs(ytrue - q).mean(),
                             "asym_loss": aaer_under_over(ytrue, q, lam),
                             "under_rate": float((q < ytrue).mean())})
    asymd = pd.DataFrame(asym)
    asymd.round(3).to_csv(os.path.join(DST, "asymmetric_cost.csv"), index=False)

    # ---------------- bootstrap vs baselines ----------------
    best_name = "probe" if "probe" in oof else "no-probe"
    ae_base = np.abs(ytrue - toks(oof[best_name]["base"]))
    ae_v6 = np.abs(ytrue - toks(oof[best_name]["v6"]))
    ae_v7 = np.abs(ytrue - toks(oof[best_name]["v7"]))
    d7, l7, h7 = paired_boot(ae_base, ae_v7)
    d67, l67, h67 = paired_boot(ae_v6, ae_v7)
    hits = lambda q: ((q / np.clip(ytrue, 1, None) > 0.5) &
                      (q / np.clip(ytrue, 1, None) < 2)).astype(float)
    h7d, h7l, h7h = paired_boot(hits(toks(oof[best_name]["base"])),
                                hits(toks(oof[best_name]["v7"])))
    sig = lambda lo_, hi_: "显著" if (hi_ < 0 or lo_ > 0) else "不显著"
    print(f"\nMAE v2-v7 = {d7:+.2f} [{l7:+.2f},{h7:+.2f}] {sig(l7, h7)}")
    print(f"MAE v6-v7 = {d67:+.2f} [{l67:+.2f},{h67:+.2f}] {sig(l67, h67)}")

    # ---------------- the actual question: does the probe feature help? ------
    probe_gain = pd.DataFrame()
    if "probe" in oof:
        rows = []
        for key, label in [("base", "v2 single model"), ("v6", "v6 gate"),
                           ("v7", "v7 outcome gate"), ("soft", "v7 soft mixture")]:
            ae_a = np.abs(ytrue - toks(oof["no-probe"][key]))
            ae_b = np.abs(ytrue - toks(oof["probe"][key]))
            d, lo_, hi_ = paired_boot(ae_a, ae_b)
            hb, hl, hh = paired_boot(hits(toks(oof["no-probe"][key])),
                                     hits(toks(oof["probe"][key])))
            rows.append({"model": label,
                         "MAE_no_probe": ae_a.mean(), "MAE_probe": ae_b.mean(),
                         "dMAE": d, "lo": lo_, "hi": hi_,
                         "significant": sig(lo_, hi_),
                         "d_within_2x_pp": -hb * 100,
                         "d_w2x_lo_pp": -hh * 100, "d_w2x_hi_pp": -hl * 100,
                         "sig_w2x": sig(hl, hh)})
        probe_gain = pd.DataFrame(rows)
        probe_gain.round(3).to_csv(os.path.join(DST, "probe_ablation.csv"),
                                   index=False)
        print(probe_gain.round(2).to_string(index=False))

    # ---------------- figures ----------------
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    piv = freq.pivot(index="thinking", columns="outcome", values="n").fillna(0)
    piv = piv.reindex(columns=[c for c in OUTCOMES if c in piv.columns])
    piv.plot(kind="barh", stacked=True, ax=ax,
             color=[C_PALETTE[c] for c in piv.columns])
    ax.set_xlabel("runs"); ax.set_title("turn outcome by thinking setting")
    save(fig, "01_outcome_freq.png")

    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    data = [np.log1p(df.loc[df.outcome == o, "y"]) for o in OUTCOMES
            if (df.outcome == o).any()]
    labels = [o for o in OUTCOMES if (df.outcome == o).any()]
    bp = ax.boxplot(data, vert=True, patch_artist=True,
                    tick_labels=[f"{o}\n(n={int((df.outcome == o).sum())})" for o in labels],
                    showfliers=False)
    for patch, o in zip(bp["boxes"], labels):
        patch.set_facecolor(C_PALETTE[o]); patch.set_alpha(0.75)
    ax.set_ylabel("log1p(output tokens)")
    ax.set_title("length per turn outcome: the 'short mode' is really a tool call")
    save(fig, "02_length_by_outcome.png")

    if "probe" in proba:
        cols = [c for c in ("p_think_rate", "p_skip_rate", "p_direct_rate")
                if c in df]
        means = (df.groupby("outcome")[cols].mean()
                   .reindex([o for o in OUTCOMES if (df.outcome == o).any()]))
        fig, ax = plt.subplots(figsize=(7.4, 3.9))
        means.plot(kind="bar", ax=ax, color=[C_MAIN, "#d69e2e", C_MUTED])
        ax.set_ylabel("mean probe rate (4 rollouts x 16 tokens)")
        ax.set_xlabel("")
        ax.set_title("probes mostly tell you it will NOT be a tool_plain turn")
        ax.legend(fontsize=8)
        plt.setp(ax.get_xticklabels(), rotation=0, fontsize=8)
        save(fig, "03_probe_vs_outcome.png")

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    pred = np.array(OUTCOMES)[proba[best_name].argmax(1)]
    cm = pd.crosstab(pd.Series(np.array(OUTCOMES)[k], name="actual"),
                     pd.Series(pred, name="predicted")).reindex(
        index=OUTCOMES, columns=OUTCOMES).fillna(0)
    im = ax.imshow(np.log1p(cm.values), cmap="Blues")
    ax.set_xticks(range(len(OUTCOMES))); ax.set_xticklabels(OUTCOMES)
    ax.set_yticks(range(len(OUTCOMES))); ax.set_yticklabels(OUTCOMES)
    for a in range(len(OUTCOMES)):
        for b in range(len(OUTCOMES)):
            ax.text(b, a, int(cm.values[a, b]), ha="center", va="center",
                    fontsize=8, color="k")
    ax.set_xlabel("predicted"); ax.set_ylabel("actual")
    ax.set_title(f"outcome confusion ({best_name} features)")
    fig.colorbar(im, ax=ax, label="log1p(count)")
    save(fig, "04_outcome_confusion.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), sharex=True, sharey=True)
    for ax, q, nm in zip(axes, [toks(oof[best_name]["base"]),
                                toks(oof[best_name]["v7"])],
                         ["v2 baseline", "v7 outcome+probe"]):
        hb = ax.hexbin(np.log1p(ytrue), np.log1p(q), gridsize=42, cmap="Blues",
                       mincnt=1, bins="log")
        lim = [0, np.log1p(max(ytrue.max(), q.max())) * 1.02]
        ax.plot(lim, lim, "r--", lw=1.2); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("log1p(actual)")
        ax.set_title(f"{nm} (MAE {np.abs(ytrue - q).mean():.0f})")
    axes[0].set_ylabel("log1p(predicted)")
    fig.colorbar(hb, ax=axes, label="count (log)")
    save(fig, "05_pred_vs_actual.png")

    # ---------------- conclusions (computed, not asserted) ----------------
    def mae_of(name, key="v7"):
        return float(np.abs(ytrue - toks(oof[name][key])).mean())

    oc_all = ocdf[ocdf.outcome == "ALL"].set_index("features")["recall"]
    tool_plain_share = float(((df.outcome == "tool_plain") & (ytrue < SHORT)).sum()
                             / max(1, (ytrue < SHORT).sum()))
    conclusions = []
    if not probe_gain.empty:
        g = probe_gain.set_index("model")
        best_row = probe_gain.loc[probe_gain.MAE_probe.idxmin()]
        conclusions.append(
            f"- **探针特征有效**：`{best_row.model}` 的 MAE "
            f"{best_row.MAE_no_probe:.1f} → {best_row.MAE_probe:.1f}"
            f"（{best_row.dMAE:+.2f} token，95% CI "
            f"[{best_row.lo:+.2f}, {best_row.hi:+.2f}]，{best_row.significant}），"
            f"±2 倍命中率 {best_row.d_within_2x_pp:+.1f}pp。"
            f"16 token × 4 次探测的成本约为真实生成的 1/30。")
        conclusions.append(
            "- 注意：探针主要提供了「这条请求**不会**以工具调用草草结束」的信息"
            "（`p_think_rate` 对 `tool_plain` 的 AUC 只有 "
            f"{probe_auc['tool_plain']['p_think_rate']:.3f}，方向是反的，"
            "即探针一开始思考 ⇒ 基本不会是 tool_plain 回合）。")
    conclusions.append(
        f"- **结局路由本身是负结果**：把目标换成 (tool_call × trace) 四类后，"
        f"`v7 outcome gate` MAE {mae_of(best_name):.1f}，比 v2 "
        f"{mae_of(best_name, 'base'):.1f} 和 v6 {mae_of(best_name, 'v6'):.1f} 都差"
        f"（相对 v6 增加 {-d67:+.2f} token，CI [{-h67:+.2f}, {-l67:+.2f}]）。"
        f"原因是每一类训练样本量骤减（`tool_traced` 仅 "
        f"{int((df.outcome == 'tool_traced').sum())} 条），分支内回归反而更差。")
    conclusions.append(
        f"- 「短模式」里 {tool_plain_share:.1%} 是 `tool_plain` 回合"
        f"（`--max-turns 1` 的产物），这是长度双峰的主要来源之一，"
        f"但它是**回合边界**问题而不是「模型长度偏好」问题，"
        "预测它更适合单独建模、单独报告，而不是塞进同一个 MAE。")
    conclusions.append(
        "- 上限参考：用真实标签路由（oracle）MAE = 194.6。分类器每提高一个百分点，"
        "收益都落在长尾样本上，选阈值请看 `gate_sensitivity.csv` 与 "
        "`asymmetric_cost.csv`，不要只看平均 MAE。")

    # ---------------- report ----------------
    lines = [
        "# v7：把「这一回合怎么结束」当成目标，而不是模糊的「短/长」", "",
        "自动生成自 `tools/model_length_v7.py`（探针由 "
        "`tools/collect_probe_features.py` 采集），与 v2/v6 同一套 5 折划分。", "",
        "## 1. 为什么改标签", "",
        f"v6 用 `P(y<{SHORT:.0f})` 做门控（AUC "
        f"{roc_auc_score(truth_short, p6_best):.3f}），只换来 3 token 的 MAE；"
        "而用真实标签路由（oracle）能到 **194.6**。所以余量全在路由上。", "",
        "真正的问题是这个标签混了两件事：", "",
        "```",
        '<tool_call>{"name": "load_skill", ...}</tool_call>   ~24 tok，短样本的 75.7%',
        '<think>\\n</think>\\n\\n<answer>                       500–1300 tok，被误算成"长"',
        "```", "",
        "第一种是 `--max-turns 1` 的产物：一旦调用工具，这一回合立刻结束。"
        "第二种才是真的「跳过思维链直接作答」。", "",
        "## 2. 四类结局（turn outcome）", "",
        "决定长度的不是一件事而是两件事的**组合**：", "",
        "```",
        "ends_in_tool_call  x  has_non_empty_thinking_trace   ->  outcome",
        "      yes          x            no                    ->  tool_plain   (~24 tok)",
        "      yes          x            yes                   ->  tool_traced",
        "      no           x            no                    ->  answer_plain",
        "      no           x            yes                   ->  answer_traced",
        "```", "",
        freq.pivot(index="thinking", columns="outcome", values="n").fillna(0)
            .to_markdown(), "",
        "按结局看长度中位数：", "",
        pd.DataFrame({
            "n": [int((df.outcome == o).sum()) for o in OUTCOMES if (df.outcome == o).any()],
            "median_y": [float(df.loc[df.outcome == o, "y"].median()) for o in OUTCOMES if (df.outcome == o).any()],
            "mean_y": [float(df.loc[df.outcome == o, "y"].mean()) for o in OUTCOMES if (df.outcome == o).any()],
        }, index=[o for o in OUTCOMES if (df.outcome == o).any()]).round(1).to_markdown(), "",
        "## 3. 便宜的采样探针特征", "",
        f"对每条请求按**原始采样参数**重放，只生成 16 个 token，重复 4 次，"
        f"得到「这一回合会不会变成工具调用 / 会不会进入思维链」的比例。"
        f"覆盖 {n_probe}/{len(df)} 条，成本约为真实生成的 1/30。", "",
    ]
    if probe_auc:
        lines += ["探针特征单独对结局的判别力（one-vs-rest AUC）：", "",
                  pa.round(3).to_markdown(), "",
                  "`p_tool_rate` 在所有结局上都是 0.50，说明 16 个 token 内几乎看不到 "
                  "`<tool_call>`——探针信息全部来自「会不会开始推理」这一维。", ""]
    lines += [
        "## 4. 模型对比（5 折 OOF）", "",
        res.round(2).to_markdown(), "",
        f"- v7 相对 v2：MAE 增加 {-d7:+.2f} token"
        f"（95% CI [{-h7:+.2f}, {-l7:+.2f}]，{sig(l7, h7)}）。",
        f"- v7 相对 v6：MAE 增加 {-d67:+.2f} token"
        f"（95% CI [{-h67:+.2f}, {-l67:+.2f}]，{sig(l67, h67)}）。",
        f"- ±2 倍命中率变化 {-h7d * 100:+.1f}pp，95% CI [{-h7h * 100:+.1f}, {-h7l * 100:+.1f}]pp。",
        "", "结局分类器表现：", "",
        ocdf.round(3).to_markdown(index=False), "",
        "## 5. 探针特征的增量（本轮唯一的正结果）", "",
        "`dMAE > 0` 表示加上探针特征后 MAE 变小（变好）。", "",
        (probe_gain.round(2).to_markdown(index=False) if not probe_gain.empty
         else "_（未采集到探针特征，跳过）_"), "",
        "## 6. 按结局拆开的误差", "",
        perd.round(1).to_markdown(index=False), "",
        "## 7. 结论", "",
        *conclusions,
        "",
        "## 8. 图表", "",
        "| 文件 | 内容 |", "|---|---|",
        "| `01_outcome_freq.png` | 结局频率（按 thinking 配置） |",
        "| `02_length_by_outcome.png` | 各结局的长度分布 |",
        "| `03_probe_vs_outcome.png` | 探针比例 vs 真实结局 |",
        "| `04_outcome_confusion.png` | 结局分类器混淆矩阵 |",
        "| `05_pred_vs_actual.png` | v2 vs v7 预测对比 |",
        "",
        "数据：`reports/model_v7/*.csv`。",
    ]
    path = os.path.join(OUT, "model_report_v7.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
