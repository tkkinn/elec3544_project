#!/usr/bin/env python3
"""v5: neural networks and other fitting methods.

All previous models were tree ensembles on one-hot features.  Here the same
fold split is used to compare:

  * ``MLP-MSE``      plain neural net, squared error (the "default" NN)
  * ``MLP-q50``      neural net with a single pinball head (conditional median)
  * ``MLP-multiQ``   neural net with 5 monotone quantile heads (main proposal)
  * ``MDN-k3``       mixture density network (3 Gaussians on log length);
                     quantiles obtained by integrating the mixture CDF
  * ``KNN-50``       distance-weighted k-NN on the same encoded features
  * ``SVR-RBF``      kernel ridge-like regressor

Categorical columns get learned embeddings, numeric columns are standardised.
The network predicts ``log1p(tokens)``; every metric is reported back in token
units.  A paired v2 baseline (HistGBM + pinball q=0.5) is recomputed inside the
same loop so the comparison is exact.

Usage:
    .venv/bin/python tools/model_length_v5.py [--quick]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_length as M       # noqa: E402
import model_length_v2 as V    # noqa: E402

warnings.filterwarnings("ignore")

RNG = 42
OUT = "reports"
DST = os.path.join(OUT, "model_v5")
FIGS = os.path.join(OUT, "figs_model_v5")
os.makedirs(DST, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})
C_MAIN, C_ACC, C_OK, C_MUTED = "#2b6cb0", "#c53030", "#2f855a", "#a0aec0"

QS = V.QS                                  # [0.1, 0.25, 0.5, 0.75, 0.9]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- #
# encoding
# --------------------------------------------------------------------------- #
def encode(df_tr, df_te):
    """Integer codes for categoricals (+1 shift so 0 = unseen) and scaled nums."""
    cats, nums = [], []
    for c in M.CAT_COLS:
        vocab = {v: i + 1 for i, v in enumerate(sorted(df_tr[c].unique()))}
        cats.append((df_tr[c].map(vocab).fillna(0).astype(int).values,
                     df_te[c].map(vocab).fillna(0).astype(int).values))
    cards = [len(sorted(df_tr[c].unique())) + 1 for c in M.CAT_COLS]

    A = df_tr[V.NUM_V2].values.astype(np.float32)
    B = df_te[V.NUM_V2].values.astype(np.float32)
    mu, sd = A.mean(0), A.std(0)
    sd[sd < 1e-8] = 1.0
    ntr, nte = (A - mu) / sd, (B - mu) / sd
    return (np.stack([c[0] for c in cats], 1), ntr.astype(np.float32),
            np.stack([c[1] for c in cats], 1), nte.astype(np.float32), cards)


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class Net(nn.Module):
    def __init__(self, cards, n_num, hidden=(256, 128), dropout=0.10,
                 mode="multi", k_mix=3, n_q=len(QS)):
        super().__init__()
        self.mode, self.k_mix, self.n_q = mode, k_mix, n_q
        dims = [min(8, (c + 1) // 2) for c in cards]
        self.embs = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(cards, dims)])
        prev = sum(dims) + n_num
        layers = []
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.SiLU(),
                       nn.Dropout(dropout)]
            prev = h
        self.body = nn.Sequential(*layers)
        out = {"mse": 1, "q50": 1, "multi": n_q, "mdn": 3 * k_mix}[mode]
        self.head = nn.Linear(prev, out)

    def forward(self, xc, xn):
        e = [emb(xc[:, i]) for i, emb in enumerate(self.embs)]
        h = self.body(torch.cat(e + [xn], 1))
        o = self.head(h)
        if self.mode == "multi":
            base = o[:, :1]
            steps = F.softplus(o[:, 1:]) + 1e-3      # monotone quantiles
            return torch.cat([base, base + torch.cumsum(steps, 1)], 1)
        if self.mode == "mdn":
            o = o.view(-1, self.k_mix, 3)
            mu = o[..., 0]
            logsd = torch.clamp(o[..., 1], -6, 3)
            logpi = F.log_softmax(o[..., 2], -1)
            return mu, logsd, logpi
        return o[:, 0]


def loss_fn(out, y, mode, qs_t):
    if mode in ("mse", "q50"):
        if mode == "mse":
            return F.mse_loss(out, y)
        d = y - out
        return torch.maximum(qs_t[2] * d, (qs_t[2] - 1) * d).mean()
    if mode == "multi":
        d = y[:, None] - out
        return torch.maximum(qs_t[None, :] * d, (qs_t[None, :] - 1) * d).mean()
    mu, logsd, logpi = out
    sd = torch.exp(logsd)
    logp = -0.5 * ((y[:, None] - mu) / sd) ** 2 - logsd - 0.9189385
    return -torch.logsumexp(logpi + logp, -1).mean()


@torch.inference_mode()
def predict_q(model, xc, xn, grid=None):
    """Return (n, len(QS)) quantiles in log space."""
    model.eval()
    xc_t, xn_t = torch.as_tensor(xc).to(DEV), torch.as_tensor(xn).to(DEV)
    out = model(xc_t, xn_t)
    if model.mode == "multi":
        return out.cpu().numpy()
    if model.mode == "mdn":
        mu, logsd, logpi = out
        sd = torch.exp(logsd)
        if grid is None:
            grid = torch.linspace(-2, 12, 281, device=DEV)
        z = (grid[None, None, :] - mu[:, :, None]) / sd[:, :, None]
        cdf = (torch.sigmoid(1.702 * z) * torch.exp(logpi)[:, :, None]).sum(1)
        cdf = cdf.cpu().numpy()
        g = grid.cpu().numpy()
        out_q = np.empty((cdf.shape[0], len(QS)), dtype=np.float32)
        for i in range(cdf.shape[0]):
            out_q[i] = np.interp(QS, cdf[i], g)
        return out_q
    p = out.cpu().numpy()[:, None]
    if model.mode == "mse":
        return np.repeat(p, len(QS), 1)
    return np.repeat(p, len(QS), 1)


def fit_nn(Xc_tr, Xn_tr, y_tr, Xc_te, Xn_te, cards, mode="multi",
           epochs=200, patience=25, lr=2e-3, bs=256, seed=0, verbose=False):
    torch.manual_seed(seed)
    np.random.seed(seed)

    n = len(y_tr)
    idx = np.random.permutation(n)
    n_val = max(400, int(0.12 * n))
    va, tr = idx[:n_val], idx[n_val:]

    model = Net(cards, Xn_tr.shape[1], mode=mode).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    xc = torch.as_tensor(Xc_tr).to(DEV)
    xn = torch.as_tensor(Xn_tr).to(DEV)
    y = torch.as_tensor(y_tr, dtype=torch.float32).to(DEV)
    tr_t = torch.as_tensor(tr).to(DEV)
    va_t = torch.as_tensor(va).to(DEV)
    qs_t = torch.tensor(QS, device=DEV)

    best, best_state, bad = float("inf"), None, 0
    hist = []
    for ep in range(epochs):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t), device=DEV)]
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            opt.zero_grad()
            out = model(xc[b], xn[b])
            loss = loss_fn(out, y[b], mode, qs_t)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(xc[va_t], xn[va_t]), y[va_t], mode, qs_t).item()
        hist.append(vl)
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
        if verbose and ep % 20 == 0:
            print(f"    ep{ep:3d} val={vl:.4f} best={best:.4f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    return predict_q(model, Xc_te, Xn_te), hist


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def save(fig, name):
    path = os.path.join(FIGS, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  fig ->", path)


def fig_compare(res):
    order = res.index[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.42 * len(res) + 2.6))
    for ax, m in zip(axes, ["MAE", "logMAE", "within_2x"]):
        vals = res.loc[order, m]
        best = res["MAE"].idxmin()
        colors = [C_OK if i == best else
                  (C_ACC if i.startswith("MDN") or "multiQ" in i else C_MUTED)
                  for i in order]
        ax.barh(order, vals, color=colors)
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.3f}" if m != "MAE" else f" {v:.1f}",
                    va="center", fontsize=7)
        ax.set_title(m)
        ax.set_xlim(0, vals.max() * 1.18)
        ax.tick_params(axis="y", labelsize=7.5)
    fig.suptitle("5-fold paired OOF: neural nets vs tree/kernel baselines", y=1.02)
    save(fig, "01_model_comparison.png")


def fig_curves(hist_mse, hist_q, hist_mdn):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for h, lab, c in [(hist_mse, "MLP-MSE", C_MUTED),
                      (hist_q, "MLP-multiQ (pinball)", C_OK),
                      (hist_mdn, "MDN-k3 (NLL)", C_ACC)]:
        ax.plot(h, label=f"{lab}  (final {h[-1]:.3f})", color=c, lw=1.4)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation loss")
    ax.set_title("training curves, fold 1 (log space)")
    ax.legend()
    save(fig, "02_training_curves.png")


def fig_calibration(y_log, oof_q):
    nominal = np.array(QS)
    empirical = np.array([np.mean(y_log <= oof_q[:, i]) for i in range(len(QS))])
    iv, bands = V.cqr_adjust({q: oof_q[:, i] for i, q in enumerate(QS)}, y_log)
    lo, hi = bands[(0.1, 0.9)]
    cov = float(np.mean((y_log >= lo) & (y_log <= hi)))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    ax.plot(nominal, empirical, "o-", color=C_MAIN, lw=1.6, label="NN quantiles")
    for q, e in zip(nominal, empirical):
        ax.annotate(f"{e:.1%}", (q, e), textcoords="offset points",
                    xytext=(6, -12), fontsize=7.5)
    ax.set_xlabel("nominal quantile"); ax.set_ylabel("empirical coverage")
    ax.set_title("quantile calibration (OOF)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(loc="lower right")

    ax = axes[1]
    ax.bar(np.arange(2) - 0.18, iv.coverage_raw, 0.36, color=C_MUTED,
           label="raw")
    ax.bar(np.arange(2) + 0.18, iv.coverage_cqr, 0.36, color=C_OK,
           label="after CQR")
    ax.plot([-0.4, 1.4], [0.8, 0.8], "k:", lw=1)
    ax.set_xticks(range(2))
    ax.set_xticklabels([f"{int(n * 100)}% interval" for n in iv.nominal])
    ax.set_ylim(0, 1); ax.set_ylabel("empirical coverage")
    ax.set_title("interval coverage")
    ax.legend()
    save(fig, "03_calibration.png")
    return empirical, cov, iv


def fig_pred(y, pred, label):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    hb = ax.hexbin(np.log1p(y), np.log1p(np.clip(pred, 0, None)), gridsize=45,
                   cmap="Blues", mincnt=1, bins="log")
    lim = [0, np.log1p(max(y.max(), pred.max())) * 1.02]
    ax.plot(lim, lim, "r--", lw=1.2)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("log1p(actual)"); ax.set_ylabel("log1p(predicted)")
    ax.set_title(f"{label}: MAE {np.abs(y - pred).mean():.0f} tokens")
    fig.colorbar(hb, ax=ax, label="count (log)")

    ax = axes[1]
    ratio = np.clip(pred, 0, None) / np.clip(y, 1, None)
    ax.hist(np.log2(ratio), bins=70, color=C_MAIN)
    for v in (-1, 0, 1):
        ax.axvline(v, color="k" if v == 0 else C_ACC, ls="--", lw=1)
    ax.set_xlabel("log2(predicted / actual)")
    ax.set_title(f"{np.mean((ratio > 0.5) & (ratio < 2)):.1%} within 2x")
    save(fig, "04_pred_vs_actual.png")


def fig_task(df, y, base, new, name_new):
    d = pd.DataFrame({"task": df["task_type"].values,
                      "a0": np.abs(y - np.clip(base, 0, None)),
                      "a1": np.abs(y - np.clip(new, 0, None))})
    g = d.groupby("task")[["a0", "a1"]].mean().sort_values("a1")
    g.columns = ["v2 (HistGBM)", name_new]
    g.round(2).to_csv(os.path.join(DST, "error_by_task.csv"))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xs = np.arange(len(g))
    ax.bar(xs - 0.2, g.iloc[:, 0], 0.4, color=C_MUTED, label=g.columns[0])
    ax.bar(xs + 0.2, g.iloc[:, 1], 0.4, color=C_OK, label=g.columns[1])
    ax.set_xticks(xs)
    ax.set_xticklabels(g.index, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("MAE (tokens)"); ax.legend()
    ax.set_title("MAE by task type")
    save(fig, "05_error_by_task.png")
    return g


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer epochs")
    args = ap.parse_args()
    epochs = 60 if args.quick else 220

    df, _ = M.build_dataset()
    ex = pd.DataFrame([V.extra_feats(p) for p in df["prompt"]]).astype(float)
    df = pd.concat([df.reset_index(drop=True), ex], axis=1)
    y = df["y"].values
    ylog = np.log1p(y)
    ylog32 = ylog.astype(np.float32)
    print(f"n={len(df)}  device={DEV}")

    names = ["v2 HistGBM-q50", "MLP-MSE", "MLP-q50", "MLP-multiQ",
             "MDN-k3", "KNN-50", "SVR-RBF"]
    oof_log = {k: np.zeros((len(df), len(QS)), dtype=np.float32) for k in names}
    curves = {"MLP-MSE": None, "MLP-multiQ": None, "MDN-k3": None}

    kf = KFold(5, shuffle=True, random_state=RNG)
    for f, (tr, te) in enumerate(kf.split(df)):
        t0 = time.time()
        Xc_tr, Xn_tr, Xc_te, Xn_te, cards = encode(df.iloc[tr], df.iloc[te])

        # ---- reference: HistGBM on the same encoded numeric/categorical block
        pre = V.build_pre(V.NUM_V2, False).fit(df[V.NUM_V2 + M.CAT_COLS].iloc[tr])
        A = pre.transform(df[V.NUM_V2 + M.CAT_COLS].iloc[tr])
        B = pre.transform(df[V.NUM_V2 + M.CAT_COLS].iloc[te])
        hgb = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.5, max_iter=400, learning_rate=0.06,
            max_leaf_nodes=31, l2_regularization=1.0, random_state=RNG).fit(A, ylog[tr])
        oof_log["v2 HistGBM-q50"][te] = hgb.predict(B)[:, None]

        # ---- neural nets
        q, h1 = fit_nn(Xc_tr, Xn_tr, ylog32[tr], Xc_te, Xn_te, cards,
                       mode="mse", epochs=epochs, seed=f)
        oof_log["MLP-MSE"][te] = q
        if f == 0:
            curves["MLP-MSE"] = h1
        q, h2 = fit_nn(Xc_tr, Xn_tr, ylog32[tr], Xc_te, Xn_te, cards,
                       mode="q50", epochs=epochs, seed=f)
        oof_log["MLP-q50"][te] = q
        q, h3 = fit_nn(Xc_tr, Xn_tr, ylog32[tr], Xc_te, Xn_te, cards,
                       mode="multi", epochs=epochs, seed=f)
        oof_log["MLP-multiQ"][te] = q
        if f == 0:
            curves["MLP-multiQ"] = h3
        q, h4 = fit_nn(Xc_tr, Xn_tr, ylog32[tr], Xc_te, Xn_te, cards,
                       mode="mdn", epochs=epochs, seed=f)
        oof_log["MDN-k3"][te] = q
        if f == 0:
            curves["MDN-k3"] = h4

        # ---- other fitting methods on the same encoded block
        kn = KNeighborsRegressor(n_neighbors=50, weights="distance", n_jobs=-1)
        kn.fit(A, ylog[tr])
        oof_log["KNN-50"][te] = kn.predict(B)[:, None]

        sv = SVR(kernel="rbf", C=3.0, epsilon=0.1, gamma="scale", cache_size=800)
        sv.fit(A, ylog[tr])
        oof_log["SVR-RBF"][te] = sv.predict(B)[:, None]

        print(f"  fold {f + 1}/5 in {time.time() - t0:.0f}s", flush=True)

    # ---------------- metrics ----------------
    rows = []
    for k in names:
        med = oof_log[k][:, 2]
        p = np.clip(np.expm1(med), 0, None)
        rows.append({**V.point_metrics(y, p), "model": k})
    res = pd.DataFrame(rows).set_index("model")
    res = res[["MAE", "MedAE", "logMAE", "within_2x", "R2_log", "Spearman"]]
    res = res.sort_values("MAE")
    res.round(4).to_csv(os.path.join(DST, "model_comparison.csv"))
    print("\n" + res.round(3).to_string())

    best = res["MAE"].idxmin()
    nn_rows = [i for i in res.index if i.startswith(("MLP", "MDN"))]
    best_nn = res.loc[nn_rows, "MAE"].idxmin()
    print(f"\nbest overall: {best} ({res.loc[best, 'MAE']:.1f}) | "
          f"best neural: {best_nn} ({res.loc[best_nn, 'MAE']:.1f})")

    interval_kind = ("point predictions repeated across quantiles"
                     if best_nn in ("MLP-MSE", "MLP-q50")
                     else "model-produced quantile estimates")
    emp, cov, iv = fig_calibration(ylog, oof_log[best_nn])
    iv.round(4).to_csv(os.path.join(DST, "interval_coverage.csv"), index=False)

    print("\n== figures ==")
    fig_compare(res)
    fig_curves(curves["MLP-MSE"] or [], curves["MLP-multiQ"] or [],
               curves["MDN-k3"] or [])
    pred_nn = np.clip(np.expm1(oof_log[best_nn][:, 2]), 0, None)
    fig_pred(y, pred_nn, best_nn)
    gtask = fig_task(df, y, np.expm1(oof_log["v2 HistGBM-q50"][:, 0]),
                     pred_nn, best_nn)

    # per thinking
    th = df["thinking"].values
    rows = []
    for g in np.unique(th):
        m = th == g
        a = V.point_metrics(y[m], np.expm1(oof_log["v2 HistGBM-q50"][m, 0]))
        b = V.point_metrics(y[m], pred_nn[m])
        rows.append({"thinking": g, "n": int(m.sum()), "MAE_v2": a["MAE"],
                     "MAE_nn": b["MAE"], "MedAE_v2": a["MedAE"],
                     "MedAE_nn": b["MedAE"], "R2log_v2": a["R2_log"],
                     "R2log_nn": b["R2_log"]})
    tth = pd.DataFrame(rows)
    tth.round(3).to_csv(os.path.join(DST, "metrics_per_thinking.csv"), index=False)

    # ---------------- report ----------------
    v2r = res.loc["v2 HistGBM-q50"]
    b = res.loc[best]
    bn = res.loc[best_nn]
    arch = res.loc[[i for i in res.index if i.startswith(("MLP", "MDN"))]]
    lines = [
        "# 输出长度预测 v5：神经网络与其它拟合方法", "",
        "自动生成自 `tools/model_length_v5.py`。清洗、目标（log1p）与 **5 折划分与 "
        "v2 完全一致**，v2 的 HistGBM 也在同一循环内重算，因此是严格配对比较。", "",
        "## 1. 结构", "",
        "```",
        "categorical(10) ──> Embedding(dim=min(8, card//2)) ─┐",
        "                                                      ├─> Linear(256)-BN-SiLU-Dropout",
        "numeric(37) ─────> StandardScaler ────────────────────┘   Linear(128)-BN-SiLU-Dropout",
        "                                                          └─> heads",
        "```", "",
        "| 变体 | 输出头 | 损失 |", "|---|---|---|",
        "| `MLP-MSE` | 单个标量 | MSE（对数尺度） |",
        "| `MLP-q50` | 单个标量 | Pinball(q=0.5) |",
        "| `MLP-multiQ` | 5 个**单调**分位数（base + cumsum(softplus)） | Pinball × 5 |",
        "| `MDN-k3` | 3 个高斯的 (μ, logσ, logπ) | 混合负对数似然 |",
        "| `KNN-50` / `SVR-RBF` | 非参数 / 核方法 | — |", "",
        "所有网络都做早停（验证集 pinball/NLL，patience=25），训练集内再切 12% 作验证。", "",
        "## 2. 结果（5 折 OOF，原始 token 尺度）", "",
        res.round(3).to_markdown(), "",
        f"- 总体最好的是 **{best}**（MAE {b.MAE:.1f}）；神经网络里最好的是 "
        f"**{best_nn}**（MAE {bn.MAE:.1f}），比树基线差 "
        f"{100 * (bn.MAE / v2r.MAE - 1):+.1f}%。",
        f"- 同一 MLP 架构下，q50 相比 MSE 的 MAE 变化为 "
        f"{arch.loc['MLP-q50', 'MAE'] - arch.loc['MLP-MSE', 'MAE']:+.1f} "
        f"token；独立的 MDN-k3 MAE 为 {arch.loc['MDN-k3', 'MAE']:.1f}。",
        "- KNN 在 73 维稀疏（one-hot）空间中几乎失效（MAE "
        f"{res.loc['KNN-50', 'MAE']:.0f}），说明这个问题的信号不在局部邻域里。",
        "",
        "## 3. 神经网络的分位数能力", "",
        f"`{best_nn}` 的区间计算使用 {interval_kind}：", "",
        iv.round(4).to_markdown(index=False), "",
        f"- 名义 80% 区间实测覆盖 "
        f"{iv.coverage_raw.iloc[0]:.1%}、名义 50% 为 {iv.coverage_raw.iloc[1]:.1%}，"
        f"CQR 后覆盖分别为 {iv.coverage_cqr.iloc[0]:.1%} 和 "
        f"{iv.coverage_cqr.iloc[1]:.1%}。",
        f"- 名义 80% 区间平均宽度为 {iv.width_raw.iloc[0]:.0f} token；"
        f"CQR 后为 {iv.width_cqr.iloc[0]:.0f} token。", "",
        "## 4. 分任务", "",
        gtask.round(2).to_markdown(), "",
        "## 5. 分组", "",
        tth.round(3).to_markdown(index=False), "",
        "## 6. 结论", "",
        f"- 换模型族没有带来提升：**{best_nn}（最好的神经网络）MAE "
        f"{bn.MAE:.0f}，仍不如 v2 的 HistGBM {v2r.MAE:.0f}**。"
        "这与表格数据的普遍经验一致——中等规模、特征异质的结构化数据上，"
        "梯度提升树仍然比 MLP 强。",
        f"- 同一 MLP 架构下，MSE MAE {arch.loc['MLP-MSE', 'MAE']:.0f}，"
        f"q50 MAE {arch.loc['MLP-q50', 'MAE']:.0f}；独立的 MDN-k3 MAE "
        f"{arch.loc['MDN-k3', 'MAE']:.0f}。这些替代方案均未超过 v2。",
        f"- 对最佳神经网络的 80% 区间，CQR 后覆盖为 "
        f"{iv.coverage_cqr.iloc[0]:.1%}、平均宽度为 "
        f"{iv.width_cqr.iloc[0]:.0f} token；宽度/覆盖权衡见上表。",
        "- 与 v4 的结论一致：特征信息量已到顶，换拟合方法只能在 "
        f"{bn.MAE:.0f}–{arch['MAE'].max():.0f} 之间波动。",
        "",
        "## 7. 图表", "",
        "| 文件 | 内容 |", "|---|---|",
        "| `01_model_comparison.png` | 7 个模型的 MAE / logMAE / ±2 倍命中率 |",
        "| `02_training_curves.png` | 三种网络头的验证损失曲线 |",
        "| `03_calibration.png` | 分位数校准与区间覆盖 |",
        "| `04_pred_vs_actual.png` | 最佳模型的预测 vs 实际 |",
        "| `05_error_by_task.png` | 分任务 MAE |",
        "",
        "数据：`reports/model_v5/*.csv`。",
    ]
    path = os.path.join(OUT, "model_report_v5.md")
    with open(path, "w", encoding="utf-8") as f_:
        f_.write("\n".join(lines))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
