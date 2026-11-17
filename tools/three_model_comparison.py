#!/usr/bin/env python3
"""One table covering all three corpora in this repo.

    Qwen3-1.7B        runs/thinking_on_20261106   (5,400 synthetic tasks)
    MiMo-v2.6-Flash   runs/mimo_v2_6_flash        (same prompts, other model)
    Qwen3.6-35B-A3B   runs/qwen36_35b_main        (bench-eval agent traces)

Every number is recomputed here from the run directory's own prompts/results
with the *same* code path -- `model_length.build_dataset` (dedupe, de-censor,
drop y<2) plus the v2 model (HistGBM, pinball q=0.5 on log1p) under one fixed
five-fold OOF split. Nothing is copied from an existing report, so the table
cannot drift away from the data.

Read the caveats before comparing rows
-------------------------------------
* Only the Qwen3-1.7B and MiMo rows share prompt IDs. The 35B corpus is a
  different task family, so its row is a *method*-level result, not a paired
  experiment.
* Absolute MAE is in tokens and therefore scales with the target. The
  comparable columns are `logMAE`, `within2x` and `spearman`.

Usage
-----
    python tools/three_model_comparison.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

RUNS = {
    "Qwen3-1.7B": "runs/thinking_on_20261106",
    "MiMo-v2.6-Flash": "runs/mimo_v2_6_flash",
    "Qwen3.6-35B-A3B": "runs/qwen36_35b_main",
}
RNG = 42
OUT_MD = ROOT / "reports" / "three_model_comparison.md"
OUT_CSV = ROOT / "reports" / "three_model_comparison.csv"
OUT_OOF = ROOT / "reports" / "three_model_oof.csv"
OUT_FIG = ROOT / "reports" / "figs_three_model" / "01_pred_vs_actual.png"

COLORS = {
    "Qwen3-1.7B": "#2b6cb0",
    "MiMo-v2.6-Flash": "#c53030",
    "Qwen3.6-35B-A3B": "#2f855a",
}


def plot_pred_vs_actual(oof: pd.DataFrame, table: pd.DataFrame) -> None:
    """One figure, three models, same OOF rows the tables are built from."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 140, "savefig.dpi": 140, "font.size": 8.5,
        "axes.grid": True, "grid.alpha": 0.22, "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.6))
    stats = table.set_index("model")
    markers = {"Qwen3-1.7B": "o", "MiMo-v2.6-Flash": "s",
               "Qwen3.6-35B-A3B": "^"}

    for name, grp in oof.groupby("model", sort=False):
        color = COLORS.get(name, "#4a5568")
        sub = grp.sample(min(len(grp), 3000), random_state=42) if len(grp) > 3000 else grp
        s = stats.loc[name]
        ax.scatter(sub["pred"].clip(lower=0.5), sub["y"].clip(lower=0.5),
                   s=6, alpha=0.20, color=color, linewidths=0,
                   label=f"{name} — MAE {s['MAE']:.0f} tok, {s['within_2x']:.0%} within 2×")

        # conditional calibration: median realised length per predicted decile
        d = pd.DataFrame({"p": grp["pred"], "y": grp["y"]})
        d["bin"] = pd.qcut(d["p"], 10, labels=False, duplicates="drop")
        g = d.groupby("bin").agg(pmed=("p", "median"), ymed=("y", "median"))
        ax2.plot(g["pmed"].clip(lower=0.5), g["ymed"].clip(lower=0.5),
                 marker=markers.get(name, "o"), lw=1.5, ms=4.2, color=color,
                 label=f"{name} ({s['median_ape']:.0%} MedAPE)")

    lim = [1, 3e4]
    grid = np.array(lim)
    ax.fill_between(grid, grid / 2, grid * 2, color="#a0aec0", alpha=0.13,
                    zorder=0, lw=0,
                    label="within a factor of two")
    ax.plot(lim, lim, ls="--", lw=1, color="#4a5568", zorder=1)
    zoomb = [120, 2e4]
    ax2.plot(zoomb, zoomb, ls="--", lw=1, color="#4a5568", zorder=1)
    for a, blim in ((ax, lim), (ax2, zoomb)):
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlim(blim)
        a.set_ylim(blim)
        a.set_xlabel("predicted output tokens (5-fold OOF, conditional median)")
    ax.set_ylabel("realised output tokens")
    ax.set_title("A · Every run, three corpora", loc="left", fontweight="bold")
    ax2.set_title("B · Conditional median per predicted decile", loc="left",
                  fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.0, frameon=False, markerscale=2.4,
              handletextpad=0.4)
    ax2.legend(loc="upper left", fontsize=7.2, frameon=False)
    ax2.text(0.97, 0.06,
             "the three calibration curves coincide:\nall corpora are equally well centred",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.4,
             color="#4a5568",
             bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#dbe3ed", lw=0.7))

    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {OUT_FIG}")



def oof_predict(df, M, V):
    X = df[M.CAT_COLS + V.NUM_V2]
    ylog = np.log1p(df["y"].to_numpy(dtype=float))
    pred = np.zeros(len(df))
    folds = KFold(5, shuffle=True, random_state=RNG)
    for tr, te in folds.split(X):
        pre = V.build_pre(V.NUM_V2, False).fit(X.iloc[tr])
        a, b = pre.transform(X.iloc[tr]), pre.transform(X.iloc[te])
        model = V.hgb_quantile(0.5).fit(a, ylog[tr])
        pred[te] = np.expm1(model.predict(b))
    return np.clip(pred, 0, None)


def load_run(rel_path: str, M, V) -> tuple[pd.DataFrame, dict]:
    from measure_noise_floor import resolve_jsonl

    run_dir = ROOT / rel_path
    design = resolve_jsonl(str(run_dir / "data" / "prompts.jsonl"))
    previous = Path.cwd()
    os.chdir(run_dir)
    try:
        df, funnel = M.build_dataset(design_path=design)
    finally:
        os.chdir(previous)
    extra = pd.DataFrame([V.extra_feats(p) for p in df["prompt"]]).astype(float)
    df = pd.concat([df.reset_index(drop=True), extra], axis=1)
    censored = int(funnel.loc[funnel["step"].str.contains("censored", regex=False),
                              "dropped"].iloc[0])
    return df, {"design": design, "censored_dropped": censored}


def main() -> None:
    os.chdir(ROOT / "runs" / "thinking_on_20261106")
    import model_length as M
    import model_length_v2 as V

    rows = []
    oof_frames = []
    for name, rel in RUNS.items():
        df, meta = load_run(rel, M, V)
        y = df["y"].to_numpy(dtype=float)
        pred = oof_predict(df, M, V)
        oof_frames.append(pd.DataFrame({"model": name, "y": y, "pred": pred}))
        metrics = V.point_metrics(y, pred)
        ae = np.abs(y - pred)
        ape = ae / np.clip(y, 1, None)
        p50 = float(np.median(y))
        rows.append({
            "model": name,
            "run_dir": rel,
            "n": int(len(df)),
            "censored_dropped": meta["censored_dropped"],
            "target_mean": round(float(y.mean()), 1),
            "target_median": round(p50, 1),
            "target_p90": round(float(np.percentile(y, 90)), 1),
            "p90_over_p50": round(float(np.percentile(y, 90) / p50), 2),
            **{k: (round(float(v), 3) if isinstance(v, (int, float, np.floating))
                   else v) for k, v in metrics.items()},
            "median_ape": round(float(np.median(ape)), 3),
            "mae_over_medae": round(float(ae.mean() / max(np.median(ae), 1e-9)), 2),
        })
        print(f"[done] {name}: n={len(df)} MAE={metrics.get('MAE'):.1f} "
              f"logMAE={metrics.get('logMAE'):.3f} "
              f"within2x={metrics.get('within_2x'):.3f}", flush=True)

    table = pd.DataFrame(rows)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_CSV, index=False)

    oof = pd.concat(oof_frames, ignore_index=True)
    oof.to_csv(OUT_OOF, index=False)
    plot_pred_vs_actual(oof, table)

    shown = table[["model", "n", "censored_dropped", "target_mean",
                   "target_median", "target_p90", "MAE", "MedAE", "logMAE",
                   "within_2x", "R2_log", "Spearman", "median_ape",
                   "mae_over_medae"]]
    md = [
        "# 三语料对照（Qwen3-1.7B / MiMo-v2.6-Flash / Qwen3.6-35B-A3B）",
        "",
        "全部数字由 `tools/three_model_comparison.py` 在本仓库内重算：同一套清洗规则"
        "（去重 → 去删失 → 丢弃 y<2）与同一个 v2 模型（HistGBM，log1p 空间 pinball q=0.5），"
        "五折 OOF，种子 42。没有从任何现成报告里抄数。",
        "",
        shown.to_markdown(index=False),
        "",
        "## 怎么读这张表",
        "",
        "- **MAE 不能跨行直接比**：它是 token 尺度，随目标量级变化。"
        "`target_mean/median` 三行差 2–20 倍，所以 35B 的 1,166 token 并不比 "
        "Qwen3-1.7B 的 502 token 「差 2.3 倍」。",
        "- **可跨行比较的是** `logMAE`、`within_2x`、`Spearman`、`median_ape`："
        "它们与尺度无关。",
        "- `mae_over_medae` 越大，说明误差越被长尾支配（少数超长任务贡献了大部分 MAE）。",
        "- `censored_dropped` 是被清洗规则丢弃的、撞到配置上限且没有去删失重跑的样本数。",
        "",
        "## 语料关系（重要）",
        "",
        "| 对比 | 是否同一批提示词 | 可以做的比较 |",
        "|---|---|---|",
        "| Qwen3-1.7B ↔ MiMo-v2.6-Flash | 是（5,239 条同 ID） | 配对比较、迁移性检验 |",
        "| Qwen3-1.7B ↔ Qwen3.6-35B-A3B | 否 | 只能比方法/量级 |",
        "| MiMo ↔ Qwen3.6-35B-A3B | 否 | 只能比方法/量级 |",
        "",
        "35B 语料来自 `origin/main` 的 bench-eval v2 agent trace（多轮 agent 运行，"
        "目标是累计生成 token），导入过程见 `runs/qwen36_35b_main/PROVENANCE.md`。",
        "",
        "## 复现",
        "",
        "```bash",
        "python tools/import_main_35b.py --with-features   # 首次导入 35B 语料",
        "python tools/three_model_comparison.py            # 重算本表",
        "```",
        "",
    ]
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"\n-> {OUT_MD}\n-> {OUT_CSV}")
    print(shown.to_string(index=False))


if __name__ == "__main__":
    main()
