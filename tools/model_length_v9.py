#!/usr/bin/env python3
"""Compare calibrated multi-band short-output prediction with v2 and v6.

Run from the experiment directory, for example:
    .venv/bin/python ../../tools/model_length_v9.py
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_length as M  # noqa: E402
import model_length_v2 as V  # noqa: E402

warnings.filterwarnings("ignore")

RNG = 42
OUT = "reports"
DST = os.path.join(OUT, "model_v9")
FIGS = os.path.join(OUT, "figs_model_v9")
EDGES = (32.0, 128.0, 512.0)
BAND_NAMES = ("2–32", "33–128", "129–512", ">512")
GATE_THRESHOLDS = (0.5, 0.6, 0.7, 0.8)
os.makedirs(DST, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)


def q50():
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=0.5, max_iter=400,
        learning_rate=0.06, max_leaf_nodes=31,
        l2_regularization=1.0, random_state=RNG)


def classifier():
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.06, max_leaf_nodes=15,
        l2_regularization=1.0, random_state=RNG)


def band_ids(y: np.ndarray) -> np.ndarray:
    return np.digitize(y, EDGES, right=True)


def token_predictions(log_predictions: np.ndarray) -> np.ndarray:
    return np.clip(np.expm1(log_predictions), 0, None)


def class_probabilities(model, transformed: np.ndarray, n_classes: int) -> np.ndarray:
    probabilities = np.zeros((len(transformed), n_classes), dtype=float)
    predicted = model.predict_proba(transformed)
    for column, label in enumerate(model.classes_):
        probabilities[:, int(label)] = predicted[:, column]
    return probabilities


def calibration_metrics(y_class: np.ndarray,
                        probabilities: np.ndarray) -> dict[str, float]:
    one_hot = np.eye(len(BAND_NAMES))[y_class]
    ece = []
    for cls in range(len(BAND_NAMES)):
        p = probabilities[:, cls]
        observed = one_hot[:, cls]
        class_ece = 0.0
        for lo in np.linspace(0, 0.9, 10):
            hi = lo + 0.1
            mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
            if mask.any():
                class_ece += mask.mean() * abs(p[mask].mean() -
                                               observed[mask].mean())
        ece.append(class_ece)
    return {
        "multiclass_brier": float(np.mean(np.sum((probabilities - one_hot) ** 2,
                                                 axis=1))),
        "macro_classwise_ece": float(np.mean(ece)),
    }


def bin_error_table(y: np.ndarray, predictions: dict[str, np.ndarray]
                    ) -> pd.DataFrame:
    actual_band = band_ids(y)
    rows = []
    for name, pred in predictions.items():
        log_bias = np.log1p(pred) - np.log1p(y)
        ratio = (pred + 1) / (y + 1)
        for idx, band in enumerate(BAND_NAMES):
            mask = actual_band == idx
            rows.append({
                "model": name,
                "actual_band": band,
                "n": int(mask.sum()),
                "MAE": float(np.mean(np.abs(pred[mask] - y[mask]))),
                "mean_log_bias_pred_minus_actual": float(log_bias[mask].mean()),
                "geometric_ratio_pred_plus1_over_actual_plus1":
                    float(np.exp(log_bias[mask].mean())),
                "overestimate_rate": float(np.mean(pred[mask] > y[mask])),
            })
    return pd.DataFrame(rows)


def make_figures(y: np.ndarray, predictions: dict[str, np.ndarray],
                 errors: pd.DataFrame, metrics: pd.DataFrame,
                 low_gate_coverage: pd.DataFrame) -> None:
    compared = [
        "v2 baseline", "v6 binary gate",
        "multi-band gate 0.7", "low-band gate raw 0.1",
    ]
    colors = ("#2b6cb0", "#2f855a", "#805ad5", "#c53030")
    x = np.arange(len(BAND_NAMES))
    width = 0.19
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    handles = []
    for i, (name, color) in enumerate(zip(compared, colors)):
        subset = (errors[errors["model"] == name]
                  .set_index("actual_band").reindex(BAND_NAMES))
        offset = (i - (len(compared) - 1) / 2) * width
        bars = axes[0].bar(x + offset, subset["mean_log_bias_pred_minus_actual"],
                           width, color=color, label=name)
        handles.append(bars)
        axes[1].bar(x + offset, subset["overestimate_rate"],
                    width, color=color, label=name)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_ylabel("Mean log bias (predicted − actual)")
    axes[0].set_title("Bias by actual output band")
    axes[1].set_ylabel("Fraction overestimated")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Overestimation rate by actual output band")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(BAND_NAMES)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    fig.legend(handles, compared, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(os.path.join(FIGS, "01_error_by_actual_band.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    raw_coverage = low_gate_coverage[
        low_gate_coverage["probabilities"] == "raw"
    ].sort_values("threshold")
    thresholds = raw_coverage["threshold"].to_numpy()
    low_mae = [
        errors.loc[
            (errors["model"] == f"low-band gate raw {threshold:.1f}") &
            (errors["actual_band"] == BAND_NAMES[0]), "MAE"
        ].iloc[0]
        for threshold in thresholds
    ]
    overall_mae = [
        metrics.loc[f"low-band gate raw {threshold:.1f}", "MAE"]
        for threshold in thresholds
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    axes[0].plot(thresholds, low_mae, "o-", color="#c53030")
    axes[0].set_ylabel("MAE (tokens)")
    axes[0].set_title("MAE on actual 2–32-token cases")
    axes[1].plot(thresholds, overall_mae, "o-", color="#2b6cb0",
                 label="low-band gate")
    axes[1].axhline(metrics.loc["v2 baseline", "MAE"], color="#718096",
                    linestyle="--", label="v2 baseline")
    axes[1].set_ylabel("MAE (tokens)")
    axes[1].set_title("Overall MAE")
    axes[1].legend(frameon=False)
    axes[2].plot(thresholds, raw_coverage["precision_for_y_le_32"],
                 "o-", color="#2f855a", label="precision")
    axes[2].plot(thresholds, raw_coverage["recall_for_y_le_32"],
                 "s-", color="#805ad5", label="recall")
    axes[2].set_ylabel("Rate")
    axes[2].set_ylim(0, 1)
    axes[2].set_title("Low-band detection")
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.set_xlabel("P(y≤32) gate threshold")
        ax.grid(alpha=0.25)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "02_low_gate_tradeoff.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    compared = [
        "v2 baseline", "v6 binary gate",
        "multi-band gate 0.8", "low-band gate raw 0.1",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), sharex=True, sharey=True)
    limit = np.log1p(max(float(y.max()),
                         max(float(predictions[name].max()) for name in compared))) * 1.02
    bounds = [0, limit]
    for ax, name in zip(axes.ravel(), compared):
        pred = predictions[name]
        hb = ax.hexbin(np.log1p(y), np.log1p(pred), gridsize=42,
                       cmap="Blues", mincnt=1, bins="log")
        ax.plot(bounds, bounds, "r--", linewidth=1.1)
        ax.set_xlim(bounds)
        ax.set_ylim(bounds)
        ax.set_title(f"{name} (MAE {metrics.loc[name, 'MAE']:.0f})")
        ax.set_xlabel("log1p(actual tokens)")
        ax.set_ylabel("log1p(predicted tokens)")
    fig.subplots_adjust(left=0.08, right=0.88, bottom=0.08, top=0.92,
                        wspace=0.14, hspace=0.24)
    colorbar_axis = fig.add_axes([0.91, 0.18, 0.018, 0.64])
    fig.colorbar(hb, cax=colorbar_axis, label="count (log)")
    fig.suptitle("Predicted vs actual output length (OOF)", y=0.98)
    fig.savefig(os.path.join(FIGS, "03_pred_vs_actual.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    df, _ = M.build_dataset()
    extra = pd.DataFrame([V.extra_feats(prompt) for prompt in df["prompt"]]
                         ).astype(float)
    df = pd.concat([df.reset_index(drop=True), extra], axis=1)
    y = df["y"].to_numpy(dtype=float)
    y_log = np.log1p(y)
    y_band = band_ids(y)
    x_cols = M.CAT_COLS + V.NUM_V2
    X = df[x_cols]
    n = len(df)

    baseline = np.zeros(n)
    v6_gated = np.zeros(n)
    binary_prob = np.zeros(n)
    band_prob_raw = np.zeros((n, len(BAND_NAMES)))
    band_prob_cal = np.zeros_like(band_prob_raw)
    band_reg_predictions = np.zeros((n, len(BAND_NAMES)))

    for fold, (train, test) in enumerate(
            KFold(5, shuffle=True, random_state=RNG).split(X), start=1):
        pre = V.build_pre(V.NUM_V2, False).fit(X.iloc[train])
        a = pre.transform(X.iloc[train])
        b = pre.transform(X.iloc[test])

        baseline[test] = q50().fit(a, y_log[train]).predict(b)

        is_short = (y[train] < 100).astype(int)
        short_classifier = classifier().fit(a, is_short)
        binary_prob[test] = short_classifier.predict_proba(b)[:, 1]
        pred_short = q50().fit(a[is_short == 1],
                               y_log[train][is_short == 1]).predict(b)
        pred_long = q50().fit(a[is_short == 0],
                              y_log[train][is_short == 0]).predict(b)
        routed = baseline[test].copy()
        routed[binary_prob[test] > 0.8] = pred_short[binary_prob[test] > 0.8]
        routed[binary_prob[test] < 0.2] = pred_long[binary_prob[test] < 0.2]
        v6_gated[test] = routed

        raw_classifier = classifier().fit(a, y_band[train])
        band_prob_raw[test] = class_probabilities(
            raw_classifier, b, len(BAND_NAMES))

        calibrated_pipeline = Pipeline([
            ("pre", V.build_pre(V.NUM_V2, False)),
            ("classifier", classifier()),
        ])
        calibrated = CalibratedClassifierCV(
            estimator=calibrated_pipeline, method="sigmoid", cv=3,
            ensemble=True)
        calibrated.fit(X.iloc[train], y_band[train])
        band_prob_cal[test] = class_probabilities(
            calibrated, X.iloc[test], len(BAND_NAMES))

        for band in range(len(BAND_NAMES)):
            in_band = y_band[train] == band
            if not in_band.any():
                raise ValueError(f"fold {fold} has no training samples in {BAND_NAMES[band]}")
            estimate = token_predictions(q50().fit(
                a[in_band], y_log[train][in_band]).predict(b))
            lower = 2.0 if band == 0 else EDGES[band - 1]
            upper = EDGES[band] if band < len(EDGES) else np.inf
            band_reg_predictions[test, band] = np.clip(estimate, lower, upper)

        print(f"fold {fold}/5 complete", flush=True)

    raw_calibration = calibration_metrics(y_band, band_prob_raw)
    calibrated_metrics = calibration_metrics(y_band, band_prob_cal)
    pd.DataFrame([
        {"probabilities": "uncalibrated", **raw_calibration},
        {"probabilities": "sigmoid calibrated", **calibrated_metrics},
    ]).to_csv(os.path.join(DST, "class_calibration.csv"), index=False)

    chosen_band = np.argmax(band_prob_cal, axis=1)
    rows = np.arange(n)
    hard_band = band_reg_predictions[rows, chosen_band]
    max_prob = band_prob_cal.max(axis=1)
    predictions = {
        "v2 baseline": token_predictions(baseline),
        "v6 binary gate": token_predictions(v6_gated),
        "multi-band argmax": hard_band,
    }
    for threshold in GATE_THRESHOLDS:
        predictions[f"multi-band gate {threshold:.1f}"] = np.where(
            max_prob >= threshold, hard_band, predictions["v2 baseline"])
    low_band_regression = band_reg_predictions[:, 0]
    for probability_name, probabilities in (
            ("raw", band_prob_raw), ("calibrated", band_prob_cal)):
        for threshold in (0.1, 0.2, 0.3, 0.4, 0.5):
            predictions[f"low-band gate {probability_name} {threshold:.1f}"] = (
                np.where(probabilities[:, 0] >= threshold,
                         low_band_regression, predictions["v2 baseline"]))

    metric_rows = []
    for name, pred in predictions.items():
        metric_rows.append({"model": name, **V.point_metrics(y, pred)})
    metrics = pd.DataFrame(metric_rows).set_index("model")
    metrics.to_csv(os.path.join(DST, "metrics.csv"))

    errors = bin_error_table(y, predictions)
    errors.to_csv(os.path.join(DST, "per_actual_bin.csv"), index=False)

    low_gate_rows = []
    low_actual = y <= EDGES[0]
    for probability_name, probabilities in (
            ("raw", band_prob_raw), ("calibrated", band_prob_cal)):
        for threshold in (0.1, 0.2, 0.3, 0.4, 0.5):
            selected = probabilities[:, 0] >= threshold
            low_gate_rows.append({
                "probabilities": probability_name,
                "threshold": threshold,
                "selection_rate": float(selected.mean()),
                "precision_for_y_le_32": float(low_actual[selected].mean())
                if selected.any() else 0.0,
                "recall_for_y_le_32": float(selected[low_actual].mean()),
            })
    low_gate_coverage = pd.DataFrame(low_gate_rows)
    low_gate_coverage.to_csv(os.path.join(DST, "low_gate_coverage.csv"),
                             index=False)
    make_figures(y, predictions, errors, metrics, low_gate_coverage)

    sensitivity = errors[
        errors["model"].str.startswith(("multi-band gate", "low-band gate"))
    ].pivot(index="model", columns="actual_band",
            values=["MAE", "mean_log_bias_pred_minus_actual",
                    "overestimate_rate"])
    sensitivity.to_csv(os.path.join(DST, "threshold_sensitivity.csv"))

    oof = pd.DataFrame({
        "y": y,
        "actual_band": [BAND_NAMES[i] for i in y_band],
        "pred_v2": predictions["v2 baseline"],
        "pred_v6": predictions["v6 binary gate"],
        "pred_multiband_argmax": hard_band,
        "p_band_2_32": band_prob_cal[:, 0],
        "p_band_33_128": band_prob_cal[:, 1],
        "p_band_129_512": band_prob_cal[:, 2],
        "p_band_gt512": band_prob_cal[:, 3],
        "p_band_2_32_raw": band_prob_raw[:, 0],
        "p_band_2_32_calibrated": band_prob_cal[:, 0],
        "max_band_probability": max_prob,
    })
    for band, label in enumerate(BAND_NAMES):
        oof[f"conditional_median_{label}"] = band_reg_predictions[:, band]
    for threshold in GATE_THRESHOLDS:
        oof[f"pred_multiband_gate_{threshold:.1f}"] = predictions[
            f"multi-band gate {threshold:.1f}"]
    oof.to_csv(os.path.join(DST, "oof_predictions.csv"), index=False)

    primary = "low-band gate raw 0.2"
    low_errors = errors[
        errors["actual_band"].isin(BAND_NAMES[:2]) &
        errors["model"].isin(["v2 baseline", "v6 binary gate",
                              "multi-band argmax",
                              "multi-band gate 0.7",
                              "low-band gate raw 0.1", primary])
    ]
    report_rows = low_errors[[
        "actual_band", "model", "n", "MAE",
        "mean_log_bias_pred_minus_actual", "overestimate_rate",
    ]]
    gate_01 = errors[
        (errors["model"] == "low-band gate raw 0.1") &
        (errors["actual_band"] == BAND_NAMES[0])
    ].iloc[0]
    baseline_01 = errors[
        (errors["model"] == "v2 baseline") &
        (errors["actual_band"] == BAND_NAMES[0])
    ].iloc[0]
    gate_coverage_01 = low_gate_coverage[
        (low_gate_coverage["probabilities"] == "raw") &
        (low_gate_coverage["threshold"] == 0.1)
    ].iloc[0]
    lines = [
        "# v9：短输出分档分类与校准", "",
        "由 `tools/model_length_v9.py` 生成。五折 OOF；所有回归器、分类器和概率校准均只在对应训练折拟合。", "",
        "分档为 `2–32`、`33–128`、`129–512` 和 `>512` tokens。多档模型先预测分档概率，再取概率最高档的条件中位数；若最高档概率低于阈值，则回退到 v2 基线。主报告使用预先固定的 0.7 阈值，同时列出阈值敏感性，不在 OOF 测试标签上挑最佳阈值。", "",
        "## 整体 OOF 指标", "",
        metrics.round(3).to_markdown(), "",
        "![Predicted vs actual](figs_model_v9/03_pred_vs_actual.png)", "",
        "## 低 token 档的核心指标", "",
        "正的 mean log bias 表示高估；`geometric_ratio` 是 `(预测+1)/(实际+1)` 的几何平均比率。", "",
        "![按真实长度档比较高估](figs_model_v9/01_error_by_actual_band.png)", "",
        report_rows.round(3).to_markdown(index=False), "",
        "完整分档结果见 `model_v9/per_actual_bin.csv`；各阈值对比见 `model_v9/threshold_sensitivity.csv`。", "",
        "![低档门控阈值权衡](figs_model_v9/02_low_gate_tradeoff.png)", "",
        f"例如，raw `P(y≤32)≥0.1` 门控将 `2–32` 档 MAE 从 "
        f"{baseline_01.MAE:.1f} 降至 {gate_01.MAE:.1f}，高估率从 "
        f"{baseline_01.overestimate_rate:.1%} 降至 {gate_01.overestimate_rate:.1%}；"
        f"但全局 MAE 从 {metrics.loc['v2 baseline', 'MAE']:.1f} 增至 "
        f"{metrics.loc['low-band gate raw 0.1', 'MAE']:.1f}。此门控只覆盖 "
        f"{gate_coverage_01.selection_rate:.1%} 的样本，其中 {gate_coverage_01.precision_for_y_le_32:.1%} "
        "实际落在 32 tokens 内；这是面向低输出风险的取舍，不应默认替代全局模型。", "",
        "注意：raw 0.1 仅作为阈值敏感性中的探索性示例；是在查看这轮 OOF 对照后选来展示低档/全局误差取舍的，不是独立的阈值验证。上线前应在训练折内嵌套选择阈值，或用单独留出的验证集确认。", "",
        "该低档门控的选择率、精确率和召回率见 `model_v9/low_gate_coverage.csv`。", "",
        "## 分档概率校准", "",
        pd.read_csv(os.path.join(DST, "class_calibration.csv")).round(4).to_markdown(index=False), "",
        "多分类 Brier 分数和宏平均 classwise ECE 越低越好。校准使用训练折内 3 折 sigmoid 校准，再对外层测试折预测。", "",
        "低档识别能力（OOF）：", "",
    ]
    for band, label in enumerate(BAND_NAMES):
        is_band = (y_band == band).astype(int)
        lines.append(
            f"- `{label}`：ROC AUC {roc_auc_score(is_band, band_prob_raw[:, band]):.3f}；"
            f"average precision {average_precision_score(is_band, band_prob_raw[:, band]):.3f}。"
        )
    lines += [
        "",
        "低档专用门控只在 `P(y≤32)` 达到阈值时切换到该档的条件中位数；否则保留 v2 预测。raw 与 sigmoid-calibrated 概率、多个固定阈值的对照都在阈值敏感性表中。整体 Brier/ECE 显示本数据上的 sigmoid 校准没有改善，因此 raw 分数更适合本次排序门控实验；部署时应在目标流量上做训练折内校准，并按误报/漏报代价选阈值。", "",
        "OOF 概率及每种方法的逐样本预测保存在 `model_v9/oof_predictions.csv`。这些概率适用于当前实验分布；部署前应在目标流量上重新验证。",
    ]
    report_path = os.path.join(OUT, "model_report_v9.md")
    with open(report_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    print("\nOverall OOF metrics:")
    print(metrics.round(3).to_string())
    print(f"\nCalibration:\n{pd.read_csv(os.path.join(DST, 'class_calibration.csv')).round(4)}")
    print(f"\nReport -> {report_path}")


if __name__ == "__main__":
    main()
