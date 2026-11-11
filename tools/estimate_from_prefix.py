#!/usr/bin/env python3
"""Evaluate output-length estimates after observing an answer prefix."""
from __future__ import annotations

import argparse
import json
import hashlib
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import httpx
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_length as M  # noqa: E402
import model_length_v2 as V  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "thinking_on_20261106"
OUT = RUN / "reports" / "prefix_estimate"
CHECKPOINTS = (64, 128, 256, 512, 1024, 2048)
PREFIX_NUM = [
    "prefix_chars", "prefix_lines", "prefix_words", "prefix_digits",
    "prefix_zh_ratio", "prefix_has_code", "prefix_has_think_end",
    "prefix_calls_started", "prefix_calls_completed",
]
PREFIX_TOKEN_NUM = PREFIX_NUM + ["prefix_token_count", "prefix_chars_per_token"]
INLINE_NUM = ["d_inline_rating", "d_inline_len_bucket", "d_inline_parse"]

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 160, "axes.grid": True,
    "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
})


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def select_attempt(records: list[dict], result: dict) -> list[dict]:
    records = sorted(records, key=lambda row: row.get("t0", 0))
    count = int(result.get("request_count") or 0)
    if not count:
        return []
    end_time = result.get("t_request")
    end = next(
        (i for i in range(len(records) - 1, -1, -1)
         if end_time is not None and abs(records[i].get("t0", 0) - end_time) < 1e-3),
        len(records) - 1,
    )
    selected = records[max(0, end - count + 1):end + 1]
    if len(selected) != count:
        return []
    observed = sum(int((row.get("usage") or {}).get("completion_tokens") or 0)
                   for row in selected)
    if observed != result.get("completion_tokens"):
        return []
    return selected


def prefix_features(text: str, checkpoint: int,
                    calls_started: int, calls_completed: int) -> dict:
    text = text[:checkpoint]
    return {
        "prefix_chars": len(text),
        "prefix_lines": text.count("\n") + 1,
        "prefix_words": len(re.findall(r"\b[\w']+\b", text)),
        "prefix_digits": sum(char.isdigit() for char in text),
        "prefix_zh_ratio": sum("\u4e00" <= char <= "\u9fff" for char in text)
                            / max(1, len(text)),
        "prefix_has_code": int("```" in text),
        "prefix_has_think_end": int("</think>" in text),
        "prefix_calls_started": calls_started,
        "prefix_calls_completed": calls_completed,
    }


def make_prefix_table(df: pd.DataFrame, results: dict[str, dict],
                      main_logs: dict[str, list[dict]],
                      uncapped_results: dict[str, dict],
                      uncapped_logs: dict[str, list[dict]]) -> tuple[dict, dict, dict]:
    features = {checkpoint: {} for checkpoint in CHECKPOINTS}
    prefix_text = {checkpoint: {} for checkpoint in CHECKPOINTS}
    sources = defaultdict(int)
    skipped = defaultdict(int)
    for row in df.itertuples():
        run_id = row.run_id
        main_result = results.get(run_id)
        if main_result is None:
            skipped["no_main_result"] += 1
            continue
        if main_result.get("finish_reason") == "length":
            result = uncapped_results.get(run_id)
            calls = select_attempt(uncapped_logs.get(run_id, []), result or {})
            if result is None or result.get("finish_reason") == "length" or not calls:
                skipped["no_complete_uncapped_trace"] += 1
                continue
            sources["uncapped_replacement"] += 1
        else:
            result = main_result
            calls = select_attempt(main_logs.get(run_id, []), result)
            if not calls:
                skipped["main_trace_mismatch"] += 1
                continue
            sources["main_run"] += 1

        chunks = [call.get("response_text") or "" for call in calls]
        joined = "\n".join(chunks)
        if not joined:
            skipped["empty_text_trace"] += 1
            continue
        char_ends = []
        cursor = 0
        for chunk in chunks:
            cursor += len(chunk)
            char_ends.append(cursor)
            cursor += 1

        for checkpoint in CHECKPOINTS:
            if len(joined) < checkpoint:
                continue
            call_index = next((i for i, end in enumerate(char_ends)
                               if end + i >= checkpoint), len(chunks) - 1)
            at_call_boundary = (
                call_index > 0
                and char_ends[call_index - 1] + call_index == checkpoint
            )
            text = joined[:checkpoint]
            features[checkpoint][run_id] = prefix_features(
                text, checkpoint,
                call_index if at_call_boundary else call_index + 1,
                call_index if at_call_boundary else call_index)
            prefix_text[checkpoint][run_id] = text
    return features, prefix_text, {
        "sources": dict(sources), "skipped": dict(skipped)}


def tokenize_prefixes(prefix_features: dict[int, dict[str, dict]],
                      prefix_text: dict[int, dict[str, str]]) -> dict[int, dict[str, int]]:
    cache_path = OUT / "tokenizer_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    pending = {}
    for checkpoint, texts in prefix_text.items():
        for run_id, text in texts.items():
            key = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if key not in cache:
                pending[key] = text

    def tokenize(item: tuple[str, str]) -> tuple[str, int]:
        key, text = item
        response = httpx.post(
            "http://127.0.0.1:8000/tokenize",
            json={"model": "Qwen3-1.7B", "prompt": text,
                  "add_special_tokens": False},
            timeout=30,
        )
        response.raise_for_status()
        count = response.json().get("count")
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"Unexpected tokenizer response for prefix hash {key}")
        return key, count

    if pending:
        print(f"Tokenizing {len(pending)} unique prefixes with local vLLM tokenizer",
              flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for index, (key, count) in enumerate(pool.map(tokenize, pending.items()), 1):
                cache[key] = count
                if index % 1000 == 0:
                    cache_path.write_text(json.dumps(cache), encoding="utf-8")
                    print(f"  tokenized {index}/{len(pending)}", flush=True)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")

    counts = {checkpoint: {} for checkpoint in CHECKPOINTS}
    for checkpoint, texts in prefix_text.items():
        for run_id, text in texts.items():
            key = hashlib.sha256(text.encode("utf-8")).hexdigest()
            count = cache[key]
            counts[checkpoint][run_id] = count
            prefix_features[checkpoint][run_id].update({
                "prefix_token_count": count,
                "prefix_chars_per_token": len(text) / max(count, 1),
            })
    cache_path.write_text(json.dumps(cache), encoding="utf-8")
    return counts


def paired_ci(baseline_ae: np.ndarray, prefix_ae: np.ndarray,
              seed: int = 42, draws: int = 2000) -> tuple[float, float, float]:
    delta = baseline_ae - prefix_ae
    rng = np.random.default_rng(seed)
    sampled = delta[rng.integers(0, len(delta), size=(draws, len(delta)))].mean(axis=1)
    return (float(delta.mean()), float(np.quantile(sampled, .025)),
            float(np.quantile(sampled, .975)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/merged.jsonl",
                        help="Goose results collected with --inline-self-assessment")
    parser.add_argument("--uncapped-results", default="results/uncapped.jsonl",
                        help="uncapped Goose results collected with inline assessment")
    parser.add_argument("--logs", default="logs",
                        help="proxy log directory for the main Goose run")
    parser.add_argument("--uncapped-logs", default="logs_uncapped",
                        help="proxy log directory for the uncapped Goose run")
    args = parser.parse_args()

    os.chdir(RUN)
    OUT.mkdir(parents=True, exist_ok=True)
    df, _ = M.build_dataset(args.results, args.uncapped_results)
    df = df.reset_index(drop=True)
    extra = pd.DataFrame([V.extra_feats(prompt) for prompt in df["prompt"]]).astype(float)
    df = pd.concat([df, extra], axis=1)
    inline_path = RUN / "data" / "difficulty_features.jsonl"
    if "d_inline_parse" not in df and inline_path.exists():
        inline = pd.read_json(inline_path, lines=True)
        if not inline.empty:
            inline = inline.groupby("run_id", as_index=False, sort=False).last()
        inline = inline[["run_id"] + [c for c in INLINE_NUM if c in inline]]
    else:
        inline = pd.DataFrame(columns=["run_id"])
    for column in INLINE_NUM:
        if column not in inline:
            inline[column] = np.nan
    df = df.merge(inline[["run_id"] + INLINE_NUM], on="run_id", how="left",
                  suffixes=("", "_collected"))
    for column in INLINE_NUM:
        collected = f"{column}_collected"
        if collected in df:
            if column not in df:
                df[column] = df[collected]
            else:
                df[column] = df[column].combine_first(df[collected])
            df.drop(columns=collected, inplace=True)
    inline_attempted = df["d_inline_parse"].notna().to_numpy()
    inline_X = df[INLINE_NUM].apply(pd.to_numeric, errors="coerce")
    inline_X["d_inline_rating"] = inline_X["d_inline_rating"].fillna(0)
    inline_X["d_inline_len_bucket"] = inline_X["d_inline_len_bucket"].fillna(0)

    main_rows = load_jsonl(RUN / args.results)
    uncapped_rows = load_jsonl(RUN / args.uncapped_results)
    main_results = {row["run_id"]: row for row in main_rows if row.get("ok")}
    uncapped_results = {row["run_id"]: row for row in uncapped_rows if row.get("ok")}
    main_logs: dict[str, list[dict]] = defaultdict(list)
    uncapped_logs: dict[str, list[dict]] = defaultdict(list)
    for folder, target in ((args.logs, main_logs),
                           (args.uncapped_logs, uncapped_logs)):
        for path in sorted((RUN / folder).glob("proxy_*.jsonl")):
            for record in load_jsonl(path):
                if record.get("run_id") and record.get("usage"):
                    target[record["run_id"]].append(record)

    prefixes, prefix_text, trace_summary = make_prefix_table(
        df, main_results, main_logs, uncapped_results, uncapped_logs)
    token_counts = tokenize_prefixes(prefixes, prefix_text)
    trace_summary["clean_training_rows"] = len(df)
    trace_summary["aligned_trace_rows"] = sum(trace_summary["sources"].values())
    trace_summary["prefix_64_rows"] = len(set().union(
        *(set(prefixes[c]) for c in CHECKPOINTS)))
    inline_attempt_count = int(inline_attempted.sum())
    inline_parse_count = int(df["d_inline_rating"].notna().sum())
    inline_parse_rate = (
        float(inline_parse_count / inline_attempt_count)
        if inline_attempt_count else None
    )
    trace_summary["inline_probe_attempts"] = inline_attempt_count
    trace_summary["inline_probe_parse_rate"] = inline_parse_rate
    (OUT / "trace_summary.json").write_text(
        json.dumps(trace_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    y = df["y"].to_numpy(dtype=float)
    X0 = df[M.CAT_COLS + V.NUM_V2].copy()
    folds = list(KFold(5, shuffle=True, random_state=42).split(X0))
    baseline = np.full(len(df), np.nan)
    baseline_inline = np.full(len(df), np.nan)
    prefix_predictions = {
        checkpoint: np.full(len(df), np.nan) for checkpoint in CHECKPOINTS
    }
    token_predictions = {
        checkpoint: np.full(len(df), np.nan) for checkpoint in CHECKPOINTS
    }
    prefix_inline_predictions = {
        checkpoint: np.full(len(df), np.nan) for checkpoint in CHECKPOINTS
    }
    token_inline_predictions = {
        checkpoint: np.full(len(df), np.nan) for checkpoint in CHECKPOINTS
    }
    counts = []

    for fold_id, (train_idx, test_idx) in enumerate(folds, start=1):
        baseline_pre = V.build_pre(V.NUM_V2, False).fit(X0.iloc[train_idx])
        base_model = V.hgb_quantile(.5).fit(
            baseline_pre.transform(X0.iloc[train_idx]),
            np.log1p(y[train_idx]))
        baseline[test_idx] = np.expm1(
            base_model.predict(baseline_pre.transform(X0.iloc[test_idx])))

        inline_train = train_idx[inline_attempted[train_idx]]
        inline_test = test_idx[inline_attempted[test_idx]]
        if len(inline_train) >= 200 and len(inline_test) >= 25:
            X0_inline = pd.concat([X0, inline_X], axis=1)
            inline_pre = V.build_pre(V.NUM_V2 + INLINE_NUM, False).fit(
                X0_inline.iloc[inline_train])
            inline_model = V.hgb_quantile(.5).fit(
                inline_pre.transform(X0_inline.iloc[inline_train]),
                np.log1p(y[inline_train]))
            baseline_inline[inline_test] = np.expm1(
                inline_model.predict(inline_pre.transform(
                    X0_inline.iloc[inline_test])))

        for checkpoint in CHECKPOINTS:
            available_ids = set(prefixes[checkpoint])
            train_rows = np.array([i for i in train_idx
                                   if df.iloc[i].run_id in available_ids], dtype=int)
            test_rows = np.array([i for i in test_idx
                                  if df.iloc[i].run_id in available_ids], dtype=int)
            if len(train_rows) < 200 or len(test_rows) < 25:
                continue
            dynamic = pd.DataFrame.from_records(
                [prefixes[checkpoint].get(
                    run_id, {column: np.nan for column in PREFIX_NUM})
                 for run_id in df["run_id"]],
                index=df.index,
            )
            Xp = pd.concat([X0, dynamic], axis=1)
            num_cols = V.NUM_V2 + PREFIX_NUM
            pre = V.build_pre(num_cols, False).fit(Xp.iloc[train_rows])
            model = V.hgb_quantile(.5).fit(
                pre.transform(Xp.iloc[train_rows]), np.log1p(y[train_rows]))
            prefix_predictions[checkpoint][test_rows] = np.expm1(
                model.predict(pre.transform(Xp.iloc[test_rows])))
            token_pre = V.build_pre(V.NUM_V2 + PREFIX_TOKEN_NUM, False).fit(
                Xp.iloc[train_rows])
            token_model = V.hgb_quantile(.5).fit(
                token_pre.transform(Xp.iloc[train_rows]), np.log1p(y[train_rows]))
            token_predictions[checkpoint][test_rows] = np.expm1(
                token_model.predict(token_pre.transform(Xp.iloc[test_rows])))
            inline_train_rows = train_rows[inline_attempted[train_rows]]
            inline_test_rows = test_rows[inline_attempted[test_rows]]
            if len(inline_train_rows) >= 200 and len(inline_test_rows) >= 25:
                Xp_inline = pd.concat([X0, inline_X, dynamic], axis=1)
                inline_pre = V.build_pre(
                    V.NUM_V2 + INLINE_NUM + PREFIX_NUM, False).fit(
                        Xp_inline.iloc[inline_train_rows])
                inline_model = V.hgb_quantile(.5).fit(
                    inline_pre.transform(Xp_inline.iloc[inline_train_rows]),
                    np.log1p(y[inline_train_rows]))
                prefix_inline_predictions[checkpoint][inline_test_rows] = np.expm1(
                    inline_model.predict(inline_pre.transform(
                        Xp_inline.iloc[inline_test_rows])))

                token_inline_pre = V.build_pre(
                    V.NUM_V2 + INLINE_NUM + PREFIX_TOKEN_NUM, False).fit(
                        Xp_inline.iloc[inline_train_rows])
                token_inline_model = V.hgb_quantile(.5).fit(
                    token_inline_pre.transform(Xp_inline.iloc[inline_train_rows]),
                    np.log1p(y[inline_train_rows]))
                token_inline_predictions[checkpoint][inline_test_rows] = np.expm1(
                    token_inline_model.predict(token_inline_pre.transform(
                        Xp_inline.iloc[inline_test_rows])))
            counts.append({"fold": fold_id, "prefix_chars": checkpoint,
                           "train_n": len(train_rows), "test_n": len(test_rows),
                           "inline_train_n": len(inline_train_rows),
                           "inline_test_n": len(inline_test_rows)})
        print(f"fold {fold_id}/5 complete", flush=True)

    rows = []
    for checkpoint in CHECKPOINTS:
        pred = prefix_predictions[checkpoint]
        token_pred = token_predictions[checkpoint]
        valid = np.isfinite(pred)
        if not valid.any():
            continue
        base_metrics = V.point_metrics(y[valid], baseline[valid])
        prefix_metrics = V.point_metrics(y[valid], pred[valid])
        improvement, low, high = paired_ci(
            np.abs(y[valid] - baseline[valid]), np.abs(y[valid] - pred[valid]))
        token_baseline_improvement, token_baseline_low, token_baseline_high = paired_ci(
            np.abs(y[valid] - baseline[valid]),
            np.abs(y[valid] - token_pred[valid]))
        token_metrics = V.point_metrics(y[valid], token_pred[valid])
        token_improvement, token_low, token_high = paired_ci(
            np.abs(y[valid] - pred[valid]),
            np.abs(y[valid] - token_pred[valid]))
        inline_pred = prefix_inline_predictions[checkpoint]
        token_inline_pred = token_inline_predictions[checkpoint]
        inline_valid = (np.isfinite(inline_pred)
                        & np.isfinite(token_inline_pred)
                        & np.isfinite(baseline_inline)
                        & np.isfinite(prefix_predictions[checkpoint])
                        & np.isfinite(token_predictions[checkpoint]))
        if inline_valid.any():
            inline_base_gain, inline_base_low, inline_base_high = paired_ci(
                np.abs(y[inline_valid] - baseline[inline_valid]),
                np.abs(y[inline_valid] - baseline_inline[inline_valid]))
            inline_prefix_gain, inline_prefix_low, inline_prefix_high = paired_ci(
                np.abs(y[inline_valid] - prefix_predictions[checkpoint][inline_valid]),
                np.abs(y[inline_valid] - inline_pred[inline_valid]))
            inline_token_gain, inline_token_low, inline_token_high = paired_ci(
                np.abs(y[inline_valid] - token_predictions[checkpoint][inline_valid]),
                np.abs(y[inline_valid] - token_inline_pred[inline_valid]))
            inline_metrics = {
                "inline_n": int(inline_valid.sum()),
                "inline_coverage": float(inline_valid.mean()),
                "baseline_inline_MAE": float(np.abs(
                    y[inline_valid] - baseline_inline[inline_valid]).mean()),
                "prefix_inline_MAE": float(np.abs(
                    y[inline_valid] - inline_pred[inline_valid]).mean()),
                "token_prefix_inline_MAE": float(np.abs(
                    y[inline_valid] - token_inline_pred[inline_valid]).mean()),
                "inline_gain_over_baseline": inline_base_gain,
                "inline_baseline_ci_low": inline_base_low,
                "inline_baseline_ci_high": inline_base_high,
                "inline_prefix_gain": inline_prefix_gain,
                "inline_prefix_ci_low": inline_prefix_low,
                "inline_prefix_ci_high": inline_prefix_high,
                "inline_token_gain": inline_token_gain,
                "inline_token_ci_low": inline_token_low,
                "inline_token_ci_high": inline_token_high,
            }
        else:
            inline_metrics = {
                "inline_n": 0, "inline_coverage": 0.0,
                "baseline_inline_MAE": np.nan,
                "prefix_inline_MAE": np.nan,
                "token_prefix_inline_MAE": np.nan,
                "inline_gain_over_baseline": np.nan,
                "inline_baseline_ci_low": np.nan,
                "inline_baseline_ci_high": np.nan,
                "inline_prefix_gain": np.nan,
                "inline_prefix_ci_low": np.nan,
                "inline_prefix_ci_high": np.nan,
                "inline_token_gain": np.nan,
                "inline_token_ci_low": np.nan,
                "inline_token_ci_high": np.nan,
            }
        rows.append({
            "prefix_chars": checkpoint, "n": int(valid.sum()),
            "coverage": float(valid.mean()),
            "baseline_MAE": base_metrics["MAE"],
            "prefix_MAE": prefix_metrics["MAE"],
            "MAE_improvement": improvement, "improvement_ci_low": low,
            "improvement_ci_high": high,
            "baseline_MedAE": base_metrics["MedAE"],
            "prefix_MedAE": prefix_metrics["MedAE"],
            "token_prefix_MAE": token_metrics["MAE"],
            "token_prefix_MedAE": token_metrics["MedAE"],
            "token_MAE_improvement_over_baseline": token_baseline_improvement,
            "token_baseline_ci_low": token_baseline_low,
            "token_baseline_ci_high": token_baseline_high,
            "token_MAE_improvement_over_char": token_improvement,
            "token_improvement_ci_low": token_low,
            "token_improvement_ci_high": token_high,
            "baseline_logMAE": base_metrics["logMAE"],
            "prefix_logMAE": prefix_metrics["logMAE"],
            "baseline_within_2x": base_metrics["within_2x"],
            "prefix_within_2x": prefix_metrics["within_2x"],
            "token_prefix_within_2x": token_metrics["within_2x"],
            "prefix_Spearman": prefix_metrics["Spearman"],
            "token_prefix_Spearman": token_metrics["Spearman"],
            **inline_metrics,
        })
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT / "fold_coverage.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(metrics["prefix_chars"], metrics["baseline_MAE"], "o--",
            label="v2 baseline, matched rows")
    ax.plot(metrics["prefix_chars"], metrics["prefix_MAE"], "o-",
            label="character-prefix model")
    ax.plot(metrics["prefix_chars"], metrics["token_prefix_MAE"], "o-",
            label="exact-token-prefix model")
    ax.set_xlabel("Observed answer prefix (characters)")
    ax.set_ylabel("OOF MAE (tokens)")
    ax.set_title("Does observing a partial answer improve length estimates?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "mae_by_prefix.png", bbox_inches="tight")
    plt.close(fig)

    has_inline_predictions = bool(metrics["inline_n"].gt(0).any())
    if has_inline_predictions:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for column, label, style in (
            ("baseline_inline_MAE", "pre-generation + self-assessment", "o--"),
            ("prefix_inline_MAE", "character prefix + self-assessment", "o-"),
            ("token_prefix_inline_MAE", "token prefix + self-assessment", "s-"),
        ):
            ax.plot(metrics["prefix_chars"], metrics[column], style, label=label)
        ax.set_xlabel("Observed answer prefix (characters)")
        ax.set_ylabel("OOF MAE (tokens)")
        ax.set_title("Does first-output self-assessment improve estimates?")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / "mae_with_inline_self_assessment.png",
                    bbox_inches="tight")
        plt.close(fig)

    inline_method = (
        f"- Goose 首轮自评成功解析 {inline_parse_count}/{inline_attempt_count} 条"
        f"（{inline_parse_rate:.1%}）。代理把自评模块加到 Goose 发出的第一条"
        "模型请求开头，并从该次真实响应的首行读取 "
        "`ESTIMATE: D=<1-5>; L=<1-5>`；不另发自评 API 请求。",
        "- 自评模块会改变 Goose 与模型的真实交互；自评行本身也计入该 run 的"
        "生成 token 标签。基线和前缀对比均使用启用该模块的同一批 run。",
    ) if inline_attempt_count else (
        "- 当前结果尚未启用 Goose 首轮自评。用 `run_goose.py "
        "--inline-self-assessment` 重新运行 prompts 后，指定对应的结果和日志目录。",
    )
    lines = [
        "# 生成中途前缀长度估计实验", "",
        "本实验把已生成的模型文本前缀作为信号，预测该 Agent run 的最终累计输入外 token。"
        "另外测试把模型首段自评作为补充信号；所有结果采用固定 5 折 OOF，"
        "并在相同样本上比较加入自评前后的 MAE。", "",
        "## 数据与方法", "",
        f"- v2 清洗后的样本数：{len(df)}；可恢复并与 usage 对齐的完整逐请求文本轨迹："
        f"{trace_summary['aligned_trace_rows']} 条；至少达到 64 字符检查点："
        f"{trace_summary['prefix_64_rows']} 条。",
        f"- 轨迹来源：{trace_summary['sources']}；未纳入轨迹：{trace_summary['skipped']}。",
        "- 对发生截断且重跑成功的任务，使用去截断重跑本身的逐请求文本和标签；"
        "重跑后仍截断的样本已按训练流程排除。",
        "- 检查点仍以响应字符定义；另通过本地 vLLM `/tokenize` 接口加入精确的 "
        "Qwen tokenizer 前缀 token 数和字符/token 比例："
        f"{', '.join(map(str, CHECKPOINTS))} 字符。特征包括前缀行/词/数字/中文比例、"
        "代码块与 thinking 结束标记、以及当时已开始/完成的 Agent 请求数。",
        "- 目标仍是所有请求的累计 total_tokens − prompt_tokens，包含 thinking token。",
        "- 同折 v2 基线在完整训练折拟合；前缀模型只在训练折中有足够长前缀的样本拟合。"
        "对测试折中达到该前缀长度的样本进行配对比较。", "",
        *inline_method, "",
        "## 五折 OOF 结果", "",
        metrics.round(3).to_markdown(index=False), "",
        "MAE 改善定义为「匹配样本上的 v2 基线 MAE − 字符前缀模型 MAE」；"
        "正数表示前缀模型更准。另报告 tokenizer-token 前缀模型相对两者的 MAE 改善及"
        "配对 bootstrap 区间。`baseline_inline_MAE`、`prefix_inline_MAE` 和 "
        "`token_prefix_inline_MAE` 分别表示加入首段自评后的生成前、字符前缀和 "
        "token 前缀模型；对应 `inline_*_gain` 为相对未使用首段自评特征模型的"
        "配对 MAE 改善，正数表示特征有帮助。95% 区间来自配对 bootstrap。", "",
        "![MAE by prefix](mae_by_prefix.png)", "",
        *(["![Inline self-assessment ablation](mae_with_inline_self_assessment.png)", ""]
          if has_inline_predictions else []),
        "## 解读限制", "",
        "- 这是事后回放的离线可行性实验，并未测量额外流式延迟或实现线上早停。",
        "- 记录中没有原始 tokenizer token ID，因此检查点按字符而非精确生成 token 定义；"
        "部署时应在流式生成中用模型 tokenizer 计数并在线验证。",
        "- 能达到长前缀的请求是条件子集；不同检查点之间样本覆盖率不同，应同时查看 n 和 coverage。",
        "- 记录中的 response_text 可能含 thinking 内容；若生产侧不能访问这些生成文本，"
        "需在可观测的文本条件下重新评估。",
    ]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(metrics.round(3).to_string(index=False))
    print(f"reports: {OUT}")


if __name__ == "__main__":
    main()
