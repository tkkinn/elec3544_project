#!/usr/bin/env python3
"""How much of the prediction error is *irreducible* (label noise)?

The question this answers
------------------------
`model_report_v2.md` (Qwen) and its MiMo counterpart report MAE in the 500-900
token range. Two very different explanations fit that number:

  (a) the regressor is leaving signal on the table, or
  (b) output length simply is not a function of the prompt, so *no* prompt-only
      predictor can do better.

The discriminator is test-retest: replay the *exact same request* K times and
measure how much the target moves on its own. If the within-prompt spread is as
large as the model's MAE, the model is already at the noise floor.

Method
------
`results/merged.jsonl` stores `rendered_messages` for every run -- exactly the
system + user messages that were sent. We replay those messages verbatim, with
the run's own temperature / top_p / presence_penalty / thinking setting, so the
only thing that changes is sampling randomness. The completion cap is raised
(`--cap`, default 4096) because the original caps censored 26-83% of runs; a
binding cap would masquerade as "low variance".

Outputs (per observation, append-only and resumable):
    results/noise_floor.jsonl   base_id, rep, completion_tokens, ...

Then a one-way random-effects decomposition:

    Var(y) = Var_between_prompt + Var_within_prompt
    ICC(1) = Var_between / (Var_between + Var_within)

and the noise floor itself, estimated leave-one-out so that k=3 does not
flatter it:

    floor_MAE = mean_ij | y_ij - median(y_i, -j) |

Compare `floor_MAE` with the reported OOF MAE (`--model-mae`). floor/total close
to 1 means the regressor is done; floor/total well below 1 means there is room.

Usage
-----
    # 60 base prompts x 3 replays against MiMo (cheap pilot)
    python tools/measure_noise_floor.py --n 60 --reps 3

    # full design
    python tools/measure_noise_floor.py --n 300 --reps 3 --workers 8

    # analyse only, no API calls
    python tools/measure_noise_floor.py --skip-run --model-mae 885.4
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RUN_DIR = os.path.join(ROOT, "runs", "mimo_v2_6_flash")

_lock = threading.Lock()


def log(msg: str) -> None:
    with _lock:
        print(msg, flush=True)


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
def load_env(path: str) -> None:
    """Minimal .env loader; real environment always wins."""
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def api_config() -> tuple[str, str, str]:
    key = os.environ.get("MIMO_API_KEY", "").strip()
    base = os.environ.get("MIMO_BASE_URL", "https://api.xiaomimimo.com/v1").rstrip("/")
    model = os.environ.get("MIMO_MODEL", "mimo-v2.6-flash")
    if not key:
        raise SystemExit(
            "MIMO_API_KEY is not set. Put it in .env, or export it, then rerun.\n"
            "Nothing was called, so nothing was billed.")
    return key, base, model


# --------------------------------------------------------------------------- #
# building the replay plan
# --------------------------------------------------------------------------- #
def latest_rows(results_path: str) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for line in open(results_path, encoding="utf-8"):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "run_id" in row:
            latest[row["run_id"]] = row
    return latest


def resolve_jsonl(path: str) -> str:
    """Follow a POSIX symlink that git checked out as a text file on Windows."""
    if not os.path.exists(path):
        return path
    if os.path.getsize(path) > 4096:
        return path
    first = open(path, encoding="utf-8", errors="replace").readline().strip()
    if first.startswith("{"):
        return path
    candidate = first
    if not os.path.isabs(candidate):
        candidate = os.path.join(ROOT, candidate)
    if os.path.exists(candidate):
        log(f"[plan] {os.path.basename(path)} is a symlink stub -> {candidate}")
        return candidate
    # absolute POSIX target from another machine: re-root it inside ROOT
    parts = [p for p in first.replace("\\", "/").split("/") if p]
    for i in range(1, len(parts)):
        rebound = os.path.join(ROOT, *parts[i:])
        if os.path.exists(rebound):
            log(f"[plan] {os.path.basename(path)} symlink stub rebound -> {rebound}")
            return rebound
    return path


def build_plan(run_dir: str, n: int, seed: int, only_natural: bool,
               stratify: bool, design_path: str | None = None) -> list[dict]:
    design_path = resolve_jsonl(
        design_path or os.path.join(run_dir, "data", "prompts.jsonl"))
    results_path = os.path.join(run_dir, "results", "merged.jsonl")

    design = {json.loads(l)["id"]: json.loads(l)
              for l in open(design_path, encoding="utf-8")}
    rows = latest_rows(results_path)

    pool = []
    for run_id, row in rows.items():
        if not row.get("ok") or run_id not in design:
            continue
        messages = row.get("rendered_messages") or []
        if len(messages) < 2:
            continue
        if only_natural and row.get("finish_reason") != "stop":
            continue  # keep the pool representative of uncensored outputs
        params = row.get("request_params") or {}
        pool.append({
            "base_id": run_id,
            "task_type": design[run_id].get("task_type"),
            "orig_len": row.get("tokens_ex_input"),
            "messages": [{"role": m["role"], "content": m.get("content") or ""}
                         for m in messages],
            "temperature": params.get("temperature", 1.0),
            "top_p": params.get("top_p", 1.0),
            "presence_penalty": params.get("presence_penalty", 0.0),
            "thinking": (params.get("thinking") or {}).get("type") == "enabled",
        })

    if not pool:
        raise SystemExit("no replayable rows found")
    if len(pool) < n:
        log(f"[plan] pool has only {len(pool)} rows; using all of them")
        n = len(pool)

    rng = random.Random(seed)
    if stratify:
        by_task: dict[str, list[dict]] = {}
        for item in pool:
            by_task.setdefault(item["task_type"], []).append(item)
        picked: list[dict] = []
        share = n / len(pool)
        for task, items in sorted(by_task.items()):
            take = max(1, round(len(items) * share))
            picked += rng.sample(items, min(take, len(items)))
        rng.shuffle(picked)
        pool = picked[:n]
    else:
        pool = rng.sample(pool, n)

    return sorted(pool, key=lambda x: x["base_id"])


# --------------------------------------------------------------------------- #
# replaying
# --------------------------------------------------------------------------- #
def call_once(cfg, item: dict, rep: int, cap: int, timeout: int = 180) -> dict:
    key, base, model = cfg
    body = {
        "model": model,
        "messages": item["messages"],
        "temperature": item["temperature"],
        "top_p": item["top_p"],
        "presence_penalty": item["presence_penalty"],
        "max_completion_tokens": cap,
        "stream": False,
    }
    if item["thinking"] is not None:
        body["thinking"] = {"type": "enabled" if item["thinking"] else "disabled"}
    payload = json.dumps(body).encode()

    record = {
        "base_id": item["base_id"], "rep": rep, "task_type": item["task_type"],
        "orig_len": item["orig_len"], "cap": cap,
        "temperature": item["temperature"], "top_p": item["top_p"],
        "thinking": item["thinking"], "ok": False, "error": None,
        "completion_tokens": None, "finish_reason": None, "latency": None,
    }

    for attempt in range(4):
        try:
            req = urllib.request.Request(
                f"{base}/chat/completions", data=payload,
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {key}"})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode())
            record["latency"] = round(time.time() - t0, 2)
            choice = data["choices"][0]
            usage = data.get("usage") or {}
            record["completion_tokens"] = usage.get("completion_tokens")
            record["finish_reason"] = choice.get("finish_reason")
            record["ok"] = record["completion_tokens"] is not None
            if not record["ok"]:
                record["error"] = "usage.completion_tokens missing"
            return record
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:200]
            record["error"] = f"HTTP {exc.code}: {detail}"
            if exc.code in (400, 401, 403, 404):
                return record  # not retryable
        except Exception as exc:  # noqa: BLE001 - network noise
            record["error"] = f"{type(exc).__name__}: {exc}"
        time.sleep(2 ** attempt)
    return record


def run_replays(cfg, plan, reps, cap, out_path, workers, max_calls=None) -> None:
    done: set[tuple[str, int]] = set()
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("ok"):
                done.add((row["base_id"], row["rep"]))
        log(f"[replay] resuming: {len(done)} observations already on disk")

    todo = [(item, rep) for item in plan for rep in range(1, reps + 1)
            if (item["base_id"], rep) not in done]
    if max_calls:
        todo = todo[:max_calls]
    if not todo:
        log("[replay] nothing to do")
        return
    log(f"[replay] {len(todo)} calls, {workers} workers, cap={cap}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    counter = {"n": 0, "ok": 0}
    with open(out_path, "a", encoding="utf-8") as sink:
        def work(pair):
            item, rep = pair
            rec = call_once(cfg, item, rep, cap)
            with _lock:
                sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
                sink.flush()
                counter["n"] += 1
                counter["ok"] += int(rec["ok"])
                if counter["n"] % 10 == 0 or not rec["ok"]:
                    log(f"  {counter['n']}/{len(todo)}  ok={counter['ok']}"
                        + ("" if rec["ok"] else f"  ERR {rec['error']}"))
            return rec

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(work, todo):
                pass
    log(f"[replay] finished {counter['n']} calls, {counter['ok']} ok")


# --------------------------------------------------------------------------- #
# analysis
# --------------------------------------------------------------------------- #
def summarize(records_path: str, model_mae: float | None, out_dir: str) -> str:
    rows = [json.loads(l) for l in open(records_path, encoding="utf-8")]
    df = pd.DataFrame(rows)
    df = df[df["ok"] & df["completion_tokens"].notna()].copy()
    df["y"] = df["completion_tokens"].astype(float)

    censored = (df["finish_reason"] == "length")
    n_rep = df.groupby("base_id").size()
    keep = n_rep[n_rep >= 2].index
    df = df[df["base_id"].isin(keep)]
    if df.empty:
        return "# 噪声地板测量\n\n不足两条重复观测，无法估计。\n"

    g = df.groupby("base_id")["y"]
    per = pd.DataFrame({"mean": g.mean(), "median": g.median(),
                        "std": g.std(ddof=1), "n": g.size()})
    per["cv"] = per["std"] / per["mean"].replace(0, np.nan)

    # replay granularity check: original runs summed several requests
    orig_mean = float(pd.to_numeric(df["orig_len"], errors="coerce").median())
    orig_ratio = float(df["y"].mean() / orig_mean) if orig_mean else None

    # ---- leave-one-out noise floor: unbiased at small k -------------------
    loo = []
    loo_rel = []
    for base, grp in df.groupby("base_id"):
        ys = grp["y"].to_numpy()
        if len(ys) < 3:
            continue
        for j in range(len(ys)):
            others = np.delete(ys, j)
            med = float(np.median(others))
            loo.append(abs(ys[j] - med))
            loo_rel.append(abs(ys[j] - med) / max(med, 1.0))
    loo = np.asarray(loo, dtype=float)
    loo_rel = np.asarray(loo_rel, dtype=float)
    floor_med = float(loo.mean()) if loo.size else float("nan")
    floor_rel = float(np.median(loo_rel)) if loo_rel.size else float("nan")

    loo_mean_dev = []
    for base, grp in df.groupby("base_id"):
        ys = grp["y"].to_numpy()
        if len(ys) < 3:
            continue
        for j in range(len(ys)):
            others = np.delete(ys, j)
            loo_mean_dev.append(abs(ys[j] - others.mean()))
    floor_mean = float(np.mean(loo_mean_dev)) if loo_mean_dev else float("nan")

    # ---- one-way random effects ANOVA ------------------------------------
    grand = per["mean"].mean()
    ni = per["n"].to_numpy()
    ss_b = float((ni * (per["mean"] - grand) ** 2).sum())
    ss_w = float(((df["y"] - df.groupby("base_id")["y"].transform("mean")) ** 2).sum())
    df_b, df_w = len(per) - 1, len(df) - len(per)
    ms_b, ms_w = ss_b / max(df_b, 1), ss_w / max(df_w, 1)
    n0 = float(ni.mean())
    var_b = max(0.0, (ms_b - ms_w) / n0)
    icc = var_b / (var_b + ms_w) if (var_b + ms_w) > 0 else float("nan")

    # ---- report ----------------------------------------------------------
    lines = [
        "# 噪声地板（test–retest）测量",
        "",
        f"- 基础提示词 **{len(per)}** 条，每条重复 **{int(ni.min())}–{int(ni.max())}** 次，"
        f"共 **{len(df)}** 次有效调用",
        f"- 采样上限 `max_completion_tokens` = {int(df['cap'].iloc[0])}；"
        f"撞上限比例 **{censored.mean():.1%}**（撞顶观测已保留但会低估真实抖动）",
        "",
        "## 1. 同一个请求重放，目标自己抖多少",
        "",
        f"- 组内标准差：中位 **{per['std'].median():.1f}** tokens，"
        f"均值 {per['std'].mean():.1f}，p90 {per['std'].quantile(0.9):.1f}",
        f"- 组内变异系数（SD / 该提示均值）：中位 **{(per['std'] / per['mean'].replace(0, np.nan)).median():.1%}**",
        f"- 组间标准差（提示词之间）：{per['mean'].std():.1f} tokens",
        f"- **ICC(1) = {icc:.3f}**　（1 = 长度完全由提示决定；0 = 纯随机）",
        f"- 组内变异占总方差 **{1 - icc:.1%}**",
        "",
        "## 2. 噪声地板 vs 现有模型误差",
        "",
        "`floor_MAE` 用留一中位数的绝对误差估计，即「已知该提示、但对其余一无所知」时"
        "**任何**预测器的最优可达误差量级（k=3 时留一可避免小样本自证）。",
        "",
        f"- floor_MAE（对准中位数）= **{floor_med:.1f} tokens**",
        f"- floor_MAE（对准均值）  = **{floor_mean:.1f} tokens**",
        f"- floor 相对误差中位（|y-med| / med）= **{floor_rel:.1%}**",
    ]
    if model_mae and orig_ratio:
        lines += [
            "",
            f"> 粒度校验：原始 run 的平均生成长度 {orig_mean:.0f} tokens，"
            f"本次单次重放平均 {df['y'].mean():.0f} tokens（比值 {orig_ratio:.2f}×）。"
            "原始 run 含多轮请求，因此**绝对 token 不可直接比**；"
            "比值接近 1 时才能用 floor_MAE 与模型 MAE 直接相除。",
        ]
    if model_mae:
        ratio = floor_med / model_mae
        lines += [
            f"- 现有模型 OOF MAE = {model_mae:.1f} tokens",
            f"- **噪声地板 / 模型 MAE = {ratio:.0%}**",
            "",
        ]
        if ratio >= 0.85:
            lines.append("结论：**模型基本已经到噪声地板**，剩余误差不是回归器能消掉的。")
        elif ratio >= 0.6:
            lines.append("结论：地板占大头，但仍有可解释的信号空间；优先补"
                         "**新信息**（原生 probe / 生成中前缀），而不是换模型。")
        else:
            lines.append("结论：地板只占小部分，说明还有可利用的信号，"
                         "问题更偏向特征与建模，而非目标本身的随机性。")
        lines.append("")

    lines += [
        "## 3. 分组",
        "",
        per.join(df.groupby("base_id")["task_type"].first()).groupby("task_type").agg(
            n=("mean", "size"), median_len=("median", "median"),
            within_sd_median=("std", "median"),
            within_cv_median=("cv", "median")).round(2).sort_values(
                "median_len", ascending=False).to_markdown(),
        "",
        "## 4. 读这个报告时要注意",
        "",
        "- 这是**同一提示 + 同一采样参数**的重复，测的是 aleatoric（偶然）不确定性；"
        "它不包含「提示里缺失、但生成时才会出现」的信息。",
        "- 重放用的是记录下来的 system+user 原文与原始 temperature/top_p，"
        "但没有经过 goose 的第二轮工具调用，因此对应的是单轮长度。",
        "- 若撞上限比例较高，真实抖动会被截断压低，ICC 会被高估。",
        "",
    ]
    os.makedirs(out_dir, exist_ok=True)
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "noise_floor.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    per.join(df.groupby("base_id")["task_type"].first()).to_csv(
        os.path.join(out_dir, "noise_floor_per_prompt.csv"))
    return text


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    ap.add_argument("--records", default=None,
                    help="observations jsonl (default <run-dir>/results/noise_floor.jsonl)")
    ap.add_argument("--out-dir", default=None,
                    help="report dir (default <run-dir>/reports/noise_floor)")
    ap.add_argument("--n", type=int, default=60, help="base prompts")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cap", type=int, default=4096,
                    help="max_completion_tokens for replays (must not bind)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model-mae", type=float, default=None,
                    help="OOF MAE to compare the floor against, e.g. 885.4")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--all-finished", action="store_true",
                    help="pool = every run, not just naturally-finished ones")
    ap.add_argument("--max-calls", type=int, default=0)
    ap.add_argument("--skip-run", action="store_true", help="analyse only")
    ap.add_argument("--dry-run", action="store_true", help="print the plan only")
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    records = args.records or os.path.join(run_dir, "results", "noise_floor.jsonl")
    out_dir = args.out_dir or os.path.join(run_dir, "reports", "noise_floor")

    plan = build_plan(run_dir, args.n, args.seed,
                      only_natural=not args.all_finished, stratify=True)
    log(f"[plan] {len(plan)} base prompts x {args.reps} reps = "
        f"{len(plan) * args.reps} calls")
    log(f"[plan] tasks: " + ", ".join(
        f"{k}={v}" for k, v in pd.Series(
            [p["task_type"] for p in plan]).value_counts().items()))
    if args.dry_run:
        for p in plan[:5]:
            log(f"  {p['base_id']} {p['task_type']} orig_len={p['orig_len']} "
                f"T={p['temperature']} top_p={p['top_p']} think={p['thinking']}")
        return

    if not args.skip_run:
        load_env(os.path.join(ROOT, ".env"))
        cfg = api_config()
        run_replays(cfg, plan, args.reps, args.cap, records, args.workers,
                    args.max_calls or None)

    print(summarize(records, args.model_mae, out_dir))


if __name__ == "__main__":
    main()
