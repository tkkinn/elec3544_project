#!/usr/bin/env python3
"""MiMo-native pre-answer signals (the one lever never tested on MiMo).

Why this script exists
----------------------
Qwen's 16-token probe cut holdout MAE from 508.3 to 481.5 tokens (paired gain
26.8 [12.6, 41.1]) and the 35B corpus gains 46.3 tokens [26.3, 65.9] from
`diff+len` features. MiMo never got its own version: its `d_inline_*` fields
have **0% coverage** in the recorded runs, and *Qwen-derived* signals provably
do not transfer (`pre_generation_signal_report.md`: every gain interval
includes zero). So the only untested, evidence-backed lever on MiMo is a
MiMo-native probe.

What is collected (same wording as `tools/collect_difficulty.py`, so Qwen and
MiMo stay comparable)
---------------------------------------------------------------------
* `d_*`   constrained difficulty rating 1-5, appended turn, thinking off
* `dl_*`  constrained answer-length bucket 1-5, appended turn, thinking off
* `p_*`   16-token *sampled* continuation of the real request: does the turn
          commit to a tool call, to an empty thinking block, or to a real trace

Output: one resumable row per prompt id in `--out`.

Usage
-----
    python tools/collect_mimo_probe.py --n 120 --workers 6      # pilot
    python tools/collect_mimo_probe.py --eval                   # score it
    python tools/collect_mimo_probe.py --n 1000 --workers 8     # full run
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

DIGIT = re.compile(r"[1-5]")

DIFFICULTY_QUESTION = (
    "Before doing anything else, rate how hard it would be for you to COMPLETE "
    "this task correctly and carefully. Use a 1-5 scale: "
    "1 = trivial, 2 = easy, 3 = moderate, 4 = hard, 5 = very hard. "
    "Reply with a single digit 1-5 and nothing else."
)
LEN_QUESTION = (
    "Before doing anything else, estimate how many tokens your complete answer "
    "to the task above will take. Use this scale: "
    "1 = under 50 tokens, 2 = 50-200, 3 = 200-500, 4 = 500-1500, "
    "5 = over 1500. Reply with a single digit 1-5 and nothing else."
)
LEN_BUCKETS = np.array([25.0, 125.0, 350.0, 1000.0, 2500.0])

_lock = threading.Lock()


def log(msg):
    with _lock:
        print(msg, flush=True)


def load_env(path):
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# --------------------------------------------------------------------------- #
def build_plan(run_dir, n, seed, only_natural=True):
    from measure_noise_floor import resolve_jsonl

    design_path = os.path.join(run_dir, "data", "prompts.jsonl")
    design_path = resolve_jsonl(design_path)
    design = {json.loads(l)["id"]: json.loads(l)
              for l in open(design_path, encoding="utf-8")}

    latest = {}
    for line in open(os.path.join(run_dir, "results", "merged.jsonl"),
                     encoding="utf-8"):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "run_id" in row:
            latest[row["run_id"]] = row

    pool = []
    for run_id, row in latest.items():
        if not row.get("ok") or run_id not in design:
            continue
        msgs = row.get("rendered_messages") or []
        if len(msgs) < 2:
            continue
        if only_natural and row.get("finish_reason") != "stop":
            continue
        pool.append({
            "run_id": run_id,
            "task_type": design[run_id].get("task_type"),
            "messages": [{"role": m["role"], "content": m.get("content") or ""}
                         for m in msgs],
            "temperature": (row.get("request_params") or {}).get("temperature", 0.7),
            "top_p": (row.get("request_params") or {}).get("top_p", 1.0),
        })
    rng = random.Random(seed)
    if n and n < len(pool):
        by_task = {}
        for item in pool:
            by_task.setdefault(item["task_type"], []).append(item)
        picked, share = [], n / len(pool)
        for task, items in sorted(by_task.items()):
            take = max(1, round(len(items) * share))
            picked += rng.sample(items, min(take, len(items)))
        rng.shuffle(picked)
        pool = picked[:n]
    return sorted(pool, key=lambda x: x["run_id"])


# --------------------------------------------------------------------------- #
def post(cfg, body, timeout=45, attempts=3):
    key, base, model = cfg
    body = dict(body)
    body["model"] = model
    body.setdefault("stream", False)
    payload = json.dumps(body).encode()
    last = None
    for attempt in range(attempts):
        req = urllib.request.Request(
            f"{base}/chat/completions", data=payload,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:160]
            last = f"HTTP {exc.code}: {detail}"
            if exc.code in (400, 401, 403, 404):
                raise RuntimeError(last) from exc
        except Exception as exc:  # noqa: BLE001 - timeouts, resets, DNS
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(1 + attempt)
    raise RuntimeError(last or "unknown failure")


def rating_call(cfg, item, question, prefix, timeout=45):
    """Append the rating question and ask for a single digit."""
    body = {
        "messages": item["messages"] + [{"role": "user", "content": question}],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_completion_tokens": 16,
        "thinking": {"type": "disabled"},
    }
    try:
        data = post(cfg, body, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        return {f"{prefix}digit": np.nan, f"{prefix}parse": 0.0,
                f"{prefix}raw": f"ERR {type(exc).__name__}: {exc}"[:80]}
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    text = (msg.get("content") or "").strip()
    m = DIGIT.search(text)
    return {
        f"{prefix}digit": float(m.group()) if m else np.nan,
        f"{prefix}parse": 1.0 if m else 0.0,
        f"{prefix}raw": text[:32],
    }


def branch_probe(cfg, item, max_tokens=16, timeout=45, thinking=True):
    """The real request, stopped after 16 sampled tokens: which branch?"""
    body = {
        "messages": item["messages"],
        "temperature": max(float(item["temperature"] or 0.7), 0.7),
        "top_p": item["top_p"],
        "max_completion_tokens": max_tokens,
        "thinking": {"type": "enabled" if thinking else "disabled"},
    }
    try:
        data = post(cfg, body, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        return {"p_err": f"{type(exc).__name__}"}
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    text = (msg.get("content") or "")
    reasoning = (msg.get("reasoning_content") or "")
    return {
        "p_tool": int("<tool_call>" in text or choice.get("finish_reason") == "tool_calls"),
        "p_think_chars": len(reasoning),
        "p_text_chars": len(text),
        "p_len_16": int((data.get("usage") or {}).get("completion_tokens") or 0),
    }


def collect_one(cfg, item, timeout=45, branch_samples=0, probe_thinking=True):
    rec = {"run_id": item["run_id"], "task_type": item["task_type"]}
    rec.update(rating_call(cfg, item, DIFFICULTY_QUESTION, "d_", timeout=timeout))
    rec.update(rating_call(cfg, item, LEN_QUESTION, "dl_", timeout=timeout))
    if not branch_samples:
        rec["p_n"] = 0
        return rec
    probes = [branch_probe(cfg, item, timeout=timeout,
                           thinking=probe_thinking)
              for _ in range(branch_samples)]
    good = [p for p in probes if "p_err" not in p]
    rec["p_n"] = len(good)
    for key in ("p_tool", "p_think_chars", "p_text_chars", "p_len_16"):
        vals = [p[key] for p in good]
        rec[key] = float(np.mean(vals)) if vals else np.nan
    return rec


def run_collect(cfg, plan, out_path, workers, timeout=45, branch_samples=0,
                probe_thinking=True):
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            try:
                done.add(json.loads(line)["run_id"])
            except Exception:  # noqa: BLE001
                pass
        log(f"[collect] resuming, {len(done)} prompts already done")
    todo = [p for p in plan if p["run_id"] not in done]
    if not todo:
        log("[collect] nothing to do")
        return
    log(f"[collect] {len(todo)} prompts x 4 calls, {workers} workers")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n = {"done": 0}
    with open(out_path, "a", encoding="utf-8") as sink:
        def work(item):
            rec = collect_one(cfg, item, timeout=timeout,
                              branch_samples=branch_samples,
                              probe_thinking=probe_thinking)
            with _lock:
                sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
                sink.flush()
                n["done"] += 1
                log(f"  {n['done']}/{len(todo)}  {item['run_id']} "
                    f"d={rec.get('d_digit')} dl={rec.get('dl_digit')}"
                    + ("" if rec.get("p_n") else "  PROBE_ERR"))
            return rec

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(work, todo))
    log(f"[collect] finished {n['done']} prompts")


# --------------------------------------------------------------------------- #
def evaluate(run_dir, probe_path):
    import model_length as M
    import model_length_v2 as V
    from sklearn.model_selection import KFold

    from measure_noise_floor import resolve_jsonl
    design = resolve_jsonl(os.path.join(run_dir, "data", "prompts.jsonl"))
    previous = os.getcwd()
    os.chdir(run_dir)
    try:
        df, _ = M.build_dataset(design_path=design)
    finally:
        os.chdir(previous)
    df = pd.concat([df.reset_index(drop=True),
                    pd.DataFrame([V.extra_feats(p) for p in df["prompt"]]).astype(float)],
                   axis=1)

    probe = pd.read_json(probe_path, lines=True)
    probe["dl_ev_tok"] = LEN_BUCKETS[probe["dl_digit"].fillna(0).astype(int)
                                     .clip(0, 4) - 1].where(probe["dl_digit"].notna())
    probe["dl_ev_log"] = np.log(probe["dl_ev_tok"])
    probe["p_think_rate"] = (probe["p_think_chars"] > 0).astype(float)
    cols = ["d_digit", "dl_digit", "dl_ev_log", "dl_ev_tok",
            "p_tool", "p_think_chars", "p_text_chars", "p_len_16"]
    df = df.merge(probe[["run_id"] + cols], left_on="run_id", right_on="run_id",
                  how="inner")
    log(f"[eval] {len(df)} probed rows overlap the cleaned dataset")

    base = M.CAT_COLS + V.NUM_V2
    probe_cols = ["p_tool", "p_think_chars", "p_text_chars", "p_len_16"]
    variants = {
        "base": base,
        "base+rating": base + ["d_digit"],
        "base+len": base + ["dl_ev_log", "dl_ev_tok", "dl_digit"],
        "base+probe": base + probe_cols,
        "base+diff+len": base + ["d_digit", "dl_ev_log", "dl_ev_tok", "dl_digit"],
        "base+all": base + ["d_digit", "dl_ev_log", "dl_ev_tok", "dl_digit"]
                    + probe_cols,
    }
    y = df["y"].to_numpy(dtype=float)
    folds = list(KFold(5, shuffle=True, random_state=42).split(df))
    oof = {}
    for name, cols_ in variants.items():
        pred = np.full(len(df), np.nan)
        for tr, te in folds:
            sub = df.iloc[tr][cols_].fillna(-1)
            pre = V.build_pre(cols_, False).fit(sub)
            model = V.hgb_quantile(0.5).fit(pre.transform(sub),
                                            np.log1p(y[tr]))
            pred[te] = np.expm1(model.predict(
                pre.transform(df.iloc[te][cols_].fillna(-1))))
        oof[name] = np.clip(pred, 0, None)

    rows = []
    for name, pred in oof.items():
        m = V.point_metrics(y, pred)
        rows.append({"variant": name, **{k: round(float(v), 3) for k, v in m.items()}})
    table = pd.DataFrame(rows)

    rng = np.random.default_rng(42)
    deltas = []
    for name in variants:
        if name == "base":
            continue
        d = np.abs(y - oof["base"]) - np.abs(y - oof[name])
        idx = rng.integers(0, len(y), size=(5000, len(y)))
        mean = d[idx].mean(axis=1)
        deltas.append({
            "variant": name,
            "mae_gain": round(float(d.mean()), 2),
            "ci_low": round(float(np.quantile(mean, 0.025)), 2),
            "ci_high": round(float(np.quantile(mean, 0.975)), 2),
            "significant": bool(np.quantile(mean, 0.025) > 0),
        })
    delta = pd.DataFrame(deltas)

    out_dir = os.path.join(run_dir, "reports", "mimo_probe")
    os.makedirs(out_dir, exist_ok=True)
    table.to_csv(os.path.join(out_dir, "ablation.csv"), index=False)
    delta.to_csv(os.path.join(out_dir, "paired_delta.csv"), index=False)

    print(table.to_string(index=False))
    print()
    print(delta.to_string(index=False))
    print()
    print("parse rates: d_ %.1f%%, dl_ %.1f%%" % (
        100 * probe["d_parse"].mean(), 100 * probe["dl_parse"].mean()))
    print("corr(d_digit, log y) = %.3f | corr(dl_digit, log y) = %.3f" % (
        df[["d_digit"]].join(np.log1p(df["y"]).rename("ly")).corr().iloc[0, 1],
        df[["dl_digit"]].join(np.log1p(df["y"]).rename("ly")).corr().iloc[0, 1]))
    print(f"-> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "runs", "mimo_v2_6_flash"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=120, help="0 = every prompt")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=45,
                    help="per-request timeout in seconds; long hangs are retried")
    ap.add_argument("--branch-samples", type=int, default=0,
                    help="thinking-enabled 16-token branch probes per prompt "
                         "(default 0: degenerate on MiMo, and very slow)")
    ap.add_argument("--probe-thinking", choices=("on", "off"), default="on",
                    help="run the 16-token probe with thinking on (faithful but "
                         "slow) or off (fast; measures the answer opening)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--all-finished", action="store_true")
    ap.add_argument("--eval", action="store_true", help="score what is on disk")
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    out_path = args.out or os.path.join(run_dir, "data", "mimo_probe.jsonl")

    if args.eval:
        evaluate(run_dir, out_path)
        return

    load_env(os.path.join(ROOT, ".env"))
    key = os.environ.get("MIMO_API_KEY", "").strip()
    if not key:
        raise SystemExit("MIMO_API_KEY not set; nothing was called")
    cfg = (key,
           os.environ.get("MIMO_BASE_URL", "https://api.xiaomimimo.com/v1").rstrip("/"),
           os.environ.get("MIMO_MODEL", "mimo-v2.6-flash"))
    plan = build_plan(run_dir, args.n, args.seed,
                      only_natural=not args.all_finished)
    log(f"[plan] {len(plan)} prompts")
    run_collect(cfg, plan, out_path, args.workers, timeout=args.timeout,
                branch_samples=args.branch_samples,
                probe_thinking=(args.probe_thinking == "on"))


if __name__ == "__main__":
    main()
