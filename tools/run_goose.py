#!/usr/bin/env python3
"""Drive N parallel `goose run` processes over the prompt corpus.

Each worker talks to its OWN logging-proxy port, so the proxy log can be
attributed to a specific prompt without shared state / races.

Worker loop:
  1. POST /__meta {"run_id": id}              (tag the next request)
  2. spawn `goose run -t <prompt> ...`        (env carries model settings)
  3. read newly appended proxy-log lines      (exact usage + rendered prompt)
  4. append merged row to results/merged.jsonl

Usage:
  python tools/run_goose.py --workers 10 --prompts data/prompts.jsonl \
      --out results/merged.jsonl --proxy-base-port 9101
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import urllib.request

MODEL = os.environ.get("SERVED_MODEL", "Qwen3-1.7B")

_print_lock = threading.Lock()


def log(msg):
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


SYSTEM_PROMPTS = {
    "goose_default": None,
    "custom_short": "You are a concise assistant. Prefer short, direct answers.",
    "custom_long": (
        "You are a meticulous senior technical writer. Before answering, consider the "
        "audience, the constraints imposed by the user and the structure of the input. "
        "Prefer precise wording, define unusual terms, and close with one sentence that "
        "states the main takeaway. Avoid filler, avoid hedging, and never invent facts. "
        "If information is missing, state the assumption you made and continue."),
}


def post_meta(port, item, inline_self_assessment=False):
    meta = {
        "run_id": item["id"],
        "temperature": item["temperature"],
        "top_p": item["top_p"],
        "max_tokens": item["max_tokens"],
        "presence_penalty": item["presence_penalty"],
        "enable_thinking": item["thinking"] == "on",
        "tool_choice": "none",
        "inline_self_assessment": inline_self_assessment,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/__meta",
        data=json.dumps(meta).encode(),
        headers={"Content-Type": "application/json"},
    )
    for _ in range(20):
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                r.read()
            return True
        except Exception:
            time.sleep(0.3)
    return False


def goose_cmd(item, goose_bin, extra, max_turns):
    cmd = [goose_bin, "run", "-t", item["prompt"],
           "--max-turns", str(max_turns), "--no-session", "--quiet",
           "--output-format", "json"]
    cmd += ["--no-profile"]
    sysmsg = SYSTEM_PROMPTS.get(item.get("system_style", "goose_default"))
    if sysmsg:
        cmd += ["--system", sysmsg]
    if item.get("tools") == "on":
        cmd += ["--with-builtin", "developer"]
    cmd += extra
    return cmd


def run_one(item, worker, port, logpath, args, offsets):
    env = dict(os.environ)
    env.update({
        "GOOSE_PROVIDER": "openai",
        "GOOSE_MODEL": MODEL,
        "OPENAI_HOST": f"http://127.0.0.1:{port}",
        "OPENAI_BASE_URL": f"http://127.0.0.1:{port}/v1",
        "OPENAI_API_KEY": "sk-local",
        "OPENAI_TIMEOUT": "180",
        "GOOSE_MODE": item["goose_mode"],
        "GOOSE_TEMPERATURE": str(item["temperature"]),
        "GOOSE_MAX_TOKENS": str(item["max_tokens"]),
        "GOOSE_CONTEXT_LIMIT": str(args.context_limit),
        "GOOSE_DISABLE_KEYRING": "1",
        "GOOSE_CLI_SHOW_COST": "0",
        "RUST_LOG": "error",
    })
    # Preserve the dataset's thinking mode for the model gateway.
    env.setdefault("GOOSE_THINKING", item["thinking"])

    post_meta(port, item, args.inline_self_assessment)
    t0 = time.time()
    ok, err = True, None
    try:
        p = subprocess.run(goose_cmd(item, args.goose_bin, args.goose_extra,
                                     args.max_turns),
                           env=env, capture_output=True, text=True,
                           timeout=args.timeout)
        if p.returncode != 0:
            ok, err = False, (p.stderr or p.stdout)[-800:]
    except subprocess.TimeoutExpired:
        ok, err = False, "timeout"
    dt = time.time() - t0

    # collect proxy records for this run id
    recs = []
    log_deadline = time.monotonic() + 3
    while True:
        try:
            with open(logpath, "r", encoding="utf-8") as f:
                f.seek(offsets.get(logpath, 0))
                for line in f:
                    try:
                        o = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if o.get("run_id") == item["id"]:
                        recs.append(o)
                offsets[logpath] = f.tell()
        except FileNotFoundError:
            pass
        if recs or time.monotonic() >= log_deadline:
            break
        time.sleep(0.1)

    if not recs:
        return {"run_id": item["id"], "ok": False, "error": err or "no proxy record",
                "wall_s": round(dt, 2)}
    used = recs[-1]
    msgs = used["request"].get("messages", [])
    all_msgs = [m for rec in recs for m in rec["request"].get("messages", [])]
    sys_chars = sum(len(m.get("content") or "") for m in all_msgs
                    if m.get("role") == "system")
    usr_chars = sum(len(m.get("content") or "") for m in all_msgs
                    if m.get("role") != "system")
    tool_defs = [tool for rec in recs for tool in rec["request"].get("tools", [])]
    usages = [rec.get("usage") or {} for rec in recs]

    def sum_usage(field):
        values = [usage.get(field) for usage in usages]
        if any(value is None for value in values):
            return None
        return sum(int(value) for value in values)

    prompt_tokens = sum_usage("prompt_tokens")
    completion_tokens = sum_usage("completion_tokens")
    total_tokens = sum_usage("total_tokens")
    if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
        total_tokens = prompt_tokens + completion_tokens
    tokens_ex_input = (
        total_tokens - prompt_tokens
        if total_tokens is not None and prompt_tokens is not None
        else completion_tokens
    )
    return {
        "run_id": item["id"],
        "ok": ok,
        "error": err,
        "max_turns": args.max_turns,
        "wall_s": round(dt, 2),
        "latency": round(float(used.get("latency", 0)), 3),
        "request_count": len(recs),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "tokens_ex_input": tokens_ex_input,
        "finish_reason": (
            "length" if any(rec.get("finish_reason") == "length" for rec in recs)
            else used.get("finish_reason")
        ),
        "n_messages": len(all_msgs),
        "n_tool_defs": len(tool_defs),
        "tool_schema_chars": sum(
            len(json.dumps(rec["request"].get("tools") or [])) for rec in recs),
        "request_messages_chars": sys_chars + usr_chars,
        "system_chars": sys_chars,
        "user_chars": usr_chars,
        "response_text": used.get("response_text", ""),
        "d_inline_rating": next(
            (rec["d_inline_rating"] for rec in recs
             if rec.get("inline_self_assessment")
             and rec.get("d_inline_rating") is not None), None),
        "d_inline_len_bucket": next(
            (rec["d_inline_len_bucket"] for rec in recs
             if rec.get("inline_self_assessment")
             and rec.get("d_inline_len_bucket") is not None), None),
        "d_inline_parse": next(
            (rec["d_inline_parse"] for rec in recs
             if rec.get("inline_self_assessment")), None),
        "request_params": {k: used["request"].get(k) for k in
                           ("temperature", "top_p", "max_tokens",
                            "max_completion_tokens", "presence_penalty",
                            "stream", "chat_template_kwargs", "thinking")},
        "rendered_messages": msgs,
        "t_request": used.get("t0"),
    }


def worker(wid, work_q, args, results_lock, out_f, done_ids, offsets):
    port = args.proxy_base_port + wid
    logpath = f"{args.proxy_log_dir}/proxy_{port}.jsonl"
    while True:
        try:
            item = work_q.get_nowait()
        except queue.Empty:
            return
        try:
            row = run_one(item, wid, port, logpath, args, offsets)
        except Exception as e:  # noqa: BLE001
            row = {"run_id": item["id"], "ok": False, "error": f"exception: {e}"}
        if args.require_ok and row.get("ok") and (
                row.get("prompt_tokens") is None
                or row.get("tokens_ex_input") is None):
            row["ok"] = False
            row["error"] = "missing token usage"
        with results_lock:
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_f.flush()
            n = len(done_ids) + 1
            done_ids.add(item["id"])
        if n % 25 == 0:
            log(f"progress {n}/{args.total}  (last ok={row.get('ok')} "
                f"tokens_ex_input={row.get('tokens_ex_input')})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="data/prompts.jsonl")
    ap.add_argument("--out", default="results/merged.jsonl")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--proxy-base-port", type=int, default=9101)
    ap.add_argument("--proxy-log-dir", default="logs")
    ap.add_argument("--goose-bin", default=os.path.expanduser("~/.local/bin/goose"))
    ap.add_argument("--goose-extra", nargs="*", default=[])
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--context-limit", type=int, default=32768)
    ap.add_argument("--max-turns", type=int, default=1)
    ap.add_argument("--inline-self-assessment", action="store_true",
                    help="inject self-assessment into each run's first Goose request")
    ap.add_argument("--require-ok", action="store_true")
    args = ap.parse_args()
    if args.max_turns < 1:
        ap.error("--max-turns must be at least 1")

    items = [json.loads(l) for l in open(args.prompts, encoding="utf-8")]
    items = items[args.offset:]
    if args.limit:
        items = items[:args.limit]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs(args.proxy_log_dir, exist_ok=True)

    done_ids, ok_rows = set(), {}
    if os.path.exists(args.out):
        for l in open(args.out, encoding="utf-8"):
            try:
                o = json.loads(l)
            except Exception:
                continue
            has_usage = (
                o.get("prompt_tokens") is not None
                and o.get("tokens_ex_input") is not None
            )
            if not args.require_ok or (o.get("ok") and has_usage):
                done_ids.add(o["run_id"])
                ok_rows[o["run_id"]] = o
    todo = [i for i in items if i["id"] not in done_ids]
    args.total = len(items)
    log(f"{len(items)} items, {len(done_ids)} already done, {len(todo)} to run")

    q = queue.Queue()
    for it in todo:
        q.put(it)
    lock = threading.Lock()
    offsets = {}
    with open(args.out, "a", encoding="utf-8") as out_f:
        threads = [threading.Thread(target=worker, daemon=True,
                                    args=(w, q, args, lock, out_f, done_ids, offsets))
                   for w in range(args.workers)]
        for t in threads:
            t.start()
        try:
            for t in threads:
                t.join()
        except KeyboardInterrupt:
            log("interrupted, partial results kept")
    log("done")


if __name__ == "__main__":
    main()
