#!/usr/bin/env python3
"""Collect *model-judged task difficulty* as a pre-generation feature.

Why
---
`reports/model_report_v2.md` ends with "to go one step further we need a
semantic / difficulty signal, e.g. let the model self-assess task difficulty".
v3 only tried two *implicit* proxies (prompt logprob perplexity, self-estimated
length) and both were flat.  This script asks the model under test the question
directly, **before** it answers:

    "rate how hard the task above is for you, 1 (trivial) .. 5 (very hard)"

That is a legitimate pre-hoc feature: it costs one extra prefill and does not
touch the measured run (we never inject the question into the real turn --
that would change the behaviour we are trying to predict).

Elicitations (``forced``/``len``/``elicit`` on by default)
----------------------------------------------------------
``forced``  one forward pass, ``max_tokens=1`` with logprobs; the distribution
            over the digit tokens 1..5 is read out directly.  Gives
            ``d_ev`` (expected difficulty), ``d_entropy`` (how undecided the
            model is), ``d_margin`` and ``d_mass`` (how much probability sits
            on the 1-5 scale at all -> a validity check).
``elicit``  ``--samples`` short sampled generations at the *real* temperature,
            parsed to a digit: ``d_free_mean / d_free_std / d_free_agree``.
            A rating that flips across samples carries no information, so the
            agreement rate matters as much as the value.
``len``     the same trick, but the question is a constrained 5-bucket
            self-estimate of the answer length (``<50 / 50-200 / 200-500 /
            500-1500 / >1500``) -> ``dl_ev_tok``.  v3's free-form token guess
            was mostly parse noise; this is the graded version.
``think``   same question with ``enable_thinking=True``, task quoted and
            "do not solve it" in the prompt.  *Opt-in only (``--modes
            forced,elicit,think``)*: a 1.7B ignores the instruction and starts
            solving the task, so the rating is usually unparseable.  Kept in
            the file as a documented negative result, not used by v8.
``inline``  read the self-assessment from the first response of an actual
            Goose run started with ``run_goose.py --inline-self-assessment``.
            No extra model request is sent by this collector.

Output: ``data/difficulty_features.jsonl`` -- resumable, one row per run_id.

Usage:
    .venv/bin/python tools/collect_difficulty.py --limit 64      # smoke test
    .venv/bin/python tools/collect_difficulty.py --limit 400     # signal check
    .venv/bin/python tools/collect_difficulty.py                  # full run
    .venv/bin/python tools/collect_difficulty.py --modes inline
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_length as M                        # noqa: E402
from collect_probe_features import load_requests  # noqa: E402
from inline_assessment import parse_assessment  # noqa: E402

LOCK = threading.Lock()
DIGIT_RE = re.compile(r"[1-5]")

# knobs that would make the probe non-comparable or truncate the digit
DROP_KEYS = ("stream", "stream_options", "extra_body", "stop", "stop_token_ids",
             "min_p", "top_k", "repetition_penalty")

QUESTION = (
    "Before doing anything else, rate how hard the task above is for you to "
    "COMPLETE correctly and carefully. Use a 1-5 scale: "
    "1 = trivial, 2 = easy, 3 = moderate, 4 = hard, 5 = very hard. "
    "Reply with a single digit 1-5 and nothing else."
)

# with thinking enabled the model happily starts *solving* the task, so the
# rating question gets its own, task-quoting prompt instead of an appended turn
THINK_PROMPT = """You will be shown a task. Do NOT solve it and do NOT reply to it.

Task:
\"\"\"
{task}
\"\"\"

Think briefly, then estimate how hard it would be for *you* to complete this
task correctly and carefully, on this scale:
1 = trivial, 2 = easy, 3 = moderate, 4 = hard, 5 = very hard.

When you are done thinking, output exactly one line: Answer: N"""

# v3 asked for a free-form token count and the parse/noise ate the signal; this
# asks the *same* question as a constrained 5-bucket readout instead.
LEN_QUESTION = (
    "Before doing anything else, estimate how many tokens your complete answer "
    "to the task above will take. Use this scale: "
    "1 = under 50 tokens, 2 = 50-200, 3 = 200-500, 4 = 500-1500, "
    "5 = over 1500. Reply with a single digit 1-5 and nothing else."
)
LEN_BUCKETS = (25.0, 100.0, 350.0, 1000.0, 2500.0)


def _task_text(payload) -> str:
    """The last user message -- the task the model is asked to rate."""
    for m in reversed(payload.get("messages") or []):
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
        if c:
            return str(c)
    return ""


def _think_body(payload, strip_tools):
    body = {k: v for k, v in payload.items() if k not in DROP_KEYS}
    system = [m for m in (payload.get("messages") or [])
              if m.get("role") == "system"]
    body["messages"] = system + [
        {"role": "user", "content": THINK_PROMPT.format(task=_task_text(payload))}
    ]
    if strip_tools:
        for k in ("tools", "tool_choice", "parallel_tool_calls"):
            body.pop(k, None)
    return body


# --------------------------------------------------------------------------- #
def _chat(session, base_url, payload, *, max_tokens, temperature, seed,
          thinking, top_logprobs=None, strip_tools=False, timeout=180,
          question=QUESTION):
    """Replay the logged request plus one extra 'rate the difficulty' turn."""
    body = {k: v for k, v in payload.items() if k not in DROP_KEYS}
    msgs = list(body.get("messages") or [])
    msgs.append({"role": "user", "content": question})
    body["messages"] = msgs
    body["max_tokens"] = max_tokens
    body["temperature"] = temperature
    body["seed"] = seed
    body["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
    if strip_tools:
        for k in ("tools", "tool_choice", "parallel_tool_calls"):
            body.pop(k, None)
    if top_logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = int(top_logprobs)
    else:
        body.pop("logprobs", None)
        body.pop("top_logprobs", None)
    r = session.post(f"{base_url}/v1/chat/completions", json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _content_logprobs(resp) -> list[dict]:
    lp = (resp.get("choices") or [{}])[0].get("logprobs")
    if isinstance(lp, dict):
        return lp.get("content") or []
    if isinstance(lp, list):                     # older/plain-completion shape
        return lp
    return []


def forced_features(session, base_url, payload, strip_tools=False, timeout=180,
                    question=QUESTION, prefix="d_"):
    """Single forward: read P(digit) over 1..5 straight out of the logprobs."""
    resp = _chat(session, base_url, payload, max_tokens=1, temperature=0.0,
                 seed=0, thinking=False, top_logprobs=20,
                 strip_tools=strip_tools, timeout=timeout, question=question)
    content = _content_logprobs(resp)
    first_tok = ""
    best: dict[int, float] = {}          # digit -> best logprob seen
    if content:
        head = content[0] if isinstance(content[0], dict) else {}
        first_tok = str(head.get("token") or "")
        for cand in [head] + list(head.get("top_logprobs") or []):
            tok = str(cand.get("token") or "").strip()
            if tok in {"1", "2", "3", "4", "5"}:
                k = int(tok)
                best[k] = max(best.get(k, -1e9), float(cand.get("logprob", -1e9)))
    out = {f"{prefix}p{k}": 0.0 for k in range(1, 6)}
    out.update({f"{prefix}ev": np.nan, f"{prefix}entropy": np.nan,
                f"{prefix}top": np.nan, f"{prefix}margin": np.nan,
                f"{prefix}mass": np.nan, f"{prefix}n_found": 0,
                f"{prefix}tok": first_tok[:16]})
    if best:
        ks = sorted(best)
        lps = np.array([best[k] for k in ks], dtype=float)
        out[f"{prefix}mass"] = float(np.exp(lps).sum())   # prob. on the 1-5 scale
        p = np.exp(lps - lps.max())
        p /= p.sum()
        for k, pk in zip(ks, p):
            out[f"{prefix}p{k}"] = float(pk)
        out[f"{prefix}ev"] = float((np.array(ks, dtype=float) * p).sum())
        out[f"{prefix}entropy"] = float(-(p * np.log(p + 1e-12)).sum())
        order = np.argsort(-p)
        out[f"{prefix}top"] = int(ks[int(order[0])])
        out[f"{prefix}margin"] = float(
            p[order[0]] - (p[order[1]] if len(p) > 1 else 0.0))
        out[f"{prefix}n_found"] = int(len(ks))
    return out


def len_features(session, base_url, payload, strip_tools=False, timeout=180):
    """Constrained self-estimated length: P(bucket) -> expected tokens."""
    out = forced_features(session, base_url, payload, strip_tools=strip_tools,
                          timeout=timeout, question=LEN_QUESTION, prefix="dl_")
    p = np.array([out[f"dl_p{k}"] for k in range(1, 6)], dtype=float)
    if p.sum() > 0:
        logs = np.log(np.array(LEN_BUCKETS))
        out["dl_ev_log"] = float((p * logs).sum())
        out["dl_ev_tok"] = float(np.exp(out["dl_ev_log"]))
    else:
        out["dl_ev_log"] = np.nan
        out["dl_ev_tok"] = np.nan
    return out


def elicit_features(session, base_url, payload, samples=3, strip_tools=False,
                    timeout=180):
    """Sampled short generations at the run's real temperature -> mean/std."""
    vals, raws, ok = [], [], 0
    temp = float(payload.get("temperature", 0.7) or 0.7)
    temp = max(temp, 0.7)                        # greedy would be deterministic
    for s in range(samples):
        try:
            resp = _chat(session, base_url, payload, max_tokens=12,
                         temperature=temp, seed=200 + s, thinking=False,
                         strip_tools=strip_tools, timeout=timeout)
        except Exception:                        # noqa: BLE001
            vals.append(np.nan)
            continue
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        txt = (msg.get("content") or "").strip()
        m = DIGIT_RE.search(txt)
        vals.append(float(m.group()) if m else np.nan)
        if s == 0:
            raws.append(txt[:24])
        ok += int(m is not None)
    a = np.asarray(vals, dtype=float)
    good = a[~np.isnan(a)]
    if len(good) == 0:
        return {"d_free_mean": np.nan, "d_free_std": np.nan,
                "d_free_agree": np.nan, "d_free_parse": 0.0, "d_free_raw": ""}
    mode = float(np.bincount(good.astype(int)).argmax())
    return {"d_free_mean": float(good.mean()), "d_free_std": float(good.std()),
            "d_free_agree": float((good == mode).mean()),
            "d_free_parse": ok / max(1, samples),
            "d_free_raw": (raws[0] if raws else "")}


def think_features(session, base_url, payload, max_tokens=512,
                   strip_tools=False, timeout=300):
    """Deliberated rating: the answer plus how long the model deliberated.

    The task is *quoted* inside the prompt and the model is told not to solve
    it -- otherwise a thinking-enabled 1.7B just starts working on the task and
    the 512-token cap is hit with no rating at all.
    """
    body = _think_body(payload, strip_tools)
    body["max_tokens"] = max_tokens
    body["temperature"] = 0.0
    body["seed"] = 0
    body["chat_template_kwargs"] = {"enable_thinking": True}
    body.pop("logprobs", None)
    body.pop("top_logprobs", None)
    r = session.post(f"{base_url}/v1/chat/completions", json=body, timeout=timeout)
    r.raise_for_status()
    resp = r.json()
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    txt = (msg.get("content") or "").strip()
    reasoning = msg.get("reasoning_content") or ""
    if not reasoning and "<think>" in txt and "</think>" in txt:
        reasoning = txt[txt.find("<think>") + len("<think>"):txt.find("</think>")]
    answer = txt.split("</think>")[-1] if "</think>" in txt else txt
    hits = list(DIGIT_RE.finditer(answer))
    usage = resp.get("usage") or {}
    return {
        "d_think_val": float(hits[-1].group()) if hits else np.nan,
        "d_think_len": float(usage.get("completion_tokens") or 0),
        "d_think_reason_chars": float(len(reasoning)),
        "d_think_trunc": int(ch.get("finish_reason") == "length"),
        "d_think_raw": answer.strip()[:32],
    }


def load_inline_features(pattern: str) -> dict[str, dict]:
    """Read self-assessments captured from Goose's actual first requests."""
    out = {}
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as file:
            for line in file:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not rec.get("inline_self_assessment"):
                    continue
                run_id = rec.get("run_id")
                if not run_id:
                    continue
                parsed = parse_assessment(
                    rec.get("response_reasoning") or "",
                    rec.get("response_text") or "",
                )
                out[run_id] = parsed
    return out


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/difficulty_features.jsonl")
    ap.add_argument("--logs", default="logs/proxy_*.jsonl")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--modes", default="forced,len,elicit")
    ap.add_argument("--strip-tools", action="store_true",
                    help="drop tool schemas for the probe (cleaner digit reply)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    df, _ = M.build_dataset()
    reqs = load_requests(args.logs)
    inline_by_run = load_inline_features(args.logs) if "inline" in args.modes.split(",") else {}
    run_ids = [r for r in df["run_id"].tolist() if r in reqs]
    if args.limit:
        run_ids = run_ids[: args.limit]

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    mode_keys = {
        "forced": ("d_ev",),
        "len": ("dl_ev",),
        "elicit": ("d_free_parse",),
        "think": ("d_think_len",),
        "inline": ("d_inline_parse",),
    }
    unknown_modes = set(modes) - set(mode_keys)
    if unknown_modes:
        raise SystemExit(f"unknown mode(s): {', '.join(sorted(unknown_modes))}")

    cached: dict[str, set[str]] = {}
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                try:
                    old = json.loads(line)
                    rid = old["run_id"]
                    present = cached.setdefault(rid, set())
                    present.update(
                        mode for mode in modes
                        if any(key in old for key in mode_keys[mode])
                    )
                except (json.JSONDecodeError, KeyError):
                    pass
    pending = {
        rid: [mode for mode in modes if mode not in cached.get(rid, set())]
        for rid in run_ids
    }
    pending = {rid: todo_modes for rid, todo_modes in pending.items() if todo_modes}
    print(f"{len(run_ids)} runs, {len(run_ids) - len(pending)} cached, "
          f"{len(pending)} to go, "
          f"modes={modes}", flush=True)

    local = threading.local()

    def sess():
        if not hasattr(local, "s"):
            local.s = requests.Session()
            local.s.headers.update({"Content-Type": "application/json"})
        return local.s

    def one(rid, pending_modes):
        payload = reqs[rid]
        row = {"run_id": rid}
        for mode in pending_modes:
            try:
                if mode == "forced":
                    row.update(forced_features(sess(), args.base_url, payload,
                                               args.strip_tools))
                elif mode == "len":
                    row.update(len_features(sess(), args.base_url, payload,
                                            args.strip_tools))
                elif mode == "elicit":
                    row.update(elicit_features(sess(), args.base_url, payload,
                                               args.samples, args.strip_tools))
                elif mode == "think":
                    row.update(think_features(sess(), args.base_url, payload,
                                              strip_tools=args.strip_tools))
                elif mode == "inline":
                    if rid not in inline_by_run:
                        raise ValueError(
                            "no inline self-assessment from Goose; run "
                            "run_goose.py with --inline-self-assessment first"
                        )
                    row.update(inline_by_run[rid])
            except Exception as exc:             # noqa: BLE001
                row[f"{mode}_error"] = repr(exc)[:120]
        return row

    n_ok = n_err = 0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as fout, \
            ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(one, rid, todo_modes)
                for rid, todo_modes in pending.items()]
        for i, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            err = any(k.endswith("_error") for k in row)
            with LOCK:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                n_ok += int(not err)
                n_err += int(err)
            if i % 100 == 0 or i == len(pending):
                print(f"  {i}/{len(pending)}  errors {n_err}", flush=True)

    print(f"done: {n_ok} ok / {n_err} with errors")
    print("->", args.out)


if __name__ == "__main__":
    sys.exit(main())
