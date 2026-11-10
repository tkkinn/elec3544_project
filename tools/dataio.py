#!/usr/bin/env python3
"""Raw -> labeled rows adapter.

Two collection sources are supported by the same schema:
  * tools/run_goose.py + tools/logproxy.py (legacy goose runs), and
  * tools/collect_agent_trace.py (bench-eval v2 agent traces read from the
    Postgres database, no new generation).

`results/merged.jsonl` is written by one of those collectors.
This module converts it into a tidy pandas frame joined with the design matrix
and adds derived text features.  Shared by analyze.py / uncapped.py and by
model_length.py (v1-v9).
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd


def zh_ratio(s: str) -> float:
    if not s:
        return 0.0
    return sum(1 for c in s if "\u4e00" <= c <= "\u9fff") / max(1, len(s))


def text_feats(s: str) -> dict:
    words = re.findall(r"[A-Za-z']+", s)
    return {
        "input_chars": len(s),
        "input_words": len(words),
        "zh_char_ratio": zh_ratio(s),
        "has_code_fence": int("```" in s),
        "has_table": int(s.count("|") >= 6),
        "n_digits": sum(c.isdigit() for c in s),
        "n_newlines": s.count("\n"),
        "n_questions": s.count("?") + s.count("？"),
        "mean_line_len": float(np.mean([len(l) for l in s.split("\n")])) if s else 0.0,
        "unique_word_ratio": (len(set(w.lower() for w in words)) / len(words)) if words else 0.0,
        "has_numbered_list": int(bool(re.search(r"(^|\n)\s*\d+[\.\)]", s))),
    }


def tokens_excluding_input(df: pd.DataFrame) -> pd.Series:
    """Return all generated-token usage, including thinking, across requests."""
    completion = pd.to_numeric(df.get("completion_tokens"), errors="coerce")
    if "total_tokens" in df and "prompt_tokens" in df:
        total = pd.to_numeric(df["total_tokens"], errors="coerce")
        prompt = pd.to_numeric(df["prompt_tokens"], errors="coerce")
        measured = total - prompt
        if "tokens_ex_input" in df:
            measured = measured.fillna(
                pd.to_numeric(df["tokens_ex_input"], errors="coerce"))
        return measured.fillna(completion)
    if "tokens_ex_input" in df:
        return pd.to_numeric(df["tokens_ex_input"], errors="coerce").fillna(completion)
    return completion


def load(design_path="data/prompts.jsonl", results_path="results/merged.jsonl",
         require_ok=True):
    design_rows = [json.loads(l) for l in open(design_path, encoding="utf-8")
                   if l.strip()]
    rows = [json.loads(l) for l in open(results_path, encoding="utf-8")
            if l.strip()]
    # the agent-trace corpus has no de-censoring re-runs, so the uncapped files
    # are legitimately empty -> return an empty frame with the columns the v1
    # cleaning funnel reads, instead of crashing on an empty merge.
    if not design_rows or not rows:
        return pd.DataFrame(columns=["id", "run_id", "out_len",
                                     "tokens_ex_input", "truncated"])
    design = pd.DataFrame(design_rows)
    res = pd.DataFrame(rows)
    if require_ok and "ok" in res:
        res = res[res["ok"] == True]  # noqa: E712
    df = design.merge(res, left_on="id", right_on="run_id", how="inner")
    feats = df["prompt"].apply(text_feats).apply(pd.Series)
    df = pd.concat([df.reset_index(drop=True), feats], axis=1)
    df["tokens_ex_input"] = tokens_excluding_input(df)
    df["out_len"] = df["tokens_ex_input"].astype(float)
    df["truncated"] = (df["finish_reason"] == "length").astype(int)
    request_count = (pd.to_numeric(df["request_count"], errors="coerce").fillna(1)
                     if "request_count" in df else 1)
    df["tool_schema_chars"] = (
        df["system_chars"] - 573 * request_count).clip(lower=0)
    df["is_thinking"] = (df["thinking"] == "on").astype(int)
    return df


def bootstrap_ci(x, n=1000, alpha=0.05, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) < 5:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


if __name__ == "__main__":
    d = load()
    print(f"{len(d)} rows; mean out_len={d.out_len.mean():.1f}; "
          f"truncated={d.truncated.mean():.1%}")
