#!/usr/bin/env python3
"""OpenAI-compatible LLM client for the QD-Evolve mutation operator.

Talks to the local LiteLLM gateway (Qwen/Qwen3.8-27B by default). The client is
deliberately thin: one blocking chat call per worker thread, explicit timeouts,
retries on transport errors, and full accounting of reasoning/content tokens so
the search log can report cost.

parse_candidate() extracts the SPEC/RATIONALE assignments from the model answer
with ast, which tolerates extra prose and is stricter than regexes.
"""
from __future__ import annotations

import ast
import json
import os
import time

import requests

RETRYABLE = (requests.ConnectionError, requests.Timeout)
TICK = chr(96)


class LLMError(RuntimeError):
    pass


def load_gateway(config):
    gw = config["gateway"]
    key = os.environ.get(gw.get("api_key_env", "LITELLM_API_KEY"))
    if not key:
        key = gw.get("api_key_fallback")
    if not key:
        raise LLMError("no API key: set LITELLM_API_KEY or gateway.api_key_fallback")
    return {
        "base_url": gw["base_url"].rstrip("/"),
        "model": gw["model"],
        "api_key": key,
    }


class LLMClient:
    def __init__(self, config):
        self.gw = load_gateway(config)
        self.temperature = float(config["search"].get("temperature", 0.75))
        self.max_tokens = int(config["search"].get("max_tokens", 8192))
        self.timeout = float(config["search"].get("request_timeout_s", 420))
        self.enable_thinking = bool(config["search"].get("enable_thinking", False))
        self.session = requests.Session()

    def chat(self, messages, temperature=None, max_tokens=None, timeout=None,
             model=None):
        """Return {content, reasoning, usage, latency_s, finish_reason}."""
        payload = {
            "model": model or self.gw["model"],
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        if not self.enable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        url = self.gw["base_url"] + "/v1/chat/completions"
        headers = {"Authorization": "Bearer " + self.gw["api_key"],
                   "Content-Type": "application/json"}
        t0 = time.time()
        last_err = None
        data = None
        for attempt in range(5):
            try:
                r = self.session.post(url, headers=headers, json=payload,
                                      timeout=self.timeout)
            except RETRYABLE as exc:
                last_err = exc
                time.sleep(3 * (attempt + 1))
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = LLMError(f"gateway HTTP {r.status_code}: {r.text[:300]}")
                time.sleep(3 * (attempt + 1))
                continue
            if r.status_code != 200:
                raise LLMError(f"gateway HTTP {r.status_code}: {r.text[:500]}")
            data = r.json()
            break
        if data is None:
            raise LLMError(f"gateway failed after retries: {last_err}")
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        usage = data.get("usage") or {}
        return {
            "content": content,
            "reasoning": reasoning,
            "usage": usage,
            "latency_s": round(time.time() - t0, 2),
            "finish_reason": choice.get("finish_reason"),
            "model": data.get("model"),
        }


def extract_code_block(text):
    """Return the contents of the last fenced code block, or the whole text."""
    if not text:
        return ""
    fence = TICK * 3
    parts = text.split(fence)
    if len(parts) >= 3:
        block = parts[-2]
        if block.startswith("python"):
            block = block[len("python"):]
        return block.strip()
    return text.strip()


def _literal(node, block):
    """Evaluate a literal node, tolerating JSON-style true/false/null."""
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError):
        pass
    seg = ast.get_source_segment(block, node)
    if seg is None:
        raise ValueError("cannot recover the literal source text")
    try:
        return json.loads(seg)
    except ValueError:
        pass
    fixed = (seg.replace(": false", ": False").replace(": true", ": True")
             .replace(": null", ": None").replace(":false", ":False")
             .replace(":true", ":True").replace(":null", ":None"))
    return ast.literal_eval(fixed)


def parse_candidate(text):
    """Parse SPEC and RATIONALE assignments out of a model answer.

    Returns (spec, rationale, error). On failure spec is None and error explains
    what the repair loop should fix. JSON-style true/false/null emitted by some
    models is accepted.
    """
    block = extract_code_block(text)
    if not block:
        return None, "", "the answer contained no code block"
    try:
        tree = ast.parse(block)
    except SyntaxError as exc:
        return None, "", f"the code block is not valid Python: {exc}"
    raw = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in ("SPEC", "RATIONALE"):
                raw[target.id] = node.value
    if "SPEC" not in raw:
        return None, "", "the code block did not assign SPEC = {...}"
    try:
        spec = _literal(raw["SPEC"], block)
    except (ValueError, SyntaxError) as exc:
        return None, "", f"SPEC is not a Python/JSON literal: {exc}"
    rationale = ""
    if "RATIONALE" in raw:
        try:
            rationale = str(_literal(raw["RATIONALE"], block))
        except (ValueError, SyntaxError):
            rationale = ""
    return spec, rationale, ""
