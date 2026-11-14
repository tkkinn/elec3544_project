#!/usr/bin/env python3
"""Transparent OpenAI-compatible logging proxy for a local model or remote API.

* forwards /v1/chat/completions (streaming or not) to the upstream server
* forces `stream_options.include_usage = true` so we always get exact token counts
* logs one JSON record per request:
      run_id, requested params, rendered messages, response text,
      prompt_tokens, completion_tokens, total_tokens, latency

The run_id is taken from the request header `X-Run-Id` (falling back to
`X-Run-Id` set through /__meta) so the driver can tag each Goose run.

Usage: python tools/logproxy.py --port 9101 --upstream http://127.0.0.1:8000 \
                                 --log logs/proxy_9101.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import time

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from inline_assessment import inject_assessment, parse_assessment

app = FastAPI()
CFG = {
    "upstream": "http://127.0.0.1:8000",
    "log": "logs/proxy.jsonl",
    "meta": {},
    "api_key": None,
    "model": None,
}
CLIENT: httpx.AsyncClient | None = None
INLINE_INJECTED_RUN: str | None = None


def write(rec):
    with open(CFG["log"], "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


@app.on_event("startup")
async def _startup():
    global CLIENT
    headers = {"api-key": CFG["api_key"]} if CFG["api_key"] else {}
    CLIENT = httpx.AsyncClient(
        base_url=CFG["upstream"], headers=headers, timeout=None)


@app.post("/__meta")
async def meta(request: Request):
    global INLINE_INJECTED_RUN
    CFG["meta"] = await request.json()
    INLINE_INJECTED_RUN = None
    return {"ok": True}


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/__config")
async def config():
    return {
        "upstream": CFG["upstream"],
        "model": CFG["model"],
        "api_key_configured": bool(CFG["api_key"]),
    }


@app.get("/v1/models")
async def models():
    r = await CLIENT.get("v1/models")
    return JSONResponse(r.json())


@app.post("/v1/chat/completions")
async def chat(request: Request):
    global INLINE_INJECTED_RUN
    body = await request.json()
    run_id = request.headers.get("x-run-id") or CFG["meta"].get("run_id", "unknown")
    stream = bool(body.get("stream"))
    if stream:
        body.setdefault("stream_options", {})["include_usage"] = True

    # ---- per-run settings injection (authoritative) ----
    original = {k: body.get(k) for k in
                ("temperature", "top_p", "max_tokens", "presence_penalty",
                 "frequency_penalty", "chat_template_kwargs",
                 "max_completion_tokens", "thinking")}
    for k in ("temperature", "top_p", "max_tokens", "presence_penalty",
              "frequency_penalty", "seed", "tool_choice"):
        v = CFG["meta"].get(k)
        if v is not None:
            body[k] = v
    think = CFG["meta"].get("enable_thinking")
    if think is not None:
        ctk = dict(body.get("chat_template_kwargs") or {})
        ctk["enable_thinking"] = bool(think)
        body["chat_template_kwargs"] = ctk
    inline_assessment = bool(
        CFG["meta"].get("inline_self_assessment")
        and INLINE_INJECTED_RUN != run_id
    )
    if inline_assessment:
        inject_assessment(body)
        INLINE_INJECTED_RUN = run_id

    if CFG["api_key"]:
        body["model"] = CFG["model"]
        body.pop("chat_template_kwargs", None)
        body.pop("seed", None)
        max_tokens = body.pop("max_tokens", None)
        if max_tokens is not None:
            body.setdefault("max_completion_tokens", max_tokens)
        if think is not None:
            body["thinking"] = {
                "type": "enabled" if bool(think) else "disabled"}

    t0 = time.time()
    if not stream:
        r = await CLIENT.post("chat/completions", json=body)
        dt = time.time() - t0
        data = r.json()
        usage = data.get("usage", {}) or {}
        text = ""
        reasoning = ""
        try:
            message = data["choices"][0]["message"]
            text = message.get("content") or ""
            reasoning = message.get("reasoning_content") or ""
        except Exception:
            pass
        inline_features = parse_assessment(reasoning, text) if inline_assessment else {}
        write({"run_id": run_id, "t0": t0, "latency": dt, "request": body,
               "request_original": original,
               "response_text": text, "response_reasoning": reasoning,
               "inline_self_assessment": inline_assessment,
               **inline_features, "usage": usage, "finish_reason":
               (data.get("choices") or [{}])[0].get("finish_reason")})
        return JSONResponse(data, status_code=r.status_code)

    # streaming pass-through with accumulation
    async def gen():
        chunks_text = []
        chunks_reasoning = []
        usage = {}
        finish = None
        buf = b""
        recorded = False

        def record_response(status=None, error_body=None):
            nonlocal recorded
            if recorded:
                return
            response_text = "".join(chunks_text)
            response_reasoning = "".join(chunks_reasoning)
            inline_features = (
                parse_assessment(response_reasoning, response_text)
                if inline_assessment else {}
            )
            rec = {
                "run_id": run_id, "t0": t0, "latency": time.time() - t0,
                "request": body, "request_original": original,
                "response_text": response_text,
                "response_reasoning": response_reasoning,
                "inline_self_assessment": inline_assessment,
                **inline_features, "usage": usage, "finish_reason": finish,
            }
            if status is not None:
                rec["status"] = status
            if error_body is not None:
                rec["error_body"] = error_body
            write(rec)
            recorded = True

        try:
            async with CLIENT.stream("POST", "chat/completions", json=body) as r:
                if r.status_code != 200:
                    err = await r.aread()
                    record_response(
                        status=r.status_code,
                        error_body=err.decode(errors="replace")[:2000])
                    yield err
                    return
                async for chunk in r.aiter_raw():
                    buf += chunk
                    saw_done = False
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        line = line.strip()
                        if not line.startswith(b"data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == b"[DONE]":
                            saw_done = True
                            continue
                        try:
                            obj = json.loads(payload)
                        except json.JSONDecodeError:
                            continue
                        if obj.get("usage"):
                            usage = obj["usage"]
                        for ch in obj.get("choices", []):
                            delta = ch.get("delta") or {}
                            if delta.get("content"):
                                chunks_text.append(delta["content"])
                            reasoning = (delta.get("reasoning_content")
                                         or delta.get("reasoning"))
                            if reasoning:
                                chunks_reasoning.append(reasoning)
                            if ch.get("finish_reason"):
                                finish = ch["finish_reason"]
                    if saw_done:
                        record_response()
                    yield chunk
        finally:
            record_response()

    return StreamingResponse(gen(), media_type="text/event-stream")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9101)
    ap.add_argument("--upstream", default="http://127.0.0.1:8000")
    ap.add_argument("--log", default="logs/proxy.jsonl")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    CFG.update(
        upstream=a.upstream,
        log=a.log,
        api_key=os.environ.get("MIMO_API_KEY"),
        model=os.environ.get("MIMO_MODEL"),
    )
    if CFG["api_key"] and not CFG["model"]:
        raise SystemExit("MIMO_MODEL must be set when MIMO_API_KEY is set")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
