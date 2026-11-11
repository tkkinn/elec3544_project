"""Shared prompt injection and parsing for Goose's first-request assessment."""
from __future__ import annotations

import re

INLINE_MODULE = """Before doing any work on the user's task, emit this exact first line:
ESTIMATE: D=<1-5>; L=<1-5>
D estimates how difficult the task is for you (1=trivial, 5=very hard).
L estimates the length of your complete answer (1=<50 tokens, 2=50-200,
3=200-500, 4=500-1500, 5=>1500).
Put this line at the very start of your response, before reasoning, tool use,
or the answer. Then continue the task normally. Do not omit or explain the line."""

INLINE_RE = re.compile(
    r"^\s*(?:<think>\s*)?ESTIMATE\s*:\s*D\s*=\s*([1-5])\s*;\s*"
    r"L\s*=\s*([1-5])(?:\s|$)",
    re.IGNORECASE,
)


def inject_assessment(body: dict) -> None:
    """Prepend the assessment to the system instructions in-place."""
    messages = list(body.get("messages") or [])
    system_index = next((i for i, message in enumerate(messages)
                         if message.get("role") == "system"), None)
    if system_index is None:
        messages.insert(0, {"role": "system", "content": INLINE_MODULE})
    else:
        system = dict(messages[system_index])
        content = system.get("content")
        if isinstance(content, str):
            system["content"] = INLINE_MODULE + "\n\n" + content
        elif isinstance(content, list):
            system["content"] = [{"type": "text", "text": INLINE_MODULE}, *content]
        else:
            system["content"] = INLINE_MODULE + (
                f"\n\n{content}" if content is not None else "")
        messages[system_index] = system
    body["messages"] = messages


def parse_assessment(reasoning: str, content: str) -> dict:
    """Parse only the first generated line from the model's reasoning/output."""
    initial = reasoning if reasoning.strip() else content
    match = INLINE_RE.match(initial)
    return {
        "d_inline_rating": float(match.group(1)) if match else None,
        "d_inline_len_bucket": float(match.group(2)) if match else None,
        "d_inline_parse": int(match is not None),
        "d_inline_raw": initial[:96].replace("\n", "\\n"),
    }
