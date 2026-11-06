#!/usr/bin/env python3
"""Generate a large, feature-labelled prompt corpus for output-length modelling.

Every sample is ONE single-turn input (no multi-turn).  The design is a
randomised factorial over:

  input features   : task_type, language, domain, target input length,
                     instruction style, output constraint, few-shot count,
                     code/table/number presence
  settings features: thinking mode, temperature, top_p, max_tokens,
                     presence_penalty, system prompt style, tools on/off,
                     goose mode

Run:  python tools/gen_data.py --n 5400 --out data/prompts.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import string

# --------------------------------------------------------------------------
# content generators
# --------------------------------------------------------------------------

EN_SUBJ = ["The operations team", "The research group", "Our supplier", "The city council",
           "The engineering department", "A regional hospital", "The logistics partner",
           "The analytics unit", "The maintenance crew", "A mid-sized retailer",
           "The climate observatory", "The software vendor", "The finance office",
           "The field survey crew", "The marketing team"]
EN_VERB = ["reported", "confirmed", "estimated", "observed", "announced", "noted",
           "measured", "documented", "predicted", "flagged"]
EN_OBJ = ["a steady increase in throughput", "a minor delay in the delivery schedule",
          "an unexpected drop in sensor accuracy", "higher than expected energy use",
          "a change in the sampling procedure", "improved response times",
          "an anomaly in the weekly figures", "a reduction in maintenance downtime",
          "a shift in customer preference", "a gap in the reporting pipeline"]
EN_TAIL = ["during the third quarter", "after the upgrade last spring",
           "compared with the same period a year earlier", "across all three sites",
           "while the pilot programme was running", "despite the budget reduction",
           "in the northern district", "as part of the routine audit",
           "before the new policy took effect", "throughout the holiday season"]
EN_NUM = ["12", "3.7", "48", "0.9", "240", "7", "19.5", "63", "2.4", "118"]


def en_sentence(rng: random.Random) -> str:
    r = rng.random()
    s = f"{rng.choice(EN_SUBJ)} {rng.choice(EN_VERB)} {rng.choice(EN_OBJ)} {rng.choice(EN_TAIL)}"
    if r < 0.35:
        s += f", citing a {rng.choice(EN_NUM)} percent difference from the baseline"
    elif r < 0.55:
        s += f"; the recorded value was {rng.choice(EN_NUM)} units"
    elif r < 0.7:
        s += ", although the sample size was small"
    return s + "."


def en_paragraph(rng: random.Random, n_sent: int) -> str:
    return " ".join(en_sentence(rng) for _ in range(n_sent))


ZH_SUBJ = ["运营团队", "研究小组", "我们的供应商", "市政府", "工程部门", "一家地区医院",
           "物流合作伙伴", "数据分析部门", "维修班组", "一家中型零售商", "气候观测站"]
ZH_VERB = ["报告了", "确认了", "估计了", "观察到", "公布了", "记录了", "预测了"]
ZH_OBJ = ["产能的稳定增长", "交付计划的轻微延迟", "传感器精度的意外下降", "高于预期的能耗",
          "采样流程的变化", "响应时间的改善", "周度数据中的异常", "维护停机时间的减少",
          "顾客偏好的转变", "报表流程中的缺口"]
ZH_TAIL = ["在第三季度", "在去年春季升级之后", "与去年同期相比", "在所有三个站点",
           "在试点项目运行期间", "尽管预算被削减", "在北部片区", "作为常规审计的一部分"]


def zh_sentence(rng: random.Random) -> str:
    s = f"{rng.choice(ZH_SUBJ)}{rng.choice(ZH_VERB)}{rng.choice(ZH_OBJ)}{rng.choice(ZH_TAIL)}"
    if rng.random() < 0.4:
        s += f"，比基线相差{rng.choice(EN_NUM)}%"
    return s + "。"


def zh_paragraph(rng: random.Random, n_sent: int) -> str:
    return "".join(zh_sentence(rng) for _ in range(n_sent))


PY_TEMPLATES = [
    """def process_{name}(records):
    \"\"\"Aggregate {field} over the given records.\"\"\"
    total = 0
    count = 0
    for r in records:
        if r.get("{field}") is None:
            continue
        total += r["{field}"]
        count += 1
    return total / count if count else 0.0""",
    """def {name}_filter(items, threshold={num}):
    out = []
    for i in items:
        if i.get("score", 0) >= threshold:
            out.append(i)
    return sorted(out, key=lambda x: x["score"], reverse=True)""",
    """class {Name}Cache:
    def __init__(self, capacity={num}):
        self.capacity = capacity
        self.data = {{}}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value""",
]


def code_block(rng: random.Random, n_items: int) -> str:
    names = ["compute", "load", "sync", "merge", "flush", "rank", "expand", "verify"]
    parts = []
    for _ in range(n_items):
        tpl = rng.choice(PY_TEMPLATES)
        name = rng.choice(names) + "_" + rng.choice(["data", "rows", "batch", "state"])
        parts.append(tpl.format(name=name, Name=name.capitalize(), field=rng.choice(
            ["latency", "score", "weight", "count"]), num=rng.choice(EN_NUM)))
    return "\n\n".join(parts)


def table_block(rng: random.Random, n_rows: int) -> str:
    head = "| region | month | units | revenue | growth |\n|---|---|---|---|---|"
    rows = []
    for i in range(n_rows):
        rows.append(f"| R{rng.randint(1, 9)} | {rng.choice(['Jan','Feb','Mar','Apr','May','Jun'])} | "
                    f"{rng.randint(20, 900)} | {rng.randint(1000, 99000)} | "
                    f"{rng.uniform(-12, 34):.1f}% |")
    return head + "\n" + "\n".join(rows)


def dialogue_block(rng: random.Random, n_turns: int) -> str:
    speakers = ["user", "assistant"]
    lines = []
    for i in range(n_turns):
        spk = speakers[i % 2]
        if spk == "user":
            lines.append("user: " + en_sentence(rng))
        else:
            lines.append("assistant: " + en_paragraph(rng, 2))
    return "\n".join(lines)


def math_block(rng: random.Random, n_items: int) -> str:
    ops = ["+", "-", "*"]
    out = []
    for _ in range(n_items):
        a, b = rng.randint(12, 480), rng.randint(3, 40)
        out.append(f"{a} {rng.choice(ops)} {b}")
    return ", ".join(out)


def list_block(rng: random.Random, n_items: int) -> str:
    return "\n".join(f"{i+1}. {en_sentence(rng)}" for i in range(n_items))


def pad_to_target(rng, target_tokens, language, domain):
    """Build a body of roughly `target_tokens` model tokens."""
    if language == "zh":
        per_sent_tok = 26
        def gen(n): return zh_paragraph(rng, n)
    else:
        per_sent_tok = 22
        def gen(n): return en_paragraph(rng, n)

    if domain == "code":
        # each template ~ 90 tokens
        n = max(1, target_tokens // 90)
        return code_block(rng, n), 90
    if domain == "table":
        n = max(2, target_tokens // 22)
        return table_block(rng, n), 22
    if domain == "dialogue":
        n = max(2, target_tokens // 55)
        return dialogue_block(rng, n), 55
    if domain == "list":
        n = max(2, target_tokens // 30)
        return list_block(rng, n), 30
    if domain == "math":
        n = max(1, target_tokens // 12)
        return math_block(rng, n), 12
    if domain == "mixed":
        half = target_tokens // 2
        a, _ = pad_to_target(rng, half, language, "prose")
        b, _ = pad_to_target(rng, target_tokens - half, language, "table")
        return a + "\n\n" + b, per_sent_tok
    # prose
    n = max(1, int(target_tokens / per_sent_tok))
    return gen(n), per_sent_tok


TASK_SPECS = {
    "summarize": {
        "verbs": ["Summarize the following text", "Give a summary of the text below",
                  "Condense the report below into its key findings"],
        "payload": True,
    },
    "translate": {
        "verbs": ["Translate the following text into {other_lang}",
                  "Render the passage below in {other_lang}, keeping the register"],
        "payload": True,
    },
    "code_generate": {
        "verbs": ["Write a Python function that aggregates the input shown below",
                  "Implement the described transformation for the sample data below"],
        "payload": True,
    },
    "code_explain": {
        "verbs": ["Explain what the following code does", "Walk through the code below"],
        "payload": True,
    },
    "code_fix": {
        "verbs": ["Find and fix the bug in the following code", "Debug the function below"],
        "payload": True,
    },
    "math": {
        "verbs": ["Solve the following problems", "Compute the answers for the expressions below"],
        "payload": True,
    },
    "extract_json": {
        "verbs": ["Extract the entities below into JSON", "Convert the records below into structured JSON"],
        "payload": True,
    },
    "classify": {
        "verbs": ["Classify each item below as positive, neutral or negative",
                  "Assign a topic label to each item below"],
        "payload": True,
    },
    "creative": {
        "verbs": ["Write a short story set in the situation described below",
                  "Compose a scene based on the notes below"],
        "payload": True,
    },
    "qa": {
        "verbs": ["Answer the question using the context below", "Using the passage below, answer the question"],
        "payload": True,
    },
    "rewrite": {
        "verbs": ["Rewrite the passage below so it reads more formally",
                  "Edit the text below for clarity and concision"],
        "payload": True,
    },
    "plan": {
        "verbs": ["Produce a step-by-step plan for the project described below",
                  "Outline an implementation plan for the following requirements"],
        "payload": True,
    },
    "data_analysis": {
        "verbs": ["Analyse the table below and report the main trends",
                  "Compute summary statistics for the dataset below"],
        "payload": True,
    },
}

CONSTRAINTS = {
    "none": "",
    "brief": ["Answer in at most one short sentence.", "Be extremely brief.", "Reply with a single word."],
    "word_limit": ["Answer in under 50 words.", "Keep the answer below 120 words.",
                   "Use no more than 200 words."],
    "count_items": ["List exactly 5 bullet points.", "Give exactly 3 examples.",
                    "Provide 10 numbered items."],
    "json_schema": ["Return only JSON with keys: summary, entities, confidence.",
                    "Respond with valid JSON containing the fields name, date and total."],
    "detailed": ["Explain thoroughly, step by step, with examples.",
                 "Be comprehensive and cover edge cases in detail."],
}

THINKING = ["on", "off"]
TEMPS = [0.0, 0.2, 0.6, 1.0]
TOP_PS = [0.8, 0.95, 1.0]
MAX_TOKENS = [256, 512, 1024, 2048]
PENALTIES = [0.0, 0.0, 1.5]
SYS_STYLES = ["goose_default", "goose_default", "custom_short", "custom_long"]
TOOLS = ["off", "off", "off", "on"]
MODES = ["chat", "chat", "auto"]


def build_prompt(rng, task, language, domain, target_tokens, style, constraint, fewshot_k,
                 input_len_bucket):
    spec = TASK_SPECS[task]
    other_lang = "Chinese" if language == "en" else "English"
    verb = rng.choice(spec["verbs"]).format(other_lang=other_lang)

    body, _ = pad_to_target(rng, target_tokens, language, domain)

    if task == "qa":
        q = ("What was the main change reported, and how large was it?"
             if language == "en" else "文中报告的主要变化是什么，幅度多大？")
        payload = f"Context:\n{body}\n\nQuestion: {q}"
    elif task == "extract_json" or task == "classify":
        payload = "Items:\n" + body
    elif task == "math":
        payload = "Expressions: " + body
    elif task == "code_generate":
        payload = "Sample data / requirements:\n" + body
    elif domain == "code":
        payload = "```python\n" + body + "\n```"
    elif domain == "table":
        payload = body
    else:
        payload = body

    parts = [verb + "."]
    if constraint != "none":
        parts.append(rng.choice(CONSTRAINTS[constraint]))
    if style == "question":
        parts.append("")
    instr = " ".join(p for p in parts if p)

    shots = ""
    if fewshot_k:
        examples = []
        for _ in range(fewshot_k):
            ex_body, _ = pad_to_target(rng, max(20, target_tokens // (fewshot_k + 1)),
                                       language, rng.choice(["prose", "list"]))
            examples.append(f"Example input:\n{ex_body}\nExample output:\n"
                            + ("A short summary of the example." if language == "en"
                               else "该示例的简短摘要。"))
        shots = "\n\n".join(examples) + "\n\nNow handle the real input:\n\n"

    if style == "question":
        prompt = f"{instr}\n\n{shots}{payload}\n\nCould you help me with this?"
    elif style == "implicit":
        prompt = f"{instr}\n\n{shots}{payload}"
        if language == "zh":
            prompt = prompt.replace("。", "。", 1)
    else:
        prompt = f"{instr}\n\n{shots}{payload}"

    if input_len_bucket == "long" and rng.random() < 0.5:
        prompt += "\n\nPlease take your time." if language == "en" else "\n\n请仔细处理。"
    return prompt


def sample(n, seed=7, thinking="random"):
    rng = random.Random(seed)
    tasks = list(TASK_SPECS)
    # length buckets, roughly log-uniform
    buckets = {"tiny": (10, 40), "short": (60, 200), "medium": (250, 700),
               "long": (800, 1800), "very_long": (2000, 4000)}
    bucket_p = [0.12, 0.28, 0.30, 0.20, 0.10]
    bucket_names = list(buckets)

    rows = []
    for i in range(n):
        task = rng.choice(tasks)
        language = rng.choices(["en", "zh", "mixed"], [0.6, 0.3, 0.1])[0]
        if task == "translate":
            language = "en" if rng.random() < 0.55 else "zh"
        domain_pool = ["prose", "prose", "code", "table", "dialogue", "list", "math", "mixed"]
        if task in ("code_explain", "code_fix", "code_generate"):
            domain = "code"
        elif task in ("data_analysis", "extract_json"):
            domain = rng.choice(["table", "prose", "list"])
        elif task == "math":
            domain = "math"
        elif task == "creative":
            domain = "prose"
        else:
            domain = rng.choice(domain_pool)
        bucket = rng.choices(bucket_names, bucket_p)[0]
        lo, hi = buckets[bucket]
        target = rng.randint(lo, hi)

        style = rng.choices(["imperative", "question", "implicit"], [0.6, 0.25, 0.15])[0]
        constraint = rng.choices(list(CONSTRAINTS), [0.28, 0.16, 0.14, 0.14, 0.14, 0.14])[0]
        fewshot_k = rng.choices([0, 1, 3], [0.7, 0.18, 0.12])[0]
        prompt = build_prompt(
            rng, task, language, domain, target,
            style=style, constraint=constraint, fewshot_k=fewshot_k,
            input_len_bucket=bucket,
        )
        if language == "mixed":
            prompt = prompt + "\n\n" + zh_paragraph(rng, 1)

        sampled_thinking = rng.choice(THINKING)
        if thinking != "random":
            sampled_thinking = thinking

        rows.append({
            "id": f"r{i:06d}",
            "task_type": task,
            "language": language,
            "domain": domain,
            "length_bucket": bucket,
            "input_len_target": target,
            "instruction_style": style,
            "constraint": constraint,
            "fewshot_k": fewshot_k,
            "thinking": sampled_thinking,
            "temperature": rng.choice(TEMPS),
            "top_p": rng.choice(TOP_PS),
            "max_tokens": rng.choice(MAX_TOKENS),
            "presence_penalty": rng.choice(PENALTIES),
            "system_style": rng.choice(SYS_STYLES),
            "tools": rng.choice(TOOLS),
            "goose_mode": rng.choice(MODES),
            "prompt": prompt,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5400)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--thinking", choices=("random", "on", "off"), default="random")
    ap.add_argument("--out", default="data/prompts.jsonl")
    a = ap.parse_args()
    rows = sample(a.n, a.seed, a.thinking)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} samples -> {a.out}")
    import collections
    for k in ("task_type", "domain", "language", "length_bucket", "constraint" if False else "thinking"):
        print(k, dict(collections.Counter(r[k] for r in rows)))


if __name__ == "__main__":
    main()
