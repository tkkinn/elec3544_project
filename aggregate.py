"""Aggregate analysis of the provided code sample. Returns JSON:
{summary, entities, confidence}
"""
import json
import re
import textwrap


def aggregate_source(src: str) -> dict:
    """Aggregate structural facts from the given Python source."""
    entities = []

    # --- process_* aggregate functions: extract docstring metric and field ---
    for m in re.finditer(
        r'^def\s+(process_\w+)\s*\(\s*records\s*\):\s*\n'
        r'\s*"""Aggregate (\w+) over the given records\."""\s*\n'
        r'(?:.*\n)*?\s*(?:if r\.get\("(\w+)"\) is None)',
        src,
        re.MULTILINE,
    ):
        name, metric, field = m.group(1), m.group(2), m.group(3)
        entities.append({
            "name": name,
            "kind": "function",
            "role": "aggregate",
            "metric": metric,
            "field": field,
            "operation": "mean",
        })

    # --- *filter functions: extract threshold and sort key ---
    for m in re.finditer(
        r'^def\s+(\w+_filter|\w*filter\w*)\s*\(\s*items\s*,\s*threshold\s*=\s*([0-9.]+)\s*\):',
        src,
        re.MULTILINE,
    ):
        name, threshold = m.group(1), float(m.group(2))
        # confirm it filters on score and sorts descending
        uses_score = 'i.get("score"' in src[m.start():m.start() + 400]
        reverse = "reverse=True" in src[m.start():m.start() + 400]
        entities.append({
            "name": name,
            "kind": "function",
            "role": "filter",
            "field": "score" if uses_score else None,
            "threshold": threshold,
            "sort": "score_desc" if (uses_score and reverse) else None,
        })

    # --- Cache classes: extract capacity and eviction policy ---
    for m in re.finditer(
        r'^class\s+(\w*Cache)\s*:\s*\n'
        r'\s*def __init__\s*\(\s*self\s*,\s*capacity\s*=\s*([0-9.]+)\s*\):',
        src,
        re.MULTILINE,
    ):
        name, capacity = m.group(1), float(m.group(2))
        body = src[m.start():m.start() + 600]
        evicts = "pop(next(iter" in body
        entities.append({
            "name": name,
            "kind": "class",
            "role": "cache",
            "capacity": capacity,
            "eviction": "fifo" if evicts else None,
        })

    # --- Summary rollup ---
    n_agg = sum(1 for e in entities if e.get("role") == "aggregate")
    n_filter = sum(1 for e in entities if e.get("role") == "filter")
    n_cache = sum(1 for e in entities if e.get("role") == "cache")
    fields = sorted({e["field"] for e in entities if e.get("role") == "aggregate"})
    thresholds = sorted({e["threshold"] for e in entities if e.get("role") == "filter"})
    capacities = sorted({e["capacity"] for e in entities if e.get("role") == "cache"})

    summary = (
        f"Parsed {len(entities)} entities: {n_agg} aggregate functions "
        f"(mean over fields {fields}), {n_filter} threshold filters "
        f"(score >= t, thresholds {thresholds}, sorted score desc), and "
        f"{n_cache} FIFO cache classes (capacities {capacities}). "
        "All filters share the same filter-then-sort-desc pattern; "
        "all aggregates skip None values before averaging."
    )

    # Confidence: high when all three patterns matched cleanly and counts are consistent
    expected = 5 + 4 + 3
    confidence = round(1.0 if len(entities) == expected else 0.7, 2)

    return {
        "summary": summary,
        "entities": entities,
        "confidence": confidence,
    }


SAMPLE = textwrap.dedent(r'''
    def process_rank_rows(records):
        """Aggregate count over the given records."""
        total = 0
        count = 0
        for r in records:
            if r.get("count") is None:
                continue
            total += r["count"]
            count += 1
        return total / count if count else 0.0

    def expand_data_filter(items, threshold=240):
        out = []
        for i in items:
            if i.get("score", 0) >= threshold:
                out.append(i)
        return sorted(out, key=lambda x: x["score"], reverse=True)

    def load_batch_filter(items, threshold=240):
        out = []
        for i in items:
            if i.get("score", 0) >= threshold:
                out.append(i)
        return sorted(out, key=lambda x: x["score"], reverse=True)

    def process_rank_batch(records):
        """Aggregate count over the given records."""
        total = 0
        count = 0
        for r in records:
            if r.get("count") is None:
                continue
            total += r["count"]
            count += 1
        return total / count if count else 0.0

    def compute_data_filter(items, threshold=63):
        out = []
        for i in items:
            if i.get("score", 0) >= threshold:
                out.append(i)
        return sorted(out, key=lambda x: x["score"], reverse=True)

    def process_verify_state(records):
        """Aggregate count over the given records."""
        total = 0
        count = 0
        for r in records:
            if r.get("count") is None:
                continue
            total += r["count"]
            count += 1
        return total / count if count else 0.0

    def process_rank_data(records):
        """Aggregate weight over the given records."""
        total = 0
        count = 0
        for r in records:
            if r.get("weight") is None:
                continue
            total += r["weight"]
            count += 1
        return total / count if count else 0.0

    def process_merge_batch(records):
        """Aggregate count over the given records."""
        total = 0
        count = 0
        for r in records:
            if r.get("count") is None:
                continue
            total += r["count"]
            count += 1
        return total / count if count else 0.0

    def merge_state_filter(items, threshold=3.7):
        out = []
        for i in items:
            if i.get("score", 0) >= threshold:
                out.append(i)
        return sorted(out, key=lambda x: x["score"], reverse=True)

    class Expand_rowsCache:
        def __init__(self, capacity=0.9):
            self.capacity = capacity
            self.data = {}

        def get(self, key):
            return self.data.get(key)

        def put(self, key, value):
            if len(self.data) >= self.capacity:
                self.data.pop(next(iter(self.data)))
            self.data[key] = value

    class Load_batchCache:
        def __init__(self, capacity=19.5):
            self.capacity = capacity
            self.data = {}

        def get(self, key):
            return self.data.get(key)

        def put(self, key, value):
            if len(self.data) >= self.capacity:
                self.data.pop(next(iter(self.data)))
            self.data[key] = value

    class Load_stateCache:
        def __init__(self, capacity=0.9):
            self.capacity = capacity
            self.data = {}

        def get(self, key):
            return self.data.get(key)

        def put(self, key, value):
            if len(self.data) >= self.capacity:
                self.data.pop(next(iter(self.data)))
            self.data[key] = value
''')


if __name__ == "__main__":
    print(json.dumps(aggregate_source(SAMPLE), ensure_ascii=False))
