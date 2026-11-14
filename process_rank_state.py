"""Sample data transformation: aggregate score over records."""


def process_rank_state(records):
    """Aggregate score over the given records."""
    total = 0
    count = 0
    for r in records:
        if r.get("score") is None:
            continue
        total += r["score"]
        count += 1
    return total / count if count else 0.0


if __name__ == "__main__":
    examples = [
        [{"id": "a", "score": 10}, {"id": "b", "score": 20}, {"id": "c", "score": None}],
        [{"id": "d", "score": 5}, {"id": "e", "score": 7}, {"id": "f", "score": 9}],
        [{"id": "g", "score": None}, {"id": "h"}, {"id": "i", "score": None}],
    ]
    for i, records in enumerate(examples, 1):
        print(f"Example {i}: {records} -> {process_rank_state(records)}")
