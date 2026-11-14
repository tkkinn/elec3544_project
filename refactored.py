def filter_by_score(items, threshold):
    out = []
    for i in items:
        if i.get("score", 0) >= threshold:
            out.append(i)
    return sorted(out, key=lambda x: x["score"], reverse=True)


def sync_batch_filter(items, threshold=12):
    return filter_by_score(items, threshold)


def rank_rows_filter(items, threshold=2.4):
    return filter_by_score(items, threshold)


def load_data_filter(items, threshold=3.7):
    return filter_by_score(items, threshold)


def aggregate_score(records):
    """Aggregate score over the given records."""
    total = 0
    count = 0
    for r in records:
        if r.get("score") is None:
            continue
        total += r["score"]
        count += 1
    return total / count if count else 0.0


def process_load_state(records):
    return aggregate_score(records)


def process_rank_rows(records):
    return aggregate_score(records)
