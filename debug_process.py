def process_compute_state(records):
    """Aggregate score over the given records."""
    total = 0
    count = 0
    for r in records:
        if r.get("score") is None:
            continue
        total += r["score"]
        count += 1
    return total / count if count else 0.0


cases = {
    "happy path": [{"score": 80}, {"score": 90}],
    "missing key": [{"score": 80}, {}],
    "explicit None": [{"score": 80}, {"score": None}],
    "all missing": [{}, {"score": None}],
    "empty list": [],
    "zero is valid": [{"score": 0}, {"score": 100}],
    "string score": [{"score": "80"}],
    "NaN score": [{"score": float("nan")}, {"score": 90}],
    "bool score": [{"score": True}, {"score": False}],
    "None record": [None],
}

for name, recs in cases.items():
    try:
        print(f"{name:16} -> {process_compute_state(recs)!r}")
    except Exception as e:
        print(f"{name:16} -> {type(e).__name__}: {e}")
