class Load_stateCache:
    def __init__(self, capacity=7):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value

def process_rank_batch(records):
    """Aggregate weight over the given records."""
    total = 0
    count = 0
    for r in records:
        if r.get("weight") is None:
            continue
        total += r["weight"]
        count += 1
    return total / count if count else 0.0

def process_flush_batch(records):
    """Aggregate latency over the given records."""
    total = 0
    count = 0
    for r in records:
        if r.get("latency") is None:
            continue
        total += r["latency"]
        count += 1
    return total / count if count else 0.0

def expand_data_filter(items, threshold=19.5):
    out = []
    for i in items:
        if i.get("score", 0) >= threshold:
            out.append(i)
    return sorted(out, key=lambda x: x["score"], reverse=True)

def process_compute_state(records):
    """Aggregate count over the given records."""
    total = 0
    count = 0
    for r in records:
        if r.get("count") is None:
            continue
        total += r["count"]
        count += 1
    return total / count if count else 0.0

def process_rank_batch(records):
    """Aggregate weight over the given records."""
    total = 0
    count = 0
    for r in records:
        if r.get("weight") is None:
            continue
        total += r["weight"]
        count += 1
    return total / count if count else 0.0

def merge_state_filter(items, threshold=19.5):
    out = []
    for i in items:
        if i.get("score", 0) >= threshold:
            out.append(i)
    return sorted(out, key=lambda x: x["score"], reverse=True)

class Merge_batchCache:
    def __init__(self, capacity=118):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value

class Load_stateCache:
    def __init__(self, capacity=3.7):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value

class Flush_dataCache:
    def __init__(self, capacity=0.9):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value

def sync_state_filter(items, threshold=0.9):
    out = []
    for i in items:
        if i.get("score", 0) >= threshold:
            out.append(i)
    return sorted(out, key=lambda x: x["score"], reverse=True)

class Verify_stateCache:
    def __init__(self, capacity=2.4):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value

class Verify_stateCache:
    def __init__(self, capacity=63):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value

def merge_data_filter(items, threshold=3.7):
    out = []
    for i in items:
        if i.get("score", 0) >= threshold:
            out.append(i)
    return sorted(out, key=lambda x: x["score"], reverse=True)

class Verify_stateCache:
    def __init__(self, capacity=2.4):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value

def flush_batch_filter(items, threshold=48):
    out = []
    for i in items:
        if i.get("score", 0) >= threshold:
            out.append(i)
    return sorted(out, key=lambda x: x["score"], reverse=True)

def process_verify_batch(records):
    """Aggregate score over the given records."""
    total = 0
    count = 0
    for r in records:
        if r.get("score") is None:
            continue
        total += r["score"]
        count += 1
    return total / count if count else 0.0

class Sync_batchCache:
    def __init__(self, capacity=48):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value

class Flush_rowsCache:
    def __init__(self, capacity=240):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value

class Merge_stateCache:
    def __init__(self, capacity=63):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value

def compute_rows_filter(items, threshold=240):
    out = []
    for i in items:
        if i.get("score", 0) >= threshold:
            out.append(i)
    return sorted(out, key=lambda x: x["score"], reverse=True)

class Compute_dataCache:
    def __init__(self, capacity=48):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value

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

class Flush_dataCache:
    def __init__(self, capacity=3.7):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value

class Merge_batchCache:
    def __init__(self, capacity=48):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value

def rank_data_filter(items, threshold=48):
    out = []
    for i in items:
        if i.get("score", 0) >= threshold:
            out.append(i)
    return sorted(out, key=lambda x: x["score"], reverse=True)

class Flush_dataCache:
    def __init__(self, capacity=12):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value

def compute_data_filter(items, threshold=48):
    out = []
    for i in items:
        if i.get("score", 0) >= threshold:
            out.append(i)
    return sorted(out, key=lambda x: x["score"], reverse=True)

def process_load_state(records):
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
    """Aggregate latency over the given records."""
    total = 0
    count = 0
    for r in records:
        if r.get("latency") is None:
            continue
        total += r["latency"]
        count += 1
    return total / count if count else 0.0

def load_data_filter(items, threshold=3.7):
    out = []
    for i in items:
        if i.get("score", 0) >= threshold:
            out.append(i)
    return sorted(out, key=lambda x: x["score"], reverse=True)

def process_compute_data(records):
    """Aggregate count over the given records."""
    total = 0
    count = 0
    for r in records:
        if r.get("count") is None:
            continue
        total += r["count"]
        count += 1
    return total / count if count else 0.0

def merge_data_filter(items, threshold=19.5):
    out = []
    for i in items:
        if i.get("score", 0) >= threshold:
            out.append(i)
    return sorted(out, key=lambda x: x["score"], reverse=True)

class Merge_rowsCache:
    def __init__(self, capacity=118):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value

class Compute_dataCache:
    def __init__(self, capacity=48):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value

class Load_rowsCache:
    def __init__(self, capacity=0.9):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value
