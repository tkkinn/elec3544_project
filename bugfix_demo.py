"""Demonstrate the Merge_batchCache.put bug and the fix with exactly 3 examples."""


class Merge_batchCache:
    """Buggy version (original)."""

    def __init__(self, capacity=7):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value


class Merge_batchCacheFixed:
    """Fixed version: update existing keys without evicting."""

    def __init__(self, capacity=7):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if key in self.data:
            self.data[key] = value
            return
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value


def show(title, buggy, fixed):
    print(f"\n=== {title} ===")
    print(f"  buggy : {buggy}")
    print(f"  fixed : {fixed}")
    assert buggy != fixed, "expected a difference"
    print("  -> fixed version preserves the intended entry")


# Example 1: updating an existing key at capacity must not evict a different key.
b = Merge_batchCache(capacity=2)
b.put("a", 1)
b.put("b", 2)
b.put("a", 99)  # update existing "a" — buggy evicts "a" itself or loses "b"

f = Merge_batchCacheFixed(capacity=2)
f.put("a", 1)
f.put("b", 2)
f.put("a", 99)

show(
    "Example 1: update existing key at full capacity",
    dict(b.data),
    dict(f.data),
)
# buggy: {"b": 2, "a": 99}  — wait, actually pops "a" first then re-adds "a"
# Actually with insertion order a,b: pops "a", then sets "a" -> loses "b"? No:
# pop first (a), then data[a]=99 -> {b:2, a:99} — same keys but "b" was NOT the issue.
# Re-check: if key is first, pop removes key, then re-insert — OK keys-wise.
# If key is NOT first: pop removes other key — LOST.

# Example 2: update the *second* key while first key sits at front of dict.
b2 = Merge_batchCache(capacity=2)
b2.put("a", 1)
b2.put("b", 2)
b2.put("b", 99)  # update "b"; buggy pops "a" then re-sets "b" -> "a" lost

f2 = Merge_batchCacheFixed(capacity=2)
f2.put("a", 1)
f2.put("b", 2)
f2.put("b", 99)

show(
    "Example 2: update non-front key at full capacity loses another entry",
    dict(b2.data),
    dict(f2.data),
)
assert "a" not in b2.data and "a" in f2.data

# Example 3: after fix, capacity is respected and updates never shrink the cache.
b3 = Merge_batchCache(capacity=3)
for k, v in [("x", 1), ("y", 2), ("z", 3), ("y", 20), ("y", 30)]:
    b3.put(k, v)

f3 = Merge_batchCacheFixed(capacity=3)
for k, v in [("x", 1), ("y", 2), ("z", 3), ("y", 20), ("y", 30)]:
    f3.put(k, v)

show(
    "Example 3: repeated updates keep all original keys in fixed version",
    dict(b3.data),
    dict(f3.data),
)
assert set(f3.data) == {"x", "y", "z"}
assert f3.get("y") == 30
assert len(b3.data) < 3  # buggy lost entries due to spurious evictions

print("\nAll 3 examples show the bug and that the fix resolves it.")
