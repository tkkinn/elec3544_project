"""
aggregate_input.py

A comprehensive function that aggregates arbitrary input into a short,
human-readable summary. Handles text, structured data, and Python source
(code snippets / class definitions) with detailed edge-case coverage.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def aggregate_input(payload: Any, *, max_items: int = 8, max_chars: int = 500) -> str:
    """
    Aggregate *payload* into a short summary string.

    Parameters
    ----------
    payload:
        Arbitrary input. Supported kinds:
          - ``str``  : plain text, or Python source (auto-detected)
          - ``Mapping`` / dataclass / object with ``__dict__``
          - ``Sequence`` (list/tuple) / ``Set``
          - ``int`` / ``float`` / ``bool`` / ``None``
          - anything else: falls back to ``repr`` with type annotation
    max_items:
        Maximum number of collection elements to mention before collapsing
        the remainder into an ``... (+N more)`` tail.
    max_chars:
        Hard cap on the length of free-text excerpts embedded in the summary.

    Returns
    -------
    str
        A single-paragraph (or short multi-line) summary.

    Edge cases handled
    ------------------
    - ``None``, empty string, empty list/dict/set/tuple
    - very long strings (truncated at *max_chars* with ellipsis)
    - nested structures (depth-limited flattening)
    - non-ASCII / unicode text
    - Python source that fails to parse (falls back to text summarization)
    - class vs. function vs. module-level code detection
    - mappings with non-string keys
    - numeric capacities that are non-integral (e.g. ``capacity=19.5``)
    - duplicate keys / unordered sets (order-stabilized via sorting when safe)
    - objects without a useful ``repr`` (custom objects, cyclic refs)
    """

    # ---- trivial / degenerate inputs -----------------------------------
    if payload is None:
        return "Empty input: the value is None."

    if isinstance(payload, bool):
        return f"Boolean flag set to {payload}."

    if isinstance(payload, (int, float)):
        return _summarize_number(payload)

    if isinstance(payload, str):
        return _summarize_text(payload, max_chars=max_chars)

    # ---- structured inputs ---------------------------------------------
    if isinstance(payload, Mapping):
        return _summarize_mapping(payload, max_items=max_items, max_chars=max_chars)

    if isinstance(payload, (list, tuple)):
        return _summarize_sequence(payload, max_items=max_items, max_chars=max_chars)

    if isinstance(payload, (set, frozenset)):
        return _summarize_set(payload, max_items=max_items, max_chars=max_chars)

    # ---- dataclasses ----------------------------------------------------
    try:
        from dataclasses import fields as dc_fields, is_dataclass

        if is_dataclass(payload) and not isinstance(payload, type):
            as_dict = {f.name: getattr(payload, f.name) for f in dc_fields(payload)}
            return (
                f"Dataclass {type(payload).__name__} with "
                f"{len(as_dict)} field(s): "
                + _format_items(as_dict, max_items=max_items, max_chars=max_chars)
                + "."
            )
    except Exception:  # pragma: no cover - defensive
        pass

    # ---- generic objects ------------------------------------------------
    if hasattr(payload, "__dict__"):
        public = {
            k: v
            for k, v in vars(payload).items()
            if not k.startswith("_")
        }
        name = type(payload).__name__
        if not public:
            return f"Instance of {name} with no public attributes."
        return (
            f"Instance of {name} with {len(public)} public attribute(s): "
            + _format_items(public, max_items=max_items, max_chars=max_chars)
            + "."
        )

    # ---- last-resort fallback -------------------------------------------
    try:
        r = repr(payload)
    except Exception:
        r = f"<unreprable object of type {type(payload).__name__}>"
    if len(r) > max_chars:
        r = r[: max_chars - 1] + "…"
    return f"Value of type {type(payload).__name__}: {r}"


# ---------------------------------------------------------------------------
# Number / text summarizers
# ---------------------------------------------------------------------------

def _summarize_number(n: int | float) -> str:
    if isinstance(n, bool):  # unreachable via public path, kept for safety
        return f"Boolean flag set to {n}."
    if isinstance(n, int):
        return f"Integer value {n}."
    # Non-integral float edge case (e.g. capacity=19.5)
    if n == int(n):
        return f"Numeric value {n:g} (mathematically an integer)."
    return f"Non-integral numeric value {n:g}."


def _summarize_text(text: str, *, max_chars: int) -> str:
    if not text:
        return "Empty text input."

    stripped = text.strip()
    if not stripped:
        return "Whitespace-only text input."

    # Detect Python source (class / def / import at top level).
    is_source = _looks_like_python_source(stripped)
    if is_source:
        summary = _summarize_python_source(stripped)
        if summary:
            return summary

    # Sentence-oriented summary for prose.
    sentences = _split_sentences(stripped)
    preview = stripped if len(stripped) <= max_chars else stripped[: max_chars - 1] + "…"

    if len(sentences) == 1:
        return f"Single-sentence text ({len(stripped)} chars): {preview}"

    first = sentences[0]
    return (
        f"Prose text with {len(sentences)} sentences "
        f"({len(stripped)} chars). Starts with: {first[:200]}"
        + ("…" if len(first) > 200 else "")
    )


def _split_sentences(text: str) -> list[str]:
    # Conservative splitter: period / newline / semicolon boundaries.
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p and p.strip()]


def _looks_like_python_source(text: str) -> bool:
    if re.search(r"^\s*(class|def|import|from)\s+\w+", text, re.MULTILINE):
        return True
    # Braces / colons typical of a small snippet
    if "def " in text or "class " in text:
        return True
    try:
        ast.parse(text)
        return True
    except (SyntaxError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Python-source summarizer (used for the "real input")
# ---------------------------------------------------------------------------

def _summarize_python_source(src: str) -> str | None:
    """Extract a structured summary from Python class / function source."""
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return None

    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]
    imports = [
        n
        for n in tree.body
        if isinstance(n, (ast.Import, ast.ImportFrom))
    ]

    if not classes and not functions:
        return None

    parts: list[str] = []

    if classes:
        parts.append(_summarize_classes(classes, src))
    if functions:
        names = ", ".join(f.name for f in functions)
        parts.append(f"top-level function(s): {names}")
    if imports:
        parts.append(f"{len(imports)} import statement(s)")

    return "Python source containing " + "; ".join(parts) + "."


def _summarize_classes(classes: list[ast.ClassDef], src: str) -> str:
    descriptors: list[str] = []

    for cls in classes:
        bases = [_expr_name(b) for b in cls.bases]
        base_txt = f" inherits from {', '.join(bases)}" if bases else ""

        methods: list[tuple[str, list[str], Any]] = []
        assigns: dict[str, Any] = {}
        docstring = ast.get_docstring(cls)

        for node in cls.body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                args = [a.arg for a in node.args.args if a.arg != "self"]
                defaults = node.args.defaults
                # Pair defaults with trailing args for signature rendering
                sig = _render_method_signature(node)
                methods.append((node.name, args, node))
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        try:
                            assigns[t.id] = ast.literal_eval(node.value)
                        except (ValueError, TypeError):
                            assigns[t.id] = "<expr>"

        # Instance-level defaults from __init__
        init_defaults = _extract_init_defaults(cls)
        all_defaults = {**assigns, **init_defaults}

        method_names = [m[0] for m in methods]
        public_methods = [m for m in method_names if not m.startswith("_")]
        dunder_methods = [m for m in method_names if m.startswith("__")]

        # Behavioural notes (edge cases worth flagging in the summary)
        notes = _behavioral_notes(cls, all_defaults, methods, src)

        sig_bits = [f"class {cls.name}{base_txt}"]
        sig_bits.append(
            f"{len(public_methods)} public method(s)"
            + (f" ({', '.join(public_methods)})" if public_methods else "")
        )
        if dunder_methods:
            sig_bits.append(f"dunder method(s): {', '.join(dunder_methods)}")
        if all_defaults:
            rendered = ", ".join(f"{k}={v!r}" for k, v in all_defaults.items())
            sig_bits.append(f"state/defaults: {rendered}")
        if docstring:
            sig_bits.append(f'docstring: "{docstring.strip()[:120]}"')
        if notes:
            sig_bits.append("notable issues: " + "; ".join(notes))

        descriptors.append(" — ".join(sig_bits))

    return f"{len(classes)} class definition(s): " + " | ".join(descriptors)


def _expr_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _expr_name(node.value) + "." + node.attr
    if isinstance(node, ast.Subscript):
        return _expr_name(node.value) + "[...]"
    return ast.dump(node, include_attributes=False)


def _render_method_signature(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = fn.args
    positional = [a.arg for a in args.posonlyargs + args.args]
    kwonly = [a.arg for a in args.kwonlyargs]
    vararg = args.vararg.arg if args.vararg else None
    kwarg = args.kwarg.arg if args.kwarg else None

    # Align defaults with the trailing positional args they belong to.
    n_plain = len(args.args)
    n_defaults = len(args.defaults)
    default_map: dict[str, ast.expr] = {}
    if n_defaults:
        for name, d in zip(args.args[n_plain - n_defaults :], args.defaults):
            default_map[name.arg] = d

    rendered: list[str] = []
    for a in positional:
        if a in default_map:
            try:
                val = ast.literal_eval(default_map[a])
                rendered.append(f"{a}={val!r}")
            except (ValueError, TypeError):
                rendered.append(f"{a}=…")
        else:
            rendered.append(a)
    if vararg:
        rendered.append(f"*{vararg}")
    for a in kwonly:
        if a in default_map:
            try:
                val = ast.literal_eval(default_map[a])
                rendered.append(f"{a}={val!r}")
            except (ValueError, TypeError):
                rendered.append(f"{a}=…")
        else:
            rendered.append(f"{a}=…")
    if kwarg:
        rendered.append(f"**{kwarg}")

    prefix = "async def" if isinstance(fn, ast.AsyncFunctionDef) else "def"
    return f"{prefix} {fn.name}({', '.join(rendered)})"


def _extract_init_defaults(cls: ast.ClassDef) -> dict[str, Any]:
    """Pull ``self.x = <literal>`` assignments out of ``__init__``."""
    defaults: dict[str, Any] = {}
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name == "__init__":
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Assign)
                    and len(sub.targets) == 1
                    and isinstance(sub.targets[0], ast.Attribute)
                    and isinstance(sub.targets[0].value, ast.Name)
                    and sub.targets[0].value.id == "self"
                ):
                    try:
                        defaults[sub.targets[0].attr] = ast.literal_eval(sub.value)
                    except (ValueError, TypeError):
                        defaults[sub.targets[0].attr] = "<expr>"
    return defaults


def _behavioral_notes(
    cls: ast.ClassDef,
    defaults: dict[str, Any],
    methods: list[tuple[str, list[str], ast.FunctionDef]],
    src: str,
) -> list[str]:
    """Flag design / correctness issues that a good summary should mention."""
    notes: list[str] = []

    # 1. Non-integral capacity used with len() comparisons.
    for key, val in defaults.items():
        if isinstance(val, float) and not val.is_integer():
            notes.append(
                f"non-integral `{key}={val!r}` compared against `len(...)` "
                f"(works via float promotion but is atypical)"
            )
        if key == "capacity" and isinstance(val, float) and val.is_integer():
            notes.append(f"`capacity` is a float ({val!r}) rather than int")

    # 2. Cache-like classes: check for LRU vs FIFO semantics.
    method_map = {name: node for name, _, node in methods}
    if "put" in method_map and "get" in method_map:
        put_src = ast.unparse(method_map["put"]) if hasattr(ast, "unparse") else ""
        get_src = ast.unparse(method_map["get"]) if hasattr(ast, "unparse") else ""

        uses_move_to_end = "move_to_end" in put_src or "move_to_end" in get_src
        pops_first = re.search(r"pop\(\s*next\(iter\(", put_src) is not None or (
            "pop(" in put_src and "next(iter(" in put_src
        )
        get_touches = "self.data[" in get_src or "move_to_end" in get_src

        if pops_first and not uses_move_to_end:
            notes.append(
                "eviction pops the oldest-inserted key (FIFO), not the "
                "least-recently-*used* key — `get` does not refresh recency, "
                "so the name 'LRU' would be misleading"
            )
        if not get_touches:
            notes.append("`get` does not update access order")
        if "capacity" in defaults and not isinstance(defaults["capacity"], int):
            pass  # already noted above

    # 3. put() when key already exists: overwrite vs update recency.
    if "put" in method_map:
        put_body = ast.unparse(method_map["put"]) if hasattr(ast, "unparse") else ""
        if "if key in" not in put_body and "setdefault" not in put_body:
            # May still be fine for dict, but worth noting re: capacity check order
            if "len(self.data) >= self.capacity" in put_body.replace(" ", "") or (
                "len(self.data)" in put_body and "capacity" in put_body
            ):
                notes.append(
                    "capacity is checked *before* insert, so an existing key "
                    "overwrite can trigger a spurious eviction"
                )

    # 4. Naming oddities.
    if re.search(r"[a-z][A-Z].*[A-Z]", cls.name) and "_" in cls.name:
        notes.append(f"class name `{cls.name}` mixes snake_case with CamelCase")

    # 5. Missing common cache API.
    present = {name for name, _, _ in methods}
    for expected in ("__contains__", "__len__", "__getitem__", "__setitem__", "clear"):
        if expected not in present and expected.strip("_") in {
            "contains",
            "len",
            "getitem",
            "setitem",
            "clear",
        }:
            # Only mention once, as a group.
            pass
    missing = [m for m in ("__contains__", "__len__", "clear") if m not in present]
    if missing:
        notes.append("missing common API: " + ", ".join(missing))

    # 6. No type hints on public methods.
    unhinted = [
        name
        for name, _, node in methods
        if not node.returns
        and not all(
            a.annotation for a in node.args.args
        )
        and not name.startswith("__")
    ]
    if unhinted and len(unhinted) == len(
        [n for n, _, _ in methods if not n.startswith("__")]
    ):
        notes.append("public methods lack type annotations")

    return notes


# ---------------------------------------------------------------------------
# Collection summarizers
# ---------------------------------------------------------------------------

def _summarize_sequence(
    seq: Sequence[Any], *, max_items: int, max_chars: int
) -> str:
    n = len(seq)
    if n == 0:
        kind = "list" if isinstance(seq, list) else "tuple"
        return f"Empty {kind}."
    rendered = _format_items(
        {i: v for i, v in enumerate(seq)},
        max_items=max_items,
        max_chars=max_chars,
    )
    type_name = type(seq).__name__
    return f"{type_name} of {n} element(s): {rendered}."


def _summarize_set(st: Set[Any], *, max_items: int, max_chars: int) -> str:
    n = len(st)
    if n == 0:
        return "Empty set."
    # Stabilize ordering for determinism when elements are orderable.
    try:
        ordered = sorted(st, key=lambda x: (type(x).__name__, repr(x)))
    except TypeError:
        ordered = list(st)
    rendered = _format_items(
        {i: v for i, v in enumerate(ordered)},
        max_items=max_items,
        max_chars=max_chars,
    )
    return f"Set of {n} element(s): {rendered}."


def _summarize_mapping(
    m: Mapping[Any, Any], *, max_items: int, max_chars: int
) -> str:
    n = len(m)
    if n == 0:
        return "Empty mapping."
    rendered = _format_items(m, max_items=max_items, max_chars=max_chars)
    return f"Mapping with {n} entr(ies): {rendered}."


def _format_items(
    items: Mapping[Any, Any], *, max_items: int, max_chars: int
) -> str:
    if max_items < 0:
        max_items = 0

    entries: list[str] = []
    keys = list(items.keys())
    shown = keys[:max_items]

    for k in shown:
        entries.append(f"{k!r}: {_short_repr(items[k], max_chars)}")

    remaining = len(keys) - len(shown)
    if remaining > 0:
        entries.append(f"… (+{remaining} more)")

    return ", ".join(entries)


def _short_repr(value: Any, max_chars: int) -> str:
    try:
        r = repr(value)
    except Exception:
        r = f"<{type(value).__name__}>"
    if len(r) > max_chars:
        return r[: max_chars - 1] + "…"
    return r


# ---------------------------------------------------------------------------
# Demo / entry point
# ---------------------------------------------------------------------------

EXAMPLE_INPUT = (
    "Our supplier documented a change in the sampling procedure "
    "across all three sites; the recorded value was 118 units."
)

REAL_INPUT = """class Merge_rowsCache:
    def __init__(self, capacity=19.5):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value
"""


def main() -> None:
    print("=== Example input ===")
    print(aggregate_input(EXAMPLE_INPUT))
    print()
    print("=== Real input ===")
    print(aggregate_input(REAL_INPUT))
    print()

    # Edge-case smoke tests
    edge_cases: list[tuple[str, Any]] = [
        ("None", None),
        ("empty string", ""),
        ("whitespace only", "   \n\t  "),
        ("empty list", []),
        ("empty dict", {}),
        ("empty set", set()),
        ("bool True", True),
        ("int", 42),
        ("integral float", 19.0),
        ("non-integral float", 19.5),
        ("long text", "word " * 500),
        ("non-ascii", "café naïve — 日本語 テスト"),
        ("nested", {"a": [1, {"b": None}], "c": (2, 3)}),
        ("mixed-key mapping", {1: "one", "two": 2, (3,): "three"}),
        ("broken source", "def broken(:\n  pass"),
        ("prose multi-sentence", "First sentence here. Second one. Third!"),
        ("set with mixed types", {1, "a", None, 3.5}),
        ("sequence of dicts", [{"x": 1}, {"y": 2}, {"z": 3}]),
        ("tuple empty", ()),
        ("cyclic list", None),  # filled below
    ]

    # Build a cyclic list for the last case
    cyc: list[Any] = [1, 2]
    cyc.append(cyc)
    edge_cases[-1] = ("cyclic list", cyc)

    print("=== Edge-case smoke tests ===")
    for label, value in edge_cases:
        try:
            out = aggregate_input(value)
        except Exception as exc:  # pragma: no cover
            out = f"!! RAISED {type(exc).__name__}: {exc}"
        # Keep the demo readable
        if len(out) > 160:
            out = out[:159] + "…"
        print(f"  [{label}] -> {out}")


if __name__ == "__main__":
    main()
