#!/usr/bin/env python3
"""Feature builders shared by the QD-Evolve evaluator.

The modeling table is elec3544_project/data/agentic_modeling.jsonl: one row per
benchmark run with PRE-RUN predictors (benchmark identity, configuration, first
prompt size, instruction text statistics, task metadata) and POST-RUN outcomes
(y_tokens, failed, any_length, steps, latency, ...).

Leakage rule: candidate programs may only consume the PRE-RUN columns below.
Post-run columns are never exposed to the feature builder; expressions that
reference them raise SpecError.

Feature groups available to a candidate SPEC:
  structural   benchmark identity, tier, max-token config, prompt/tool sizes
  config       agent configuration numerics (max_steps, temperature, top_p, ...)
  text_stats   instruction-text statistics (t_*, x_*)
  meta         parsed task_metadata features (meta_*)
  tfidf        TF-IDF -> TruncatedSVD components of the instruction text
  embeddings   prompt-embedding SVD components (data/prompt_emb.npz, mean/last)
  extra        candidate-written pandas expressions over allowed columns
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "agentic_modeling.jsonl"
EMB_PATH = ROOT / "data" / "prompt_emb.npz"
PROBE_PATH = ROOT / "data" / "probe_features.jsonl"
DIFF_PATH = ROOT / "data" / "difficulty_features.jsonl"
SELFEST_PATH = ROOT / "data" / "prompt_features.jsonl"
RNG = 42

# Columns that are POST-RUN outcomes or identifiers: never usable as predictors.
LEAKY_COLS = {
    "run_id", "y_tokens", "out_chars", "failed", "passed_flag", "score_max",
    "steps", "request_count", "latency", "wall_s", "any_length", "log_y",
}
RAW_TEXT_COLS = {"instruction", "env_spec", "task_meta", "verifier"}
CAT_ALLOWED = {"bench", "tier_cat", "max_tokens_cat", "thinking_cat",
               "verifier_cat"}
GROUPS = ("structural", "config", "text_stats", "meta", "tfidf",
          "embeddings", "probes", "difficulty", "selfest", "extra")
MAX_SVD = 256

# Pre-run LLM probe features (v3). Collected before the run with a surrogate
# model through the local LiteLLM gateway: a model-judged difficulty readout
# from one forward pass (d_*), a graded length self-estimate (dl_*), a 16-token
# sampling probe (p_*) and a free-form token self-estimate (se_*). They are
# legitimate pre-run predictors; the extra cost is one short inference per run.
PROBE_NUM = ["p_tool_rate", "p_think_rate", "p_tokens_log", "p_n_ok"]
DIFF_NUM = [
    "d_p1", "d_p2", "d_p3", "d_p4", "d_p5", "d_ev", "d_entropy", "d_top",
    "d_margin", "d_mass", "d_n_found", "dl_p1", "dl_p2", "dl_p3", "dl_p4",
    "dl_p5", "dl_ev", "dl_entropy", "dl_top", "dl_margin", "dl_mass",
    "dl_n_found", "dl_ev_log", "dl_ev_tok", "d_free_mean", "d_free_std",
    "d_free_agree", "d_free_parse",
]
SELFEST_NUM = ["se_tokens", "se_tokens_log"]


class SpecError(ValueError):
    """A candidate SPEC is invalid; the message is fed to the repair loop."""


# --------------------------------------------------------------------------- #
# table construction (cached per process; the evaluator is run in a pool)
def _meta_feats(s):
    if isinstance(s, dict):
        d = s
    else:
        try:
            d = json.loads(s) if isinstance(s, str) and s.strip() else {}
        except Exception:
            d = {}

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return np.nan

    return {
        "meta_n_keys": len(d),
        "meta_n_links": len(d.get("links") or []),
        "meta_n_eval": len(d.get("evaluation") or []),
        "meta_answer_len": len(str(d.get("answer", ""))),
        "meta_level": num(d.get("level")),
        "meta_difficulty": num(d.get("difficulty")),
        "meta_num_apis": num(d.get("num_apis")),
        "meta_num_apps": num(d.get("num_apps")),
        "meta_kind": str(d.get("kind", "none")),
        "meta_category": str(d.get("category", "none")),
        "meta_question_type": str(d.get("question_type", "none")),
        "meta_op": str(d.get("op", "none")),
        "meta_domain": str(d.get("domain", "none")),
        "meta_field": str(d.get("field", "none")),
        "meta_format": str(d.get("format", "none")),
    }


def _complexity_feats(s):
    low = s.lower()
    return {
        "x_must": low.count("must") + low.count("should") + low.count("need"),
        "x_exactly": low.count("exactly") + low.count("only"),
        "x_numbers": len(re.findall(r"\d+", s)),
        "x_imperatives": len(re.findall(
            r"(?:^|\.|\n)\s*(?:write|create|read|open|list|find|compute|"
            r"calculate|return|report|answer|summari[sz]e|extract|convert)\b",
            low)),
        "x_parens": s.count("(") + s.count("["),
    }


@lru_cache(maxsize=1)
def load_table() -> pd.DataFrame:
    df = pd.read_json(DATA_PATH, lines=True)
    df = df[df["failed"].notna()].copy()
    df["failed"] = df["failed"].astype(int)
    df["tier_cat"] = df["tier"].astype(str)
    df["max_tokens_cat"] = df["max_tokens"].astype(str)
    df["thinking_cat"] = df["thinking"].astype(str)
    df["verifier_cat"] = df["verifier"].astype(str)
    df["log_prompt_tokens"] = np.log1p(df["first_prompt_tokens"].clip(lower=0))
    df["chars_per_token"] = df["user_chars"] / df["first_prompt_tokens"].clip(lower=1)
    df["system_ratio"] = df["system_chars"] / (
        df["system_chars"] + df["user_chars"]).clip(lower=1)
    mf = pd.DataFrame([_meta_feats(s) for s in df["task_meta"]])
    cf = pd.DataFrame([_complexity_feats(str(s)) for s in df["instruction"]])
    df = pd.concat([df.reset_index(drop=True), mf, cf], axis=1)
    return df


@lru_cache(maxsize=1)
def _aux_frames():
    """Align the pre-run LLM probe tables (v3 feature groups) to the model table.

    All three probe tables are keyed by run id. Missing rows become NaN and are
    imputed downstream; the difficulty readout exists for the 5,442 non-censored
    runs (the censored runs are excluded from its collection).
    """
    df = load_table()
    keys = df["run_id"].astype(str).values

    def align(path, key, cols):
        src = pd.read_json(path, lines=True)
        src["__key"] = src[key].astype(str)
        keep = ["__key"] + [c for c in cols if c in src.columns]
        take = src[keep].drop_duplicates("__key").set_index("__key").reindex(keys)
        out = pd.DataFrame(index=df.index)
        for c in cols:
            if c in take.columns:
                out[c] = pd.to_numeric(take[c].values, errors="coerce")
            else:
                out[c] = np.nan
        return out

    probe = align(PROBE_PATH, "run_id",
                  ["p_tool_rate", "p_think_rate", "p_tokens_to_close", "p_n_ok"])
    probe["p_tokens_log"] = np.log1p(probe["p_tokens_to_close"].clip(lower=0))
    probe = probe[PROBE_NUM]
    diff = align(DIFF_PATH, "run_id", DIFF_NUM)
    selfest = align(SELFEST_PATH, "id", ["se_tokens"])
    selfest["se_tokens_log"] = np.log1p(selfest["se_tokens"].clip(lower=0))
    return {"probes": probe, "difficulty": diff, "selfest": selfest}


# group column definitions ------------------------------------------------ #
STRUCT_CAT = ["bench", "tier_cat", "max_tokens_cat", "thinking_cat",
              "verifier_cat"]
STRUCT_NUM = ["max_steps", "max_tokens", "env_spec_chars", "env_spec_keys",
              "first_prompt_tokens", "n_tool_defs", "tool_schema_chars",
              "system_chars", "user_chars", "request_messages_chars",
              "log_prompt_tokens", "chars_per_token", "system_ratio"]
CONFIG_NUM = ["max_steps", "max_tokens", "temperature", "top_p",
              "first_prompt_tokens", "n_tool_defs", "tool_schema_chars",
              "request_messages_chars", "log_prompt_tokens"]
TEXT_NUM = ["t_in_chars", "t_in_words", "t_in_lines", "t_in_digits",
            "t_in_questions", "t_in_code_fences", "t_in_code_lines",
            "t_in_bullets", "t_in_commas", "t_in_colons", "t_in_upper",
            "t_zh_ratio", "t_unique_word_ratio", "t_mean_line_len",
            "t_has_numbered_list", "x_must", "x_exactly", "x_numbers",
            "x_imperatives", "x_parens"]
META_NUM = ["meta_n_keys", "meta_n_links", "meta_n_eval", "meta_answer_len",
            "meta_level", "meta_difficulty", "meta_num_apis", "meta_num_apps"]
META_CAT = ["meta_kind", "meta_category", "meta_question_type", "meta_op",
            "meta_domain", "meta_field", "meta_format"]


def _numeric_columns(df):
    return [c for c in df.columns
            if c not in LEAKY_COLS and c not in RAW_TEXT_COLS
            and pd.api.types.is_numeric_dtype(df[c])]


def _expr_namespace(df):
    ns = {"np": np, "log": np.log, "log1p": np.log1p, "exp": np.exp,
          "sqrt": np.sqrt, "abs": np.abs, "clip": np.clip, "where": np.where}
    for c in _numeric_columns(df):
        ns[c] = df[c]
    return ns


@lru_cache(maxsize=8)
def _tfidf_svd(source: str, max_features: int, ngram_max: int, dim: int):
    df = load_table()
    if source == "instruction":
        text = df["instruction"].astype(str)
    elif source == "env_spec":
        text = df["env_spec"].astype(str)
    else:
        raise SpecError(f"tfidf.source must be 'instruction' or 'env_spec', got {source!r}")
    tf = TfidfVectorizer(ngram_range=(1, ngram_max), min_df=3,
                         max_features=max_features, sublinear_tf=True)
    A = tf.fit_transform(text)
    dim = min(dim, max(2, A.shape[1] - 1))
    svd = TruncatedSVD(n_components=dim, random_state=RNG)
    Z = svd.fit_transform(A)
    cols = [f"tfidf_{source}_{i:03d}" for i in range(dim)]
    return pd.DataFrame(Z, columns=cols), cols


@lru_cache(maxsize=4)
def _embedding_svd(kind: str, dim: int):
    z = np.load(EMB_PATH)
    ids = list(z["ids"])
    df = load_table()
    if kind not in ("mean", "last"):
        raise SpecError(f"embeddings.kind must be 'mean' or 'last', got {kind!r}")
    E = np.asarray(z[kind], dtype=np.float32)
    order = {rid: i for i, rid in enumerate(ids)}
    idx = [order.get(r, -1) for r in df["run_id"]]
    if any(i < 0 for i in idx):
        raise SpecError("prompt embedding ids do not cover the modeling table")
    E = E[idx]
    dim = min(dim, max(2, E.shape[1] - 1))
    svd = TruncatedSVD(n_components=dim, random_state=RNG)
    Z = svd.fit_transform(E)
    cols = [f"emb_{kind}_{i:03d}" for i in range(dim)]
    return pd.DataFrame(Z, columns=cols), cols


def validate_features(spec_features):
    if not isinstance(spec_features, dict):
        raise SpecError("features must be an object")
    groups = spec_features.get("groups")
    if not isinstance(groups, list) or not groups:
        raise SpecError("features.groups must be a non-empty list")
    bad = [g for g in groups if g not in GROUPS]
    if bad:
        raise SpecError(f"unknown feature group(s) {bad}; allowed: {list(GROUPS)}")
    tf = spec_features.get("tfidf")
    if "tfidf" in groups:
        if not isinstance(tf, dict):
            raise SpecError("features.tfidf must be an object when group 'tfidf' is used")
        if tf.get("source", "instruction") not in ("instruction", "env_spec"):
            raise SpecError("features.tfidf.source must be 'instruction' or 'env_spec'")
        mf = int(tf.get("max_features", 20000))
        ng = int(tf.get("ngram_max", 2))
        dim = int(tf.get("svd", 100))
        if not 500 <= mf <= 50000:
            raise SpecError("features.tfidf.max_features must be in [500, 50000]")
        if ng not in (1, 2, 3):
            raise SpecError("features.tfidf.ngram_max must be 1, 2 or 3")
        if not 2 <= dim <= MAX_SVD:
            raise SpecError(f"features.tfidf.svd must be in [2, {MAX_SVD}]")
    emb = spec_features.get("embeddings")
    if "embeddings" in groups:
        if not isinstance(emb, dict):
            raise SpecError("features.embeddings must be an object when group 'embeddings' is used")
        if emb.get("kind", "mean") not in ("mean", "last"):
            raise SpecError("features.embeddings.kind must be 'mean' or 'last'")
        dim = int(emb.get("svd", 64))
        if not 2 <= dim <= MAX_SVD:
            raise SpecError(f"features.embeddings.svd must be in [2, {MAX_SVD}]")
    extra = spec_features.get("extra", [])
    if extra is None:
        extra = []
    if not isinstance(extra, list):
        raise SpecError("features.extra must be a list of expression strings")
    if len(extra) > 12:
        raise SpecError("features.extra may contain at most 12 expressions")
    for e in extra:
        if not isinstance(e, str) or not e.strip():
            raise SpecError("each features.extra entry must be a non-empty string")
        if len(e) > 160:
            raise SpecError("features.extra expressions must be <= 160 characters")
    if "scale_num" in spec_features and not isinstance(spec_features["scale_num"], bool):
        raise SpecError("features.scale_num must be a boolean")
    if "bench_id" in spec_features and not isinstance(spec_features["bench_id"], bool):
        raise SpecError("features.bench_id must be a boolean")


def build_matrix(spec):
    """Return (X, cat_cols, num_cols, notes) for a validated SPEC."""
    feats = spec["features"]
    validate_features(feats)
    groups = feats["groups"]
    df = load_table().copy()
    cat_cols, num_cols, blocks, notes = [], [], [], []

    if "structural" in groups:
        cat_cols += STRUCT_CAT
        num_cols += STRUCT_NUM
        notes.append("structural")
        if feats.get("bench_id", True) is False:
            # transfer-oriented option: drop benchmark identity so the model
            # must rely on benchmark-agnostic prompt/task features.
            cat_cols = [c for c in cat_cols if c != "bench"]
            notes.append("no_bench_id")
    if "config" in groups:
        num_cols += [c for c in CONFIG_NUM if c not in num_cols]
        notes.append("config")
    if "text_stats" in groups:
        num_cols += TEXT_NUM
        notes.append("text_stats")
    if "meta" in groups:
        cat_cols += META_CAT
        num_cols += META_NUM
        notes.append("meta")
    aux = None
    for g in ("probes", "difficulty", "selfest"):
        if g in groups:
            aux = aux or _aux_frames()
            Z = aux[g]
            for c in Z.columns:
                df[c] = Z[c].values
            num_cols += list(Z.columns)
            notes.append(g)
    if "tfidf" in groups:
        tf = feats["tfidf"]
        Z, zc = _tfidf_svd(str(tf.get("source", "instruction")),
                           int(tf.get("max_features", 20000)),
                           int(tf.get("ngram_max", 2)), int(tf.get("svd", 100)))
        blocks.append((Z, zc))
        notes.append(f"tfidf:{tf.get('source','instruction')}")
    if "embeddings" in groups:
        emb = feats["embeddings"]
        Z, zc = _embedding_svd(str(emb.get("kind", "mean")), int(emb.get("svd", 64)))
        blocks.append((Z, zc))
        notes.append(f"embeddings:{emb.get('kind','mean')}")
    if "extra" in groups:
        ns = _expr_namespace(df)
        cols = []
        for expr in feats.get("extra") or []:
            try:
                val = eval(expr, {"__builtins__": {}}, ns)
            except Exception as exc:  # noqa: BLE001
                raise SpecError(f"features.extra expression {expr!r} failed: {exc}")
            if np.isscalar(val):
                val = pd.Series([val] * len(df))
            if not isinstance(val, pd.Series) or len(val) != len(df):
                raise SpecError(f"features.extra expression {expr!r} must yield a per-row value")
            name = "x_" + re.sub(r"[^0-9a-zA-Z_]+", "_", expr)[:40].strip("_")
            s = pd.to_numeric(val, errors="coerce")
            df[name] = s
            cols.append(name)
            ns[name] = s
        num_cols += cols
        notes.append(f"extra:{len(cols)}")
        if not cols:
            notes.append("extra:empty")

    cat_cols = list(dict.fromkeys(cat_cols))
    num_cols = list(dict.fromkeys(num_cols))
    if not cat_cols and not num_cols and not blocks:
        raise SpecError("feature selection produced no columns")

    # only real table columns can be taken from df; TF-IDF/embedding components
    # are appended as separate blocks below
    base_num = [c for c in num_cols if c in df.columns]
    base_cols = cat_cols + base_num
    X = df[base_cols].copy() if base_cols else pd.DataFrame(index=df.index)
    num_cols = base_num[:]
    for Z, zc in blocks:
        X = pd.concat([X.reset_index(drop=True), Z.reset_index(drop=True)], axis=1)
        num_cols += zc
    num_cols = [c for c in dict.fromkeys(num_cols) if c in X.columns]
    cat_cols = [c for c in cat_cols if c in X.columns]
    if feats.get("scale_num"):
        notes.append("scale_num")
    return X, cat_cols, num_cols, notes


def feature_regime(spec):
    """Coarse behaviour descriptor for the MAP-Elites archive."""
    groups = set(spec["features"]["groups"])
    if "embeddings" in groups:
        return "embeddings"
    if "difficulty" in groups:
        return "difficulty"
    if "probes" in groups or "selfest" in groups:
        return "probes"
    if "tfidf" in groups:
        return "tfidf"
    if "meta" in groups:
        return "meta"
    if "text_stats" in groups:
        return "text"
    if "extra" in groups and "structural" in groups:
        return "extra"
    if "structural" in groups:
        return "structural"
    if "config" in groups:
        return "config"
    return "other"
