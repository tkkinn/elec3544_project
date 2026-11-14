#!/usr/bin/env python3
"""QD-Evolve controller: quality-diversity evolutionary search over modeling SPECs.

This controller implements, on the agentic cost/failure prediction task, the
iteration loop shared by the two systems surveyed in
reports/qd_evolution/research_notes.md:

  * OpenEvolve: islands + MAP-Elites archive keyed by behaviour descriptors,
    LLM mutation seeded with archive inspirations and evaluator artifacts,
    parallel workers, checkpoint/resume.
  * IDEAgent: lineage tracking, explicit comparison against completed ideas /
    historical variants / rejected proposals, bounded repair, refinement of the
    best candidates, and a diversity objective (archive-cell coverage).

Search loop per generation:
  1. For each island, select a parent (fitness tournament + archive injection)
     and sample inspirations from other archive cells.
  2. Ask the LLM (Qwen/Qwen3.8-27B via LiteLLM, 4 parallel requests) for a
     mutated SPEC, with repair attempts on invalid output.
  3. Evaluate valid SPECs with the fixed 5-fold OOF evaluator (4 parallel
     processes) and insert the results into the islands and MAP-Elites archive.
  4. Refine the best candidate of the generation; migrate island elites; log
     lineage, usage and archive state; checkpoint for resume.

Outputs (under reports/qd_evolution/<run>/):
  search_log.jsonl   every proposed candidate, metrics, lineage, usage
  lineage.jsonl      parent -> child edges with mutation mode and rationale
  archive.json       final MAP-Elites archive
  best_spec.json     best SPEC + metrics
  generations.jsonl  per-generation progress
  checkpoint.json    resumable search state

Usage:
  python -m tools.qd_evolve.qd_search --config tools/qd_evolve/config.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from . import evaluator as E
from . import evaluator_v2 as V
from . import evaluator_v3 as V3
from . import features as F
from . import initial_program as IP
from . import initial_program_v3 as IP3
from . import llm_client as L
from . import models as M
from . import prompts as P
from . import prompts_v2 as P2
from . import prompts_v3 as P3

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ["boosting", "forest", "linear", "tree", "kernel", "nn", "other"]
REGIMES = ["structural", "config", "text", "meta", "tfidf", "embeddings",
           "difficulty", "probes", "extra", "other"]
MODES = ["exploit", "feature", "model", "combine"]
ALL_CELLS = [f"{fam}/{reg}" for fam in FAMILIES for reg in REGIMES]

# worker-process global set by the pool initializer: "v1" or "v2"
_MODE = "v1"


def _init_worker(mode):
    global _MODE
    _MODE = mode


# --------------------------------------------------------------------------- #
# process-pool helpers (top-level so they pickle under spawn)
def _evaluate_task(spec):
    try:
        if _MODE == "v3":
            return {"ok": True, "metrics": V3.evaluate_spec_v3(spec, with_lobo=True)}
        if _MODE == "v2":
            return {"ok": True, "metrics": V.evaluate_spec_v2(spec, with_lobo=True)}
        return {"ok": True, "metrics": E.evaluate_spec(spec)}
    except (F.SpecError, M.ModelError) as exc:
        return {"ok": False, "error": str(exc), "kind": "validation"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                "kind": "runtime"}


def _pick_model(config):
    """Weighted choice from an optional LLM ensemble in the gateway config."""
    models = (config.get("gateway") or {}).get("models")
    if not models:
        return None
    weights = [float(m.get("weight", 1.0)) for m in models]
    return random.choices([m["model"] for m in models], weights=weights, k=1)[0]


def _propose_task(args):
    """Thread worker: ask the LLM for a mutated SPEC, repair invalid output."""
    (config, parent_spec, parent_metrics, parent_fitness, inspirations,
     archive_map, failures, generation, island, mode, seed, candidate_id) = args
    client = L.LLMClient(config)
    fitness_mode = (config.get("search") or {}).get("fitness_mode", "v1")
    model = _pick_model(config)
    if fitness_mode == "v3":
        system = {"role": "system", "content": P3.SYSTEM_PROMPT_V3}
        parent = {"spec": parent_spec, "fitness": parent_fitness,
                  "metrics": parent_metrics}
        user_text = P3.mutation_prompt_v3(parent, parent_metrics, inspirations,
                                          archive_map, failures, generation,
                                          island, mode, seed)
    elif fitness_mode == "v2":
        system = {"role": "system", "content": P2.SYSTEM_PROMPT_V2}
        parent = {"spec": parent_spec, "fitness": parent_fitness,
                  "metrics": parent_metrics}
        user_text = P2.mutation_prompt_v2(parent, parent_metrics, inspirations,
                                          archive_map, failures, generation,
                                          island, mode, seed)
    else:
        system = {"role": "system", "content": P.SYSTEM_PROMPT}
        parent = {"spec": parent_spec, "fitness": parent_fitness,
                  "metrics": parent_metrics}
        user_text = P.mutation_prompt(parent, parent_metrics, inspirations,
                                      archive_map, failures, generation, island,
                                      mode, seed)
    messages = [system, {"role": "user", "content": user_text}]
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    attempts = []
    last_text = ""
    error = ""
    for attempt in range(int(config["search"].get("repair_attempts", 2)) + 1):
        try:
            resp = client.chat(messages, model=model)
        except L.LLMError as exc:
            error = f"LLM error: {exc}"
            attempts.append({"attempt": attempt, "error": error})
            time.sleep(2)
            continue
        for k in usage_total:
            usage_total[k] += int((resp.get("usage") or {}).get(k) or 0)
        last_text = resp.get("content") or ""
        spec, rationale, error = L.parse_candidate(last_text)
        if not error:
            try:
                E.validate_spec(spec)
            except (F.SpecError, M.ModelError) as exc:
                error = str(exc)
        attempts.append({"attempt": attempt, "error": error,
                         "latency_s": resp.get("latency_s"),
                         "reasoning_chars": len(resp.get("reasoning") or "")})
        if not error:
            return {
                "id": candidate_id, "status": "proposed", "spec": spec,
                "rationale": rationale, "error": "", "raw_output": last_text,
                "attempts": attempts, "usage": usage_total,
                "latency_s": sum(float(a.get("latency_s") or 0) for a in attempts),
                "finish_reason": resp.get("finish_reason"),
                "model": model or client.gw["model"],
            }
        if fitness_mode == "v2":
            repair_text = P.repair_prompt(last_text, error, parent_spec)
        else:
            repair_text = P.repair_prompt(last_text, error, parent_spec)
        messages = [system, {"role": "user", "content": repair_text}]
    return {
        "id": candidate_id, "status": "invalid", "spec": None,
        "rationale": "", "error": error, "raw_output": last_text,
        "attempts": attempts, "usage": usage_total,
        "latency_s": sum(float(a.get("latency_s") or 0) for a in attempts),
        "finish_reason": None,
    }


def _refine_task(args):
    (config, spec, metrics, candidate_id) = args
    client = L.LLMClient(config)
    fitness_mode = (config.get("search") or {}).get("fitness_mode", "v1")
    if bool((config.get("search") or {}).get("enable_thinking_refine", False)):
        client.enable_thinking = True
    model = _pick_model(config)
    if fitness_mode == "v3":
        system = {"role": "system", "content": P3.SYSTEM_PROMPT_V3}
        user_text = P3.refinement_prompt_v3(spec, metrics)
    elif fitness_mode == "v2":
        system = {"role": "system", "content": P2.SYSTEM_PROMPT_V2}
        user_text = P2.refinement_prompt_v2(spec, metrics)
    else:
        system = {"role": "system", "content": P.SYSTEM_PROMPT}
        user_text = P.refinement_prompt(spec, metrics)
    messages = [system, {"role": "user", "content": user_text}]
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    attempts = []
    last_text = ""
    error = ""
    for attempt in range(int(config["search"].get("repair_attempts", 2)) + 1):
        try:
            resp = client.chat(messages, model=model)
        except L.LLMError as exc:
            error = f"LLM error: {exc}"
            attempts.append({"attempt": attempt, "error": error})
            time.sleep(2)
            continue
        for k in usage_total:
            usage_total[k] += int((resp.get("usage") or {}).get(k) or 0)
        last_text = resp.get("content") or ""
        new_spec, rationale, error = L.parse_candidate(last_text)
        if not error:
            try:
                E.validate_spec(new_spec)
            except (F.SpecError, M.ModelError) as exc:
                error = str(exc)
        attempts.append({"attempt": attempt, "error": error,
                         "latency_s": resp.get("latency_s")})
        if not error:
            return {"id": candidate_id, "status": "proposed", "spec": new_spec,
                    "rationale": rationale, "error": "", "attempts": attempts,
                    "usage": usage_total, "latency_s": resp.get("latency_s")}
        messages = [system, {"role": "user",
                             "content": P.repair_prompt(last_text, error, spec)}]
    return {"id": candidate_id, "status": "invalid", "spec": None,
            "rationale": "", "error": error, "attempts": attempts,
            "usage": usage_total, "latency_s": 0.0}


# --------------------------------------------------------------------------- #
class SearchState:
    def __init__(self, config, outdir):
        self.config = config
        self.cfg = config["search"]
        self.outdir = outdir
        self.rng = random.Random(int(self.cfg.get("seed", 42)))
        self.candidates = {}
        self.islands = [[] for _ in range(int(self.cfg.get("islands", 4)))]
        self.archive = {}
        self.failures = []
        self.gen = 0
        self.best_id = None
        self.best_fitness = -1e9
        self.last_refined = None
        self.anchors = None
        self.history = []
        self.tokens_total = 0
        self.start = time.time()
        self.checkpoint = outdir / "checkpoint.json"
        self.log_path = outdir / "search_log.jsonl"
        self.lineage_path = outdir / "lineage.jsonl"
        self.gen_path = outdir / "generations.jsonl"

    # -- persistence ------------------------------------------------------ #
    def save(self):
        tmp = self.checkpoint.with_suffix(".tmp")
        payload = {
            "config": self.config,
            "gen": self.gen,
            "candidates": self.candidates,
            "islands": self.islands,
            "archive": self.archive,
            "failures": self.failures,
            "best_id": self.best_id,
            "best_fitness": self.best_fitness,
            "last_refined": self.last_refined,
            "anchors": self.anchors,
            "history": self.history,
            "tokens_total": self.tokens_total,
            "elapsed_s": round(time.time() - self.start, 1),
        }
        tmp.write_text(json.dumps(payload))
        tmp.replace(self.checkpoint)

    def load(self):
        payload = json.loads(self.checkpoint.read_text())
        self.gen = payload["gen"]
        self.candidates = payload["candidates"]
        self.islands = payload["islands"]
        self.archive = payload["archive"]
        self.failures = payload["failures"]
        self.best_id = payload["best_id"]
        self.best_fitness = payload["best_fitness"]
        self.last_refined = payload.get("last_refined")
        self.anchors = payload.get("anchors")
        self.history = payload["history"]
        self.tokens_total = payload["tokens_total"]
        print(f"[resume] gen={self.gen} archive={len(self.archive)} "
              f"best={self.best_fitness:.4f}", flush=True)

    def append_jsonl(self, path, record):
        with open(path, "a") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    # -- archive ---------------------------------------------------------- #
    @staticmethod
    def cell_key(metrics):
        fam = metrics["behavior"]["reg_family"]
        reg = metrics["behavior"]["feature_regime"]
        if fam not in FAMILIES:
            fam = "other"
        if reg not in REGIMES:
            reg = "other"
        return f"{fam}/{reg}"

    def archive_map(self):
        occupied = sorted(self.archive.keys())
        empty = [c for c in ALL_CELLS if c not in self.archive]
        return {"occupied": occupied, "empty": empty}

    def best_archive(self):
        if not self.archive:
            return None
        return max(self.archive.values(), key=lambda r: r["fitness"])

    def insert(self, record):
        """Register an evaluated candidate in the islands and MAP-Elites archive."""
        self.candidates[record["id"]] = record
        improved = False
        cell = self.cell_key(record["metrics"])
        record["archive_cell"] = cell
        prev = self.archive.get(cell)
        if prev is None or record["fitness"] > prev["fitness"]:
            self.archive[cell] = record
            improved = True
        if record["fitness"] > self.best_fitness:
            self.best_fitness = record["fitness"]
            self.best_id = record["id"]
            improved = True
        island = int(record["island"])
        self.islands[island].append(record["id"])
        self.islands[island].sort(
            key=lambda cid: self.candidates[cid]["fitness"], reverse=True)
        keep = int(self.cfg.get("population_size", 6))
        self.islands[island] = self.islands[island][:keep]
        self.append_jsonl(self.log_path, record)
        return improved

    # -- selection -------------------------------------------------------- #
    def select_parent(self, island):
        pop = [cid for cid in self.islands[island] if cid in self.candidates]
        if not pop:
            seeds = [c for c in self.candidates.values() if c["gen"] == 0]
            if seeds:
                return self.rng.choice(seeds)
            return self.rng.choice(list(self.candidates.values()))
        if self.rng.random() < 0.25:
            arch = self.best_archive()
            if arch is not None:
                return arch
        sample = self.rng.sample(pop, min(3, len(pop)))
        return max((self.candidates[c] for c in sample),
                   key=lambda r: r["fitness"])

    def sample_inspirations(self, parent, island):
        insp = []
        arch = sorted(self.archive.values(), key=lambda r: r["fitness"],
                      reverse=True)
        if arch:
            insp.append(arch[0])
        others = [r for r in arch if r["id"] != parent["id"] and r["archive_cell"]
                  != parent.get("archive_cell")]
        self.rng.shuffle(others)
        insp += others[:2]
        # elite from a different island (migration-style cross-pollination)
        for j in range(len(self.islands)):
            if j == island:
                continue
            pop = [self.candidates[c] for c in self.islands[j]
                   if c in self.candidates]
            if pop:
                insp.append(max(pop, key=lambda r: r["fitness"]))
                break
        seen, out = set(), []
        for r in insp:
            if r["id"] not in seen:
                seen.add(r["id"])
                out.append(r)
        return out[:4]

    # -- migration -------------------------------------------------------- #
    def migrate(self):
        n = len(self.islands)
        elites = []
        for i in range(n):
            pop = [self.candidates[c] for c in self.islands[i]
                   if c in self.candidates]
            if pop:
                elites.append(max(pop, key=lambda r: r["fitness"])["id"])
            else:
                elites.append(None)
        for i, cid in enumerate(elites):
            if cid is None:
                continue
            j = (i + 1) % n
            if cid not in self.islands[j]:
                self.islands[j].append(cid)
                self.islands[j].sort(
                    key=lambda c: self.candidates[c]["fitness"], reverse=True)
                self.islands[j] = self.islands[j][:int(self.cfg.get("population_size", 6))]
        return elites


# --------------------------------------------------------------------------- #
def seed_phase(state, pool):
    """Evaluate the manual-iteration seeds so evolution starts from the human
    baseline; these are gen-0 candidates and populate the archive.

    In v2 mode the seed results also provide the anchors that normalise the
    balanced fitness (best manual value per axis), so anchors are computed here
    and persisted in the checkpoint."""
    mode = state.cfg.get("fitness_mode", "v1")
    seeds = IP3.SEEDS_V3 if mode == "v3" else IP.SEEDS
    print(f"[seed] evaluating {len(seeds)} seed SPECs (parallel {state.cfg['parallel_eval']}, mode {mode})", flush=True)
    results = list(pool.map(_evaluate_task, [s for s in seeds]))
    if mode == "v2":
        raw_ok = [r["metrics"] for r in results if r["ok"]]
        state.anchors = V.compute_anchors(raw_ok)
        print("[anchor] best-seed values: " + json.dumps(state.anchors, default=str),
              flush=True)
    elif mode == "v3":
        print("[anchor] fixed prior-best frontier: " + json.dumps(V3.ANCHORS),
              flush=True)
    for i, (spec, res) in enumerate(zip(seeds, results)):
        cid = f"c00_i{i}_{uuid.uuid4().hex[:6]}"
        rec = {
            "id": cid, "gen": 0, "island": i % len(state.islands),
            "mode": "seed", "parent_id": None, "inspiration_ids": [],
            "spec": spec, "rationale": spec.get("rationale", ""),
            "status": "ok" if res["ok"] else "invalid",
            "error": "" if res["ok"] else res["error"],
            "attempts": [], "usage": {"total_tokens": 0},
            "latency_s": 0.0, "created_at": time.time(),
        }
        if res["ok"]:
            rec["metrics"] = res["metrics"]
            if mode == "v3":
                rec["fitness"] = res["metrics"]["fitness_v3"]
                rec["fitness_v1_style"] = None
                rec["sub_scores"] = res["metrics"].get("sub_scores")
                rec["dominance"] = res["metrics"].get("dominance")
                rec["frontier_criteria"] = res["metrics"].get("frontier_criteria")
                rec["dominates_prior_frontier"] = res["metrics"].get("dominates_prior_frontier")
            elif mode == "v2":
                scored = V.score_v2(res["metrics"], state.anchors)
                rec["fitness"] = scored["fitness_v2"]
                rec["fitness_v1_style"] = scored["fitness_v1_style"]
                rec["sub_scores"] = scored["sub_scores"]
                rec["metrics"]["fitness_v2"] = scored["fitness_v2"]
                rec["metrics"]["fitness_v1_style"] = scored["fitness_v1_style"]
                rec["metrics"]["sub_scores"] = scored["sub_scores"]
            else:
                rec["fitness"] = res["metrics"]["fitness"]
            improved = state.insert(rec)
            print("  seed %-30s fitness %.4f MAE %.0f AUC %.3f cell %s%s"
                  % (spec["name"], rec["fitness"],
                     rec["metrics"]["regression"]["MAE"],
                     rec["metrics"]["classification"]["roc_auc"],
                     rec["archive_cell"], " [ARCHIVE]" if improved else ""),
                  flush=True)
            if mode == "v3":
                print("    dominance %.2f criteria %s sub-scores: %s"
                      % (rec.get("dominance", float("nan")),
                         json.dumps(rec.get("frontier_criteria"), default=str),
                         json.dumps(rec.get("sub_scores"), default=str)),
                      flush=True)
            elif mode == "v2":
                print("    sub-scores: " + json.dumps(rec.get("sub_scores"), default=str),
                      flush=True)
        else:
            rec["metrics"] = None
            rec["fitness"] = -1e9
            state.candidates[cid] = rec
            state.failures.append({"gen": 0, "island": i,
                                   "spec_name": spec["name"],
                                   "error": rec["error"]})
            print("  seed %-30s FAILED: %s" % (spec["name"], rec["error"]),
                  flush=True)
    state.save()


def propose_generation(state):
    """Step 1: generate one mutation per island, in parallel."""
    fitness_mode = state.cfg.get("fitness_mode", "v1")
    tasks = []
    parents = {}
    for island in range(len(state.islands)):
        parent = state.select_parent(island)
        parent_metrics = parent.get("metrics") or {}
        if not parent_metrics:
            if fitness_mode == "v3":
                parent_metrics = V3.evaluate_spec_v3(parent["spec"])
                parent["fitness"] = parent_metrics["fitness_v3"]
            elif fitness_mode == "v2":
                parent_metrics = V.evaluate_spec_v2(parent["spec"])
                scored = V.score_v2(parent_metrics, state.anchors)
                parent["fitness"] = scored["fitness_v2"]
                parent_metrics["fitness_v2"] = scored["fitness_v2"]
                parent_metrics["sub_scores"] = scored["sub_scores"]
            else:
                parent_metrics = E.evaluate_spec(parent["spec"])
                parent["fitness"] = parent_metrics["fitness"]
            parent["metrics"] = parent_metrics
        insp = state.sample_inspirations(parent, island)
        mode = MODES[island % len(MODES)]
        cid = f"c{state.gen:02d}_i{island}_{uuid.uuid4().hex[:6]}"
        seed = state.rng.randrange(1 << 30)
        tasks.append((state.config, parent["spec"], parent_metrics,
                      parent["fitness"], insp, state.archive_map(),
                      state.failures, state.gen, island, mode, seed, cid))
        parents[cid] = (parent, insp, mode)
    with ThreadPoolExecutor(max_workers=int(state.cfg["parallel_llm"])) as ex:
        results = list(ex.map(_propose_task, tasks))
    return results, parents


def evaluate_proposals(state, pool, proposals, parents):
    """Step 2: evaluate valid proposals in parallel and insert them."""
    ok = [p for p in proposals if p["status"] == "proposed"]
    if not ok:
        return []
    fitness_mode = state.cfg.get("fitness_mode", "v1")
    evals = list(pool.map(_evaluate_task, [p["spec"] for p in ok]))
    inserted = []
    for prop, res in zip(ok, evals):
        parent, insp, mode = parents[prop["id"]]
        rec = {
            "id": prop["id"], "gen": state.gen, "island": int(
                prop["id"].split("_i")[1].split("_")[0]),
            "mode": mode, "parent_id": parent["id"],
            "inspiration_ids": [r["id"] for r in insp],
            "spec": prop["spec"], "rationale": prop["rationale"],
            "attempts": prop["attempts"], "usage": prop["usage"],
            "latency_s": prop["latency_s"], "created_at": time.time(),
            "raw_output": prop.get("raw_output", ""),
            "model": prop.get("model"),
        }
        state.tokens_total += int((prop.get("usage") or {}).get("total_tokens") or 0)
        if res["ok"]:
            rec["status"] = "ok"
            rec["metrics"] = res["metrics"]
            if fitness_mode == "v3":
                rec["fitness"] = res["metrics"]["fitness_v3"]
                rec["fitness_v1_style"] = None
                rec["sub_scores"] = res["metrics"].get("sub_scores")
                rec["dominance"] = res["metrics"].get("dominance")
                rec["frontier_criteria"] = res["metrics"].get("frontier_criteria")
                rec["dominates_prior_frontier"] = res["metrics"].get("dominates_prior_frontier")
            elif fitness_mode == "v2":
                scored = V.score_v2(res["metrics"], state.anchors)
                rec["fitness"] = scored["fitness_v2"]
                rec["fitness_v1_style"] = scored["fitness_v1_style"]
                rec["sub_scores"] = scored["sub_scores"]
                rec["metrics"]["fitness_v2"] = scored["fitness_v2"]
                rec["metrics"]["fitness_v1_style"] = scored["fitness_v1_style"]
                rec["metrics"]["sub_scores"] = scored["sub_scores"]
            else:
                rec["fitness"] = res["metrics"]["fitness"]
            rec["error"] = ""
            improved = state.insert(rec)
            inserted.append(rec)
            state.append_jsonl(state.lineage_path, {
                "child": rec["id"], "parent": parent["id"],
                "inspirations": rec["inspiration_ids"], "gen": state.gen,
                "island": rec["island"], "mode": mode,
                "fitness": rec["fitness"], "parent_fitness": parent["fitness"],
                "delta": rec["fitness"] - parent["fitness"],
                "archive_cell": rec["archive_cell"], "improved": improved,
                "rationale": rec["rationale"],
            })
            print("  gen %02d island %d %-8s fitness %.4f (parent %.4f, delta %+.4f) MAE %.0f AUC %.3f cell %s%s"
                  % (state.gen, rec["island"], mode, rec["fitness"],
                     parent["fitness"], rec["fitness"] - parent["fitness"],
                     rec["metrics"]["regression"]["MAE"],
                     rec["metrics"]["classification"]["roc_auc"],
                     rec["archive_cell"], " [ARCHIVE]" if improved else ""),
                  flush=True)
            if fitness_mode == "v3":
                print("    dominance %.2f criteria %s sub-scores: %s"
                      % (rec.get("dominance", float("nan")),
                         json.dumps(rec.get("frontier_criteria"), default=str),
                         json.dumps(rec.get("sub_scores"), default=str)),
                      flush=True)
            elif fitness_mode == "v2":
                print("    sub-scores: " + json.dumps(rec.get("sub_scores"), default=str),
                      flush=True)
        else:
            rec["status"] = "eval_error"
            rec["metrics"] = None
            rec["fitness"] = -1e9
            rec["error"] = res["error"]
            state.candidates[rec["id"]] = rec
            state.failures.append({"gen": state.gen, "island": rec["island"],
                                   "spec_name": rec["spec"].get("name"),
                                   "error": res["error"]})
            state.append_jsonl(state.log_path, rec)
            print("  gen %02d island %d %-8s EVAL ERROR: %s"
                  % (state.gen, rec["island"], mode, res["error"]), flush=True)
    for prop in proposals:
        if prop["status"] == "invalid":
            state.failures.append({"gen": state.gen, "island": -1,
                                   "spec_name": None,
                                   "error": prop["error"]})
    return inserted


def refine_best(state, pool, inserted, force=False):
    """IDEAgent-style refinement of an accepted idea.

    Targets: the best accepted candidate of this generation when it is near the
    global best, or (every other generation) the current global best. The child
    is accepted only under a non-regression rule (fitness strictly improves on
    the parent); otherwise it is logged and rejected, leaving the archive intact.
    """
    target = None
    if inserted:
        cand = max(inserted, key=lambda r: r["fitness"])
        if cand["fitness"] >= state.best_fitness - 0.05:
            target = cand
    if target is None and (force or state.gen % 2 == 1):
        best = state.candidates.get(state.best_id)
        if best is not None and best.get("metrics") and best["id"] != state.last_refined:
            target = best
    if target is None:
        return None
    state.last_refined = target["id"]
    cid = f"c{state.gen:02d}_refine_{uuid.uuid4().hex[:6]}"
    args = (state.config, target["spec"], target["metrics"], cid)
    with ThreadPoolExecutor(max_workers=1) as ex:
        prop = list(ex.map(_refine_task, [args]))[0]
    state.tokens_total += int((prop.get("usage") or {}).get("total_tokens") or 0)
    if prop["status"] != "proposed":
        state.failures.append({"gen": state.gen, "island": target["island"],
                               "spec_name": target["spec"].get("name"),
                               "error": "refinement invalid: " + prop["error"]})
        print("  refine rejected: %s" % prop["error"], flush=True)
        return None
    res = list(pool.map(_evaluate_task, [prop["spec"]]))[0]
    rec = {
        "id": cid, "gen": state.gen, "island": target["island"],
        "mode": "refine", "parent_id": target["id"], "inspiration_ids": [],
        "spec": prop["spec"], "rationale": prop["rationale"],
        "attempts": prop["attempts"], "usage": prop["usage"],
        "latency_s": prop["latency_s"], "created_at": time.time(),
        "model": prop.get("model"),
    }
    if not res["ok"]:
        state.failures.append({"gen": state.gen, "island": target["island"],
                               "spec_name": prop["spec"].get("name"),
                               "error": res["error"]})
        print("  refine eval error: %s" % res["error"], flush=True)
        return None
    fitness_mode = state.cfg.get("fitness_mode", "v1")
    rec["status"] = "ok"
    rec["metrics"] = res["metrics"]
    if fitness_mode == "v3":
        rec["fitness"] = res["metrics"]["fitness_v3"]
        rec["fitness_v1_style"] = None
        rec["sub_scores"] = res["metrics"].get("sub_scores")
        rec["dominance"] = res["metrics"].get("dominance")
        rec["frontier_criteria"] = res["metrics"].get("frontier_criteria")
        rec["dominates_prior_frontier"] = res["metrics"].get("dominates_prior_frontier")
    elif fitness_mode == "v2":
        scored = V.score_v2(res["metrics"], state.anchors)
        rec["fitness"] = scored["fitness_v2"]
        rec["fitness_v1_style"] = scored["fitness_v1_style"]
        rec["sub_scores"] = scored["sub_scores"]
        rec["metrics"]["fitness_v2"] = scored["fitness_v2"]
        rec["metrics"]["fitness_v1_style"] = scored["fitness_v1_style"]
        rec["metrics"]["sub_scores"] = scored["sub_scores"]
    else:
        rec["fitness"] = rec["metrics"]["fitness"]
    if rec["fitness"] <= target["fitness"]:
        state.candidates[rec["id"]] = rec
        state.append_jsonl(state.log_path, rec)
        state.append_jsonl(state.lineage_path, {
            "child": rec["id"], "parent": target["id"], "inspirations": [],
            "gen": state.gen, "island": rec["island"], "mode": "refine",
            "fitness": rec["fitness"], "parent_fitness": target["fitness"],
            "delta": rec["fitness"] - target["fitness"],
            "archive_cell": None, "improved": False,
            "rationale": rec["rationale"], "accepted": False,
        })
        state.failures.append({"gen": state.gen, "island": target["island"],
                               "spec_name": prop["spec"].get("name"),
                               "error": "refinement regressed (fitness %.4f <= %.4f)"
                                        % (rec["fitness"], target["fitness"])})
        print("  refine REJECTED (non-regression): %.4f <= %.4f"
              % (rec["fitness"], target["fitness"]), flush=True)
        return rec
    improved = state.insert(rec)
    state.append_jsonl(state.lineage_path, {
        "child": rec["id"], "parent": target["id"], "inspirations": [],
        "gen": state.gen, "island": rec["island"], "mode": "refine",
        "fitness": rec["fitness"], "parent_fitness": target["fitness"],
        "delta": rec["fitness"] - target["fitness"],
        "archive_cell": rec["archive_cell"], "improved": improved,
        "rationale": rec["rationale"], "accepted": True,
    })
    print("  gen %02d refine from %s: fitness %.4f (parent %.4f, delta %+.4f) cell %s%s"
          % (state.gen, target["id"], rec["fitness"], target["fitness"],
             rec["fitness"] - target["fitness"], rec["archive_cell"],
             " [ARCHIVE]" if improved else ""), flush=True)
    return rec


# --------------------------------------------------------------------------- #
def run(config, resume=False):
    outdir = ROOT / config["output_dir"]
    outdir.mkdir(parents=True, exist_ok=True)
    state = SearchState(config, outdir)
    if resume and state.checkpoint.exists():
        state.load()
    fitness_mode = state.cfg.get("fitness_mode", "v1")
    print(f"[start] output={outdir} islands={len(state.islands)} "
          f"parallel_llm={state.cfg['parallel_llm']} "
          f"parallel_eval={state.cfg['parallel_eval']} "
          f"fitness_mode={fitness_mode} "
          f"generations={state.cfg['generations']} "
          f"time_budget={state.cfg['time_budget_s']}s", flush=True)

    ctx = __import__("multiprocessing").get_context("spawn")
    with ProcessPoolExecutor(max_workers=int(state.cfg["parallel_eval"]),
                             mp_context=ctx, initializer=_init_worker,
                             initargs=(fitness_mode,)) as pool:
        if state.gen == 0 and not state.candidates:
            seed_phase(state, pool)
            # IDEAgent-style: refine the best accepted manual seed once before
            # evolution starts, so the search can improve the human baseline.
            refine_best(state, pool, [], force=True)
            state.gen = 1
            state.save()
        last_improve_gen = state.gen
        best_at_start = state.best_fitness
        for gen in range(state.gen, int(state.cfg["generations"])):
            if time.time() - state.start > float(state.cfg["time_budget_s"]):
                print("[stop] time budget reached", flush=True)
                break
            state.gen = gen
            t0 = time.time()
            print(f"[gen {gen}] proposing {len(state.islands)} mutations "
                  f"(parents selected, archive cells {len(state.archive)})",
                  flush=True)
            proposals, parents = propose_generation(state)
            inserted = evaluate_proposals(state, pool, proposals, parents)
            refined = refine_best(state, pool, inserted)
            if state.best_fitness > best_at_start + 1e-9:
                last_improve_gen = gen
                best_at_start = state.best_fitness
            if (gen + 1) % int(state.cfg.get("migration_interval", 3)) == 0:
                elites = state.migrate()
                print(f"  migration: elites {elites}", flush=True)
            gen_rec = {
                "gen": gen, "elapsed_s": round(time.time() - t0, 1),
                "proposed": len(proposals),
                "valid": len(inserted) + (1 if refined else 0),
                "archive_cells": len(state.archive),
                "best_fitness": state.best_fitness,
                "tokens_total": state.tokens_total,
                "tokens_this_gen": sum(
                    int((p.get("usage") or {}).get("total_tokens") or 0)
                    for p in proposals),
            }
            state.history.append(gen_rec)
            state.append_jsonl(state.gen_path, gen_rec)
            state.gen = gen + 1
            state.save()
            print("[gen %02d] done in %.0fs archive=%d best=%.4f tokens=%d"
                  % (gen, time.time() - t0, len(state.archive),
                     state.best_fitness, state.tokens_total), flush=True)
            patience = int(state.cfg.get("early_stop_patience", 4))
            if gen - last_improve_gen >= patience:
                print(f"[stop] no archive improvement for {patience} generations",
                      flush=True)
                break

    best = state.candidates.get(state.best_id) if state.best_id else None
    if best is None:
        best = state.best_archive()
    summary = {
        "best_id": state.best_id,
        "best_fitness": state.best_fitness,
        "best_spec": best["spec"] if best else None,
        "best_metrics": best["metrics"] if best else None,
        "archive_cells": len(state.archive),
        "archive": {k: {"id": v["id"], "fitness": v["fitness"],
                        "MAE": v["metrics"]["regression"]["MAE"],
                        "AUC": v["metrics"]["classification"]["roc_auc"],
                        "dominance": v["metrics"].get("dominance"),
                        "lobo_mape_pct": (v["metrics"].get("lobo") or {}).get("median_lobo_mape_pct"),
                        "lobo_auc": (v["metrics"].get("lobo") or {}).get("median_lobo_auc"),
                        "spec_name": v["spec"].get("name")}
                    for k, v in state.archive.items()},
        "candidates": len(state.candidates),
        "tokens_total": state.tokens_total,
        "elapsed_s": round(time.time() - state.start, 1),
        "history": state.history,
        "config": config,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    if best:
        (outdir / "best_spec.json").write_text(
            json.dumps({"spec": best["spec"], "metrics": best["metrics"],
                        "fitness": best["fitness"], "id": best["id"],
                        "gen": best["gen"], "island": best["island"]},
                       indent=2, default=str))
    (outdir / "archive.json").write_text(
        json.dumps(state.archive, indent=2, default=str))
    print("[final] best fitness %.4f, archive cells %d, candidates %d, "
          "tokens %d, elapsed %.0fs"
          % (state.best_fitness, len(state.archive), len(state.candidates),
             state.tokens_total, time.time() - state.start), flush=True)
    if best:
        print("[final] best spec:", json.dumps(best["spec"], indent=2), flush=True)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "tools" / "qd_evolve" / "config.json"))
    ap.add_argument("--generations", type=int, default=None)
    ap.add_argument("--time-budget", type=float, default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    if args.generations is not None:
        config["search"]["generations"] = args.generations
    if args.time_budget is not None:
        config["search"]["time_budget_s"] = args.time_budget
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    summary = run(config, resume=args.resume)
    return 0


if __name__ == "__main__":
    sys.exit(main())
