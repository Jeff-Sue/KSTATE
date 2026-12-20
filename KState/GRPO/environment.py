"""Read frozen OR-ShARC inputs and run one fresh KWorld dialogue per rollout."""
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

from KState.kstate import KSC_BUILD, KSC_MAP, POST_POLICY, PRE_POLICY
from KWorld.query_initialization import validate_entries
from KWorld.retrieval import BM25
from KWorld.run import FrozenRetriever, run_episode
from Model import parse_json


ROLES = {KSC_BUILD: "build", KSC_MAP: "map", PRE_POLICY: "pre_policy", POST_POLICY: "post_policy"}


class FixedModelError(RuntimeError):
    """Invalid fixed policy output. Retain the failed episode for evaluation."""

    def __init__(self, record):
        self.record = record
        super().__init__(f"{record['error']['stage']}: {record['error']['message']}")


class _InvalidOutput(ValueError):
    """KWorld can request repairs for malformed model responses."""


class _Client:
    def __init__(self, generate):
        self.generate = generate
        self.config = SimpleNamespace(model="fixed", ksc_model="ksc", ksc_staged=True,
                                      policy_evidence=True, api_key="")

    def __call__(self, prompt, inputs, *, model=None):
        self.last_response = self.last_call = None
        role = ROLES[prompt]
        if role == "build" and not inputs["cases"]:
            raise RuntimeError("Empty retrieval before KSC build")
        try:
            raw, meta = self.generate(role, prompt, inputs)
            if not isinstance(raw, str) or not isinstance(meta, dict):
                raise TypeError("generate must return (str, dict)")
        except Exception as exc:
            # KWorld retries ValueError, KeyError and TypeError as bad generations.
            # Failures before a generation was returned must escape those retries.
            raise RuntimeError(f"{role} generation failed: {exc}") from exc
        self.last_response, self.last_call = raw, meta
        if meta.get("finish_reason") == "length":
            raise _InvalidOutput(f"{role} output truncated")
        try:
            value = parse_json(raw)
        except ValueError as exc:
            raise _InvalidOutput(str(exc)) from exc
        # Avoid AttributeError from compile_plan's .get and .startswith on bad JSON types.
        if role == "build" and "groups" in value:
            groups = value["groups"]
            if (not isinstance(value.get("root", {}), dict) or not isinstance(groups, list)
                    or any(not isinstance(g, dict) or not isinstance(g.get("id"), str) for g in groups)):
                raise _InvalidOutput("Expected a root object and a list of groups with string IDs")
        return value


class _Environment:
    def __init__(self, documents, entries, negative_weight):
        self.corpus = documents
        self.entries = entries
        self.bm25 = BM25(documents, negative_weight=negative_weight)

    def run(self, episode, generate, user_llm, user_model: str, max_turns: int):
        # run_episode allocates a separate TraceLLM (including its build cache)
        # for each rollout. The initial ranking is fixed, later searches are live.
        try:
            entry = self.entries[episode["episode_id"]]
            record = run_episode(
                episode, self.corpus, FrozenRetriever(self.bm25, entry), _Client(generate),
                user_llm, top_k=5, max_turns=max_turns, user_model=user_model, agent_type="kstate",
            )
        except Exception as exc:
            raise RuntimeError(f"Cannot run KWorld episode: {exc}") from exc
        if record["status"] != "error":
            return record

        error = record["error"]
        stage, kind = error["stage"], error["type"]
        last = record["trace"][-1] if record["trace"] else {}
        validation = last.get("validation", {})
        if (last.get("stage") == "ksc" and validation.get("status") == "error"
                and validation.get("attempt") == 3 and kind == "ValueError"
                and error["message"].startswith(("KSC build validation failed", "KSC map validation failed"))):
            record["ksc_failure"] = True
            return record
        if stage in ("pre_policy", "post_policy") and kind == "_InvalidOutput":
            raise FixedModelError(record)
        if stage in ("pre_policy_validation", "post_policy_validation") and (
                kind == "ValueError" or (kind == "KeyError" and error["message"] == "'mode'")
                or (kind == "TypeError" and error["message"].startswith("unhashable type"))):
            raise FixedModelError(record)
        raise RuntimeError(f"{stage} ({kind}): {error['message']}")


def _source_ids(rows):
    ids = set()
    for row in rows:
        sources = row.get("source_ids", [])
        if not isinstance(sources, list) or not all(isinstance(i, str) and i for i in sources):
            raise ValueError(f"Invalid source_ids for episode {row['episode_id']}")
        ids.add(row["episode_id"])
        ids.update(sources)
    return ids


def load_tasks(episodes: Path, initialization: Path, corpus: Path, *, training: bool,
               negative_weight: float):
    """Require matching frozen inputs. Never extend an initial ranking or call an API."""
    episodes, initialization, corpus = map(Path, (episodes, initialization, corpus))
    if training and (episodes.name != "train.json" or episodes.resolve().name != "train.json"):
        raise ValueError("GRPO training requires train.json")
    if not math.isfinite(negative_weight) or negative_weight < 0:
        raise ValueError("negative_weight must be finite and nonnegative")
    init = json.loads(initialization.read_bytes())
    if not isinstance(init, dict) or not isinstance(init.get("records"), list):
        raise ValueError(f"Missing frozen initialization records: {initialization}")
    task_bytes, corpus_bytes = episodes.read_bytes(), corpus.read_bytes()
    expected = dict(protocol="frozen_query_initialization_v1", top_k=5,
                    episodes_sha256=hashlib.sha256(task_bytes).hexdigest(),
                    corpus_sha256=hashlib.sha256(corpus_bytes).hexdigest())
    for key, value in expected.items():
        if init.get(key) != value:
            raise ValueError(f"Frozen initialization {key} mismatch: {initialization}")
    rows, documents = json.loads(task_bytes), json.loads(corpus_bytes)
    if not rows or not isinstance(rows, list) or not isinstance(documents, dict) or not documents:
        raise ValueError("Expected a nonempty episode list and corpus dictionary")
    for row in rows:
        if not isinstance(row, dict) or not all(
                isinstance(row.get(k), str) and row[k].strip() for k in ("episode_id", "question", "golden_id")
        ) or not isinstance(row.get("scenario"), str) or row.get("response") not in ("Yes", "No"):
            raise ValueError("Malformed episode, expected ID, question, scenario, golden ID and Yes/No")
        if row["golden_id"] not in documents:
            raise ValueError(f"Unknown golden ID for episode {row['episode_id']}")
    ids = {row["episode_id"] for row in rows}
    if len(ids) != len(rows):
        raise ValueError("Duplicate episode IDs")
    if training:
        sources = _source_ids(rows)
        for folder in {episodes.parent, corpus.parent.parent / "episode"}:
            for name in ("dev.json", "test.json"):
                path = folder / name
                if path.is_file() and not sources.isdisjoint(_source_ids(json.loads(path.read_bytes()))):
                    raise ValueError(f"Training episode or source ID overlaps {path}")
    try:
        entries = validate_entries(init, rows, documents)
    except (TypeError, KeyError) as exc:
        raise ValueError(f"Malformed frozen initialization: {exc}") from exc
    if set(entries) != ids:
        raise ValueError("Frozen initialization has unexpected episode IDs")
    for key, entry in entries.items():
        if len(entry["cases"]) != 5 or any(
                isinstance(c["score"], bool) or not math.isfinite(c["score"]) for c in entry["cases"]):
            raise ValueError(f"Expected five frozen cases with finite scores for {key}")
    return rows, _Environment(documents, entries, negative_weight)
