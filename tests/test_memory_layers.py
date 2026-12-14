"""Integration tests across all 4 cognitive memory layers with deterministic Mem0 + LLM doubles."""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from agent_memory.agent import MemoryAgent
from agent_memory.config import MemorySystemConfig
from agent_memory.llm_client import LLMResponse
from agent_memory.memory_manager import CognitiveMemoryManager
from agent_memory.observability import ObservabilityManager

MEM0_EXTRACT_MARKER = "FAKE_MEM0_ADDITIVE_EXTRACTION"


class _FakeDeterministicEmbedder:
    """Deterministic 16-dim keyword-sensitive embedder for fast offline tests."""

    dims = 16
    _KEYWORDS = [
        "python", "fastapi", "mongodb", "qdrant", "postgresql", "bedrock", "429", "throttling",
        "tl;dr", "verification", "austin", "vscode", "docker", "pytest", "latency", "database",
    ]

    def embed(self, text: str, memory_action: str | None = None) -> list[float]:
        low = (text or "").lower()
        vec = [1.0 if kw in low else 0.05 for kw in self._KEYWORDS]
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]


def _expired(item: dict[str, Any]) -> bool:
    exp = item.get("expiration_date")
    return bool(exp) and date.fromisoformat(exp) < datetime.now(timezone.utc).date()


class _FakeMem0Store:
    """In-memory double of `mem0.Memory` covering the API surface the manager uses.

    With ``infer=True`` it behaves like Mem0's additive pipeline: it asks the extractor
    LLM for ``{"memory": [{"text": ...}]}`` and stores each extracted text.
    """

    def __init__(self, layer: str = "", extractor: Any = None) -> None:
        self.layer = layer
        self.extractor = extractor
        self.items: dict[str, dict[str, Any]] = {}
        self.embedder = _FakeDeterministicEmbedder()
        self.llm = None
        self.custom_instructions = None

    def _extract(self, texts: list[str]) -> list[str]:
        if self.extractor is None:
            return texts
        resp = self.extractor.chat(
            [
                {"role": "system", "content": f"{MEM0_EXTRACT_MARKER}:{self.layer}"},
                {"role": "user", "content": "\n".join(texts)},
            ],
            force_json=True,
        )
        return [m["text"] for m in json.loads(resp.content).get("memory", []) if m.get("text")]

    def add(self, messages, *, user_id=None, agent_id=None, run_id=None, metadata=None, infer=True, **kwargs):
        if isinstance(messages, str):
            texts = [messages]
        elif isinstance(messages, list):
            texts = [m["content"] for m in messages if isinstance(m, dict) and m.get("content")]
        else:
            texts = [str(messages)]
        if infer:
            texts = self._extract(texts)
        results = []
        for txt in texts:
            mid = uuid.uuid4().hex[:12]
            self.items[mid] = {
                "id": mid,
                "memory": txt,
                "user_id": user_id,
                "agent_id": agent_id,
                "run_id": run_id,
                "metadata": dict(metadata or {}),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "vec": self.embedder.embed(txt),
            }
            results.append({"id": mid, "memory": txt, "event": "ADD"})
        return {"results": results}

    def _visible(self, filters, show_expired: bool):
        for item in self.items.values():
            if filters and any(item.get(k) != v for k, v in filters.items() if k in ("user_id", "agent_id", "run_id")):
                continue
            if not show_expired and _expired(item):
                continue
            yield item

    def search(self, query: str, *, top_k: int = 20, filters=None, threshold: float = 0.0, show_expired=False, **kwargs):
        qvec = self.embedder.embed(query)
        matched = []
        for item in self._visible(filters, show_expired):
            score = sum(a * b for a, b in zip(qvec, item["vec"]))
            if score >= threshold:
                out = {k: v for k, v in item.items() if k != "vec"}
                out["score"] = round(score, 4)
                matched.append(out)
        matched.sort(key=lambda x: x["score"], reverse=True)
        return {"results": matched[:top_k]}

    def get_all(self, *, filters=None, top_k: int = 20, show_expired=False, **kwargs):
        return {"results": [{k: v for k, v in i.items() if k != "vec"} for i in self._visible(filters, show_expired)][:top_k]}

    def get(self, memory_id: str):
        item = self.items.get(memory_id)
        return None if item is None else {k: v for k, v in item.items() if k != "vec"}

    def update(self, memory_id: str, text: str | None = None, metadata=None, expiration_date=None, **kwargs):
        if memory_id not in self.items:
            raise ValueError(f"Unknown id {memory_id}")
        item = self.items[memory_id]
        if text is not None:
            item["memory"] = text
            item["vec"] = self.embedder.embed(text)
        if metadata:
            item["metadata"].update(metadata)
        if expiration_date is not None:
            item["expiration_date"] = expiration_date
        return {"message": "Memory updated successfully!"}

    def delete(self, memory_id: str):
        self.items.pop(memory_id, None)
        return {"message": "Memory deleted successfully!"}


class _ScriptedLLMClient:
    """Deterministic LLM stub for Mem0 extraction, fact supersession, and chat replies."""

    def __init__(self, cfg) -> None:
        self.config = cfg
        self.prompts_seen: list[list[dict[str, Any]]] = []

    def usage_snapshot(self) -> dict[str, float]:
        return {"calls": len(self.prompts_seen), "prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 0.0}

    def chat(self, messages, **kwargs) -> LLMResponse:
        self.prompts_seen.append(messages)
        sys_msg = messages[0]["content"]
        user_msg = messages[-1]["content"]

        if sys_msg.startswith(MEM0_EXTRACT_MARKER):
            layer = sys_msg.split(":", 1)[1]
            facts: list[str] = []
            if layer == "procedural":
                facts = ["Always begin replies with TL;DR and end with Next Verification Step"]
            elif layer == "episodic":
                facts = ["Resolved Bedrock 429 throttling by setting max_tokens to 1024"]
            elif "MongoDB" in user_msg:
                facts = ["User's primary database is MongoDB"]
            elif "Qdrant + PostgreSQL" in user_msg:
                facts = ["User's primary database is Qdrant + PostgreSQL"]
            return LLMResponse(content=json.dumps({"memory": [{"id": str(i), "text": f} for i, f in enumerate(facts)]}))

        if "long-term fact memory" in sys_msg:
            data = json.loads(user_msg)
            old = next((e["id"] for e in data["EXISTING"] if "MongoDB" in e["text"]), None)
            new = next((n["id"] for n in data["NEW"] if "Qdrant" in n["text"]), None)
            ops = [{"existing_id": old, "new_id": new, "reason": "database changed"}] if old and new else []
            return LLMResponse(content=json.dumps({"superseded": ops}))

        return LLMResponse(
            content=f"Reply grounded in context ({len(sys_msg)} chars).",
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            model="scripted-test-model",
            provider="test",
        )


def make_fake_factory(scripted: _ScriptedLLMClient):
    stores: dict[str, _FakeMem0Store] = {}

    def _factory(layer, _cfg, _ext):
        stores.setdefault(layer, _FakeMem0Store(layer, extractor=scripted))
        return stores[layer]

    return _factory, stores


def _make_manager(tmp_path: Path, *, writeback_mode: str = "sync") -> CognitiveMemoryManager:
    cfg = MemorySystemConfig()
    cfg.storage.local_object_store_dir = str(tmp_path / "obj")
    cfg.storage.working_db_path = str(tmp_path / "working.db")
    cfg.storage.qdrant_base_dir = str(tmp_path / "qdrant")
    cfg.observability.mlflow_enabled = False
    cfg.working.max_turns = 2
    cfg.episodic.consolidation_trigger = "on_session_end"
    cfg.writeback.mode = writeback_mode  # type: ignore[assignment]

    scripted = _ScriptedLLMClient(cfg.resolved_chat_llm())
    factory, _stores = make_fake_factory(scripted)
    mgr = CognitiveMemoryManager(cfg, mem0_factory=factory)
    mgr._chat_client = scripted  # type: ignore[assignment]
    mgr._extractor_client = scripted  # type: ignore[assignment]
    return mgr


def test_all_four_memory_pillars_and_object_store(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    agent = MemoryAgent(mgr, observability=ObservabilityManager(mgr.config.observability))

    # 1. Semantic: native extraction ADD, then a contradicting fact SUPERSEDEs the old one.
    r1 = agent.chat(user_id="alice", agent_id="ops_bot", run_id="s1", message="My primary database is MongoDB.")
    assert any(ev["event"] == "ADD" for ev in r1["mutations"]["semantic_events"])

    r2 = agent.chat(user_id="alice", agent_id="ops_bot", run_id="s1", message="We migrated to Qdrant + PostgreSQL.")
    assert any(ev["event"] == "SUPERSEDE" and "MongoDB" in ev["memory"] for ev in r2["mutations"]["semantic_events"])

    # 2. Procedural learning via feedback cue
    r3 = agent.chat(
        user_id="alice",
        agent_id="ops_bot",
        run_id="s1",
        message="From now on, always include TL;DR and Next Verification Step.",
    )
    assert len(r3["mutations"]["procedural_events"]) == 1

    # 3. Consolidation to Episodic + cross-session recall after Working Memory wipe
    mgr.consolidate_session("alice", "ops_bot", "s1")
    mgr.reset_working("alice", "s1", clear_scratchpad=True)
    assert mgr.working.get_state("alice", "s1").turns == []

    r4 = agent.chat(
        user_id="alice",
        agent_id="ops_bot",
        run_id="s2",
        message="What database do we use and what happened with throttling?",
        auto_extract=False,
    )
    sys_prompt = r4["assembled_prompt"][0]["content"]
    assert "Qdrant + PostgreSQL" in sys_prompt
    assert "MongoDB" not in sys_prompt  # superseded fact is hidden from retrieval
    assert "TL;DR" in sys_prompt
    assert len(r4["retrieved"]["episodic"]) >= 1

    # Superseded fact is still listed for audit, flagged as such.
    listed = mgr.list_memories(user_id="alice", agent_id="ops_bot", run_id="s2")
    assert any(m["superseded"] and "MongoDB" in m["memory"] for m in listed["semantic"])

    # 4. Object Store snapshots written cleanly
    objects = mgr.object_store.list_objects("users/alice/")
    assert any(o.key == "users/alice/semantic/facts.json" for o in objects)
    assert any(o.key == "users/alice/episodic/timeline.json" for o in objects)
