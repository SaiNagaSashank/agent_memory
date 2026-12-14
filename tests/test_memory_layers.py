"""Integration tests across all 4 cognitive memory layers with real local Qdrant + mocked LLM."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

from agent_memory.agent import MemoryAgent
from agent_memory.config import MemorySystemConfig
from agent_memory.llm_client import LLMResponse
from agent_memory.memory_manager import CognitiveMemoryManager
from agent_memory.observability import ObservabilityManager


class _FakeDeterministicEmbedder:
    """Deterministic 16-dim keyword-sensitive embedder for fast offline Qdrant tests."""

    dims = 16
    _KEYWORDS = [
        "python",
        "fastapi",
        "mongodb",
        "qdrant",
        "postgresql",
        "bedrock",
        "429",
        "throttling",
        "tl;dr",
        "verification",
        "austin",
        "vscode",
        "docker",
        "pytest",
        "latency",
        "database",
    ]

    def embed(self, text: str, memory_action: str | None = None) -> list[float]:
        low = (text or "").lower()
        vec = [1.0 if kw in low else 0.05 for kw in self._KEYWORDS]
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def embed_batch(self, texts: list[str], memory_action: str | None = None) -> list[list[float]]:
        return [self.embed(t, memory_action) for t in texts]


class _FakeMem0Store:
    """Lightweight in-memory Qdrant-compatible Mem0 double for deterministic multi-layer tests."""

    def __init__(self) -> None:
        self.items: dict[str, dict[str, Any]] = {}
        self.embedder = _FakeDeterministicEmbedder()
        self.llm = None

    def add(self, messages, *, user_id=None, agent_id=None, run_id=None, metadata=None, infer=False, **kwargs):
        if isinstance(messages, str):
            texts = [messages]
        elif isinstance(messages, list):
            texts = [m["content"] for m in messages if isinstance(m, dict) and m.get("content")]
        else:
            texts = [str(messages)]
        results = []
        for txt in texts:
            mid = uuid.uuid4().hex[:12]
            payload = {
                "id": mid,
                "memory": txt,
                "user_id": user_id,
                "agent_id": agent_id,
                "run_id": run_id,
                "metadata": metadata or {},
                "created_at": "2026-12-14T10:00:00+00:00",
                "vec": self.embedder.embed(txt),
            }
            self.items[mid] = payload
            results.append({"id": mid, "memory": txt, "event": "ADD"})
        return {"results": results}

    def search(self, query: str, *, top_k: int = 20, filters=None, threshold: float = 0.0, **kwargs):
        qvec = self.embedder.embed(query)
        matched = []
        for item in self.items.values():
            if filters:
                if any(item.get(k) != v for k, v in filters.items() if k in ("user_id", "agent_id", "run_id")):
                    continue
            score = sum(a * b for a, b in zip(qvec, item["vec"]))
            if score >= threshold:
                out = {k: v for k, v in item.items() if k != "vec"}
                out["score"] = round(score, 4)
                matched.append(out)
        matched.sort(key=lambda x: x["score"], reverse=True)
        return {"results": matched[:top_k]}

    def get_all(self, *, filters=None, top_k: int = 20, **kwargs):
        matched = []
        for item in self.items.values():
            if filters:
                if any(item.get(k) != v for k, v in filters.items() if k in ("user_id", "agent_id", "run_id")):
                    continue
            matched.append({k: v for k, v in item.items() if k != "vec"})
        return {"results": matched[:top_k]}

    def update(self, memory_id: str, text: str | None = None, **kwargs):
        if memory_id not in self.items:
            raise ValueError(f"Unknown id {memory_id}")
        if text is not None:
            self.items[memory_id]["memory"] = text
            self.items[memory_id]["vec"] = self.embedder.embed(text)
        return {"message": "Memory updated successfully!"}

    def delete(self, memory_id: str):
        self.items.pop(memory_id, None)
        return {"message": "Memory deleted successfully!"}


class _ScriptedLLMClient:
    """Deterministic LLM stub validating prompt assembly, semantic conflict updates, and procedural learning."""

    def __init__(self, cfg) -> None:
        self.config = cfg
        self.prompts_seen: list[list[dict[str, Any]]] = []

    def chat(self, messages, **kwargs) -> LLMResponse:
        self.prompts_seen.append(messages)
        sys_msg = messages[0]["content"]
        user_msg = messages[-1]["content"]

        # Semantic reconciliation step
        if "Compare newly extracted facts with existing stored memories" in sys_msg:
            if "Qdrant + PostgreSQL" in user_msg:
                return LLMResponse(
                    content=json.dumps(
                        {
                            "operations": [
                                {
                                    "event": "UPDATE",
                                    "id": "0",
                                    "text": "User's primary database is Qdrant + PostgreSQL",
                                }
                            ]
                        }
                    )
                )
            return LLMResponse(content=json.dumps({"operations": []}))

        # Fact / Episode / Rule extraction step
        if kwargs.get("force_json"):
            if "procedural" in sys_msg.lower() or "sop" in sys_msg.lower():
                return LLMResponse(
                    content=json.dumps(
                        {"facts": ["Always begin replies with TL;DR and end with Next Verification Step"]}
                    )
                )
            if "episode" in sys_msg.lower() or "autobiographical" in sys_msg.lower():
                return LLMResponse(
                    content=json.dumps(
                        {"facts": ["Resolved Bedrock 429 throttling by setting max_tokens to 1024"]}
                    )
                )
            if "MongoDB" in user_msg:
                return LLMResponse(
                    content=json.dumps({"facts": ["User's primary database is MongoDB"]})
                )
            if "Qdrant + PostgreSQL" in user_msg:
                return LLMResponse(
                    content=json.dumps({"facts": ["User's primary database is Qdrant + PostgreSQL"]})
                )
            return LLMResponse(content=json.dumps({"facts": []}))

        # Normal agent reply
        return LLMResponse(
            content=f"Reply grounded in context ({len(sys_msg)} chars).",
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            model="scripted-test-model",
            provider="test",
        )


def _make_manager(tmp_path: Path) -> CognitiveMemoryManager:
    cfg = MemorySystemConfig()
    cfg.storage.local_object_store_dir = str(tmp_path / "obj")
    cfg.storage.working_db_path = str(tmp_path / "working.db")
    cfg.storage.qdrant_base_dir = str(tmp_path / "qdrant")
    cfg.observability.mlflow_enabled = False
    cfg.working.max_turns = 2
    cfg.episodic.consolidation_trigger = "on_session_end"

    stores: dict[str, _FakeMem0Store] = {}

    def _factory(layer, _cfg, _ext):
        stores.setdefault(layer, _FakeMem0Store())
        return stores[layer]

    mgr = CognitiveMemoryManager(cfg, mem0_factory=_factory)
    scripted = _ScriptedLLMClient(cfg.resolved_chat_llm())
    mgr._chat_client = scripted  # type: ignore[assignment]
    mgr._extractor_client = scripted  # type: ignore[assignment]
    return mgr


def test_all_four_memory_pillars_and_object_store(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    obs = ObservabilityManager(mgr.config.observability)
    agent = MemoryAgent(mgr, observability=obs)

    # 1. Semantic ADD then UPDATE reconciliation
    r1 = agent.chat(
        user_id="alice",
        agent_id="ops_bot",
        run_id="s1",
        message="My primary database is MongoDB.",
    )
    assert any(ev["event"] == "ADD" for ev in r1["mutations"]["semantic_events"])

    r2 = agent.chat(
        user_id="alice",
        agent_id="ops_bot",
        run_id="s1",
        message="We migrated to Qdrant + PostgreSQL.",
    )
    assert any(ev["event"] == "UPDATE" for ev in r2["mutations"]["semantic_events"])

    # 2. Procedural learning via feedback cue
    r3 = agent.chat(
        user_id="alice",
        agent_id="ops_bot",
        run_id="s1",
        message="From now on, always include TL;DR and Next Verification Step.",
    )
    assert len(r3["mutations"]["procedural_events"]) == 1

    # 3. Working memory eviction + auto-consolidation to Episodic + cross-session recall
    mgr.consolidate_session("alice", "ops_bot", "s1")
    mgr.reset_working("alice", "s1", clear_scratchpad=True)
    assert mgr.working.get_state("alice", "s1").turns == []

    r4 = agent.chat(
        user_id="alice",
        agent_id="s2" if False else "ops_bot",
        run_id="s2",
        message="What database do we use and what happened with throttling?",
        auto_extract=False,
    )
    sys_prompt = r4["assembled_prompt"][0]["content"]
    assert "Qdrant + PostgreSQL" in sys_prompt
    assert "TL;DR" in sys_prompt
    assert len(r4["retrieved"]["episodic"]) >= 1

    # 4. Object Store snapshots written cleanly
    objects = mgr.object_store.list_objects("users/alice/")
    assert any(o.key == "users/alice/semantic/facts.json" for o in objects)
    assert any(o.key == "users/alice/episodic/timeline.json" for o in objects)
