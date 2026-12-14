"""Integration test exercising real Mem0 Memory.from_config + local Qdrant + FastEmbed."""

from __future__ import annotations

from pathlib import Path

from agent_memory.config import MemorySystemConfig
from agent_memory.memory_manager import CognitiveMemoryManager
from tests.test_memory_layers import _ScriptedLLMClient


def test_real_mem0_qdrant_fastembed_lifecycle(tmp_path: Path, monkeypatch) -> None:
    cfg = MemorySystemConfig()
    cfg.storage.local_object_store_dir = str(tmp_path / "obj")
    cfg.storage.working_db_path = str(tmp_path / "working.db")
    cfg.storage.qdrant_base_dir = str(tmp_path / "qdrant")
    cfg.observability.mlflow_enabled = False
    cfg.working.mirror_to_mem0_run_id = True

    scripted = _ScriptedLLMClient(cfg.resolved_chat_llm())
    monkeypatch.setattr(
        "agent_memory.llm_client.UnifiedLLMClient.chat",
        lambda self, messages, **kw: scripted.chat(messages, **kw),
    )

    mgr = CognitiveMemoryManager(cfg)
    try:
        # 1. Semantic add + search + update via real Mem0 + Qdrant + FastEmbed
        add_res = mgr.add_memory(
            "semantic",
            "User's primary database is MongoDB.",
            user_id="real_u1",
            agent_id="real_a1",
            run_id="real_r1",
            infer=False,
        )
        assert len(add_res) == 1
        sem_hits = mgr.search_semantic("What database does the user use?", user_id="real_u1")
        assert any("MongoDB" in h.get("memory", "") for h in sem_hits)

        # 2. Episodic add + recency-ranked search
        mgr.add_memory(
            "episodic",
            "Resolved Bedrock 429 throttling by reducing max_tokens to 1024.",
            user_id="real_u1",
            agent_id="real_a1",
            run_id="real_r1",
            infer=False,
        )
        ep_hits = mgr.search_episodic("throttling fix", user_id="real_u1")
        assert len(ep_hits) == 1
        assert "final_score" in ep_hits[0]

        # 3. Procedural rule add + hybrid retrieval
        mgr.add_memory(
            "procedural",
            "Always start responses with a TL;DR summary.",
            user_id="real_u1",
            agent_id="real_a1",
            run_id="real_r1",
            infer=False,
        )
        proc_hits = mgr.search_procedural("formatting", agent_id="real_a1")
        assert len(proc_hits) == 1

        # 4. Working turn write + Mem0 run_id mirror + snapshot
        muts = mgr.record_turn_and_extract(
            user_id="real_u1",
            agent_id="real_a1",
            run_id="real_r1",
            user_message="Remember my primary database is MongoDB.",
            assistant_message="Got it.",
            auto_extract=False,
        )
        assert muts is not None
        listed = mgr.list_memories(user_id="real_u1", agent_id="real_a1", run_id="real_r1")
        assert listed["working"]["turn_count"] == 2
        assert len(listed["semantic"]) >= 1
    finally:
        mgr._close_qdrant_stores()
