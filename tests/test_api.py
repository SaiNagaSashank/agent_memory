"""FastAPI endpoint tests for Studio, Live Events, Persistent Store, and Full Configurator."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from agent_memory.config import MemorySystemConfig
from agent_memory.memory_manager import CognitiveMemoryManager
from agent_memory.observability import ObservabilityManager
from app.server import create_app
from tests.test_memory_layers import _ScriptedLLMClient, make_fake_factory


def test_api_end_to_end_flows(tmp_path: Path, monkeypatch) -> None:
    cfg = MemorySystemConfig()
    cfg.storage.local_object_store_dir = str(tmp_path / "obj")
    cfg.storage.working_db_path = str(tmp_path / "working.db")
    cfg.storage.qdrant_base_dir = str(tmp_path / "qdrant")
    cfg.observability.mlflow_enabled = False

    scripted = _ScriptedLLMClient(cfg.resolved_chat_llm())
    monkeypatch.setattr("agent_memory.llm_client.UnifiedLLMClient.chat", lambda self, messages, **kw: scripted.chat(messages, **kw))
    factory, _stores = make_fake_factory(scripted)

    mgr = CognitiveMemoryManager(cfg, mem0_factory=factory)

    obs = ObservabilityManager(cfg.observability)
    app = create_app(
        config_path=tmp_path / "runtime_config.json",
        env_path=tmp_path / ".env",
        manager=mgr,
        observability=obs,
        auth_enabled=False,
    )
    client = TestClient(app)

    # Health & Config
    assert client.get("/api/health").status_code == 200
    cfg_resp = client.get("/api/config").json()
    assert cfg_resp["effective"]["total_context_tokens"] == 4096

    # Patch full-scale context length & working memory parameters
    patched = client.patch(
        "/api/config",
        json={
            "context_budget": {"total_context_tokens": 8192, "overflow_strategy": "proportional_trim"},
            "working": {"max_turns": 8, "max_tokens": 2000},
            "episodic": {"decay_half_life_hours": 24.0},
        },
    )
    assert patched.status_code == 200
    assert patched.json()["config"]["context_budget"]["total_context_tokens"] == 8192
    assert patched.json()["config"]["working"]["max_turns"] == 8

    # Chat + Ablation + Memories CRUD
    chat_res = client.post(
        "/api/chat",
        json={"message": "My primary database is MongoDB.", "user_id": "u1", "agent_id": "a1", "run_id": "r1"},
    )
    assert chat_res.status_code == 200
    assert "budget_report" in chat_res.json()
    job_id = chat_res.json()["writeback"]["job_id"]
    assert client.post("/api/writeback/flush").json()["idle"] is True
    assert client.get(f"/api/writeback/jobs/{job_id}").json()["status"] == "done"

    ablate = client.post(
        "/api/ablation",
        json={"message": "What database do I use?", "user_id": "u1", "agent_id": "a1", "run_id": "r1"},
    )
    assert ablate.status_code == 200
    assert "baseline" in ablate.json() and "ablated" in ablate.json()

    # Manual add + edit + delete + store explorer
    added = client.post(
        "/api/memories/add",
        json={"layer": "procedural", "content": "Always respond concisely", "user_id": "u1", "agent_id": "a1", "run_id": "r1"},
    )
    assert added.status_code == 200
    mem_id = added.json()["events"][0]["id"]
    assert client.patch(f"/api/memories/procedural/{mem_id}", json={"content": "Always include bullet points"}).status_code == 200

    overview = client.get("/api/storage/overview").json()
    assert overview["stats"]["object_count"] >= 1
    assert client.get("/api/events/history").json()["events"]
    assert client.delete(f"/api/memories/procedural/{mem_id}").status_code == 200
