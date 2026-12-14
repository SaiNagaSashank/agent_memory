"""FastAPI server powering the 4-page Interactive Agent Memory Studio & SSE Event Stream."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

os.environ.setdefault("MEM0_TELEMETRY", "False")

from agent_memory.agent import MemoryAgent  # noqa: E402
from agent_memory.config import (  # noqa: E402
    LIST_PRESETS,
    MemorySystemConfig,
    build_preset,
    load_env_settings,
    load_or_create_runtime_config,
    sanitize_config_for_ui,
    save_runtime_config,
)
from agent_memory.event_bus import EventBus  # noqa: E402
from agent_memory.llm_client import (  # noqa: E402
    discover_ollama_models,
    discover_openai_models,
    probe_providers,
)
from agent_memory.memory_manager import CognitiveMemoryManager  # noqa: E402
from agent_memory.observability import ObservabilityManager  # noqa: E402
from agent_memory.scenarios import DEMO_SCENARIOS, list_scenarios_payload  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChatRequest(BaseModel):
    message: str
    user_id: str = "demo_engineer"
    agent_id: str = "memory_studio_agent"
    run_id: str = "session_1"
    enabled_layers: dict[str, bool] = Field(
        default_factory=lambda: {
            "working": True,
            "episodic": True,
            "semantic": True,
            "procedural": True,
        }
    )
    scratchpad_update: dict[str, Any] | None = None
    auto_extract: bool = True


class AblationRequest(BaseModel):
    message: str
    user_id: str = "demo_engineer"
    agent_id: str = "memory_studio_agent"
    run_id: str = "session_1"
    baseline_layers: dict[str, bool] = Field(
        default_factory=lambda: {
            "working": True,
            "episodic": True,
            "semantic": True,
            "procedural": True,
        }
    )
    ablated_layers: dict[str, bool] = Field(
        default_factory=lambda: {
            "working": True,
            "episodic": False,
            "semantic": False,
            "procedural": False,
        }
    )


class MemoryAddRequest(BaseModel):
    layer: str
    content: str
    user_id: str = "demo_engineer"
    agent_id: str = "memory_studio_agent"
    run_id: str = "session_1"
    metadata: dict[str, Any] = Field(default_factory=dict)
    infer: bool | None = None


class MemoryUpdateRequest(BaseModel):
    content: str


class IdentityRequest(BaseModel):
    user_id: str = "demo_engineer"
    agent_id: str = "memory_studio_agent"
    run_id: str = "session_1"
    clear_scratchpad: bool = True


class ScratchpadRequest(BaseModel):
    user_id: str = "demo_engineer"
    run_id: str = "session_1"
    goal: str | None = None
    updates: dict[str, Any] = Field(default_factory=dict)
    replace_scratchpad: bool = False


class ScenarioStepRequest(BaseModel):
    step_index: int
    enabled_layers: dict[str, bool] | None = None


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in patch.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def create_app(
    *,
    config_path: Path | str | None = None,
    env_path: Path | str | None = None,
    manager: CognitiveMemoryManager | None = None,
    observability: ObservabilityManager | None = None,
) -> FastAPI:
    """Application factory supporting both live serving and isolated test injection."""
    env_settings = load_env_settings(env_path)
    bus = manager.event_bus if manager is not None else EventBus()

    if manager is None:
        cfg = load_or_create_runtime_config(config_path=config_path, env_path=env_path)
        obs = observability or ObservabilityManager(cfg.observability)
        mem_manager = CognitiveMemoryManager(cfg, event_bus=bus, env_settings=env_settings)
    else:
        mem_manager = manager
        cfg = mem_manager.config
        obs = observability or ObservabilityManager(cfg.observability)

    agent = MemoryAgent(mem_manager, observability=obs, event_bus=bus)

    app = FastAPI(title="Agent Memory Studio", version="0.1.0")
    app.state.config_path = config_path
    app.state.env_settings = env_settings
    app.state.event_bus = bus
    app.state.observability = obs
    app.state.manager = mem_manager
    app.state.agent = agent

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        mgr: CognitiveMemoryManager = app.state.manager
        return {
            "status": "ok",
            "providers": probe_providers(mgr.config, app.state.env_settings),
            "storage": mgr.object_store.get_stats(),
            "mlflow": {
                "enabled": app.state.observability.enabled,
                "ui_url": mgr.config.observability.mlflow_ui_url,
                "experiment_id": app.state.observability.experiment_id,
            },
        }

    @app.get("/api/providers/models")
    def list_provider_models(
        provider: str = Query("ollama"),
        base_url: str = Query(""),
        api_key: str = Query(""),
    ) -> dict[str, Any]:
        env = app.state.env_settings
        if provider == "ollama":
            return discover_ollama_models(base_url or env["ollama_base_url"])
        if provider == "bedrock_mantle":
            return discover_openai_models(
                base_url or env["bedrock_base_url"],
                api_key or env["bedrock_api_key"],
            )
        return discover_openai_models(
            base_url or env["cloud_base_url"],
            api_key or env["cloud_api_key"],
        )

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        mgr: CognitiveMemoryManager = app.state.manager
        env = app.state.env_settings
        chat_cfg = mgr.config.resolved_chat_llm(env)
        ext_cfg = mgr.config.resolved_extractor_llm(env)
        return {
            "config": sanitize_config_for_ui(mgr.config, env),
            "presets": LIST_PRESETS,
            "effective": {
                "chat_provider": chat_cfg.provider,
                "chat_model": chat_cfg.model_id,
                "extractor_provider": ext_cfg.provider,
                "extractor_model": ext_cfg.model_id,
                "total_context_tokens": mgr.config.context_budget.total_context_tokens,
            },
        }

    @app.patch("/api/config")
    def patch_config(patch: dict[str, Any]) -> dict[str, Any]:
        mgr: CognitiveMemoryManager = app.state.manager
        current_raw = mgr.config.model_dump()
        merged = _deep_merge(current_raw, patch)
        # Preserve existing explicit key if UI passed blank password field
        for section in ("llm", "extractor_llm"):
            if section in patch and not patch[section].get("api_key"):
                merged[section]["api_key"] = current_raw[section].get("api_key", "")
        new_cfg = MemorySystemConfig.model_validate(merged)
        mgr.apply_config(new_cfg)
        app.state.observability.configure(new_cfg.observability)
        save_runtime_config(new_cfg, app.state.config_path)
        return get_config()

    @app.post("/api/config/preset/{preset_name}")
    def apply_preset(preset_name: str) -> dict[str, Any]:
        if preset_name not in LIST_PRESETS:
            raise HTTPException(status_code=404, detail=f"Unknown preset: {preset_name}")
        new_cfg = build_preset(preset_name, app.state.env_settings)
        app.state.manager.apply_config(new_cfg)
        app.state.observability.configure(new_cfg.observability)
        save_runtime_config(new_cfg, app.state.config_path)
        return get_config()

    @app.post("/api/config/reset")
    def reset_config() -> dict[str, Any]:
        new_cfg = build_preset("local_08b_balanced", app.state.env_settings)
        app.state.manager.apply_config(new_cfg)
        app.state.observability.configure(new_cfg.observability)
        save_runtime_config(new_cfg, app.state.config_path)
        return get_config()

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> dict[str, Any]:
        try:
            return app.state.agent.chat(
                user_id=req.user_id,
                agent_id=req.agent_id,
                run_id=req.run_id,
                message=req.message,
                enabled_layers=req.enabled_layers,
                scratchpad_update=req.scratchpad_update,
                auto_extract=req.auto_extract,
                mutate_memory=True,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/ablation")
    def ablation(req: AblationRequest) -> dict[str, Any]:
        try:
            baseline = app.state.agent.chat(
                user_id=req.user_id,
                agent_id=req.agent_id,
                run_id=req.run_id,
                message=req.message,
                enabled_layers=req.baseline_layers,
                auto_extract=False,
                mutate_memory=False,
            )
            ablated = app.state.agent.chat(
                user_id=req.user_id,
                agent_id=req.agent_id,
                run_id=req.run_id,
                message=req.message,
                enabled_layers=req.ablated_layers,
                auto_extract=False,
                mutate_memory=False,
            )
            return {"baseline": baseline, "ablated": ablated}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/memories")
    def get_memories(
        user_id: str = Query("demo_engineer"),
        agent_id: str = Query("memory_studio_agent"),
        run_id: str = Query("session_1"),
    ) -> dict[str, Any]:
        return app.state.manager.list_memories(user_id=user_id, agent_id=agent_id, run_id=run_id)

    @app.post("/api/memories/add")
    def add_memory(req: MemoryAddRequest) -> dict[str, Any]:
        events = app.state.manager.add_memory(
            req.layer,
            req.content,
            user_id=req.user_id,
            agent_id=req.agent_id,
            run_id=req.run_id,
            metadata=req.metadata,
            infer=req.infer,
        )
        return {"events": events}

    @app.patch("/api/memories/{layer}/{memory_id}")
    def update_memory(layer: str, memory_id: str, req: MemoryUpdateRequest) -> dict[str, Any]:
        return app.state.manager.update_memory(layer, memory_id, req.content)

    @app.delete("/api/memories/{layer}/{memory_id}")
    def delete_memory(layer: str, memory_id: str) -> dict[str, Any]:
        ok = app.state.manager.delete_memory(layer, memory_id)
        return {"deleted": ok}

    @app.post("/api/working/scratchpad")
    def update_scratchpad(req: ScratchpadRequest) -> dict[str, Any]:
        state = app.state.manager.working.update_scratchpad(
            req.user_id,
            req.run_id,
            updates=req.updates,
            goal=req.goal,
            replace_scratchpad=req.replace_scratchpad,
        )
        app.state.event_bus.emit(
            "scratchpad_updated",
            "working",
            f"Updated scratchpad for {req.user_id}/{req.run_id}",
            user_id=req.user_id,
            run_id=req.run_id,
            payload={"goal": state.goal, "scratchpad": state.scratchpad},
        )
        return state.to_dict()

    @app.post("/api/working/consolidate")
    def consolidate_working(req: IdentityRequest) -> dict[str, Any]:
        return app.state.manager.consolidate_session(req.user_id, req.agent_id, req.run_id)

    @app.post("/api/working/reset")
    def reset_working(req: IdentityRequest) -> dict[str, Any]:
        app.state.manager.reset_working(
            req.user_id,
            req.run_id,
            clear_scratchpad=req.clear_scratchpad,
        )
        return {"status": "reset", "user_id": req.user_id, "run_id": req.run_id}

    @app.get("/api/events/history")
    def events_history(limit: int = Query(120), stage: str | None = Query(None)) -> dict[str, Any]:
        return {"events": app.state.event_bus.history(limit=limit, stage=stage)}

    @app.get("/api/events/stream")
    async def events_stream() -> StreamingResponse:
        async def _generator():
            sub = app.state.event_bus.subscribe()
            try:
                while True:
                    try:
                        event = await asyncio.wait_for(sub.__anext__(), timeout=15.0)
                        yield f"data: {json.dumps(event.model_dump())}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            except (StopAsyncIteration, asyncio.CancelledError):
                return

        return StreamingResponse(_generator(), media_type="text/event-stream")

    @app.get("/api/storage/overview")
    def storage_overview(prefix: str = Query("")) -> dict[str, Any]:
        store = app.state.manager.object_store
        objs = [
            {
                "key": o.key,
                "size_bytes": o.size_bytes,
                "updated_at": o.updated_at,
                "etag": o.etag,
                "backend": o.backend,
            }
            for o in store.list_objects(prefix)
        ]
        return {"stats": store.get_stats(), "objects": objs}

    @app.get("/api/storage/object")
    def storage_get_object(key: str = Query(...)) -> Any:
        store = app.state.manager.object_store
        if key.endswith(".jsonl"):
            return {"key": key, "records": store.read_jsonl(key, limit=200)}
        data = store.get_json(key)
        if data is None:
            raise HTTPException(status_code=404, detail=f"Object not found: {key}")
        return data

    @app.post("/api/storage/snapshot")
    def storage_snapshot(req: IdentityRequest) -> dict[str, Any]:
        written = app.state.manager.sync_snapshots(req.user_id, req.agent_id, req.run_id)
        return {"snapshots": written}

    @app.get("/api/scenarios")
    def get_scenarios() -> dict[str, Any]:
        return {"scenarios": list_scenarios_payload()}

    @app.post("/api/scenarios/{scenario_id}/step")
    def run_scenario_step(scenario_id: str, req: ScenarioStepRequest) -> dict[str, Any]:
        sc = DEMO_SCENARIOS.get(scenario_id)
        if sc is None:
            raise HTTPException(status_code=404, detail=f"Unknown scenario: {scenario_id}")
        if req.step_index < 0 or req.step_index >= len(sc.steps):
            raise HTTPException(status_code=400, detail="Invalid step_index")
        step = sc.steps[req.step_index]
        run_id = step.session_id or "scenario_session"

        if step.action == "chat":
            res = app.state.agent.chat(
                user_id=sc.user_id,
                agent_id=sc.agent_id,
                run_id=run_id,
                message=step.prompt,
                enabled_layers=req.enabled_layers,
                scratchpad_update=step.scratchpad_update or None,
                auto_extract=True,
                mutate_memory=True,
            )
            return {"action": "chat", "result": res}
        if step.action == "consolidate":
            res = app.state.manager.consolidate_session(sc.user_id, sc.agent_id, run_id)
            return {"action": "consolidate", "result": res}
        if step.action == "reset_working":
            app.state.manager.reset_working(sc.user_id, run_id, clear_scratchpad=True)
            return {"action": "reset_working", "result": {"status": "cleared"}}
        raise HTTPException(status_code=400, detail=f"Unsupported scenario action: {step.action}")

    return app


app = None if os.environ.get("AGENT_MEMORY_SKIP_DEFAULT_APP") == "1" else create_app()
