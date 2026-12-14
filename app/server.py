"""FastAPI server powering the Agent Memory Studio, its REST API, and the SSE event stream."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from urllib.parse import quote

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

os.environ.setdefault("MEM0_TELEMETRY", "False")

from agent_memory.agent import MemoryAgent  # noqa: E402
from agent_memory.auth import AUTH_DISABLED_PRINCIPAL, ApiKeyRegistry, Principal  # noqa: E402
from agent_memory.config import (  # noqa: E402
    LIST_PRESETS,
    MemorySystemConfig,
    apply_infra_env,
    build_preset,
    env_flag,
    load_env_settings,
    load_or_create_runtime_config,
    sanitize_config_for_ui,
    save_runtime_config,
)
from agent_memory.event_bus import EventBus  # noqa: E402
from agent_memory.files import ALLOWED_EXTS, CONTENT_TYPES, FileError, FileExists, FileNotFound  # noqa: E402
from agent_memory.llm_client import (  # noqa: E402
    discover_ollama_models,
    discover_openai_models,
    probe_providers,
)
from agent_memory.memory_manager import LONG_TERM_LAYERS, CognitiveMemoryManager  # noqa: E402
from agent_memory.observability import ObservabilityManager  # noqa: E402
from agent_memory.scenarios import DEMO_SCENARIOS, list_scenarios_payload  # noqa: E402
from agent_memory.writeback import WritebackBackpressureError  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
ALL_LAYERS_ON = {"working": True, "episodic": True, "semantic": True, "procedural": True}


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    user_id: str = "demo_engineer"
    agent_id: str = "memory_studio_agent"
    run_id: str = "session_1"
    enabled_layers: dict[str, bool] = Field(default_factory=lambda: dict(ALL_LAYERS_ON))
    scratchpad_update: dict[str, Any] | None = None
    auto_extract: bool = True
    use_tools: bool | None = None  # None = use config.tools.files_enabled


class AblationRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    user_id: str = "demo_engineer"
    agent_id: str = "memory_studio_agent"
    run_id: str = "session_1"
    baseline_layers: dict[str, bool] = Field(default_factory=lambda: dict(ALL_LAYERS_ON))
    ablated_layers: dict[str, bool] = Field(
        default_factory=lambda: {"working": True, "episodic": False, "semantic": False, "procedural": False}
    )


class MemoryAddRequest(BaseModel):
    layer: str
    content: str = Field(min_length=1, max_length=20000)
    user_id: str = "demo_engineer"
    agent_id: str = "memory_studio_agent"
    run_id: str = "session_1"
    metadata: dict[str, Any] = Field(default_factory=dict)
    infer: bool | None = None


class MemoryUpdateRequest(BaseModel):
    content: str = Field(min_length=1, max_length=20000)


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


class FileCreateRequest(BaseModel):
    user_id: str = "demo_engineer"
    name: str = Field(min_length=1, max_length=600)
    content: str = Field(max_length=2_000_000)
    overwrite: bool = False


class FileRestoreRequest(BaseModel):
    user_id: str = "demo_engineer"
    trash_name: str = Field(min_length=1, max_length=800)
    overwrite: bool = False


class ModelDiscoveryRequest(BaseModel):
    provider: str = "ollama"
    base_url: str = ""
    api_key: str = ""


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in patch.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _extract_api_key(request: Request) -> str | None:
    key = request.headers.get("x-api-key")
    if key:
        return key.strip()
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


def create_app(
    *,
    config_path: Path | str | None = None,
    env_path: Path | str | None = None,
    manager: CognitiveMemoryManager | None = None,
    observability: ObservabilityManager | None = None,
    auth_enabled: bool | None = None,
    api_keys_path: Path | str | None = None,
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
    auth_on = env_flag(env_settings["auth_enabled"]) if auth_enabled is None else auth_enabled
    registry = ApiKeyRegistry(api_keys_path or env_settings["api_keys_file"])

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Build Mem0 stores (embedder + BM25 model load) before the first chat instead of during it.
        asyncio.get_running_loop().run_in_executor(None, mem_manager.warm_up)
        yield
        # Drain queued Mem0 extraction and flush buffered audit-log segments to the object store.
        await asyncio.to_thread(mem_manager.close)

    app = FastAPI(title="Agent Memory Studio", version="0.2.0", lifespan=lifespan)
    app.state.config_path = config_path
    app.state.env_settings = env_settings
    app.state.event_bus = bus
    app.state.observability = obs
    app.state.manager = mem_manager
    app.state.agent = agent
    app.state.auth_enabled = auth_on
    app.state.api_keys = registry

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.exception_handler(WritebackBackpressureError)
    async def _backpressure(_request: Request, exc: WritebackBackpressureError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)}, headers={"Retry-After": "5"})

    # ---------------- auth helpers ----------------

    def principal(request: Request) -> Principal:
        if not app.state.auth_enabled:
            return AUTH_DISABLED_PRINCIPAL
        p = registry.verify(_extract_api_key(request))
        if p is None:
            if not registry.has_keys():
                detail = "No API keys configured. Run: python scripts/create_api_key.py --admin"
            else:
                detail = "Missing or invalid API key (send X-API-Key or Authorization: Bearer)."
            raise HTTPException(status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"})
        return p

    def admin(p: Principal = Depends(principal)) -> Principal:
        if not p.is_admin:
            raise HTTPException(status_code=403, detail="Admin API key required.")
        return p

    def authorize(p: Principal, *, user_id: str | None = None, agent_id: str | None = None) -> None:
        if user_id is not None and not p.can_user(user_id):
            raise HTTPException(status_code=403, detail=f"API key is not allowed to access user_id={user_id!r}.")
        if agent_id is not None and not p.can_agent(agent_id):
            raise HTTPException(status_code=403, detail=f"API key is not allowed to access agent_id={agent_id!r}.")

    def mgr() -> CognitiveMemoryManager:
        return app.state.manager

    # ---------------- public ----------------

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        """Unauthenticated liveness probe. Reveals no data."""
        return {
            "status": "ok",
            "auth_required": app.state.auth_enabled,
            "keys_configured": registry.has_keys() if app.state.auth_enabled else None,
        }

    # ---------------- identity & status ----------------

    @app.get("/api/whoami")
    def whoami(p: Principal = Depends(principal)) -> dict[str, Any]:
        return {"principal": p.to_public(), "auth_enabled": app.state.auth_enabled}

    @app.get("/api/status")
    def status(p: Principal = Depends(principal)) -> dict[str, Any]:
        m = mgr()
        return {
            "status": "ok",
            "providers": probe_providers(m.config, app.state.env_settings),
            "storage": m.object_store.get_stats(),
            "vector_store": m.vector_store_status(),
            "working_store": m.working_store_status(),
            "writeback": {"mode": m.config.writeback.mode, "pending": m.writeback.pending_count()},
            "mlflow": {
                "enabled": app.state.observability.enabled,
                "ui_url": m.config.observability.mlflow_ui_url,
                "experiment_id": app.state.observability.experiment_id,
            },
            "principal": p.to_public(),
        }

    # ---------------- configuration (admin writes) ----------------

    @app.post("/api/providers/models")
    def list_provider_models(req: ModelDiscoveryRequest, _p: Principal = Depends(admin)) -> dict[str, Any]:
        env = app.state.env_settings
        if req.provider == "ollama":
            return discover_ollama_models(req.base_url or env["ollama_base_url"])
        if req.provider == "bedrock_mantle":
            return discover_openai_models(req.base_url or env["bedrock_base_url"], req.api_key or env["bedrock_api_key"])
        return discover_openai_models(req.base_url or env["cloud_base_url"], req.api_key or env["cloud_api_key"])

    @app.get("/api/config")
    def get_config(_p: Principal = Depends(principal)) -> dict[str, Any]:
        m = mgr()
        env = app.state.env_settings
        chat_cfg = m.config.resolved_chat_llm(env)
        ext_cfg = m.config.resolved_extractor_llm(env)
        return {
            "config": sanitize_config_for_ui(m.config, env),
            "presets": LIST_PRESETS,
            "effective": {
                "chat_provider": chat_cfg.provider,
                "chat_model": chat_cfg.model_id,
                "extractor_provider": ext_cfg.provider,
                "extractor_model": ext_cfg.model_id,
                "extractor_num_ctx": ext_cfg.num_ctx,
                "total_context_tokens": m.config.context_budget.total_context_tokens,
                "writeback_mode": m.config.writeback.mode,
            },
        }

    def _apply_and_save(new_cfg: MemorySystemConfig, p: Principal) -> dict[str, Any]:
        apply_infra_env(new_cfg, app.state.env_settings)
        mgr().apply_config(new_cfg)
        app.state.observability.configure(new_cfg.observability)
        save_runtime_config(new_cfg, app.state.config_path)
        return get_config(p)

    @app.patch("/api/config")
    def patch_config(patch: dict[str, Any], p: Principal = Depends(admin)) -> dict[str, Any]:
        current_raw = mgr().config.model_dump()
        # Storage/vector endpoints and paths come from env (docker compose), not the UI.
        if isinstance(patch.get("storage"), dict):
            patch["storage"] = {k: v for k, v in patch["storage"].items() if k == "auto_snapshot_on_write"}
        merged = _deep_merge(current_raw, patch)
        for section in ("llm", "extractor_llm"):
            if section in patch and not patch[section].get("api_key"):
                merged[section]["api_key"] = current_raw[section].get("api_key", "")
        try:
            new_cfg = MemorySystemConfig.model_validate(merged)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _apply_and_save(new_cfg, p)

    @app.post("/api/config/preset/{preset_name}")
    def apply_preset(preset_name: str, p: Principal = Depends(admin)) -> dict[str, Any]:
        if preset_name not in LIST_PRESETS:
            raise HTTPException(status_code=404, detail=f"Unknown preset: {preset_name}")
        return _apply_and_save(build_preset(preset_name, app.state.env_settings), p)

    @app.post("/api/config/reset")
    def reset_config(p: Principal = Depends(admin)) -> dict[str, Any]:
        return _apply_and_save(build_preset("local_08b_balanced", app.state.env_settings), p)

    # ---------------- chat ----------------

    @app.post("/api/chat")
    def chat(req: ChatRequest, p: Principal = Depends(principal)) -> dict[str, Any]:
        authorize(p, user_id=req.user_id, agent_id=req.agent_id)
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
                use_tools=req.use_tools,
            )
        except (HTTPException, WritebackBackpressureError):
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.post("/api/ablation")
    def ablation(req: AblationRequest, p: Principal = Depends(principal)) -> dict[str, Any]:
        authorize(p, user_id=req.user_id, agent_id=req.agent_id)
        try:
            runs = {}
            for name, layers in (("baseline", req.baseline_layers), ("ablated", req.ablated_layers)):
                runs[name] = app.state.agent.chat(
                    user_id=req.user_id,
                    agent_id=req.agent_id,
                    run_id=req.run_id,
                    message=req.message,
                    enabled_layers=layers,
                    auto_extract=False,
                    mutate_memory=False,
                )
            return runs
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}") from exc

    # ---------------- memories ----------------

    @app.get("/api/memories")
    def get_memories(
        user_id: str = Query("demo_engineer"),
        agent_id: str = Query("memory_studio_agent"),
        run_id: str = Query("session_1"),
        p: Principal = Depends(principal),
    ) -> dict[str, Any]:
        authorize(p, user_id=user_id, agent_id=agent_id)
        return mgr().list_memories(user_id=user_id, agent_id=agent_id, run_id=run_id)

    @app.post("/api/memories/add")
    def add_memory(req: MemoryAddRequest, p: Principal = Depends(principal)) -> dict[str, Any]:
        authorize(p, user_id=req.user_id, agent_id=req.agent_id)
        if req.layer not in LONG_TERM_LAYERS:
            raise HTTPException(status_code=400, detail=f"layer must be one of {LONG_TERM_LAYERS}")
        events = mgr().add_memory(
            req.layer,
            req.content,
            user_id=req.user_id,
            agent_id=req.agent_id,
            run_id=req.run_id,
            metadata=req.metadata,
            infer=req.infer,
        )
        return {"events": events}

    def _owned_memory(layer: str, memory_id: str, p: Principal) -> dict[str, Any]:
        if layer not in LONG_TERM_LAYERS:
            raise HTTPException(status_code=400, detail=f"layer must be one of {LONG_TERM_LAYERS}")
        try:
            item = mgr().get_memory(layer, memory_id)
        except Exception:
            item = None
        if not item:
            raise HTTPException(status_code=404, detail="Memory not found.")
        owner_user, owner_agent = item.get("user_id"), item.get("agent_id")
        allowed = p.is_admin or (owner_user and p.can_user(owner_user)) or (
            not owner_user and owner_agent and p.can_agent(owner_agent)
        )
        if not allowed:
            # 404 rather than 403 so keys can't probe for other tenants' memory ids.
            raise HTTPException(status_code=404, detail="Memory not found.")
        return item

    @app.patch("/api/memories/{layer}/{memory_id}")
    def update_memory(layer: str, memory_id: str, req: MemoryUpdateRequest, p: Principal = Depends(principal)) -> dict[str, Any]:
        _owned_memory(layer, memory_id, p)
        return mgr().update_memory(layer, memory_id, req.content)

    @app.delete("/api/memories/{layer}/{memory_id}")
    def delete_memory(layer: str, memory_id: str, p: Principal = Depends(principal)) -> dict[str, Any]:
        _owned_memory(layer, memory_id, p)
        return {"deleted": mgr().delete_memory(layer, memory_id)}

    # ---------------- working memory ----------------

    @app.post("/api/working/scratchpad")
    def update_scratchpad(req: ScratchpadRequest, p: Principal = Depends(principal)) -> dict[str, Any]:
        authorize(p, user_id=req.user_id)
        state = mgr().working.update_scratchpad(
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
    def consolidate_working(req: IdentityRequest, p: Principal = Depends(principal)) -> dict[str, Any]:
        authorize(p, user_id=req.user_id, agent_id=req.agent_id)
        try:
            return mgr().consolidate_session_ordered(req.user_id, req.agent_id, req.run_id)
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.delete("/api/users/{user_id}")
    def delete_user(user_id: str, agent_id: str | None = Query(None), p: Principal = Depends(principal)) -> dict[str, Any]:
        """Erase a user's memory in every layer and the object store (right-to-be-forgotten)."""
        authorize(p, user_id=user_id, agent_id=agent_id)
        mgr().writeback.wait_idle(timeout=120)  # don't let a queued job re-create data after deletion
        return {"deleted": True, "user_id": user_id, **mgr().delete_user_data(user_id, agent_id)}

    @app.post("/api/working/reset")
    def reset_working(req: IdentityRequest, p: Principal = Depends(principal)) -> dict[str, Any]:
        authorize(p, user_id=req.user_id)
        mgr().reset_working(req.user_id, req.run_id, clear_scratchpad=req.clear_scratchpad)
        return {"status": "reset", "user_id": req.user_id, "run_id": req.run_id}

    # ---------------- user files (object store) ----------------

    def _file_call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except FileNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileExists as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except FileError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/files")
    def list_files(user_id: str = Query(...), folder: str = Query(""), p: Principal = Depends(principal)) -> dict[str, Any]:
        authorize(p, user_id=user_id)
        files = _file_call(mgr().files.list, user_id, folder)
        return {
            "user_id": user_id,
            "files": [f.to_dict() for f in files],
            "trash": _file_call(mgr().files.list_trash, user_id),
            "max_upload_mb": mgr().config.tools.max_upload_mb,
            "allowed_extensions": sorted(ALLOWED_EXTS),
        }

    @app.post("/api/files/upload")
    async def upload_file(
        file: UploadFile = File(...),
        user_id: str = Form(...),
        name: str = Form(""),
        overwrite: bool = Form(False),
        p: Principal = Depends(principal),
    ) -> dict[str, Any]:
        authorize(p, user_id=user_id)
        limit = mgr().files.max_upload_bytes
        data = await file.read(limit + 1)  # read at most limit+1 bytes so huge uploads are rejected early
        await file.close()
        if len(data) > limit:
            raise HTTPException(status_code=413, detail=f"File exceeds the {limit // (1024 * 1024)} MB limit.")
        target = name.strip() or (file.filename or "")
        info = await asyncio.to_thread(_file_call, mgr().files.save, user_id, target, data,
                                       overwrite=overwrite, source="upload")
        return {"file": info.to_dict()}

    @app.post("/api/files/create")
    def create_file(req: FileCreateRequest, p: Principal = Depends(principal)) -> dict[str, Any]:
        authorize(p, user_id=req.user_id)
        info = _file_call(mgr().files.create_document, req.user_id, req.name, req.content,
                          overwrite=req.overwrite, source="manual")
        return {"file": info.to_dict()}

    @app.get("/api/files/download")
    def download_file(user_id: str = Query(...), name: str = Query(...), p: Principal = Depends(principal)) -> Response:
        authorize(p, user_id=user_id)
        clean, data = _file_call(mgr().files.read_bytes, user_id, name)
        filename = clean.rsplit("/", 1)[-1]
        return Response(
            content=data,
            media_type=CONTENT_TYPES.get("." + filename.rsplit(".", 1)[-1].lower(), "application/octet-stream"),
            headers={
                # Always download, never render: stored files are untrusted content.
                "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}",
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": "sandbox",
                "Cache-Control": "private, no-store",
            },
        )

    @app.get("/api/files/text")
    def read_file_text(
        user_id: str = Query(...),
        name: str = Query(...),
        offset: int = Query(0, ge=0),
        max_chars: int = Query(20000, ge=100, le=200000),
        p: Principal = Depends(principal),
    ) -> dict[str, Any]:
        authorize(p, user_id=user_id)
        return _file_call(mgr().files.read_text, user_id, name, offset=offset, max_chars=max_chars)

    @app.delete("/api/files")
    def delete_file(user_id: str = Query(...), name: str = Query(...), p: Principal = Depends(principal)) -> dict[str, Any]:
        authorize(p, user_id=user_id)
        return _file_call(mgr().files.delete, user_id, name, source="user")

    @app.post("/api/files/restore")
    def restore_file(req: FileRestoreRequest, p: Principal = Depends(principal)) -> dict[str, Any]:
        authorize(p, user_id=req.user_id)
        info = _file_call(mgr().files.restore, req.user_id, req.trash_name, overwrite=req.overwrite)
        return {"file": info.to_dict()}

    @app.delete("/api/files/trash")
    def purge_file(user_id: str = Query(...), trash_name: str = Query(...), p: Principal = Depends(principal)) -> dict[str, Any]:
        authorize(p, user_id=user_id)
        return {"purged": _file_call(mgr().files.purge, user_id, trash_name)}

    # ---------------- background writeback ----------------

    def _visible_job(job: Any, p: Principal) -> bool:
        return p.is_admin or (job.user_id and p.can_user(job.user_id)) or (job.agent_id and p.can_agent(job.agent_id))

    @app.get("/api/writeback/jobs")
    def list_writeback_jobs(limit: int = Query(50, ge=1, le=300), p: Principal = Depends(principal)) -> dict[str, Any]:
        q = mgr().writeback
        jobs = [j.to_dict(include_result=False) for j in q.list_jobs(limit) if _visible_job(j, p)]
        return {"pending": q.pending_count(), "mode": mgr().config.writeback.mode, "jobs": jobs}

    @app.get("/api/writeback/jobs/{job_id}")
    def get_writeback_job(job_id: str, p: Principal = Depends(principal)) -> dict[str, Any]:
        job = mgr().writeback.get(job_id)
        if job is None or not _visible_job(job, p):
            raise HTTPException(status_code=404, detail="Job not found.")
        return job.to_dict()

    @app.post("/api/writeback/flush")
    def flush_writeback(timeout: float = Query(120, ge=1, le=600), _p: Principal = Depends(principal)) -> dict[str, Any]:
        idle = mgr().writeback.wait_idle(timeout)
        return {"idle": idle, "pending": mgr().writeback.pending_count()}

    # ---------------- events ----------------

    @app.get("/api/events/history")
    def events_history(
        limit: int = Query(120, ge=1, le=400),
        stage: str | None = Query(None),
        p: Principal = Depends(principal),
    ) -> dict[str, Any]:
        events = [e for e in app.state.event_bus.history(limit=400, stage=stage) if p.can_see_event(e)]
        return {"events": events[-limit:]}

    @app.get("/api/events/stream")
    async def events_stream(p: Principal = Depends(principal)) -> StreamingResponse:
        bus: EventBus = app.state.event_bus
        queue = bus.add_subscriber()

        async def _generator():
            try:
                yield ": connected\n\n"
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    data = event.model_dump()
                    if p.can_see_event(data):
                        yield f"data: {json.dumps(data, default=str)}\n\n"
            except asyncio.CancelledError:
                return
            finally:
                bus.remove_subscriber(queue)

        return StreamingResponse(
            _generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ---------------- object store ----------------

    @app.get("/api/storage/overview")
    def storage_overview(prefix: str = Query(""), p: Principal = Depends(principal)) -> dict[str, Any]:
        store = mgr().object_store
        try:
            listed = store.list_objects(prefix)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Object store unavailable: {exc}") from exc
        objs = [
            {"key": o.key, "size_bytes": o.size_bytes, "updated_at": o.updated_at, "etag": o.etag, "backend": o.backend}
            for o in listed
            if p.can_see_object_key(o.key)
        ]
        stats = store.get_stats() if p.is_admin else {
            "backend": store.backend_name,
            "label": getattr(store, "label", store.backend_name),
            "object_count": len(objs),
            "total_bytes": sum(o["size_bytes"] for o in objs),
        }
        return {"stats": stats, "objects": objs}

    @app.get("/api/storage/object")
    def storage_get_object(key: str = Query(..., min_length=1), p: Principal = Depends(principal)) -> Any:
        if not p.can_see_object_key(key):
            raise HTTPException(status_code=404, detail=f"Object not found: {key}")
        store = mgr().object_store
        if key.endswith(".jsonl"):
            return {"key": key, "records": store.read_jsonl(key, limit=200)}
        if not key.endswith(".json"):
            # Binary/user files are served by /api/files/download with safe headers.
            return {"key": key, "binary": True, "note": "Not a JSON object. Download it from the Files tab."}
        try:
            data = store.get_json(key)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if data is None:
            raise HTTPException(status_code=404, detail=f"Object not found: {key}")
        return data

    @app.post("/api/storage/snapshot")
    def storage_snapshot(req: IdentityRequest, p: Principal = Depends(principal)) -> dict[str, Any]:
        authorize(p, user_id=req.user_id, agent_id=req.agent_id)
        return {"snapshots": mgr().sync_snapshots(req.user_id, req.agent_id, req.run_id)}

    # ---------------- scenarios ----------------

    @app.get("/api/scenarios")
    def get_scenarios(_p: Principal = Depends(principal)) -> dict[str, Any]:
        return {"scenarios": list_scenarios_payload()}

    @app.post("/api/scenarios/{scenario_id}/step")
    def run_scenario_step(scenario_id: str, req: ScenarioStepRequest, p: Principal = Depends(principal)) -> dict[str, Any]:
        sc = DEMO_SCENARIOS.get(scenario_id)
        if sc is None:
            raise HTTPException(status_code=404, detail=f"Unknown scenario: {scenario_id}")
        authorize(p, user_id=sc.user_id, agent_id=sc.agent_id)
        if req.step_index < 0 or req.step_index >= len(sc.steps):
            raise HTTPException(status_code=400, detail="Invalid step_index")
        step = sc.steps[req.step_index]
        run_id = step.session_id or "scenario_session"
        m = mgr()
        # Scenarios assert on what earlier steps stored, so let queued extraction land first.
        waited_idle = m.writeback.wait_idle(timeout=180)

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
            return {"action": "chat", "result": res, "waited_for_writeback": waited_idle}
        if step.action == "consolidate":
            res = m.consolidate_session_ordered(sc.user_id, sc.agent_id, run_id)
            return {"action": "consolidate", "result": res}
        if step.action == "reset_working":
            m.reset_working(sc.user_id, run_id, clear_scratchpad=True)
            return {"action": "reset_working", "result": {"status": "cleared"}}
        raise HTTPException(status_code=400, detail=f"Unsupported scenario action: {step.action}")

    return app


app = None if os.environ.get("AGENT_MEMORY_SKIP_DEFAULT_APP") == "1" else create_app()
