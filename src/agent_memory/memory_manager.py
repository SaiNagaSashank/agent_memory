"""Four-part Cognitive Memory Manager coordinating Working, Episodic, Semantic, and Procedural Mem0 stores.

Long-term layers use Mem0's native pipeline: ``Memory.add(messages, infer=True)`` runs
Mem0's own extraction prompt (steered per layer by ``custom_instructions``), hash
dedup, entity linking, and history. Mem0 2.x extraction is additive-only, so this
module adds one step Mem0 no longer does: facts contradicted by a newer fact are
*superseded* (expired via Mem0's ``expiration_date``) rather than left to compete
with the new fact at retrieval time.
"""

from __future__ import annotations

import json
import math
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from mem0 import Memory

from agent_memory.config import MemorySystemConfig, load_env_settings
from agent_memory.event_bus import EventBus
from agent_memory.files import FileService
from agent_memory.llm_client import ResilientMem0LLM, UnifiedLLMClient, clean_json_text
from agent_memory.storage import ObjectStoreBackend, create_object_store
from agent_memory.config import StorageConfig
from agent_memory.working_memory import ContextBudgetAllocator, WorkingMemoryStore, WorkingTurn
from agent_memory.writeback import WritebackQueue


def create_working_store(storage: StorageConfig, env: dict[str, str]) -> Any:
    """Working Memory backend. Both implementations share one interface, so switching
    ``WORKING_BACKEND`` (env) is the rollback path."""
    if storage.working_backend == "langgraph_postgres":
        url = env.get("postgres_url", "")
        if not url:
            raise ValueError("WORKING_BACKEND=langgraph_postgres requires POSTGRES_URL.")
        from agent_memory.langgraph_working import LangGraphWorkingMemoryStore

        return LangGraphWorkingMemoryStore.from_postgres_url(url)
    return WorkingMemoryStore(storage.working_db_path)

LONG_TERM_LAYERS = ("episodic", "semantic", "procedural")

_FEEDBACK_CUES = (
    "from now on",
    "always ",
    "never ",
    "in the future",
    "make sure you",
    "remember to always",
    "rule:",
    "sop:",
    "checklist:",
    "don't ever",
    "do not ever",
)

_SUPERSEDE_PROMPT = """You maintain a user's long-term fact memory.
You are given NEW facts that were just learned and EXISTING facts stored earlier.
Identify existing facts that are no longer true because a new fact replaces or contradicts them
(for example a changed database, a new city, a reversed preference).
Do NOT mark an existing fact if the new fact only adds detail or is about a different topic.

Return strict JSON only:
{"superseded": [{"existing_id": "<id from EXISTING>", "new_id": "<id from NEW>", "reason": "<short reason>"}]}
Return {"superseded": []} when nothing is contradicted."""


def _parse_iso(ts: str | None) -> datetime:
    if not ts:
        return datetime.now(timezone.utc)
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return datetime.now(timezone.utc)


def _normalize_mem0_list(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, dict):
        items = raw.get("results", [])
    elif isinstance(raw, list):
        items = raw
    else:
        items = []
    return [item for item in items if isinstance(item, dict)]


def _empty_mutations() -> dict[str, Any]:
    return {
        "working_evicted": [],
        "semantic_events": [],
        "episodic_events": [],
        "procedural_events": [],
    }


class _LockedStore:
    """Serializes calls into an embedded-Qdrant Mem0 store (QdrantLocal is not thread-safe).

    Only used for ``qdrant_embedded``; with a Qdrant server, reads and the background
    writer run concurrently.
    """

    _WRAPPED = {"add", "search", "get_all", "get", "update", "delete", "delete_all", "history"}

    def __init__(self, inner: Any) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_lock", threading.RLock())

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if name in self._WRAPPED and callable(attr):
            def _locked(*args: Any, **kwargs: Any) -> Any:
                with self._lock:
                    return attr(*args, **kwargs)
            return _locked
        return attr

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._inner, name, value)


class CognitiveMemoryManager:
    """Unified 4-layer memory engine built on open-source Mem0 + Working SQLite + Object Store."""

    def __init__(
        self,
        config: MemorySystemConfig,
        *,
        event_bus: EventBus | None = None,
        env_settings: dict[str, str] | None = None,
        mem0_factory: Callable[[str, MemorySystemConfig, UnifiedLLMClient], Any] | None = None,
        object_store: ObjectStoreBackend | None = None,
    ) -> None:
        self.config = config
        self.env_settings = env_settings if env_settings is not None else load_env_settings()
        self.object_store: ObjectStoreBackend = object_store or create_object_store(config.storage, self.env_settings)
        self.event_bus = event_bus or EventBus(object_store=self.object_store)
        self.event_bus.set_object_store(self.object_store)
        self.working = create_working_store(config.storage, self.env_settings)
        self.budget_allocator = ContextBudgetAllocator()
        self.files = FileService(self.object_store, self.event_bus,
                                 max_upload_bytes=config.tools.max_upload_mb * 1024 * 1024)
        self.writeback = WritebackQueue(
            self.event_bus,
            max_queue=config.writeback.max_queue,
            max_retries=config.writeback.max_retries,
        )
        self._mem0_factory = mem0_factory
        self._lock = threading.Lock()
        self.mutation_log: list[dict[str, Any]] = []

        self._chat_client: UnifiedLLMClient | None = None
        self._extractor_client: UnifiedLLMClient | None = None
        self._stores: dict[str, Any] = {}
        self._rebuild_clients()

    # ---------------- clients & stores ----------------

    def _rebuild_clients(self) -> None:
        chat_cfg = self.config.resolved_chat_llm(self.env_settings)
        ext_cfg = self.config.resolved_extractor_llm(self.env_settings)
        self._chat_client = UnifiedLLMClient(chat_cfg)
        self._extractor_client = UnifiedLLMClient(ext_cfg)
        for store in self._stores.values():
            if hasattr(store, "llm"):
                store.llm = ResilientMem0LLM(self._extractor_client)

    def get_chat_llm(self) -> UnifiedLLMClient:
        assert self._chat_client is not None
        return self._chat_client

    def get_extractor_llm(self) -> UnifiedLLMClient:
        assert self._extractor_client is not None
        return self._extractor_client

    def apply_config(self, new_config: MemorySystemConfig) -> None:
        """Hot-reload provider, embedder, storage backend, and all 4 memory parameters."""
        # Never swap stores underneath an in-flight extraction job.
        self.writeback.wait_idle(timeout=120)
        with self._lock:
            old = self.config
            embedder_changed = new_config.embedder.signature != old.embedder.signature
            object_store_changed = (
                new_config.storage.backend != old.storage.backend
                or new_config.storage.local_object_store_dir != old.storage.local_object_store_dir
                or new_config.storage.s3_bucket != old.storage.s3_bucket
                or new_config.storage.s3_endpoint_url != old.storage.s3_endpoint_url
            )
            vector_changed = (
                new_config.storage.vector_backend != old.storage.vector_backend
                or new_config.storage.qdrant_url != old.storage.qdrant_url
                or new_config.storage.qdrant_base_dir != old.storage.qdrant_base_dir
            )
            prompts_changed = (
                new_config.semantic.custom_fact_extraction_prompt != old.semantic.custom_fact_extraction_prompt
                or new_config.episodic.custom_extraction_prompt != old.episodic.custom_extraction_prompt
                or new_config.procedural.custom_rule_extraction_prompt != old.procedural.custom_rule_extraction_prompt
            )
            self.config = new_config
            if object_store_changed:
                self.object_store.flush()
                self.object_store = create_object_store(new_config.storage, self.env_settings)
                self.event_bus.set_object_store(self.object_store)
                self.files.store = self.object_store
            self.files.max_upload_bytes = new_config.tools.max_upload_mb * 1024 * 1024
            if (
                new_config.storage.working_db_path != old.storage.working_db_path
                or new_config.storage.working_backend != old.storage.working_backend
            ):
                if hasattr(self.working, "close"):
                    self.working.close()
                self.working = create_working_store(new_config.storage, self.env_settings)
            if embedder_changed or vector_changed:
                self._close_qdrant_stores()
                self._stores.clear()
            elif prompts_changed:
                for layer, store in self._stores.items():
                    instr = self._custom_instructions(layer)
                    if instr is not None:
                        getattr(store, "_inner", store).custom_instructions = instr
            self._rebuild_clients()

        self.event_bus.emit(
            "config_updated",
            "budget",
            f"Updated config (preset={new_config.active_preset}, ctx={new_config.context_budget.total_context_tokens})",
            payload={"active_preset": new_config.active_preset, "embedder_reloaded": embedder_changed},
        )

    def close(self) -> None:
        self.writeback.shutdown(timeout=30)
        self.object_store.flush()
        self._close_qdrant_stores()
        if hasattr(self.working, "close"):
            self.working.close()

    def working_store_status(self) -> dict[str, Any]:
        backend = self.config.storage.working_backend
        status: dict[str, Any] = {"backend": backend}
        try:
            status["sessions"] = len(self.working.list_sessions())
            status["reachable"] = True
        except Exception as exc:  # noqa: BLE001 - health reporting only
            status.update({"reachable": False, "error": str(exc)})
        status["location"] = "postgres (LangGraph PostgresSaver)" if backend == "langgraph_postgres" else self.config.storage.working_db_path
        return status

    def _close_qdrant_stores(self) -> None:
        for store in self._stores.values():
            vs = getattr(store, "vector_store", None)
            client = getattr(vs, "client", None)
            if client is not None and hasattr(client, "close"):
                try:
                    client.close()
                except Exception:
                    pass

    def _get_store(self, layer: str) -> Any:
        with self._lock:
            if layer in self._stores:
                return self._stores[layer]
            ext_client = self.get_extractor_llm()
            if self._mem0_factory is not None:
                store = self._mem0_factory(layer, self.config, ext_client)
            else:
                store = self._build_mem0_store(layer, ext_client)
                if self.config.storage.vector_backend == "qdrant_embedded":
                    store = _LockedStore(store)
            self._stores[layer] = store
            return store

    def _custom_instructions(self, layer: str) -> str | None:
        return {
            "semantic": self.config.semantic.custom_fact_extraction_prompt,
            "episodic": self.config.episodic.custom_extraction_prompt,
            "procedural": self.config.procedural.custom_rule_extraction_prompt,
        }.get(layer)

    def collection_name(self, layer: str) -> str:
        """Qdrant collection for a layer. Server collections embed the embedder signature so
        switching embedders never mixes vector dimensions in one collection."""
        if self.config.storage.vector_backend == "qdrant_server":
            return f"mem0_{layer}__{self.config.embedder.signature}"
        return f"mem0_{layer}"

    def _build_mem0_store(self, layer: str, ext_client: UnifiedLLMClient) -> Memory:
        emb = self.config.embedder
        storage = self.config.storage
        base_dir = Path(storage.qdrant_base_dir) / emb.signature
        base_dir.mkdir(parents=True, exist_ok=True)
        history_db = base_dir / f"{layer}_history.db"

        embedder_cfg: dict[str, Any] = {"model": emb.model}
        if emb.provider in ("openai", "ollama"):
            embedder_cfg["embedding_dims"] = emb.embedding_dims
        if emb.provider == "ollama":
            embedder_cfg["ollama_base_url"] = (
                emb.base_url or "http://localhost:11434"
            ).rstrip("/").removesuffix("/v1")
        elif emb.provider == "openai":
            if emb.base_url:
                embedder_cfg["openai_base_url"] = emb.base_url
            if emb.api_key:
                embedder_cfg["api_key"] = emb.api_key

        vector_cfg: dict[str, Any] = {
            "collection_name": self.collection_name(layer),
            "embedding_model_dims": emb.embedding_dims,
        }
        if storage.vector_backend == "qdrant_server":
            vector_cfg["url"] = storage.qdrant_url
            api_key = self.env_settings.get("qdrant_api_key", "")
            if api_key:
                vector_cfg["api_key"] = api_key
        else:
            qdrant_dir = base_dir / layer
            qdrant_dir.mkdir(parents=True, exist_ok=True)
            vector_cfg["path"] = str(qdrant_dir)

        ext_cfg = ext_client.config
        mem0_cfg: dict[str, Any] = {
            "version": "v1.1",
            "history_db_path": str(history_db),
            "vector_store": {"provider": "qdrant", "config": vector_cfg},
            "embedder": {"provider": emb.provider, "config": embedder_cfg},
            # Placeholder so Mem0's factory validates; replaced below by ResilientMem0LLM.
            "llm": {
                "provider": "openai",
                "config": {
                    "model": ext_cfg.model_id,
                    "api_key": ext_cfg.api_key or "unused-local-placeholder",
                    "openai_base_url": ext_cfg.base_url,
                    "temperature": 0.05,
                    "max_tokens": ext_cfg.max_output_tokens,
                },
            },
        }
        instructions = self._custom_instructions(layer)
        if instructions:
            mem0_cfg["custom_instructions"] = instructions
        mem = Memory.from_config(mem0_cfg)
        mem.llm = ResilientMem0LLM(ext_client)
        return mem

    def vector_store_status(self) -> dict[str, Any]:
        storage = self.config.storage
        status: dict[str, Any] = {"backend": storage.vector_backend}
        if storage.vector_backend != "qdrant_server":
            status.update({"reachable": True, "path": storage.qdrant_base_dir})
            return status
        status["url"] = storage.qdrant_url
        try:
            from qdrant_client import QdrantClient

            api_key = self.env_settings.get("qdrant_api_key") or None
            client = QdrantClient(url=storage.qdrant_url, api_key=api_key, timeout=3)
            names = [c.name for c in client.get_collections().collections]
            client.close()
            status.update({"reachable": True, "collections": sorted(names)})
        except Exception as exc:  # noqa: BLE001 - health reporting only
            status.update({"reachable": False, "error": str(exc)})
        return status

    # ---------------- Retrieval Across All 4 Layers ----------------

    def retrieve_all(
        self,
        query: str,
        *,
        user_id: str,
        agent_id: str,
        run_id: str,
        enabled_layers: dict[str, bool] | None = None,
        trace_group_id: str = "",
    ) -> dict[str, Any]:
        layers = {
            "working": self.config.working.enabled,
            "episodic": self.config.episodic.enabled,
            "semantic": self.config.semantic.enabled,
            "procedural": self.config.procedural.enabled,
        }
        if enabled_layers:
            for k, v in enabled_layers.items():
                if k in layers:
                    layers[k] = bool(v)

        bundle: dict[str, Any] = {"working": {}, "episodic": [], "semantic": [], "procedural": []}

        if layers["working"]:
            t0 = time.perf_counter()
            wm_state = self.working.get_state(user_id, run_id).to_dict()
            wm_state["max_turns"] = self.config.working.max_turns
            wm_state["max_tokens"] = self.config.working.max_tokens
            bundle["working"] = wm_state
            self.event_bus.emit(
                "working_read",
                "working",
                f"Loaded {wm_state['turn_count']} working turns ({wm_state['total_tokens']} tok)",
                trace_group_id=trace_group_id,
                user_id=user_id,
                agent_id=agent_id,
                run_id=run_id,
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                delta_tokens=wm_state["total_tokens"],
                payload={"goal": wm_state["goal"], "scratchpad": wm_state["scratchpad"]},
            )

        if layers["episodic"]:
            bundle["episodic"] = self.search_episodic(query, user_id=user_id, trace_group_id=trace_group_id)
        if layers["semantic"]:
            bundle["semantic"] = self.search_semantic(query, user_id=user_id, trace_group_id=trace_group_id)
        if layers["procedural"]:
            bundle["procedural"] = self.search_procedural(query, agent_id=agent_id, trace_group_id=trace_group_id)
        return bundle

    def search_episodic(self, query: str, *, user_id: str, trace_group_id: str = "") -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        cfg = self.config.episodic
        store = self._get_store("episodic")
        raw = store.search(
            query=query,
            top_k=max(cfg.top_k * 2, cfg.top_k),
            filters={"user_id": user_id},
            threshold=cfg.similarity_threshold,
        )
        items = _normalize_mem0_list(raw)
        now = datetime.now(timezone.utc)
        w = cfg.recency_weight
        ranked: list[dict[str, Any]] = []
        for item in items:
            meta = item.get("metadata") or {}
            ts_str = meta.get("timestamp") or item.get("created_at")
            age_hours = max(0.0, (now - _parse_iso(ts_str)).total_seconds() / 3600.0)
            recency_score = math.exp(-math.log(2.0) * age_hours / max(0.5, cfg.decay_half_life_hours))
            sim = float(item.get("score") or 0.5)
            enriched = dict(item)
            enriched["similarity_score"] = round(sim, 4)
            enriched["recency_score"] = round(recency_score, 4)
            enriched["final_score"] = round((1.0 - w) * sim + w * recency_score, 4)
            ranked.append(enriched)

        ranked.sort(key=lambda x: x["final_score"], reverse=True)
        results = ranked[: cfg.top_k]
        self.event_bus.emit(
            "episodic_search",
            "episodic",
            f"Retrieved {len(results)} episodic experience(s)",
            trace_group_id=trace_group_id,
            user_id=user_id,
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            payload={"items": [r.get("memory") for r in results]},
        )
        return results

    def search_semantic(self, query: str, *, user_id: str, trace_group_id: str = "") -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        cfg = self.config.semantic
        store = self._get_store("semantic")
        # Superseded facts carry an expiration_date in the past; Mem0 excludes them by default.
        raw = store.search(
            query=query,
            top_k=cfg.top_k,
            filters={"user_id": user_id},
            threshold=cfg.similarity_threshold,
        )
        results = _normalize_mem0_list(raw)[: cfg.top_k]
        self.event_bus.emit(
            "semantic_search",
            "semantic",
            f"Retrieved {len(results)} semantic fact(s)",
            trace_group_id=trace_group_id,
            user_id=user_id,
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            payload={"items": [r.get("memory") for r in results]},
        )
        return results

    def search_procedural(self, query: str, *, agent_id: str, trace_group_id: str = "") -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        cfg = self.config.procedural
        store = self._get_store("procedural")

        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        if cfg.retrieval_mode in ("always_include_pinned", "hybrid"):
            all_raw = _normalize_mem0_list(store.get_all(filters={"agent_id": agent_id}, top_k=cfg.top_k * 2))
            for item in all_raw:
                meta = item.get("metadata") or {}
                if cfg.retrieval_mode == "always_include_pinned" or meta.get("pinned", True):
                    item_id = str(item.get("id") or item.get("memory"))
                    if item_id not in seen_ids:
                        seen_ids.add(item_id)
                        results.append(item)

        if cfg.retrieval_mode in ("semantic_by_query", "hybrid") and query.strip():
            searched = _normalize_mem0_list(
                store.search(
                    query=query,
                    top_k=cfg.top_k,
                    filters={"agent_id": agent_id},
                    threshold=cfg.similarity_threshold,
                )
            )
            for item in searched:
                item_id = str(item.get("id") or item.get("memory"))
                if item_id not in seen_ids:
                    seen_ids.add(item_id)
                    results.append(item)

        results = results[: cfg.top_k]
        self.event_bus.emit(
            "procedural_search",
            "procedural",
            f"Loaded {len(results)} procedural rule(s)/SOP(s)",
            trace_group_id=trace_group_id,
            agent_id=agent_id,
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            payload={"items": [r.get("memory") for r in results]},
        )
        return results

    # ---------------- Writeback: fast path (sync) ----------------

    def record_working_turns(
        self,
        *,
        user_id: str,
        run_id: str,
        user_message: str,
        assistant_message: str,
        trace_group_id: str = "",
    ) -> list[WorkingTurn]:
        """Append the turn to Working Memory. Runs inside the request so the next turn sees it."""
        if not self.config.working.enabled:
            return []
        evicted: list[WorkingTurn] = []
        for role, content in (("user", user_message), ("assistant", assistant_message)):
            evicted.extend(
                self.working.append_turn(
                    user_id,
                    run_id,
                    role,
                    content,
                    max_turns=self.config.working.max_turns,
                    max_tokens=self.config.working.max_tokens,
                )
            )
        if evicted:
            self.event_bus.emit(
                "working_evict",
                "working",
                f"Evicted {len(evicted)} working turn(s) via policy={self.config.working.eviction_policy}",
                trace_group_id=trace_group_id,
                user_id=user_id,
                run_id=run_id,
                delta_tokens=-sum(t.tokens for t in evicted),
                payload={"evicted": [t.to_dict() for t in evicted]},
            )
        return evicted

    # ---------------- Writeback: slow path (Mem0 extraction) ----------------

    def extract_long_term(
        self,
        *,
        user_id: str,
        agent_id: str,
        run_id: str,
        user_message: str,
        assistant_message: str,
        evicted_turns: list[WorkingTurn] | None = None,
        auto_extract: bool = True,
        trace_group_id: str = "",
    ) -> dict[str, Any]:
        """Mem0 extraction for one turn. Runs on the writeback worker in async mode."""
        t0 = time.perf_counter()
        mutations = _empty_mutations()
        evicted_turns = evicted_turns or []
        mutations["working_evicted"] = [t.to_dict() for t in evicted_turns]
        turn_messages = [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": assistant_message},
        ]

        if self.config.working.enabled and self.config.working.mirror_to_mem0_run_id:
            try:
                self._get_store("working").add(
                    turn_messages,
                    user_id=user_id,
                    run_id=run_id,
                    infer=False,
                    metadata={"memory_type": "working", "session_id": run_id},
                )
            except Exception as exc:  # noqa: BLE001 - mirror is best-effort, not a source of truth
                self.event_bus.emit("working_mirror_failed", "working", f"Mem0 run_id mirror failed: {exc}",
                                    status="failed", user_id=user_id, run_id=run_id, trace_group_id=trace_group_id)

        if (
            evicted_turns
            and self.config.working.auto_consolidate_on_overflow
            and self.config.working.eviction_policy in ("consolidate_to_long_term", "summarize_and_evict")
            and self.config.episodic.enabled
        ):
            mutations["episodic_events"].extend(
                self._consolidate_turns_to_episodic(
                    evicted_turns,
                    user_id=user_id,
                    run_id=run_id,
                    outcome="evicted_window_consolidated",
                    trace_group_id=trace_group_id,
                )
            )

        if auto_extract and self.config.semantic.enabled and self.config.semantic.extraction_mode == "auto_every_turn":
            mutations["semantic_events"].extend(
                self._semantic_add(turn_messages, user_id=user_id, trace_group_id=trace_group_id)
            )

        if (
            auto_extract
            and self.config.procedural.enabled
            and self.config.procedural.auto_learn_from_feedback
            and self._looks_like_procedural_feedback(user_message)
        ):
            mutations["procedural_events"].extend(
                self._procedural_add(user_message, agent_id=agent_id, trace_group_id=trace_group_id)
            )

        if auto_extract and self.config.episodic.enabled and self.config.episodic.consolidation_trigger == "every_n_turns":
            wm_state = self.working.get_state(user_id, run_id)
            if (
                wm_state.total_turns_seen > 0
                and wm_state.total_turns_seen % self.config.episodic.consolidation_interval_turns == 0
                and wm_state.turns
            ):
                mutations["episodic_events"].extend(
                    self._consolidate_turns_to_episodic(
                        wm_state.turns,
                        user_id=user_id,
                        run_id=run_id,
                        outcome="periodic_checkpoint",
                        trace_group_id=trace_group_id,
                    )
                )

        if self.config.storage.auto_snapshot_on_write:
            self.sync_snapshots(user_id, agent_id, run_id, trace_group_id=trace_group_id)

        self.event_bus.emit(
            "consolidation_complete",
            "consolidation",
            (
                f"Writeback complete (S:{len(mutations['semantic_events'])} "
                f"E:{len(mutations['episodic_events'])} P:{len(mutations['procedural_events'])})"
            ),
            trace_group_id=trace_group_id,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            payload=mutations,
        )
        return mutations

    def record_turn_and_extract(
        self,
        *,
        user_id: str,
        agent_id: str,
        run_id: str,
        user_message: str,
        assistant_message: str,
        auto_extract: bool = True,
        trace_group_id: str = "",
    ) -> dict[str, Any]:
        """Synchronous writeback (Working + Mem0 extraction) in the caller's thread."""
        evicted = self.record_working_turns(
            user_id=user_id,
            run_id=run_id,
            user_message=user_message,
            assistant_message=assistant_message,
            trace_group_id=trace_group_id,
        )
        return self.extract_long_term(
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            user_message=user_message,
            assistant_message=assistant_message,
            evicted_turns=evicted,
            auto_extract=auto_extract,
            trace_group_id=trace_group_id,
        )

    def _log_mutation(self, layer: str, ev: dict[str, Any], *, event_type: str, summary: str,
                      trace_group_id: str, **scope: str) -> dict[str, Any]:
        record = {**ev, **{k: v for k, v in scope.items() if v}, "layer": layer,
                  "timestamp": datetime.now(timezone.utc).isoformat()}
        self.mutation_log.append(record)
        if len(self.mutation_log) > 500:
            del self.mutation_log[:-500]
        self.event_bus.emit(event_type, layer, summary, trace_group_id=trace_group_id, payload=record, **scope)
        return record

    def _semantic_add(self, messages: list[dict[str, str]] | str, *, user_id: str,
                      trace_group_id: str = "") -> list[dict[str, Any]]:
        """Native Mem0 extraction for user-scoped facts, then supersede contradicted ones."""
        store = self._get_store("semantic")
        res = store.add(messages, user_id=user_id, infer=True, metadata={"memory_type": "semantic"})
        added = [ev for ev in _normalize_mem0_list(res) if ev.get("event", "ADD") == "ADD"]
        events = [
            self._log_mutation("semantic", ev, event_type="mem0_mutation",
                               summary=f"Semantic ADD: {ev.get('memory', '')}",
                               trace_group_id=trace_group_id, user_id=user_id)
            for ev in added
        ]
        if added and self.config.semantic.supersede_conflicts:
            events.extend(self._supersede_conflicts(store, added, user_id=user_id, trace_group_id=trace_group_id))
        return events

    def _supersede_conflicts(self, store: Any, added: list[dict[str, Any]], *, user_id: str,
                             trace_group_id: str = "") -> list[dict[str, Any]]:
        new_ids = {str(a.get("id")) for a in added}
        candidates: dict[str, dict[str, Any]] = {}
        for item in added:
            hits = _normalize_mem0_list(
                store.search(query=item.get("memory", ""), top_k=5, filters={"user_id": user_id}, threshold=0.1)
            )
            for hit in hits:
                hid = str(hit.get("id"))
                if hid and hid not in new_ids:
                    candidates.setdefault(hid, hit)
        if not candidates:
            return []

        # Short integer aliases keep small models from hallucinating UUIDs (same trick Mem0 uses).
        new_alias = {f"n{i}": str(a["id"]) for i, a in enumerate(added)}
        old_alias = {f"e{i}": cid for i, cid in enumerate(candidates)}
        payload = {
            "NEW": [{"id": k, "text": next(a["memory"] for a in added if str(a["id"]) == v)} for k, v in new_alias.items()],
            "EXISTING": [{"id": k, "text": candidates[v].get("memory", "")} for k, v in old_alias.items()],
        }
        resp = self.get_extractor_llm().chat(
            messages=[
                {"role": "system", "content": _SUPERSEDE_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            force_json=True,
            temperature_override=0.0,
            max_tokens_override=1024,
        )
        try:
            ops = json.loads(clean_json_text(resp.content)).get("superseded") or []
        except (json.JSONDecodeError, AttributeError):
            return []

        events: list[dict[str, Any]] = []
        yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).date().isoformat()
        now_iso = datetime.now(timezone.utc).isoformat()
        for op in ops:
            if not isinstance(op, dict):
                continue
            old_id = old_alias.get(str(op.get("existing_id")))
            new_id = new_alias.get(str(op.get("new_id")), "")
            if not old_id:
                continue
            store.update(
                old_id,
                metadata={"status": "superseded", "superseded_by": new_id, "superseded_at": now_iso,
                          "supersede_reason": str(op.get("reason", ""))[:200]},
                expiration_date=yesterday,
            )
            ev = {"id": old_id, "memory": candidates[old_id].get("memory", ""), "event": "SUPERSEDE",
                  "superseded_by": new_id, "reason": op.get("reason", "")}
            events.append(self._log_mutation("semantic", ev, event_type="mem0_mutation",
                                             summary=f"Semantic SUPERSEDE: {ev['memory']}",
                                             trace_group_id=trace_group_id, user_id=user_id))
        return events

    def _consolidate_turns_to_episodic(
        self,
        turns: list[WorkingTurn],
        *,
        user_id: str,
        run_id: str,
        outcome: str = "completed",
        trace_group_id: str = "",
        fallback_raw: bool = False,
    ) -> list[dict[str, Any]]:
        if not turns:
            return []
        store = self._get_store("episodic")
        now_iso = datetime.now(timezone.utc).isoformat()
        meta = {"memory_type": "episodic", "session_id": run_id, "timestamp": now_iso, "outcome": outcome}
        messages = [{"role": t.role if t.role in ("user", "assistant") else "user", "content": t.content} for t in turns]
        results = _normalize_mem0_list(store.add(messages, user_id=user_id, run_id=run_id, infer=True, metadata=meta))
        if not results and fallback_raw:
            # Explicit consolidation must leave a trace even if the model extracted nothing.
            summary = f"Session {run_id} ({outcome}): {turns[0].content[:160]}"
            results = _normalize_mem0_list(store.add(summary, user_id=user_id, run_id=run_id, infer=False, metadata=meta))
        return [
            self._log_mutation("episodic", {**ev, "session_id": run_id}, event_type="episodic_write",
                               summary=f"Recorded Episode ({run_id}): {ev.get('memory', '')}",
                               trace_group_id=trace_group_id, user_id=user_id, run_id=run_id)
            for ev in results
        ]

    @staticmethod
    def _looks_like_procedural_feedback(message: str) -> bool:
        low = message.lower()
        return any(cue in low for cue in _FEEDBACK_CUES)

    def _procedural_add(self, message: str, *, agent_id: str, trace_group_id: str = "") -> list[dict[str, Any]]:
        """Agent-scoped native Mem0 extraction of reusable rules.

        Mem0's ``memory_type="procedural_memory"`` is not used: it summarizes an agent's
        own action history and is marked for removal upstream. Agent-scoped ``add`` with
        rule-focused custom instructions matches "learn rules from user feedback".
        """
        store = self._get_store("procedural")
        meta = {"memory_type": "procedural", "pinned": True, "source": "feedback_distillation",
                "timestamp": datetime.now(timezone.utc).isoformat()}
        results = _normalize_mem0_list(
            store.add([{"role": "user", "content": message}], agent_id=agent_id, infer=True, metadata=meta)
        )
        if not results:
            # The feedback cue fired, so keep the instruction verbatim rather than lose it.
            results = _normalize_mem0_list(store.add(message.strip(), agent_id=agent_id, infer=False, metadata=meta))
        return [
            self._log_mutation("procedural", ev, event_type="procedural_learn",
                               summary=f"Learned Procedural Rule: {ev.get('memory', '')}",
                               trace_group_id=trace_group_id, agent_id=agent_id)
            for ev in results
        ]

    # ---------------- Manual Lifecycle & CRUD ----------------

    def consolidate_session(self, user_id: str, agent_id: str, run_id: str, trace_group_id: str = "") -> dict[str, Any]:
        state = self.working.get_state(user_id, run_id)
        if not state.turns:
            return {"status": "empty", "episodic_events": [], "semantic_events": []}
        ep_events = self._consolidate_turns_to_episodic(
            state.turns,
            user_id=user_id,
            run_id=run_id,
            outcome="session_consolidated",
            trace_group_id=trace_group_id,
            fallback_raw=True,
        )
        sem_events: list[dict[str, Any]] = []
        if self.config.semantic.enabled and self.config.semantic.extraction_mode != "manual_only":
            messages = [{"role": t.role, "content": t.content} for t in state.turns]
            sem_events = self._semantic_add(messages, user_id=user_id, trace_group_id=trace_group_id)
        self.sync_snapshots(user_id, agent_id, run_id, trace_group_id=trace_group_id)
        return {
            "status": "consolidated",
            "turns_processed": len(state.turns),
            "episodic_events": ep_events,
            "semantic_events": sem_events,
        }

    def consolidate_session_ordered(self, user_id: str, agent_id: str, run_id: str) -> dict[str, Any]:
        """Consolidate after any queued turn extraction for this session has landed."""
        if self.config.writeback.mode == "sync":
            return self.consolidate_session(user_id, agent_id, run_id)
        return self.writeback.run_ordered(
            "consolidate",
            lambda: self.consolidate_session(user_id, agent_id, run_id),
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
        )

    def reset_working(self, user_id: str, run_id: str, *, clear_scratchpad: bool = True, trace_group_id: str = "") -> None:
        self.working.clear_session(user_id, run_id, clear_scratchpad=clear_scratchpad)
        self.event_bus.emit(
            "working_reset",
            "working",
            f"Cleared Working Memory for {user_id}/{run_id} (long-term intact)",
            trace_group_id=trace_group_id,
            user_id=user_id,
            run_id=run_id,
        )

    def add_memory(
        self,
        layer: str,
        content: str,
        *,
        user_id: str,
        agent_id: str,
        run_id: str,
        metadata: dict[str, Any] | None = None,
        infer: bool | None = None,
    ) -> list[dict[str, Any]]:
        if layer not in LONG_TERM_LAYERS:
            raise ValueError(f"Unsupported persistent layer: {layer}")
        store = self._get_store(layer)
        now_iso = datetime.now(timezone.utc).isoformat()
        meta = {"memory_type": layer, "timestamp": now_iso, "source": "manual", **(metadata or {})}

        if layer == "semantic" and infer:
            events = self._semantic_add(content, user_id=user_id)
        else:
            if layer == "procedural":
                meta.setdefault("pinned", True)
                do_infer = self.config.procedural.infer_on_add if infer is None else infer
                res = store.add(content, agent_id=agent_id, infer=do_infer, metadata=meta)
            elif layer == "episodic":
                meta.setdefault("session_id", run_id)
                res = store.add(content, user_id=user_id, run_id=run_id, infer=bool(infer), metadata=meta)
            else:
                res = store.add(content, user_id=user_id, infer=False, metadata=meta)
            events = [
                self._log_mutation(layer, ev, event_type="manual_add",
                                   summary=f"Added {layer}: {ev.get('memory', content)}",
                                   trace_group_id="", user_id=user_id, agent_id=agent_id)
                for ev in _normalize_mem0_list(res)
            ]
        if self.config.storage.auto_snapshot_on_write:
            self.sync_snapshots(user_id, agent_id, run_id)
        return events

    def warm_up(self) -> None:
        """Create every layer's Mem0 store and run one search so model loading isn't paid by a user."""
        t0 = time.perf_counter()
        try:
            for layer in ("working", *LONG_TERM_LAYERS):
                store = self._get_store(layer)
                key = "agent_id" if layer == "procedural" else "user_id"
                store.search(query="warm up", top_k=1, filters={key: "__warmup__"})
            self.event_bus.emit("warm_up", "storage", f"Mem0 stores ready in {round((time.perf_counter() - t0) * 1000)}ms",
                                persist=False)
        except Exception as exc:  # noqa: BLE001 - first real request will surface the error
            self.event_bus.emit("warm_up_failed", "storage", f"Mem0 warm-up failed: {exc}", status="failed", persist=False)

    def delete_user_data(self, user_id: str, agent_id: str | None = None) -> dict[str, int]:
        """Delete a user's memories in every layer, Working Memory, and object-store snapshots."""
        for layer in ("semantic", "episodic", "working"):
            self._get_store(layer).delete_all(user_id=user_id)
        if agent_id:
            self._get_store("procedural").delete_all(agent_id=agent_id)
        for session in self.working.list_sessions(user_id):
            if hasattr(self.working, "delete_session"):
                self.working.delete_session(user_id, session["run_id"])
            else:
                self.working.clear_session(user_id, session["run_id"])
        prefixes = [f"users/{user_id}/"] + ([f"agents/{agent_id}/"] if agent_id else [])
        removed = 0
        for prefix in prefixes:
            for meta in self.object_store.list_objects(prefix):
                removed += int(self.object_store.delete_object(meta.key))
        return {"objects_removed": removed}

    def store_for(self, layer: str) -> Any:
        """The Mem0 `Memory` instance backing a layer (for importers and tooling)."""
        if layer not in (*LONG_TERM_LAYERS, "working"):
            raise ValueError(f"Unknown layer: {layer}")
        return self._get_store(layer)

    def get_memory(self, layer: str, memory_id: str) -> dict[str, Any] | None:
        if layer not in LONG_TERM_LAYERS:
            raise ValueError(f"Unsupported layer: {layer}")
        return self._get_store(layer).get(memory_id)

    def list_memories(self, *, user_id: str, agent_id: str, run_id: str) -> dict[str, Any]:
        wm = self.working.get_state(user_id, run_id).to_dict()
        wm["max_turns"] = self.config.working.max_turns
        wm["max_tokens"] = self.config.working.max_tokens

        episodic = _normalize_mem0_list(self._get_store("episodic").get_all(filters={"user_id": user_id}, top_k=100))
        # Include superseded facts so the explorer can show what was replaced and why.
        semantic = _normalize_mem0_list(
            self._get_store("semantic").get_all(filters={"user_id": user_id}, top_k=100, show_expired=True)
        )
        for item in semantic:
            meta = item.get("metadata") or {}
            item["superseded"] = meta.get("status") == "superseded"
        procedural = _normalize_mem0_list(
            self._get_store("procedural").get_all(filters={"agent_id": agent_id}, top_k=100)
        )
        return {
            "working": wm,
            "working_sessions": self.working.list_sessions(user_id),
            "episodic": episodic,
            "semantic": semantic,
            "procedural": procedural,
            "mutation_log": [
                m for m in self.mutation_log[-200:]
                if m.get("user_id") == user_id or m.get("agent_id") == agent_id
            ][-40:],
        }

    def update_memory(self, layer: str, memory_id: str, content: str) -> dict[str, Any]:
        if layer not in LONG_TERM_LAYERS:
            raise ValueError(f"Unsupported layer: {layer}")
        res = self._get_store(layer).update(memory_id, text=content)
        self._log_mutation(layer, {"id": memory_id, "memory": content, "event": "UPDATE"},
                           event_type="manual_update", summary=f"Updated {layer} {memory_id[:8]}", trace_group_id="")
        return res

    def delete_memory(self, layer: str, memory_id: str) -> bool:
        if layer not in LONG_TERM_LAYERS:
            raise ValueError(f"Unsupported layer: {layer}")
        self._get_store(layer).delete(memory_id)
        self._log_mutation(layer, {"id": memory_id, "event": "DELETE"},
                           event_type="manual_delete", summary=f"Deleted {layer} {memory_id[:8]}", trace_group_id="")
        return True

    def sync_snapshots(self, user_id: str, agent_id: str, run_id: str, trace_group_id: str = "") -> list[dict[str, Any]]:
        """Persist S3-layout JSON snapshots of all 4 cognitive memory tiers to the object store."""
        all_data = self.list_memories(user_id=user_id, agent_id=agent_id, run_id=run_id)
        mapping = {
            f"users/{user_id}/working/{run_id}.json": all_data["working"],
            f"users/{user_id}/episodic/timeline.json": all_data["episodic"],
            f"users/{user_id}/semantic/facts.json": all_data["semantic"],
            f"agents/{agent_id}/procedural/rules.json": all_data["procedural"],
        }
        written: list[dict[str, Any]] = []
        for key, payload in mapping.items():
            meta = self.object_store.put_json(key, payload)
            written.append({"key": meta.key, "size_bytes": meta.size_bytes, "etag": meta.etag, "backend": meta.backend})
        self.event_bus.emit(
            "storage_sync",
            "storage",
            f"Synced {len(written)} snapshots to {self.object_store.backend_name}",
            trace_group_id=trace_group_id,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            payload={"objects": written},
        )
        return written
