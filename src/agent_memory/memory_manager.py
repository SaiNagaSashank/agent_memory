"""Four-part Cognitive Memory Manager coordinating Working, Episodic, Semantic, and Procedural Mem0 stores."""

from __future__ import annotations

import json
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from mem0 import Memory

from agent_memory.config import MemorySystemConfig, load_env_settings
from agent_memory.event_bus import EventBus
from agent_memory.llm_client import ResilientMem0LLM, UnifiedLLMClient, clean_json_text
from agent_memory.storage import ObjectStoreBackend, create_object_store
from agent_memory.working_memory import (
    ContextBudgetAllocator,
    WorkingMemoryStore,
    WorkingTurn,
    estimate_tokens,
)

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

_COMPACT_RECONCILE_PROMPT = """Compare newly extracted facts with existing stored memories.
For each new fact, decide the minimal operation:
- ADD: genuinely new fact not already present
- UPDATE: modifies/replaces an existing memory (provide its exact integer id and updated merged text)
- DELETE: new fact directly contradicts/invalidates an existing memory without replacement (provide its exact integer id)
- NONE: already captured or redundant

Return STRICT JSON only:
{"operations": [{"event": "ADD|UPDATE|DELETE|NONE", "id": "<existing id or null>", "text": "<fact text>"}]}"""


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
    normalized: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict):
            normalized.append(item)
    return normalized


class CognitiveMemoryManager:
    """Unified 4-layer memory engine built on open-source Mem0 + Working SQLite + Object Store."""

    def __init__(
        self,
        config: MemorySystemConfig,
        *,
        event_bus: EventBus | None = None,
        env_settings: dict[str, str] | None = None,
        mem0_factory: Callable[[str, MemorySystemConfig, UnifiedLLMClient], Any] | None = None,
    ) -> None:
        self.config = config
        self.env_settings = env_settings if env_settings is not None else load_env_settings()
        self.object_store: ObjectStoreBackend = create_object_store(config.storage)
        self.event_bus = event_bus or EventBus(object_store=self.object_store)
        self.event_bus.set_object_store(self.object_store)
        self.working = WorkingMemoryStore(config.storage.working_db_path)
        self.budget_allocator = ContextBudgetAllocator()
        self._mem0_factory = mem0_factory
        self._lock = threading.Lock()
        self.mutation_log: list[dict[str, Any]] = []

        self._chat_client: UnifiedLLMClient | None = None
        self._extractor_client: UnifiedLLMClient | None = None
        self._stores: dict[str, Any] = {}
        self._rebuild_clients()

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
        with self._lock:
            embedder_changed = new_config.embedder.signature != self.config.embedder.signature
            storage_changed = (
                new_config.storage.backend != self.config.storage.backend
                or new_config.storage.local_object_store_dir != self.config.storage.local_object_store_dir
                or new_config.storage.s3_bucket != self.config.storage.s3_bucket
                or new_config.storage.qdrant_base_dir != self.config.storage.qdrant_base_dir
                or new_config.storage.working_db_path != self.config.storage.working_db_path
            )
            self.config = new_config
            if storage_changed:
                self.object_store = create_object_store(new_config.storage)
                self.event_bus.set_object_store(self.object_store)
                self.working = WorkingMemoryStore(new_config.storage.working_db_path)
            if embedder_changed or storage_changed:
                self._close_qdrant_stores()
                self._stores.clear()
            self._rebuild_clients()

        self.event_bus.emit(
            "config_updated",
            "budget",
            f"Updated config (preset={new_config.active_preset}, ctx={new_config.context_budget.total_context_tokens})",
            payload={"active_preset": new_config.active_preset, "embedder_reloaded": embedder_changed},
        )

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
            self._stores[layer] = store
            return store

    def _build_mem0_store(self, layer: str, ext_client: UnifiedLLMClient) -> Memory:
        emb = self.config.embedder
        qdrant_dir = Path(self.config.storage.qdrant_base_dir) / emb.signature / layer
        qdrant_dir.mkdir(parents=True, exist_ok=True)
        history_db = Path(self.config.storage.qdrant_base_dir) / emb.signature / f"{layer}_history.db"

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

        ext_cfg = ext_client.config
        mem0_cfg: dict[str, Any] = {
            "version": "v1.1",
            "history_db_path": str(history_db),
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": f"mem0_{layer}",
                    "path": str(qdrant_dir),
                    "embedding_model_dims": emb.embedding_dims,
                },
            },
            "embedder": {
                "provider": emb.provider,
                "config": embedder_cfg,
            },
            "llm": {
                "provider": "openai",
                "config": {
                    "model": ext_cfg.model_id,
                    "api_key": ext_cfg.api_key or "unused-local-placeholder",
                    "openai_base_url": ext_cfg.base_url,
                    "temperature": 0.05,
                    "max_tokens": min(ext_cfg.max_output_tokens, 2048),
                },
            },
        }
        mem = Memory.from_config(mem0_cfg)
        mem.llm = ResilientMem0LLM(ext_client)
        return mem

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

        bundle: dict[str, Any] = {
            "working": {},
            "episodic": [],
            "semantic": [],
            "procedural": [],
        }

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
            bundle["episodic"] = self.search_episodic(
                query, user_id=user_id, trace_group_id=trace_group_id
            )
        if layers["semantic"]:
            bundle["semantic"] = self.search_semantic(
                query, user_id=user_id, trace_group_id=trace_group_id
            )
        if layers["procedural"]:
            bundle["procedural"] = self.search_procedural(
                query, agent_id=agent_id, trace_group_id=trace_group_id
            )

        return bundle

    def search_episodic(
        self,
        query: str,
        *,
        user_id: str,
        trace_group_id: str = "",
    ) -> list[dict[str, Any]]:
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
            final_score = round((1.0 - w) * sim + w * recency_score, 4)
            enriched = dict(item)
            enriched["similarity_score"] = round(sim, 4)
            enriched["recency_score"] = round(recency_score, 4)
            enriched["final_score"] = final_score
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

    def search_semantic(
        self,
        query: str,
        *,
        user_id: str,
        trace_group_id: str = "",
    ) -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        cfg = self.config.semantic
        store = self._get_store("semantic")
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

    def search_procedural(
        self,
        query: str,
        *,
        agent_id: str,
        trace_group_id: str = "",
    ) -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        cfg = self.config.procedural
        store = self._get_store("procedural")

        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        if cfg.retrieval_mode in ("always_include_pinned", "hybrid"):
            all_raw = _normalize_mem0_list(
                store.get_all(filters={"agent_id": agent_id}, top_k=cfg.top_k * 2)
            )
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

    # ---------------- Writeback, Extraction & Consolidation ----------------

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
        t0 = time.perf_counter()
        mutations: dict[str, Any] = {
            "working_evicted": [],
            "semantic_events": [],
            "episodic_events": [],
            "procedural_events": [],
        }

        evicted_turns: list[WorkingTurn] = []
        if self.config.working.enabled:
            evicted_turns.extend(
                self.working.append_turn(
                    user_id,
                    run_id,
                    "user",
                    user_message,
                    max_turns=self.config.working.max_turns,
                    max_tokens=self.config.working.max_tokens,
                )
            )
            evicted_turns.extend(
                self.working.append_turn(
                    user_id,
                    run_id,
                    "assistant",
                    assistant_message,
                    max_turns=self.config.working.max_turns,
                    max_tokens=self.config.working.max_tokens,
                )
            )
            mutations["working_evicted"] = [t.to_dict() for t in evicted_turns]
            if self.config.working.mirror_to_mem0_run_id:
                try:
                    wm_store = self._get_store("working")
                    wm_store.add(
                        [
                            {"role": "user", "content": user_message},
                            {"role": "assistant", "content": assistant_message},
                        ],
                        user_id=user_id,
                        run_id=run_id,
                        infer=False,
                        metadata={"memory_type": "working", "session_id": run_id},
                    )
                except Exception:
                    pass
            if evicted_turns:
                self.event_bus.emit(
                    "working_evict",
                    "working",
                    f"Evicted {len(evicted_turns)} working turn(s) via policy={self.config.working.eviction_policy}",
                    trace_group_id=trace_group_id,
                    user_id=user_id,
                    run_id=run_id,
                    delta_tokens=-sum(t.tokens for t in evicted_turns),
                    payload={"evicted": mutations["working_evicted"]},
                )
                if (
                    self.config.working.auto_consolidate_on_overflow
                    and self.config.working.eviction_policy in ("consolidate_to_long_term", "summarize_and_evict")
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
            sem_events = self._extract_and_reconcile_semantic(
                f"User: {user_message}\nAssistant: {assistant_message}",
                user_id=user_id,
                trace_group_id=trace_group_id,
            )
            mutations["semantic_events"].extend(sem_events)

        if auto_extract and self.config.procedural.enabled and self.config.procedural.auto_learn_from_feedback:
            if self._looks_like_procedural_feedback(user_message):
                proc_events = self._extract_and_store_procedural(
                    user_message,
                    agent_id=agent_id,
                    trace_group_id=trace_group_id,
                )
                mutations["procedural_events"].extend(proc_events)

        if (
            auto_extract
            and self.config.episodic.enabled
            and self.config.episodic.consolidation_trigger == "every_n_turns"
        ):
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

    def _extract_facts_json(self, prompt_text: str, system_prompt: str) -> list[str]:
        resp = self.get_extractor_llm().chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_text},
            ],
            force_json=True,
            temperature_override=0.05,
            max_tokens_override=min(self.get_extractor_llm().config.max_output_tokens, 1024),
        )
        cleaned = clean_json_text(resp.content)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, dict):
            candidates = parsed.get("facts") or parsed.get("memory") or parsed.get("rules") or []
        elif isinstance(parsed, list):
            candidates = parsed
        else:
            candidates = []

        out: list[str] = []
        for item in candidates:
            if isinstance(item, str) and len(item.strip()) >= self.config.semantic.min_fact_chars:
                out.append(item.strip())
            elif isinstance(item, dict) and item.get("text"):
                text = str(item["text"]).strip()
                if len(text) >= self.config.semantic.min_fact_chars:
                    out.append(text)
        return out

    def _extract_and_reconcile_semantic(
        self,
        conversation_text: str,
        *,
        user_id: str,
        trace_group_id: str = "",
    ) -> list[dict[str, Any]]:
        facts = self._extract_facts_json(
            conversation_text,
            self.config.semantic.custom_fact_extraction_prompt,
        )
        if not facts:
            return []

        store = self._get_store("semantic")
        events: list[dict[str, Any]] = []

        if not self.config.semantic.conflict_resolution_infer:
            for fact in facts:
                res = store.add(
                    fact,
                    user_id=user_id,
                    infer=False,
                    metadata={"memory_type": "semantic", "timestamp": datetime.now(timezone.utc).isoformat()},
                )
                events.extend(_normalize_mem0_list(res))
        else:
            existing = _normalize_mem0_list(
                store.search(
                    query=" ".join(facts),
                    top_k=8,
                    filters={"user_id": user_id},
                    threshold=0.05,
                )
            )
            if not existing:
                for fact in facts:
                    res = store.add(
                        fact,
                        user_id=user_id,
                        infer=False,
                        metadata={"memory_type": "semantic", "timestamp": datetime.now(timezone.utc).isoformat()},
                    )
                    events.extend(_normalize_mem0_list(res))
            else:
                id_map = {str(idx): mem["id"] for idx, mem in enumerate(existing) if mem.get("id")}
                existing_view = [
                    {"id": str(idx), "text": mem.get("memory", "")}
                    for idx, mem in enumerate(existing)
                ]
                reconcile_sys = (
                    self.config.semantic.custom_update_memory_prompt.strip()
                    or _COMPACT_RECONCILE_PROMPT
                )
                reconcile_user = (
                    f"Existing Memories:\n{json.dumps(existing_view, ensure_ascii=False)}\n\n"
                    f"Newly Extracted Facts:\n{json.dumps(facts, ensure_ascii=False)}"
                )
                resp = self.get_extractor_llm().chat(
                    messages=[
                        {"role": "system", "content": reconcile_sys},
                        {"role": "user", "content": reconcile_user},
                    ],
                    force_json=True,
                    temperature_override=0.05,
                )
                ops = self._parse_reconcile_ops(resp.content, facts)
                for op in ops:
                    ev_type = str(op.get("event", "ADD")).upper()
                    local_id = str(op.get("id")) if op.get("id") is not None else ""
                    text = str(op.get("text") or "").strip()
                    real_id = id_map.get(local_id)

                    if ev_type == "UPDATE" and real_id and text:
                        store.update(real_id, text=text)
                        events.append({"id": real_id, "memory": text, "event": "UPDATE"})
                    elif ev_type == "DELETE" and real_id:
                        store.delete(real_id)
                        events.append({"id": real_id, "memory": text, "event": "DELETE"})
                    elif ev_type == "ADD" and text:
                        res = store.add(
                            text,
                            user_id=user_id,
                            infer=False,
                            metadata={"memory_type": "semantic", "timestamp": datetime.now(timezone.utc).isoformat()},
                        )
                        events.extend(_normalize_mem0_list(res))
                    elif ev_type == "NONE":
                        events.append({"id": real_id or "", "memory": text, "event": "NONE"})

        for ev in events:
            record = {**ev, "layer": "semantic", "timestamp": datetime.now(timezone.utc).isoformat()}
            self.mutation_log.append(record)
            self.event_bus.emit(
                "mem0_mutation",
                "semantic",
                f"Semantic {ev.get('event', 'ADD')}: {ev.get('memory', '')}",
                trace_group_id=trace_group_id,
                user_id=user_id,
                payload=record,
            )
        return events

    @staticmethod
    def _parse_reconcile_ops(raw_content: str, fallback_facts: list[str]) -> list[dict[str, Any]]:
        try:
            parsed = json.loads(clean_json_text(raw_content))
            ops = parsed.get("operations") or parsed.get("memory") or []
            if isinstance(ops, list) and ops:
                return [op for op in ops if isinstance(op, dict)]
        except Exception:
            pass
        return [{"event": "ADD", "id": None, "text": f} for f in fallback_facts]

    def _consolidate_turns_to_episodic(
        self,
        turns: list[WorkingTurn],
        *,
        user_id: str,
        run_id: str,
        outcome: str = "completed",
        trace_group_id: str = "",
    ) -> list[dict[str, Any]]:
        if not turns:
            return []
        transcript = "\n".join(f"{t.role}: {t.content}" for t in turns)
        episodes = self._extract_facts_json(
            transcript,
            self.config.episodic.custom_extraction_prompt,
        )
        if not episodes:
            episodes = [f"Session {run_id} ({outcome}): {turns[0].content[:160]}"]

        store = self._get_store("episodic")
        now_iso = datetime.now(timezone.utc).isoformat()
        events: list[dict[str, Any]] = []
        for ep in episodes:
            res = store.add(
                ep,
                user_id=user_id,
                run_id=run_id,
                infer=False,
                metadata={
                    "memory_type": "episodic",
                    "session_id": run_id,
                    "timestamp": now_iso,
                    "outcome": outcome,
                },
            )
            for ev in _normalize_mem0_list(res):
                ev_rec = {**ev, "layer": "episodic", "timestamp": now_iso, "session_id": run_id}
                events.append(ev_rec)
                self.mutation_log.append(ev_rec)
                self.event_bus.emit(
                    "episodic_write",
                    "episodic",
                    f"Recorded Episode ({run_id}): {ev.get('memory', '')}",
                    trace_group_id=trace_group_id,
                    user_id=user_id,
                    run_id=run_id,
                    payload=ev_rec,
                )
        return events

    @staticmethod
    def _looks_like_procedural_feedback(message: str) -> bool:
        low = message.lower()
        return any(cue in low for cue in _FEEDBACK_CUES)

    def _extract_and_store_procedural(
        self,
        message: str,
        *,
        agent_id: str,
        trace_group_id: str = "",
    ) -> list[dict[str, Any]]:
        rules = self._extract_facts_json(
            message,
            self.config.procedural.custom_rule_extraction_prompt,
        )
        if not rules:
            rules = [message.strip()]

        store = self._get_store("procedural")
        now_iso = datetime.now(timezone.utc).isoformat()
        events: list[dict[str, Any]] = []
        for rule in rules:
            res = store.add(
                rule,
                agent_id=agent_id,
                infer=self.config.procedural.infer_on_add,
                metadata={
                    "memory_type": "procedural",
                    "pinned": True,
                    "timestamp": now_iso,
                    "source": "feedback_distillation",
                },
            )
            for ev in _normalize_mem0_list(res):
                ev_rec = {**ev, "layer": "procedural", "timestamp": now_iso}
                events.append(ev_rec)
                self.mutation_log.append(ev_rec)
                self.event_bus.emit(
                    "procedural_learn",
                    "procedural",
                    f"Learned Procedural Rule: {ev.get('memory', '')}",
                    trace_group_id=trace_group_id,
                    agent_id=agent_id,
                    payload=ev_rec,
                )
        return events

    # ---------------- Manual Lifecycle & CRUD ----------------

    def consolidate_session(
        self,
        user_id: str,
        agent_id: str,
        run_id: str,
        trace_group_id: str = "",
    ) -> dict[str, Any]:
        state = self.working.get_state(user_id, run_id)
        if not state.turns:
            return {"status": "empty", "episodic_events": [], "semantic_events": []}
        transcript = "\n".join(f"{t.role}: {t.content}" for t in state.turns)
        ep_events = self._consolidate_turns_to_episodic(
            state.turns,
            user_id=user_id,
            run_id=run_id,
            outcome="session_consolidated",
            trace_group_id=trace_group_id,
        )
        sem_events: list[dict[str, Any]] = []
        if self.config.semantic.enabled:
            sem_events = self._extract_and_reconcile_semantic(
                transcript,
                user_id=user_id,
                trace_group_id=trace_group_id,
            )
        self.sync_snapshots(user_id, agent_id, run_id, trace_group_id=trace_group_id)
        return {
            "status": "consolidated",
            "turns_processed": len(state.turns),
            "episodic_events": ep_events,
            "semantic_events": sem_events,
        }

    def reset_working(
        self,
        user_id: str,
        run_id: str,
        *,
        clear_scratchpad: bool = True,
        trace_group_id: str = "",
    ) -> None:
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
        if layer not in ("episodic", "semantic", "procedural"):
            raise ValueError(f"Unsupported persistent layer: {layer}")
        store = self._get_store(layer)
        now_iso = datetime.now(timezone.utc).isoformat()
        meta = {"memory_type": layer, "timestamp": now_iso, **(metadata or {})}

        if layer == "procedural":
            meta.setdefault("pinned", True)
            res = store.add(
                content,
                agent_id=agent_id,
                infer=self.config.procedural.infer_on_add if infer is None else infer,
                metadata=meta,
            )
        elif layer == "episodic":
            meta.setdefault("session_id", run_id)
            res = store.add(
                content,
                user_id=user_id,
                run_id=run_id,
                infer=False if infer is None else infer,
                metadata=meta,
            )
        else:
            if infer:
                return self._extract_and_reconcile_semantic(content, user_id=user_id)
            res = store.add(content, user_id=user_id, infer=False, metadata=meta)

        events = _normalize_mem0_list(res)
        for ev in events:
            rec = {**ev, "layer": layer, "timestamp": now_iso}
            self.mutation_log.append(rec)
            self.event_bus.emit("manual_add", layer, f"Added {layer}: {ev.get('memory', content)}", payload=rec)
        if self.config.storage.auto_snapshot_on_write:
            self.sync_snapshots(user_id, agent_id, run_id)
        return events

    def list_memories(self, *, user_id: str, agent_id: str, run_id: str) -> dict[str, Any]:
        wm = self.working.get_state(user_id, run_id).to_dict()
        wm["max_turns"] = self.config.working.max_turns
        wm["max_tokens"] = self.config.working.max_tokens

        episodic = _normalize_mem0_list(
            self._get_store("episodic").get_all(filters={"user_id": user_id}, top_k=100)
        )
        semantic = _normalize_mem0_list(
            self._get_store("semantic").get_all(filters={"user_id": user_id}, top_k=100)
        )
        procedural = _normalize_mem0_list(
            self._get_store("procedural").get_all(filters={"agent_id": agent_id}, top_k=100)
        )
        return {
            "working": wm,
            "working_sessions": self.working.list_sessions(user_id),
            "episodic": episodic,
            "semantic": semantic,
            "procedural": procedural,
            "mutation_log": self.mutation_log[-40:],
        }

    def update_memory(self, layer: str, memory_id: str, content: str) -> dict[str, Any]:
        if layer not in ("episodic", "semantic", "procedural"):
            raise ValueError(f"Unsupported layer: {layer}")
        res = self._get_store(layer).update(memory_id, text=content)
        rec = {"id": memory_id, "memory": content, "event": "UPDATE", "layer": layer}
        self.mutation_log.append(rec)
        self.event_bus.emit("manual_update", layer, f"Updated {layer} {memory_id[:8]}", payload=rec)
        return res

    def delete_memory(self, layer: str, memory_id: str) -> bool:
        if layer not in ("episodic", "semantic", "procedural"):
            raise ValueError(f"Unsupported layer: {layer}")
        self._get_store(layer).delete(memory_id)
        rec = {"id": memory_id, "event": "DELETE", "layer": layer}
        self.mutation_log.append(rec)
        self.event_bus.emit("manual_delete", layer, f"Deleted {layer} {memory_id[:8]}", payload=rec)
        return True

    def sync_snapshots(
        self,
        user_id: str,
        agent_id: str,
        run_id: str,
        trace_group_id: str = "",
    ) -> list[dict[str, Any]]:
        """Persist S3-layout JSON snapshots of all 4 cognitive memory tiers to ObjectStoreBackend."""
        all_data = self.list_memories(user_id=user_id, agent_id=agent_id, run_id=run_id)
        written: list[dict[str, Any]] = []
        mapping = {
            f"users/{user_id}/working/{run_id}.json": all_data["working"],
            f"users/{user_id}/episodic/timeline.json": all_data["episodic"],
            f"users/{user_id}/semantic/facts.json": all_data["semantic"],
            f"agents/{agent_id}/procedural/rules.json": all_data["procedural"],
        }
        for key, payload in mapping.items():
            meta = self.object_store.put_json(key, payload)
            written.append(
                {
                    "key": meta.key,
                    "size_bytes": meta.size_bytes,
                    "etag": meta.etag,
                    "backend": meta.backend,
                }
            )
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
