"""Amazon Bedrock AgentCore Memory interop: import long-term records into Mem0.

AgentCore stores long-term memory as *records* produced by *strategies*
(SEMANTIC, USER_PREFERENCE, SUMMARIZATION, EPISODIC, CUSTOM). Each record lives
under one or more namespaces built from the strategy's namespace templates,
e.g. ``/strategies/{memoryStrategyId}/actors/{actorId}/sessions/{sessionId}``.

The importer:
  1. reads the strategies from ``GetMemory`` (control plane),
  2. enumerates actors (``ListActors``) and, when a template needs it, sessions,
  3. expands each template into concrete namespaces and pages through
     ``ListMemoryRecords``,
  4. writes each record into the matching Mem0 layer with ``infer=False`` (the text
     was already extracted by AgentCore), keeping the AgentCore record id, strategy,
     namespace, and original timestamp in metadata.

Re-running is idempotent: records whose ``agentcore_record_id`` is already present
in the target layer are skipped.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Iterator

from agent_memory.memory_manager import CognitiveMemoryManager

STRATEGY_LAYER: dict[str, str] = {
    "SEMANTIC": "semantic",
    "USER_PREFERENCE": "semantic",
    "CUSTOM": "semantic",
    "SUMMARIZATION": "episodic",
    "EPISODIC": "episodic",
}

_PLACEHOLDER_RE = re.compile(r"\{(\w+)\}")


def _iso(value: Any) -> str:
    if isinstance(value, datetime):
        return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).isoformat()
    return str(value) if value else datetime.now(timezone.utc).isoformat()


def strategy_type(strategy: dict[str, Any]) -> str:
    return str(strategy.get("type") or (strategy.get("configuration") or {}).get("type") or "CUSTOM").upper()


def strategy_templates(strategy: dict[str, Any]) -> list[str]:
    return list(strategy.get("namespaceTemplates") or strategy.get("namespaces") or [])


def expand_namespace(template: str, *, strategy_id: str, actor_id: str, session_ids: Iterable[str] = ()) -> list[tuple[str, str | None]]:
    """Expand a namespace template into concrete ``(namespace, session_id)`` pairs."""
    needed = set(_PLACEHOLDER_RE.findall(template))
    base = template.replace("{memoryStrategyId}", strategy_id).replace("{strategyId}", strategy_id)
    base = base.replace("{actorId}", actor_id)
    if "sessionId" in needed:
        return [(base.replace("{sessionId}", sid), sid) for sid in session_ids]
    if _PLACEHOLDER_RE.search(base):
        return []  # unknown placeholder; skip rather than query a wrong namespace
    return [(base, None)]


def render_record_text(text: str) -> tuple[str, dict[str, Any]]:
    """AgentCore stores some strategy outputs as JSON strings; flatten them for retrieval."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return text, {}
    if not isinstance(data, dict):
        return text, {}
    extra: dict[str, Any] = {}
    if isinstance(data.get("categories"), list):
        extra["categories"] = data["categories"]
    if data.get("preference"):
        rendered = f"User preference: {data['preference']}"
        if data.get("context"):
            rendered += f" (context: {data['context']})"
        return rendered, extra
    parts = [f"{k}: {v}" for k, v in data.items() if isinstance(v, (str, int, float)) and str(v).strip()]
    return ("; ".join(parts) or text), extra


class AgentCoreMemoryClient:
    """Thin paginating wrapper over the `bedrock-agentcore` and `bedrock-agentcore-control` clients."""

    def __init__(self, memory_id: str, *, region: str = "us-east-1", data_client: Any = None, control_client: Any = None) -> None:
        self.memory_id = memory_id
        if data_client is None or control_client is None:
            import boto3

            data_client = data_client or boto3.client("bedrock-agentcore", region_name=region)
            control_client = control_client or boto3.client("bedrock-agentcore-control", region_name=region)
        self.data = data_client
        self.control = control_client

    def strategies(self) -> list[dict[str, Any]]:
        memory = self.control.get_memory(memoryId=self.memory_id)["memory"]
        return list(memory.get("strategies") or [])

    def _paged(self, op: str, result_key: str, **params: Any) -> Iterator[dict[str, Any]]:
        token: str | None = None
        while True:
            call = dict(params)
            if token:
                call["nextToken"] = token
            resp = getattr(self.data, op)(**call)
            yield from resp.get(result_key) or []
            token = resp.get("nextToken")
            if not token:
                return

    def actors(self) -> list[str]:
        return [a["actorId"] for a in self._paged("list_actors", "actorSummaries", memoryId=self.memory_id, maxResults=100)]

    def sessions(self, actor_id: str) -> list[str]:
        return [
            s["sessionId"]
            for s in self._paged("list_sessions", "sessionSummaries", memoryId=self.memory_id, actorId=actor_id, maxResults=100)
        ]

    def records(self, namespace: str, strategy_id: str | None = None) -> Iterator[dict[str, Any]]:
        params: dict[str, Any] = {"memoryId": self.memory_id, "namespace": namespace, "maxResults": 100}
        if strategy_id:
            params["memoryStrategyId"] = strategy_id
        yield from self._paged("list_memory_records", "memoryRecordSummaries", **params)

    def create_event(self, actor_id: str, session_id: str, messages: list[tuple[str, str]]) -> dict[str, Any]:
        return self.data.create_event(
            memoryId=self.memory_id,
            actorId=actor_id,
            sessionId=session_id,
            eventTimestamp=datetime.now(timezone.utc),
            payload=[{"conversational": {"content": {"text": text}, "role": role.upper()}} for role, text in messages],
        )

    def retrieve(self, namespace: str, query: str, *, top_k: int = 5, strategy_id: str | None = None) -> list[dict[str, Any]]:
        criteria: dict[str, Any] = {"searchQuery": query, "topK": top_k}
        if strategy_id:
            criteria["memoryStrategyId"] = strategy_id
        resp = self.data.retrieve_memory_records(memoryId=self.memory_id, namespace=namespace, searchCriteria=criteria)
        return list(resp.get("memoryRecordSummaries") or [])


@dataclass
class ImportReport:
    memory_id: str
    dry_run: bool
    strategies: list[dict[str, Any]] = field(default_factory=list)
    actors: int = 0
    namespaces_scanned: int = 0
    records_seen: int = 0
    imported: int = 0
    skipped_existing: int = 0
    by_layer: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class AgentCoreImporter:
    def __init__(
        self,
        manager: CognitiveMemoryManager,
        client: AgentCoreMemoryClient,
        *,
        agent_id: str = "agentcore_import",
        user_prefix: str = "",
        layer_overrides: dict[str, str] | None = None,
    ) -> None:
        self.manager = manager
        self.client = client
        self.agent_id = agent_id
        self.user_prefix = user_prefix
        self.layer_map = {**STRATEGY_LAYER, **{k.upper(): v for k, v in (layer_overrides or {}).items()}}
        self._existing: dict[tuple[str, str], set[str]] = {}

    def _existing_ids(self, layer: str, user_id: str) -> set[str]:
        key = (layer, user_id)
        if key not in self._existing:
            store = self.manager.store_for(layer)
            filters = {"agent_id": self.agent_id} if layer == "procedural" else {"user_id": user_id}
            items = store.get_all(filters=filters, top_k=5000, show_expired=True)
            ids = set()
            for item in (items.get("results", []) if isinstance(items, dict) else items or []):
                rid = (item.get("metadata") or {}).get("agentcore_record_id")
                if rid:
                    ids.add(rid)
            self._existing[key] = ids
        return self._existing[key]

    def run(self, *, dry_run: bool = False, actor_ids: list[str] | None = None, max_records: int | None = None) -> ImportReport:
        report = ImportReport(memory_id=self.client.memory_id, dry_run=dry_run)
        strategies = self.client.strategies()
        actors = actor_ids or self.client.actors()
        report.actors = len(actors)
        seen: set[str] = set()
        session_cache: dict[str, list[str]] = {}

        for strat in strategies:
            sid = strat.get("strategyId") or strat.get("memoryStrategyId") or ""
            stype = strategy_type(strat)
            layer = self.layer_map.get(stype, "semantic")
            templates = strategy_templates(strat)
            report.strategies.append({"strategy_id": sid, "type": stype, "layer": layer, "templates": templates})

            for actor in actors:
                if any("{sessionId}" in t for t in templates) and actor not in session_cache:
                    session_cache[actor] = self.client.sessions(actor)
                user_id = f"{self.user_prefix}{actor}"
                for template in templates:
                    for namespace, session_id in expand_namespace(
                        template, strategy_id=sid, actor_id=actor, session_ids=session_cache.get(actor, [])
                    ):
                        report.namespaces_scanned += 1
                        try:
                            records = list(self.client.records(namespace, sid))
                        except Exception as exc:  # noqa: BLE001 - keep importing other namespaces
                            report.errors.append(f"{namespace}: {type(exc).__name__}: {exc}")
                            continue
                        for rec in records:
                            rid = rec.get("memoryRecordId")
                            if not rid or rid in seen:
                                continue
                            seen.add(rid)
                            report.records_seen += 1
                            if rid in self._existing_ids(layer, user_id):
                                report.skipped_existing += 1
                                continue
                            if max_records is not None and report.imported >= max_records:
                                continue
                            if not dry_run:
                                try:
                                    self._write(layer, rec, user_id=user_id, strategy_id=sid, strategy_type=stype,
                                                namespace=namespace, session_id=session_id)
                                except Exception as exc:  # noqa: BLE001
                                    report.errors.append(f"{rid}: {type(exc).__name__}: {exc}")
                                    continue
                                self._existing_ids(layer, user_id).add(rid)
                            report.imported += 1
                            report.by_layer[layer] = report.by_layer.get(layer, 0) + 1
        return report

    def _write(self, layer: str, rec: dict[str, Any], *, user_id: str, strategy_id: str, strategy_type: str,
               namespace: str, session_id: str | None) -> None:
        text, extra = render_record_text(str((rec.get("content") or {}).get("text") or ""))
        if not text.strip():
            return
        created = _iso(rec.get("createdAt") or rec.get("timestamp"))
        metadata: dict[str, Any] = {
            "memory_type": layer,
            "source": "agentcore",
            "agentcore_record_id": rec["memoryRecordId"],
            "agentcore_strategy_id": strategy_id,
            "agentcore_strategy_type": strategy_type,
            "agentcore_namespace": namespace,
            "timestamp": created,
            **extra,
        }
        for key, value in (rec.get("metadata") or {}).items():
            if isinstance(value, dict) and "stringValue" in value:
                metadata[f"agentcore_meta_{key}"] = value["stringValue"]
        store = self.manager.store_for(layer)
        if layer == "procedural":
            metadata["pinned"] = True
            store.add(text, agent_id=self.agent_id, infer=False, metadata=metadata)
        elif layer == "episodic":
            metadata["session_id"] = session_id or ""
            store.add(text, user_id=user_id, run_id=session_id or None, infer=False, metadata=metadata)
        else:
            if strategy_type == "USER_PREFERENCE":
                metadata["category"] = "preference"
            store.add(text, user_id=user_id, infer=False, metadata=metadata)
