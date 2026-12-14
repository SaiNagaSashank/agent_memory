"""Real-time EventBus for streaming pipeline & memory updates to the Live Data-Flow Monitor."""

from __future__ import annotations

import asyncio
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any, AsyncIterator

from pydantic import BaseModel, Field

from agent_memory.storage import ObjectStoreBackend


class PipelineEvent(BaseModel):
    """Structured telemetry event emitted on every memory & context operation."""

    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    trace_group_id: str = ""
    event_type: str
    stage: str
    status: str = "completed"
    user_id: str = ""
    agent_id: str = ""
    run_id: str = ""
    summary: str = ""
    duration_ms: float | None = None
    delta_tokens: int | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class EventBus:
    """Thread-safe event bus with bounded history and async SSE subscribers."""

    def __init__(
        self,
        max_history: int = 400,
        object_store: ObjectStoreBackend | None = None,
        persist_audit_log: bool = True,
    ) -> None:
        self._history: deque[PipelineEvent] = deque(maxlen=max_history)
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[PipelineEvent]]] = []
        self._lock = threading.Lock()
        self.object_store = object_store
        self.persist_audit_log = persist_audit_log

    def set_object_store(self, object_store: ObjectStoreBackend | None) -> None:
        self.object_store = object_store

    def emit(
        self,
        event_type: str,
        stage: str,
        summary: str,
        *,
        status: str = "completed",
        trace_group_id: str = "",
        user_id: str = "",
        agent_id: str = "",
        run_id: str = "",
        duration_ms: float | None = None,
        delta_tokens: int | None = None,
        payload: dict[str, Any] | None = None,
        persist: bool = True,
    ) -> PipelineEvent:
        event = PipelineEvent(
            trace_group_id=trace_group_id,
            event_type=event_type,
            stage=stage,
            status=status,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            summary=summary,
            duration_ms=duration_ms,
            delta_tokens=delta_tokens,
            payload=payload or {},
        )
        with self._lock:
            self._history.append(event)
            subscribers = list(self._subscribers)

        for loop, queue in subscribers:
            if loop.is_closed():
                continue
            loop.call_soon_threadsafe(self._safe_put, queue, event)

        if persist and self.persist_audit_log and self.object_store is not None:
            try:
                self.object_store.append_jsonl("events/audit_log.jsonl", event.model_dump())
            except Exception:
                # Never let audit-log persistence break interactive execution.
                pass

        return event

    @staticmethod
    def _safe_put(queue: asyncio.Queue[PipelineEvent], event: PipelineEvent) -> None:
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            pass

    def history(self, limit: int = 120, stage: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            events = list(self._history)
        if stage:
            events = [e for e in events if e.stage == stage]
        return [e.model_dump() for e in events[-limit:]]

    def clear(self) -> None:
        with self._lock:
            self._history.clear()

    def add_subscriber(self, maxsize: int = 256) -> asyncio.Queue[PipelineEvent]:
        """Register a queue on the running loop. Pair with `remove_subscriber`.

        Waiting on ``queue.get()`` with a timeout is cancellation-safe, unlike
        cancelling an async generator's ``__anext__`` (which closes the generator).
        """
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[PipelineEvent] = asyncio.Queue(maxsize=maxsize)
        with self._lock:
            self._subscribers.append((loop, queue))
        return queue

    def remove_subscriber(self, queue: asyncio.Queue[PipelineEvent]) -> None:
        with self._lock:
            self._subscribers = [entry for entry in self._subscribers if entry[1] is not queue]

    async def subscribe(self) -> AsyncIterator[PipelineEvent]:
        queue = self.add_subscriber()
        try:
            while True:
                event = await queue.get()
                yield event
        finally:
            self.remove_subscriber(queue)
