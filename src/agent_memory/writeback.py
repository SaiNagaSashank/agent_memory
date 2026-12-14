"""Background writeback queue: runs Mem0 extraction off the chat request path.

AgentCore Memory extracts long-term records asynchronously after `CreateEvent`.
This queue gives the same behavior: the chat reply returns as soon as the LLM
answers and Working Memory is updated, while semantic/episodic/procedural
extraction runs on a worker thread.

A single worker processes jobs in FIFO order. That keeps every user's writes
ordered (turn N's facts land before turn N+1's) and keeps embedded Qdrant,
which is not thread-safe, to one writer.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from agent_memory.event_bus import EventBus


class WritebackBackpressureError(RuntimeError):
    """Raised when the queue is full; callers should surface HTTP 503 and let clients retry."""


@dataclass
class WritebackJob:
    job_id: str
    kind: str
    user_id: str
    agent_id: str
    run_id: str
    trace_group_id: str
    status: str = "queued"  # queued | running | done | failed
    attempts: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: str | None = None
    finished_at: str | None = None
    queue_wait_ms: float | None = None
    duration_ms: float | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    _fn: Callable[[], dict[str, Any]] | None = field(default=None, repr=False)
    _enqueued_at: float = field(default_factory=time.perf_counter, repr=False)
    _done: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self, include_result: bool = True) -> dict[str, Any]:
        data = {
            "job_id": self.job_id,
            "kind": self.kind,
            "user_id": self.user_id,
            "agent_id": self.agent_id,
            "run_id": self.run_id,
            "trace_group_id": self.trace_group_id,
            "status": self.status,
            "attempts": self.attempts,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "queue_wait_ms": self.queue_wait_ms,
            "duration_ms": self.duration_ms,
            "error": self.error,
        }
        if include_result:
            data["result"] = self.result
        return data


class WritebackQueue:
    """Bounded FIFO job queue with one daemon worker and job status tracking."""

    def __init__(
        self,
        event_bus: EventBus,
        *,
        max_queue: int = 256,
        max_retries: int = 1,
        retry_backoff_s: float = 2.0,
        retain_jobs: int = 300,
    ) -> None:
        self.event_bus = event_bus
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s
        self._queue: queue.Queue[WritebackJob | None] = queue.Queue(maxsize=max_queue)
        self._jobs: OrderedDict[str, WritebackJob] = OrderedDict()
        self._retain = retain_jobs
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._in_flight = 0
        self._worker: threading.Thread | None = None
        self._stopping = False

    # ---------------- submission ----------------

    def submit(
        self,
        kind: str,
        fn: Callable[[], dict[str, Any]],
        *,
        user_id: str = "",
        agent_id: str = "",
        run_id: str = "",
        trace_group_id: str = "",
    ) -> WritebackJob:
        job = WritebackJob(
            job_id=uuid.uuid4().hex[:12],
            kind=kind,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            trace_group_id=trace_group_id,
            _fn=fn,
        )
        with self._lock:
            if self._stopping:
                raise WritebackBackpressureError("Writeback queue is shutting down.")
            self._ensure_worker()
            try:
                self._queue.put_nowait(job)
            except queue.Full as exc:
                raise WritebackBackpressureError(
                    f"Writeback queue is full ({self._queue.maxsize} jobs pending). Retry shortly."
                ) from exc
            self._in_flight += 1
            self._jobs[job.job_id] = job
            while len(self._jobs) > self._retain:
                oldest_id, oldest = next(iter(self._jobs.items()))
                if oldest.status in ("queued", "running"):
                    break
                self._jobs.pop(oldest_id)

        self.event_bus.emit(
            "writeback_queued",
            "consolidation",
            f"Queued {kind} writeback job {job.job_id} ({self.pending_count()} pending)",
            status="started",
            trace_group_id=trace_group_id,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            payload={"job_id": job.job_id, "kind": kind},
        )
        return job

    def _ensure_worker(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._run, name="mem0-writeback", daemon=True)
            self._worker.start()

    # ---------------- worker ----------------

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                self._queue.task_done()
                return
            try:
                self._execute(job)
            finally:
                self._queue.task_done()
                with self._lock:
                    self._in_flight -= 1
                    self._idle.notify_all()

    def _execute(self, job: WritebackJob) -> None:
        job.status = "running"
        job.started_at = datetime.now(timezone.utc).isoformat()
        job.queue_wait_ms = round((time.perf_counter() - job._enqueued_at) * 1000, 2)
        t0 = time.perf_counter()
        last_error = ""
        while job.attempts <= self.max_retries:
            job.attempts += 1
            try:
                assert job._fn is not None
                job.result = job._fn()
                job.status = "done"
                break
            except Exception as exc:  # noqa: BLE001 - job isolation: one bad job must not kill the worker
                last_error = f"{type(exc).__name__}: {exc}"
                if job.attempts <= self.max_retries:
                    time.sleep(self.retry_backoff_s * job.attempts)
                else:
                    job.status = "failed"
                    job.error = last_error
                    job.result = {"traceback": traceback.format_exc(limit=6)}
        job.duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        job.finished_at = datetime.now(timezone.utc).isoformat()
        job._fn = None
        job._done.set()

        if job.status == "done":
            res = job.result or {}
            counts = {
                k: len(res.get(k) or [])
                for k in ("semantic_events", "episodic_events", "procedural_events")
            }
            self.event_bus.emit(
                "writeback_done",
                "consolidation",
                (
                    f"Writeback {job.job_id} done in {job.duration_ms}ms "
                    f"(S:{counts['semantic_events']} E:{counts['episodic_events']} P:{counts['procedural_events']})"
                ),
                trace_group_id=job.trace_group_id,
                user_id=job.user_id,
                agent_id=job.agent_id,
                run_id=job.run_id,
                duration_ms=job.duration_ms,
                payload={"job": job.to_dict(include_result=False), "counts": counts},
            )
        else:
            self.event_bus.emit(
                "writeback_failed",
                "consolidation",
                f"Writeback {job.job_id} failed after {job.attempts} attempt(s): {last_error}",
                status="failed",
                trace_group_id=job.trace_group_id,
                user_id=job.user_id,
                agent_id=job.agent_id,
                run_id=job.run_id,
                duration_ms=job.duration_ms,
                payload={"job": job.to_dict(include_result=False)},
            )

    # ---------------- inspection & synchronization ----------------

    def get(self, job_id: str) -> WritebackJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self, limit: int = 50) -> list[WritebackJob]:
        with self._lock:
            jobs = list(self._jobs.values())
        return jobs[-limit:][::-1]

    def pending_count(self) -> int:
        with self._lock:
            return self._in_flight

    def wait(self, job_id: str, timeout: float = 300.0) -> WritebackJob | None:
        job = self.get(job_id)
        if job is None:
            return None
        job._done.wait(timeout)
        return job

    def wait_idle(self, timeout: float = 300.0) -> bool:
        """Block until every queued job has finished. Returns False on timeout."""
        deadline = time.monotonic() + timeout
        with self._lock:
            while self._in_flight > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._idle.wait(remaining)
        return True

    def run_ordered(self, kind: str, fn: Callable[[], dict[str, Any]], *, timeout: float = 300.0, **scope: str) -> dict[str, Any]:
        """Run `fn` on the worker after everything already queued, and wait for its result."""
        job = self.submit(kind, fn, **scope)
        finished = self.wait(job.job_id, timeout=timeout)
        if finished is None or finished.status == "queued" or finished.status == "running":
            raise TimeoutError(f"Writeback job {job.job_id} did not finish within {timeout}s")
        if finished.status == "failed":
            raise RuntimeError(finished.error or "writeback job failed")
        return finished.result or {}

    def shutdown(self, timeout: float = 30.0) -> None:
        """Drain pending jobs (up to `timeout`) and stop the worker."""
        with self._lock:
            self._stopping = True
            worker = self._worker
        if worker is None or not worker.is_alive():
            return
        self.wait_idle(timeout)
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            return
        worker.join(timeout=5)
