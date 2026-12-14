"""Working Memory backed by LangGraph's Postgres checkpointer (open-source, MIT).

LangGraph persists short-term "thread" state through checkpointers; it is the same
mechanism AWS exposes as `AgentCoreMemorySaver`. Here each (user_id, run_id) session
is one LangGraph thread whose state holds the conversation messages plus the goal and
scratchpad. Messages merge with LangGraph's `add_messages` reducer and are evicted with
`RemoveMessage`, so the stored state is exactly what LangGraph itself would keep.

This class has the same interface as `WorkingMemoryStore` (SQLite), so the two are
interchangeable via ``WORKING_BACKEND=sqlite|langgraph_postgres`` and rollback is a
config change.
"""

from __future__ import annotations

import operator
import threading
import uuid
from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict
from urllib.parse import quote, unquote

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from agent_memory.working_memory import WorkingSessionState, WorkingTurn, estimate_tokens

_META_KEY = "agent_memory"
_NODE = "working_memory"


class _WorkingState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    goal: str
    scratchpad: dict[str, Any]
    total_turns_seen: Annotated[int, operator.add]
    user_id: str
    run_id: str
    updated_at: str


def thread_id_for(user_id: str, run_id: str) -> str:
    return f"wm/{quote(user_id, safe='')}/{quote(run_id, safe='')}"


def _parse_thread_id(thread_id: str) -> tuple[str, str] | None:
    parts = thread_id.split("/")
    if len(parts) != 3 or parts[0] != "wm":
        return None
    return unquote(parts[1]), unquote(parts[2])


def _to_message(role: str, content: str, turn_id: str, meta: dict[str, Any]) -> BaseMessage:
    cls = {"user": HumanMessage, "assistant": AIMessage}.get(role, SystemMessage)
    return cls(content=content, id=turn_id, additional_kwargs={_META_KEY: meta})


def _to_turn(msg: BaseMessage) -> WorkingTurn:
    meta = (msg.additional_kwargs or {}).get(_META_KEY, {})
    role = {"human": "user", "ai": "assistant"}.get(msg.type, msg.type)
    content = msg.content if isinstance(msg.content, str) else str(msg.content)
    return WorkingTurn(
        turn_id=str(msg.id),
        role=role,
        content=content,
        tokens=int(meta.get("tokens", estimate_tokens(content))),
        timestamp=str(meta.get("timestamp", "")),
        metadata=dict(meta.get("metadata", {})),
    )


class LangGraphWorkingMemoryStore:
    """Drop-in replacement for `WorkingMemoryStore` using a LangGraph checkpointer."""

    backend_name = "langgraph_postgres"

    def __init__(self, checkpointer: Any, *, prune_history: bool = True, pool: Any = None) -> None:
        self.checkpointer = checkpointer
        self.prune_history = prune_history
        self._pool = pool
        self._lock = threading.Lock()
        builder = StateGraph(_WorkingState)
        builder.add_node(_NODE, lambda state: {})
        builder.add_edge(START, _NODE)
        builder.add_edge(_NODE, END)
        self.graph = builder.compile(checkpointer=checkpointer)

    @classmethod
    def from_postgres_url(cls, url: str, *, prune_history: bool = True, pool_size: int = 8) -> "LangGraphWorkingMemoryStore":
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        pool = ConnectionPool(
            conninfo=url,
            min_size=1,
            max_size=pool_size,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            open=True,
        )
        saver = PostgresSaver(pool)
        saver.setup()  # idempotent: creates/migrates LangGraph's checkpoint tables
        return cls(saver, prune_history=prune_history, pool=pool)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()

    # ---------------- helpers ----------------

    @staticmethod
    def _config(user_id: str, run_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id_for(user_id, run_id)}}

    def _values(self, user_id: str, run_id: str) -> dict[str, Any]:
        return dict(self.graph.get_state(self._config(user_id, run_id)).values or {})

    def _write(self, user_id: str, run_id: str, values: dict[str, Any]) -> None:
        values = {**values, "user_id": user_id, "run_id": run_id,
                  "updated_at": datetime.now(timezone.utc).isoformat()}
        self.graph.update_state(self._config(user_id, run_id), values, as_node=_NODE)
        if self.prune_history and hasattr(self.checkpointer, "prune"):
            try:
                # Working memory needs the current state, not LangGraph's full time-travel history.
                self.checkpointer.prune([thread_id_for(user_id, run_id)], strategy="keep_latest")
            except NotImplementedError:
                pass

    def _state_from_values(self, user_id: str, run_id: str, values: dict[str, Any]) -> WorkingSessionState:
        turns = [_to_turn(m) for m in values.get("messages", [])]
        scratchpad = dict(values.get("scratchpad") or {})
        import json

        return WorkingSessionState(
            user_id=user_id,
            run_id=run_id,
            goal=str(values.get("goal") or ""),
            scratchpad=scratchpad,
            turns=turns,
            total_tokens=sum(t.tokens for t in turns) + estimate_tokens(json.dumps(scratchpad)),
            total_turns_seen=int(values.get("total_turns_seen") or 0),
            updated_at=str(values.get("updated_at") or datetime.now(timezone.utc).isoformat()),
        )

    # ---------------- WorkingMemoryStore interface ----------------

    def get_state(self, user_id: str, run_id: str) -> WorkingSessionState:
        return self._state_from_values(user_id, run_id, self._values(user_id, run_id))

    def append_turn(
        self,
        user_id: str,
        run_id: str,
        role: str,
        content: str,
        *,
        max_turns: int,
        max_tokens: int,
        metadata: dict[str, Any] | None = None,
    ) -> list[WorkingTurn]:
        now = datetime.now(timezone.utc).isoformat()
        turn_id = uuid.uuid4().hex[:12]
        meta = {"timestamp": now, "tokens": estimate_tokens(content), "metadata": metadata or {}}
        new_msg = _to_message(role, content, turn_id, meta)

        with self._lock:
            existing = list(self._values(user_id, run_id).get("messages", []))
            window = [*existing, new_msg]
            tokens = [int((m.additional_kwargs or {}).get(_META_KEY, {}).get("tokens", 0)) for m in window]
            total = sum(tokens)
            evict: list[BaseMessage] = []
            # Same policy as the SQLite store: drop oldest until both limits hold, keep >= 1.
            while len(window) - len(evict) > 1 and (len(window) - len(evict) > max_turns or total > max_tokens):
                oldest = window[len(evict)]
                total -= tokens[len(evict)]
                evict.append(oldest)
            update: dict[str, Any] = {
                "messages": [new_msg, *[RemoveMessage(id=str(m.id)) for m in evict]],
                "total_turns_seen": 1 if role == "user" else 0,
            }
            self._write(user_id, run_id, update)
        return [_to_turn(m) for m in evict]

    def update_scratchpad(
        self,
        user_id: str,
        run_id: str,
        *,
        updates: dict[str, Any] | None = None,
        goal: str | None = None,
        replace_scratchpad: bool = False,
    ) -> WorkingSessionState:
        with self._lock:
            values = self._values(user_id, run_id)
            pad = {} if replace_scratchpad else dict(values.get("scratchpad") or {})
            if updates:
                for k, v in updates.items():
                    if v is None:
                        pad.pop(k, None)
                    else:
                        pad[k] = v
                if "current_goal" in updates and goal is None and updates["current_goal"]:
                    goal = str(updates["current_goal"])
            new_goal = str(values.get("goal") or "") if goal is None else goal
            self._write(user_id, run_id, {"scratchpad": pad, "goal": new_goal, "total_turns_seen": 0})
        return self.get_state(user_id, run_id)

    def clear_session(self, user_id: str, run_id: str, *, clear_scratchpad: bool = True) -> None:
        with self._lock:
            values = self._values(user_id, run_id)
            if not values:
                return
            update: dict[str, Any] = {
                "messages": [RemoveMessage(id=str(m.id)) for m in values.get("messages", [])],
                "total_turns_seen": 0,
            }
            if clear_scratchpad:
                update.update({"scratchpad": {}, "goal": ""})
            self._write(user_id, run_id, update)

    def delete_session(self, user_id: str, run_id: str) -> None:
        self.checkpointer.delete_thread(thread_id_for(user_id, run_id))

    def _thread_ids(self) -> list[str]:
        if self._pool is not None:
            with self._pool.connection() as conn:
                rows = conn.execute(
                    "SELECT DISTINCT thread_id FROM checkpoints WHERE thread_id LIKE 'wm/%%'"
                ).fetchall()
            return [r["thread_id"] for r in rows]
        seen: list[str] = []
        for tup in self.checkpointer.list(None):
            tid = tup.config["configurable"]["thread_id"]
            if tid not in seen:
                seen.append(tid)
        return seen

    def list_sessions(self, user_id: str | None = None) -> list[dict[str, Any]]:
        sessions = []
        for tid in self._thread_ids():
            parsed = _parse_thread_id(tid)
            if parsed is None or (user_id is not None and parsed[0] != user_id):
                continue
            sessions.append(self.get_state(*parsed).to_dict())
        sessions.sort(key=lambda s: s["updated_at"], reverse=True)
        return sessions
