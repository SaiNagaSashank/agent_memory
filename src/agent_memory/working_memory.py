"""Working Memory SQLite store and Context Budget Allocator."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from agent_memory.config import ContextBudgetConfig


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class WorkingTurn:
    """Single conversation turn stored in Working Memory."""

    turn_id: str
    role: str
    content: str
    tokens: int
    timestamp: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "role": self.role,
            "content": self.content,
            "tokens": self.tokens,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }


@dataclass
class WorkingSessionState:
    """Complete snapshot of a session's Working Memory."""

    user_id: str
    run_id: str
    goal: str
    scratchpad: dict[str, Any]
    turns: list[WorkingTurn]
    total_tokens: int
    total_turns_seen: int
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "run_id": self.run_id,
            "goal": self.goal,
            "scratchpad": self.scratchpad,
            "turns": [t.to_dict() for t in self.turns],
            "turn_count": len(self.turns),
            "total_tokens": self.total_tokens,
            "total_turns_seen": self.total_turns_seen,
            "updated_at": self.updated_at,
        }


class WorkingMemoryStore:
    """SQLite-persisted Layer 1 Working Memory buffer with eviction support."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS working_turns (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    turn_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tokens INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_working_turns_scope
                ON working_turns (user_id, run_id, seq)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS working_state (
                    user_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    goal TEXT NOT NULL DEFAULT '',
                    scratchpad_json TEXT NOT NULL DEFAULT '{}',
                    total_turns_seen INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, run_id)
                )
                """
            )

    def _ensure_state_row(self, conn: sqlite3.Connection, user_id: str, run_id: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT OR IGNORE INTO working_state
            (user_id, run_id, goal, scratchpad_json, total_turns_seen, updated_at)
            VALUES (?, ?, '', '{}', 0, ?)
            """,
            (user_id, run_id, now),
        )

    def get_state(self, user_id: str, run_id: str) -> WorkingSessionState:
        with self._lock, self._connect() as conn:
            self._ensure_state_row(conn, user_id, run_id)
            state_row = conn.execute(
                "SELECT * FROM working_state WHERE user_id = ? AND run_id = ?",
                (user_id, run_id),
            ).fetchone()
            turn_rows = conn.execute(
                """
                SELECT turn_id, role, content, tokens, timestamp, metadata_json
                FROM working_turns
                WHERE user_id = ? AND run_id = ?
                ORDER BY seq ASC
                """,
                (user_id, run_id),
            ).fetchall()

        turns = [
            WorkingTurn(
                turn_id=row["turn_id"],
                role=row["role"],
                content=row["content"],
                tokens=int(row["tokens"]),
                timestamp=row["timestamp"],
                metadata=json.loads(row["metadata_json"] or "{}"),
            )
            for row in turn_rows
        ]
        scratchpad = json.loads(state_row["scratchpad_json"] or "{}") if state_row else {}
        return WorkingSessionState(
            user_id=user_id,
            run_id=run_id,
            goal=state_row["goal"] if state_row else "",
            scratchpad=scratchpad,
            turns=turns,
            total_tokens=sum(t.tokens for t in turns) + estimate_tokens(json.dumps(scratchpad)),
            total_turns_seen=int(state_row["total_turns_seen"]) if state_row else 0,
            updated_at=state_row["updated_at"] if state_row else datetime.now(timezone.utc).isoformat(),
        )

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
        """Append a turn and evict oldest turns when capacity limits are exceeded."""
        now = datetime.now(timezone.utc).isoformat()
        turn_id = uuid.uuid4().hex[:12]
        toks = estimate_tokens(content)
        evicted: list[WorkingTurn] = []

        with self._lock, self._connect() as conn:
            self._ensure_state_row(conn, user_id, run_id)
            conn.execute(
                """
                INSERT INTO working_turns
                (turn_id, user_id, run_id, role, content, tokens, timestamp, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    turn_id,
                    user_id,
                    run_id,
                    role,
                    content,
                    toks,
                    now,
                    json.dumps(metadata or {}, ensure_ascii=False),
                ),
            )
            inc = 1 if role == "user" else 0
            conn.execute(
                """
                UPDATE working_state
                SET total_turns_seen = total_turns_seen + ?, updated_at = ?
                WHERE user_id = ? AND run_id = ?
                """,
                (inc, now, user_id, run_id),
            )

            rows = conn.execute(
                """
                SELECT seq, turn_id, role, content, tokens, timestamp, metadata_json
                FROM working_turns
                WHERE user_id = ? AND run_id = ?
                ORDER BY seq ASC
                """,
                (user_id, run_id),
            ).fetchall()

            total_tokens = sum(int(r["tokens"]) for r in rows)
            remaining = list(rows)
            while len(remaining) > 1 and (
                len(remaining) > max_turns or total_tokens > max_tokens
            ):
                oldest = remaining.pop(0)
                total_tokens -= int(oldest["tokens"])
                conn.execute("DELETE FROM working_turns WHERE seq = ?", (oldest["seq"],))
                evicted.append(
                    WorkingTurn(
                        turn_id=oldest["turn_id"],
                        role=oldest["role"],
                        content=oldest["content"],
                        tokens=int(oldest["tokens"]),
                        timestamp=oldest["timestamp"],
                        metadata=json.loads(oldest["metadata_json"] or "{}"),
                    )
                )

        return evicted

    def update_scratchpad(
        self,
        user_id: str,
        run_id: str,
        *,
        updates: dict[str, Any] | None = None,
        goal: str | None = None,
        replace_scratchpad: bool = False,
    ) -> WorkingSessionState:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            self._ensure_state_row(conn, user_id, run_id)
            row = conn.execute(
                "SELECT goal, scratchpad_json FROM working_state WHERE user_id = ? AND run_id = ?",
                (user_id, run_id),
            ).fetchone()
            current_pad = {} if replace_scratchpad else json.loads(row["scratchpad_json"] or "{}")
            if updates:
                for k, v in updates.items():
                    if v is None:
                        current_pad.pop(k, None)
                    else:
                        current_pad[k] = v
                if "current_goal" in updates and goal is None and updates["current_goal"]:
                    goal = str(updates["current_goal"])
            new_goal = row["goal"] if goal is None else goal
            conn.execute(
                """
                UPDATE working_state
                SET goal = ?, scratchpad_json = ?, updated_at = ?
                WHERE user_id = ? AND run_id = ?
                """,
                (new_goal, json.dumps(current_pad, ensure_ascii=False), now, user_id, run_id),
            )
        return self.get_state(user_id, run_id)

    def clear_session(self, user_id: str, run_id: str, *, clear_scratchpad: bool = True) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                "DELETE FROM working_turns WHERE user_id = ? AND run_id = ?",
                (user_id, run_id),
            )
            if clear_scratchpad:
                conn.execute(
                    """
                    UPDATE working_state
                    SET goal = '', scratchpad_json = '{}', updated_at = ?
                    WHERE user_id = ? AND run_id = ?
                    """,
                    (now, user_id, run_id),
                )

    def list_sessions(self, user_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if user_id:
                rows = conn.execute(
                    "SELECT * FROM working_state WHERE user_id = ? ORDER BY updated_at DESC",
                    (user_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM working_state ORDER BY updated_at DESC"
                ).fetchall()
        sessions: list[dict[str, Any]] = []
        for row in rows:
            st = self.get_state(row["user_id"], row["run_id"])
            sessions.append(st.to_dict())
        return sessions


class ContextBudgetAllocator:
    """Enforces per-layer and global `total_context_tokens` budgets before LLM generation."""

    def allocate(
        self,
        *,
        budget_cfg: ContextBudgetConfig,
        max_output_tokens: int,
        layer_caps: dict[str, int],
        system_text: str,
        user_query: str,
        sections_items: dict[str, list[str]],
        summarizer: Callable[[str, str, int], str] | None = None,
    ) -> tuple[dict[str, list[str]], dict[str, Any]]:
        available_input = max(256, budget_cfg.total_context_tokens - max_output_tokens)
        fixed_tokens = estimate_tokens(system_text) + estimate_tokens(user_query)
        remaining_for_layers = max(128, available_input - fixed_tokens)

        trimmed_sections: dict[str, list[str]] = {}
        dropped_items: dict[str, list[str]] = {}
        section_trimmed_flag: dict[str, bool] = {}

        # Step 1: Enforce per-layer max_tokens caps.
        for layer, items in sections_items.items():
            cap = layer_caps.get(layer, remaining_for_layers)
            kept, dropped, was_trimmed = self._trim_list_to_budget(
                items,
                cap,
                layer=layer,
                summarizer=summarizer if budget_cfg.overflow_strategy == "summarize_overflow" else None,
            )
            trimmed_sections[layer] = kept
            dropped_items[layer] = dropped
            section_trimmed_flag[layer] = was_trimmed

        # Step 2: Enforce global context ceiling across all 4 memory layers.
        total_layer_tokens = sum(
            sum(estimate_tokens(item) for item in items) for items in trimmed_sections.values()
        )
        global_overflow = total_layer_tokens > remaining_for_layers

        if global_overflow:
            if budget_cfg.overflow_strategy == "proportional_trim" and total_layer_tokens > 0:
                ratio = remaining_for_layers / total_layer_tokens
                for layer, items in list(trimmed_sections.items()):
                    cur = sum(estimate_tokens(x) for x in items)
                    target_cap = max(32, int(cur * ratio))
                    kept, dropped, was_trimmed = self._trim_list_to_budget(items, target_cap, layer=layer)
                    trimmed_sections[layer] = kept
                    dropped_items[layer].extend(dropped)
                    section_trimmed_flag[layer] = section_trimmed_flag[layer] or was_trimmed
            else:
                # priority_drop or summarize_overflow fallback: shed from lowest-priority layer first.
                shed_order = list(reversed(budget_cfg.layer_priority_order))
                for layer in shed_order:
                    if layer not in trimmed_sections:
                        continue
                    cur_total = sum(
                        sum(estimate_tokens(item) for item in lst)
                        for lst in trimmed_sections.values()
                    )
                    if cur_total <= remaining_for_layers:
                        break
                    excess = cur_total - remaining_for_layers
                    layer_toks = sum(estimate_tokens(item) for item in trimmed_sections[layer])
                    new_cap = max(0, layer_toks - excess)
                    kept, dropped, was_trimmed = self._trim_list_to_budget(
                        trimmed_sections[layer],
                        new_cap,
                        layer=layer,
                        summarizer=(
                            summarizer
                            if budget_cfg.overflow_strategy == "summarize_overflow"
                            else None
                        ),
                    )
                    trimmed_sections[layer] = kept
                    dropped_items[layer].extend(dropped)
                    section_trimmed_flag[layer] = section_trimmed_flag[layer] or was_trimmed

        section_stats: dict[str, dict[str, Any]] = {
            "system": {
                "used": estimate_tokens(system_text) + estimate_tokens(user_query),
                "budget": budget_cfg.system_prompt_tokens,
                "trimmed": False,
            }
        }
        for layer in ("procedural", "semantic", "episodic", "working"):
            used = sum(estimate_tokens(x) for x in trimmed_sections.get(layer, []))
            section_stats[layer] = {
                "used": used,
                "budget": layer_caps.get(layer, 0),
                "items_kept": len(trimmed_sections.get(layer, [])),
                "items_dropped": len(dropped_items.get(layer, [])),
                "trimmed": section_trimmed_flag.get(layer, False),
            }

        used_input = sum(s["used"] for s in section_stats.values())
        report = {
            "total_context_tokens": budget_cfg.total_context_tokens,
            "reserved_output_tokens": max_output_tokens,
            "available_input_tokens": available_input,
            "used_input_tokens": used_input,
            "utilization_pct": round(min(100.0, (used_input / available_input) * 100.0), 1),
            "overflow_strategy": budget_cfg.overflow_strategy,
            "overflow_trimmed": any(section_trimmed_flag.values()) or global_overflow,
            "sections": section_stats,
            "dropped_items": dropped_items,
        }
        return trimmed_sections, report

    @staticmethod
    def _trim_list_to_budget(
        items: list[str],
        cap_tokens: int,
        *,
        layer: str,
        summarizer: Callable[[str, str, int], str] | None = None,
    ) -> tuple[list[str], list[str], bool]:
        if cap_tokens <= 0:
            return [], list(items), bool(items)

        total = sum(estimate_tokens(x) for x in items)
        if total <= cap_tokens:
            return list(items), [], False

        if summarizer is not None and len(items) > 1 and cap_tokens >= 40:
            joined = "\n".join(items)
            try:
                summary = summarizer(layer, joined, cap_tokens)
                if summary and estimate_tokens(summary) <= cap_tokens:
                    return [f"[Compressed {layer}] {summary}"], list(items), True
            except Exception:
                pass

        # Working memory keeps newest items from the tail; retrieval layers keep top-ranked head items.
        kept: list[str] = []
        dropped: list[str] = []
        running = 0
        if layer == "working":
            for item in reversed(items):
                tok = estimate_tokens(item)
                if running + tok <= cap_tokens:
                    kept.insert(0, item)
                    running += tok
                else:
                    dropped.insert(0, item)
        else:
            for item in items:
                tok = estimate_tokens(item)
                if running + tok <= cap_tokens:
                    kept.append(item)
                    running += tok
                else:
                    dropped.append(item)
        return kept, dropped, True
