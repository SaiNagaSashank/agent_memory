"""Tests for WorkingMemoryStore eviction, scratchpad, and ContextBudgetAllocator."""

from __future__ import annotations

from pathlib import Path

from agent_memory.config import ContextBudgetConfig
from agent_memory.working_memory import ContextBudgetAllocator, WorkingMemoryStore


def test_working_memory_eviction_by_turns_and_tokens(tmp_path: Path) -> None:
    store = WorkingMemoryStore(tmp_path / "working.db")
    store.update_scratchpad("alice", "s1", updates={"project": "atlas"}, goal="Finish API")

    evicted_all = []
    for i in range(5):
        evicted = store.append_turn(
            "alice",
            "s1",
            "user" if i % 2 == 0 else "assistant",
            f"Turn message number {i} with some detailed content.",
            max_turns=3,
            max_tokens=500,
        )
        evicted_all.extend(evicted)

    state = store.get_state("alice", "s1")
    assert len(state.turns) == 3
    assert len(evicted_all) == 2
    assert state.goal == "Finish API"
    assert state.scratchpad == {"project": "atlas"}

    # Token-based eviction (existing 3 turns ~39 tok + 600 chars ~150 tok > 150)
    long_evicted = store.append_turn(
        "alice",
        "s1",
        "user",
        "X" * 600,
        max_turns=10,
        max_tokens=150,
    )
    assert len(long_evicted) >= 1
    assert len(store.get_state("alice", "s1").turns) >= 1


def test_context_budget_priority_drop_and_proportional_trim() -> None:
    allocator = ContextBudgetAllocator()
    cfg = ContextBudgetConfig(
        total_context_tokens=1000,
        system_prompt_tokens=100,
        overflow_strategy="priority_drop",
        layer_priority_order=["procedural", "working", "semantic", "episodic"],
    )
    sections = {
        "procedural": ["Rule 1: " + ("A" * 400)],
        "semantic": ["Fact 1: " + ("B" * 600), "Fact 2: " + ("C" * 600)],
        "episodic": ["Episode 1: " + ("D" * 700), "Episode 2: " + ("E" * 700)],
        "working": ["Turn 1: " + ("F" * 400)],
    }
    caps = {"procedural": 400, "semantic": 400, "episodic": 400, "working": 400}

    kept, report = allocator.allocate(
        budget_cfg=cfg,
        max_output_tokens=400,
        layer_caps=caps,
        system_text="System prompt",
        user_query="User query",
        sections_items=sections,
    )
    assert report["available_input_tokens"] == 600
    assert report["used_input_tokens"] <= 600
    assert report["overflow_trimmed"] is True
    # Highest priority procedural should survive while lowest priority episodic gets trimmed first
    assert len(kept["procedural"]) == 1
    assert report["sections"]["episodic"]["items_dropped"] >= 1

    # Proportional trim mode
    cfg.overflow_strategy = "proportional_trim"
    kept_prop, report_prop = allocator.allocate(
        budget_cfg=cfg,
        max_output_tokens=400,
        layer_caps=caps,
        system_text="System prompt",
        user_query="User query",
        sections_items=sections,
    )
    assert report_prop["used_input_tokens"] <= 600
    assert isinstance(kept_prop, dict)
