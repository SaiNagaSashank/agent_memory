"""Guided multi-turn demonstration scenarios showcasing all 4 cognitive memory pillars."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ScenarioStep:
    """One guided turn or lifecycle action inside a showcase scenario."""

    title: str
    action: str  # "chat" | "reset_working" | "consolidate" | "add_procedural"
    prompt: str = ""
    session_id: str = ""
    expected_highlight: str = ""
    scratchpad_update: dict[str, str] = field(default_factory=dict)


@dataclass
class DemoScenario:
    """Structured multi-step scenario demonstrating specific memory behaviors."""

    id: str
    title: str
    memory_focus: str
    description: str
    user_id: str
    agent_id: str
    steps: list[ScenarioStep]


DEMO_SCENARIOS: dict[str, DemoScenario] = {
    "working_consolidation": DemoScenario(
        id="working_consolidation",
        title="1. Working Memory & Overflow Consolidation",
        memory_focus="Working → Semantic + Episodic",
        description=(
            "Fills the bounded Working Memory buffer across rapid turns with scratchpad state, "
            "triggers sliding-window overflow, and promotes evicted turns into long-term Mem0 stores."
        ),
        user_id="demo_engineer",
        agent_id="memory_studio_agent",
        steps=[
            ScenarioStep(
                title="Set active goal & stack constraint",
                action="chat",
                session_id="wm_session_1",
                prompt="I'm building a Python FastAPI payment service and must keep latency under 50ms.",
                scratchpad_update={"current_goal": "Design <50ms FastAPI payment service", "lang": "Python"},
                expected_highlight="Working Memory stores Turn 1 + scratchpad slots; Semantic extracts Python/FastAPI/50ms constraint.",
            ),
            ScenarioStep(
                title="Add deployment preference",
                action="chat",
                session_id="wm_session_1",
                prompt="We deploy exclusively to AWS us-east-1 using Docker containers and PostgreSQL.",
                scratchpad_update={"region": "us-east-1", "db": "PostgreSQL"},
                expected_highlight="Working Memory grows; check the Context Budget bar and Live Flow Monitor.",
            ),
            ScenarioStep(
                title="Trigger overflow & consolidation",
                action="chat",
                session_id="wm_session_1",
                prompt="Also remember our team name is Atlas Core and we run pytest for every PR.",
                expected_highlight="When Working Memory hits max_turns/tokens, older turns evict and auto-consolidate into Episodic/Semantic.",
            ),
            ScenarioStep(
                title="Consolidate & verify recall after wipe",
                action="consolidate",
                session_id="wm_session_1",
                expected_highlight="Manual consolidation creates a timestamped Episode + persistent Object Store snapshot.",
            ),
        ],
    ),
    "semantic_conflicts": DemoScenario(
        id="semantic_conflicts",
        title="2. Semantic Memory & Mem0 Conflict Resolution",
        memory_focus="Semantic (ADD → UPDATE → DELETE)",
        description=(
            "Demonstrates Mem0's LLM-driven reconciliation engine updating stale facts and resolving "
            "contradictions instead of blindly duplicating entries."
        ),
        user_id="demo_semantic_user",
        agent_id="memory_studio_agent",
        steps=[
            ScenarioStep(
                title="Establish initial facts (ADD)",
                action="chat",
                session_id="sem_session_1",
                prompt="My primary database is MongoDB, my favorite editor is VS Code, and I live in Austin.",
                expected_highlight="Mem0 emits ADD mutations for MongoDB, VS Code, and Austin.",
            ),
            ScenarioStep(
                title="Update database stack (UPDATE)",
                action="chat",
                session_id="sem_session_1",
                prompt="Actually, we migrated off MongoDB last week — my primary database is now Qdrant + PostgreSQL.",
                expected_highlight="Watch Mem0 reconcile the old MongoDB fact with an UPDATE/DELETE mutation!",
            ),
            ScenarioStep(
                title="Query Semantic Memory in fresh session",
                action="reset_working",
                session_id="sem_session_2",
                expected_highlight="Working Memory cleared; moving to a clean session to test Semantic persistence.",
            ),
            ScenarioStep(
                title="Verify updated truth survives reset",
                action="chat",
                session_id="sem_session_2",
                prompt="What database and editor do I currently use?",
                expected_highlight="Agent retrieves Qdrant + PostgreSQL and VS Code from Semantic Memory without stale MongoDB.",
            ),
        ],
    ),
    "episodic_recall": DemoScenario(
        id="episodic_recall",
        title="3. Episodic Memory Across Cleared Sessions",
        memory_focus="Episodic (Timestamped Experiences)",
        description=(
            "Logs an incident troubleshooting episode in Session A, wipes Working Memory completely, "
            "and proves autobiographical cross-session recall in Session B."
        ),
        user_id="demo_ops_user",
        agent_id="memory_studio_agent",
        steps=[
            ScenarioStep(
                title="Experience an incident in Session A",
                action="chat",
                session_id="incident_day_1",
                prompt=(
                    "Yesterday our Bedrock pipeline hit 429 ThrottlingException during batch indexing. "
                    "We fixed it by lowering max_tokens from 8192 to 1024 and enabling adaptive retries."
                ),
                expected_highlight="Working Memory holds the incident context.",
            ),
            ScenarioStep(
                title="Consolidate Session A into Episodic Store",
                action="consolidate",
                session_id="incident_day_1",
                expected_highlight="Distills timestamped episode with cause & resolution into Episodic Mem0 + Object Store.",
            ),
            ScenarioStep(
                title="Wipe Working Memory (New Session B)",
                action="reset_working",
                session_id="incident_day_2",
                expected_highlight="Short-term Working Memory is now 0 turns.",
            ),
            ScenarioStep(
                title="Recall past episode in Session B",
                action="chat",
                session_id="incident_day_2",
                prompt="What happened last time we got 429 throttling on Bedrock and how did we fix it?",
                expected_highlight="Episodic Memory retrieves the timestamped Session A experience with recency ranking!",
            ),
        ],
    ),
    "procedural_skills": DemoScenario(
        id="procedural_skills",
        title="4. Procedural Memory (Learned Rules & SOPs)",
        memory_focus="Procedural (Agent Skills & Rules)",
        description=(
            "Teaches the agent a reusable formatting & operational checklist rule, clears the session, "
            "and tests whether the agent enforces the learned SOP on an unrelated prompt."
        ),
        user_id="demo_proc_user",
        agent_id="code_ops_agent",
        steps=[
            ScenarioStep(
                title="Teach a behavioral rule via feedback",
                action="chat",
                session_id="proc_session_1",
                prompt=(
                    "From now on, always start your answer with a 2-bullet 'TL;DR:' summary, "
                    "and end with a 'Next Verification Step:' line."
                ),
                expected_highlight="Procedural Memory detects feedback rule and persists it under agent_id.",
            ),
            ScenarioStep(
                title="Clear session (New Task)",
                action="reset_working",
                session_id="proc_session_2",
                expected_highlight="Working Memory wiped; testing pure Procedural rule transfer.",
            ),
            ScenarioStep(
                title="Run unrelated task under learned SOP",
                action="chat",
                session_id="proc_session_2",
                prompt="Explain why Qdrant needs matching embedding dimensions.",
                expected_highlight="Procedural Memory injects the learned TL;DR + Next Verification Step policy into the system prompt!",
            ),
        ],
    ),
}


def list_scenarios_payload() -> list[dict]:
    """Serialize all demo scenarios for UI consumption."""
    return [
        {
            "id": sc.id,
            "title": sc.title,
            "memory_focus": sc.memory_focus,
            "description": sc.description,
            "user_id": sc.user_id,
            "agent_id": sc.agent_id,
            "steps": [
                {
                    "index": idx,
                    "title": step.title,
                    "action": step.action,
                    "prompt": step.prompt,
                    "session_id": step.session_id,
                    "expected_highlight": step.expected_highlight,
                    "scratchpad_update": step.scratchpad_update,
                }
                for idx, step in enumerate(sc.steps)
            ],
        }
        for sc in DEMO_SCENARIOS.values()
    ]
