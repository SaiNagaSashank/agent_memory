"""End-to-end CLI showcase demonstrating all 4 cognitive memory types with Mem0."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agent_memory.agent import MemoryAgent  # noqa: E402
from agent_memory.config import build_preset, load_env_settings  # noqa: E402
from agent_memory.event_bus import EventBus  # noqa: E402
from agent_memory.memory_manager import CognitiveMemoryManager  # noqa: E402
from agent_memory.observability import ObservabilityManager  # noqa: E402
from agent_memory.scenarios import DEMO_SCENARIOS  # noqa: E402


def main() -> int:
    os.environ["MEM0_TELEMETRY"] = "False"
    parser = argparse.ArgumentParser(description="Run the 4-part Agent Memory CLI demonstration.")
    parser.add_argument(
        "--preset",
        default="local_08b_balanced",
        choices=[
            "local_08b_tight",
            "local_08b_balanced",
            "ollama_gemma4_cloud",
            "bedrock_nemotron_16k",
            "cloud_high_recall_32k",
        ],
        help="Runtime configuration preset to use.",
    )
    parser.add_argument(
        "--scenario",
        default="all",
        help="Scenario id or 'all' to run every demonstration.",
    )
    args = parser.parse_args()

    env = load_env_settings()
    cfg = build_preset(args.preset, env)
    bus = EventBus()
    obs = ObservabilityManager(cfg.observability)
    manager = CognitiveMemoryManager(cfg, event_bus=bus, env_settings=env)
    agent = MemoryAgent(manager, observability=obs, event_bus=bus)

    chat_cfg = cfg.resolved_chat_llm(env)
    print(f"=== Agent Memory 4-Pillar Demo ({chat_cfg.provider}: {chat_cfg.model_id}, ctx={chat_cfg.num_ctx}) ===")

    selected = (
        list(DEMO_SCENARIOS.values())
        if args.scenario == "all"
        else [DEMO_SCENARIOS[args.scenario]]
    )

    for sc in selected:
        print(f"\n--- {sc.title} [{sc.memory_focus}] ---")
        for idx, step in enumerate(sc.steps, start=1):
            run_id = step.session_id or "cli_session"
            print(f"\n[Step {idx}: {step.title}] action={step.action} run_id={run_id}")
            if step.scratchpad_update:
                manager.working.update_scratchpad(sc.user_id, run_id, updates=step.scratchpad_update)
            if step.action == "chat":
                print(f"  User: {step.prompt}")
                result = agent.chat(
                    user_id=sc.user_id,
                    agent_id=sc.agent_id,
                    run_id=run_id,
                    message=step.prompt,
                )
                print(f"  Agent ({result['latency_ms']}ms): {result['reply']}")
                print(
                    f"  Retrieved -> E:{len(result['retrieved']['episodic'])} "
                    f"S:{len(result['retrieved']['semantic'])} "
                    f"P:{len(result['retrieved']['procedural'])} | "
                    f"Budget: {result['budget_report']['used_input_tokens']}/{result['budget_report']['available_input_tokens']} tok"
                )
                if result.get("mlflow_trace_url"):
                    print(f"  MLflow Trace: {result['mlflow_trace_url']}")
                job = result.get("writeback") or {}
                if job.get("job_id"):
                    # Scenarios build on earlier steps, so wait for background extraction to land.
                    manager.writeback.wait(job["job_id"], timeout=600)
                    done = manager.writeback.get(job["job_id"])
                    res = (done.result or {}) if done else {}
                    events = [f"{k.split('_')[0]}:{e.get('event')}" for k in ("semantic_events", "episodic_events", "procedural_events") for e in res.get(k) or []]
                    print(f"  Writeback ({done.status if done else '?'}, {done.duration_ms if done else '?'}ms): {', '.join(events) or 'nothing new'}")
            elif step.action == "consolidate":
                out = manager.consolidate_session_ordered(sc.user_id, sc.agent_id, run_id)
                print(f"  Consolidated -> {out}")
            elif step.action == "reset_working":
                manager.reset_working(sc.user_id, run_id, clear_scratchpad=True)
                print("  Working Memory cleared (long-term Episodic/Semantic/Procedural preserved).")

    stats = manager.object_store.get_stats()
    print(f"\n=== Object Store Summary ===\n{stats}")
    manager.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
