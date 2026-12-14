"""Memory-aware Agent Orchestrator with context budget enforcement and MLflow 3 tracing."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from agent_memory.event_bus import EventBus
from agent_memory.memory_manager import CognitiveMemoryManager
from agent_memory.llm_client import LLMResponse, UnifiedLLMClient
from agent_memory.observability import ObservabilityManager
from agent_memory.tools import FILE_TOOL_INSTRUCTIONS, FileTools, file_tool_schemas
from agent_memory.working_memory import WorkingTurn

_READ_ONLY_TOOLS = {"list_files", "read_file"}

_BASE_SYSTEM_PROMPT = (
    "You are an intelligent assistant equipped with a 4-part cognitive memory system "
    "(Working, Episodic, Semantic, and Procedural memory). "
    "Ground your answers accurately in retrieved memories when relevant, follow all active "
    "procedural rules strictly, and be concise and truthful if something is not in memory."
)


class MemoryAgent:
    """Executes retrieve -> budget-allocate -> assemble -> generate -> consolidate turns."""

    def __init__(
        self,
        manager: CognitiveMemoryManager,
        *,
        observability: ObservabilityManager | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        self.manager = manager
        self.observability = observability or ObservabilityManager(manager.config.observability)
        self.event_bus = event_bus or manager.event_bus

    def chat(
        self,
        *,
        user_id: str,
        agent_id: str,
        run_id: str,
        message: str,
        enabled_layers: dict[str, bool] | None = None,
        scratchpad_update: dict[str, Any] | None = None,
        auto_extract: bool = True,
        mutate_memory: bool = True,
        use_tools: bool | None = None,
    ) -> dict[str, Any]:
        trace_group_id = uuid.uuid4().hex[:12]
        t_start = time.perf_counter()
        if use_tools is None:
            use_tools = self.manager.config.tools.files_enabled
        system_prompt = _BASE_SYSTEM_PROMPT + ("\n\n" + FILE_TOOL_INSTRUCTIONS if use_tools else "")

        self.event_bus.emit(
            "turn_received",
            "input",
            f"Query ({len(message)} chars) from {user_id}/{run_id}",
            status="started",
            trace_group_id=trace_group_id,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            payload={"message": message, "enabled_layers": enabled_layers},
        )

        if mutate_memory and scratchpad_update:
            self.manager.working.update_scratchpad(user_id, run_id, updates=scratchpad_update)

        with self.observability.span("agent_memory_turn", span_type="AGENT") as root_span:
            if root_span is not None:
                root_span.set_inputs(
                    {
                        "user_id": user_id,
                        "agent_id": agent_id,
                        "run_id": run_id,
                        "message": message,
                        "enabled_layers": enabled_layers,
                    }
                )

            with self.observability.span("retrieve_4_memory_layers", span_type="RETRIEVER"):
                retrieved = self.manager.retrieve_all(
                    message,
                    user_id=user_id,
                    agent_id=agent_id,
                    run_id=run_id,
                    enabled_layers=enabled_layers,
                    trace_group_id=trace_group_id,
                )

            cfg = self.manager.config
            chat_llm = self.manager.get_chat_llm()

            # Build raw text items per memory layer before ContextBudgetAllocator trims them.
            procedural_lines = [f"- {item.get('memory', '')}" for item in retrieved["procedural"] if item.get("memory")]
            semantic_lines = [f"- {item.get('memory', '')}" for item in retrieved["semantic"] if item.get("memory")]
            episodic_lines = []
            for item in retrieved["episodic"]:
                mem_txt = item.get("memory", "")
                if not mem_txt:
                    continue
                meta = item.get("metadata") or {}
                ts = str(meta.get("timestamp") or item.get("created_at") or "")[:19]
                sess = meta.get("session_id") or item.get("run_id") or ""
                if cfg.episodic.include_outcomes_and_timestamps and (ts or sess):
                    episodic_lines.append(f"- [{ts} | {sess}] {mem_txt}")
                else:
                    episodic_lines.append(f"- {mem_txt}")

            working_lines: list[str] = []
            wm = retrieved.get("working") or {}
            if wm:
                if cfg.working.include_scratchpad and (wm.get("goal") or wm.get("scratchpad")):
                    working_lines.append(
                        f"[Scratchpad] goal={wm.get('goal', '')} state={json.dumps(wm.get('scratchpad', {}))}"
                    )
                for turn in wm.get("turns", []):
                    working_lines.append(f"{turn['role']}: {turn['content']}")

            t_budget = time.perf_counter()
            layer_caps = {
                "procedural": cfg.procedural.max_tokens,
                "semantic": cfg.semantic.max_tokens,
                "episodic": cfg.episodic.max_tokens,
                "working": cfg.working.max_tokens,
            }

            def _overflow_summarizer(layer: str, text_block: str, cap_tok: int) -> str:
                res = self.manager.get_extractor_llm().chat(
                    messages=[
                        {
                            "role": "system",
                            "content": f"Compress these {layer} memory items into <= {max(20, cap_tok // 2)} words keeping key facts.",
                        },
                        {"role": "user", "content": text_block},
                    ],
                    temperature_override=0.1,
                    max_tokens_override=max(64, cap_tok),
                )
                return res.content

            with self.observability.span("context_budget_allocation", span_type="CHAIN"):
                trimmed_sections, budget_report = self.manager.budget_allocator.allocate(
                    budget_cfg=cfg.context_budget,
                    max_output_tokens=chat_llm.config.max_output_tokens,
                    layer_caps=layer_caps,
                    system_text=system_prompt,
                    user_query=message,
                    sections_items={
                        "procedural": procedural_lines,
                        "semantic": semantic_lines,
                        "episodic": episodic_lines,
                        "working": working_lines,
                    },
                    summarizer=_overflow_summarizer,
                )

            self.event_bus.emit(
                "budget_allocated",
                "budget",
                f"Context {budget_report['used_input_tokens']}/{budget_report['available_input_tokens']} tok ({budget_report['utilization_pct']}%)",
                trace_group_id=trace_group_id,
                user_id=user_id,
                run_id=run_id,
                duration_ms=round((time.perf_counter() - t_budget) * 1000, 2),
                delta_tokens=budget_report["used_input_tokens"],
                payload=budget_report,
            )

            assembled_messages = self._assemble_messages(
                section_order=cfg.context_budget.prompt_section_order,
                trimmed_sections=trimmed_sections,
                user_message=message,
                system_prompt=system_prompt,
            )

            self.event_bus.emit(
                "llm_started",
                "llm",
                f"Calling {chat_llm.config.provider}:{chat_llm.config.model_id}",
                status="started",
                trace_group_id=trace_group_id,
                user_id=user_id,
                run_id=run_id,
            )

            remaining_tokens = max(0, budget_report["available_input_tokens"] - budget_report["used_input_tokens"])
            with self.observability.span("llm_generate", span_type="LLM") as llm_span:
                llm_resp, tool_log = self._generate_with_tools(
                    chat_llm,
                    assembled_messages,
                    tools_enabled=use_tools,
                    read_only=not mutate_memory,
                    user_id=user_id,
                    run_id=run_id,
                    remaining_tokens=remaining_tokens,
                    trace_group_id=trace_group_id,
                )
                if llm_span is not None:
                    llm_span.set_outputs(
                        {
                            "content": llm_resp.content,
                            "prompt_tokens": llm_resp.prompt_tokens,
                            "completion_tokens": llm_resp.completion_tokens,
                            "model": llm_resp.model,
                            "tool_calls": tool_log,
                        }
                    )
            # What Working/long-term memory sees: the reply plus what the agent did to files.
            memory_reply = llm_resp.content
            if tool_log:
                memory_reply += "\n[File actions: " + "; ".join(t["summary"] for t in tool_log) + "]"

            self.event_bus.emit(
                "llm_completed",
                "llm",
                f"Generated {llm_resp.completion_tokens} tok in {llm_resp.latency_ms}ms",
                trace_group_id=trace_group_id,
                user_id=user_id,
                run_id=run_id,
                duration_ms=llm_resp.latency_ms,
                delta_tokens=llm_resp.total_tokens,
                payload={"model": llm_resp.model, "provider": llm_resp.provider},
            )

            mutations: dict[str, Any] = {
                "working_evicted": [],
                "semantic_events": [],
                "episodic_events": [],
                "procedural_events": [],
            }
            writeback_job: dict[str, Any] | None = None
            if mutate_memory:
                # Fast path: Working Memory is updated before replying so the next turn sees it.
                evicted = self.manager.record_working_turns(
                    user_id=user_id,
                    run_id=run_id,
                    user_message=message,
                    assistant_message=memory_reply,
                    trace_group_id=trace_group_id,
                )
                mutations["working_evicted"] = [t.to_dict() for t in evicted]

                def _extract() -> dict[str, Any]:
                    with self.observability.span("memory_writeback_and_consolidation", span_type="TOOL") as span:
                        result = self.manager.extract_long_term(
                            user_id=user_id,
                            agent_id=agent_id,
                            run_id=run_id,
                            user_message=message,
                            assistant_message=memory_reply,
                            evicted_turns=evicted,
                            auto_extract=auto_extract,
                            trace_group_id=trace_group_id,
                        )
                        if span is not None:
                            span.set_attributes({"trace_group_id": trace_group_id, "user_id": user_id})
                            span.set_outputs(result)
                        return result

                if cfg.writeback.mode == "async":
                    # Slow path: Mem0 extraction runs on the background worker (AgentCore-style).
                    job = self.manager.writeback.submit(
                        "turn",
                        _extract,
                        user_id=user_id,
                        agent_id=agent_id,
                        run_id=run_id,
                        trace_group_id=trace_group_id,
                    )
                    writeback_job = job.to_dict(include_result=False)
                else:
                    t_wb = time.perf_counter()
                    mutations = _extract()
                    writeback_job = {
                        "status": "done",
                        "mode": "sync",
                        "duration_ms": round((time.perf_counter() - t_wb) * 1000, 2),
                    }

            if root_span is not None:
                root_span.set_outputs(
                    {
                        "reply": llm_resp.content,
                        "used_input_tokens": budget_report["used_input_tokens"],
                        "mutations": mutations,
                    }
                )

        mlflow_trace_id = self.observability.get_last_trace_id()
        mlflow_trace_url = self.observability.trace_url(mlflow_trace_id)
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)

        self.observability.log_turn_experiment(
            cfg,
            metrics={
                "turn_latency_ms": total_ms,
                "llm_latency_ms": llm_resp.latency_ms,
                "prompt_tokens": float(llm_resp.prompt_tokens),
                "completion_tokens": float(llm_resp.completion_tokens),
                "budget_used_input_tokens": float(budget_report["used_input_tokens"]),
                "budget_utilization_pct": float(budget_report["utilization_pct"]),
                "episodic_hits": float(len(retrieved["episodic"])),
                "semantic_hits": float(len(retrieved["semantic"])),
                "procedural_hits": float(len(retrieved["procedural"])),
            },
            tags={"user_id": user_id, "agent_id": agent_id, "run_id": run_id},
        )

        self.event_bus.emit(
            "turn_completed",
            "input",
            f"Completed turn in {total_ms}ms",
            trace_group_id=trace_group_id,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            duration_ms=total_ms,
        )

        return {
            "reply": llm_resp.content,
            "reasoning": llm_resp.reasoning,
            "trace_group_id": trace_group_id,
            "mlflow_trace_id": mlflow_trace_id,
            "mlflow_trace_url": mlflow_trace_url,
            "latency_ms": total_ms,
            "usage": {
                "prompt_tokens": llm_resp.prompt_tokens,
                "completion_tokens": llm_resp.completion_tokens,
                "total_tokens": llm_resp.total_tokens,
                "model": llm_resp.model,
                "provider": llm_resp.provider,
            },
            "budget_report": budget_report,
            "retrieved": retrieved,
            "mutations": mutations,
            "tool_calls": tool_log,
            "writeback": writeback_job,
            "assembled_prompt": assembled_messages,
        }

    def _generate_with_tools(
        self,
        chat_llm: UnifiedLLMClient,
        messages: list[dict[str, Any]],
        *,
        tools_enabled: bool,
        read_only: bool,
        user_id: str,
        run_id: str,
        remaining_tokens: int,
        trace_group_id: str,
    ) -> tuple[LLMResponse, list[dict[str, Any]]]:
        """Call the LLM, executing file tool calls until it returns a final answer."""
        cfg = self.manager.config.tools
        if not tools_enabled:
            return chat_llm.chat(messages), []

        schemas = [s for s in file_tool_schemas() if not read_only or s["function"]["name"] in _READ_ONLY_TOOLS]
        # Keep file text inside what's left of the context window (~3 chars per token, 60% share).
        read_chars = max(500, min(cfg.read_max_chars, int(remaining_tokens * 3 * 0.6)))
        tools = FileTools(self.manager.files, user_id=user_id, read_max_chars=read_chars)
        convo = list(messages)
        log: list[dict[str, Any]] = []
        totals = {"prompt": 0, "completion": 0, "latency": 0.0}

        resp: LLMResponse | None = None
        for round_idx in range(cfg.max_tool_rounds + 1):
            last_round = round_idx == cfg.max_tool_rounds
            try:
                resp = chat_llm.chat(convo, tools=None if last_round else schemas)
            except Exception as exc:
                if round_idx == 0 and "tool" in str(exc).lower():
                    # Provider/model rejects tool definitions: answer without tools.
                    self.event_bus.emit("tools_unsupported", "llm", f"Model rejected tools; answering without them: {exc}",
                                        status="failed", trace_group_id=trace_group_id, user_id=user_id, run_id=run_id)
                    resp = chat_llm.chat(convo)
                    break
                raise
            totals["prompt"] += resp.prompt_tokens
            totals["completion"] += resp.completion_tokens
            totals["latency"] += resp.latency_ms
            if not resp.tool_calls:
                break

            convo.append({
                "role": "assistant",
                "content": resp.content or "",
                "tool_calls": [
                    {"id": tc["id"], "type": "function",
                     "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"], ensure_ascii=False)}}
                    for tc in resp.tool_calls
                ],
            })
            for tc in resp.tool_calls:
                t0 = time.perf_counter()
                if read_only and tc["name"] not in _READ_ONLY_TOOLS:
                    result = {"ok": False, "error": "This is a read-only turn; file changes are disabled."}
                else:
                    result = tools.execute(tc["name"], tc["arguments"])
                summary = FileTools.summarize(tc["name"], tc["arguments"], result)
                entry = {
                    "tool": tc["name"],
                    "arguments": {k: (v if not isinstance(v, str) or len(v) < 300 else v[:300] + "…")
                                  for k, v in tc["arguments"].items()},
                    "ok": bool(result.get("ok")),
                    "summary": summary,
                    "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                }
                log.append(entry)
                self.event_bus.emit("tool_call", "llm", summary, status="completed" if entry["ok"] else "failed",
                                    trace_group_id=trace_group_id, user_id=user_id, run_id=run_id,
                                    duration_ms=entry["duration_ms"], payload=entry)
                convo.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["name"],
                              "content": FileTools.to_message_content(result)})

        assert resp is not None
        resp.prompt_tokens = totals["prompt"] or resp.prompt_tokens
        resp.completion_tokens = totals["completion"] or resp.completion_tokens
        resp.total_tokens = resp.prompt_tokens + resp.completion_tokens
        resp.latency_ms = round(totals["latency"] or resp.latency_ms, 2)
        if not resp.content.strip() and log:
            resp.content = "Done: " + "; ".join(t["summary"] for t in log)
        return resp, log

    @staticmethod
    def _assemble_messages(
        *,
        section_order: list[str],
        trimmed_sections: dict[str, list[str]],
        user_message: str,
        system_prompt: str = _BASE_SYSTEM_PROMPT,
    ) -> list[dict[str, str]]:
        titles = {
            "procedural": "## Procedural Memory (Active Rules & SOPs)",
            "semantic": "## Semantic Memory (Known Facts & Preferences)",
            "episodic": "## Episodic Memory (Relevant Past Experiences)",
            "working": "## Working Memory (Active Scratchpad & Recent Turns)",
        }
        blocks = [system_prompt]
        for layer in section_order:
            items = trimmed_sections.get(layer) or []
            if items:
                blocks.append(f"{titles.get(layer, layer)}\n" + "\n".join(items))
        system_content = "\n\n".join(blocks)
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_message},
        ]
