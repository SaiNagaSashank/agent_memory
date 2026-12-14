"""Unit tests for thinking-tag cleanup, JSON extraction, and ResilientMem0LLM."""

from __future__ import annotations

from agent_memory.config import LLMProviderConfig
from agent_memory.llm_client import LLMResponse, ResilientMem0LLM, clean_json_text, split_thinking


def test_split_thinking_extracts_reasoning_cleanly() -> None:
    raw = "<think>First analyze the user database preference.</think>\nFinal answer: Use Qdrant."
    content, reasoning = split_thinking(raw)
    assert content == "Final answer: Use Qdrant."
    assert "analyze the user database" in reasoning


def test_clean_json_text_handles_think_fences_and_prose() -> None:
    noisy = """<think>thinking hard</think>
Here is your JSON:
```json
{"facts": ["User prefers Python", "Uses FastAPI"]}
```
Hope that helps!"""
    cleaned = clean_json_text(noisy)
    assert cleaned == '{"facts": ["User prefers Python", "Uses FastAPI"]}'


def test_resilient_mem0_llm_adapter() -> None:
    class _StubClient:
        config = LLMProviderConfig(provider="ollama", model_id="qwen3.5:0.8b")

        def chat(self, messages, **kwargs):
            return LLMResponse(content='{"facts": ["ok"]}')

    adapter = ResilientMem0LLM(_StubClient())  # type: ignore[arg-type]
    out = adapter.generate_response([{"role": "user", "content": "hi"}])
    assert out == '{"facts": ["ok"]}'
