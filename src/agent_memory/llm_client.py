"""Unified LLM client, provider discovery, and resilient JSON adapter for Mem0."""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
from openai import OpenAI

from agent_memory.config import LLMProviderConfig, MemorySystemConfig, load_env_settings

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class LLMResponse:
    """Normalized LLM completion result across Ollama, Bedrock Mantle, and Cloud APIs."""

    content: str
    reasoning: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""
    provider: str = ""
    latency_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)
    # [{"id": str, "name": str, "arguments": dict}] when the model asked to call tools.
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(clean_json_text(str(raw or "{}")) or "{}")
    except json.JSONDecodeError:
        return {"__invalid_json__": str(raw)[:500]}
    return parsed if isinstance(parsed, dict) else {"value": parsed}


def _ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI-format tool messages to Ollama's /api/chat format."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [
                {"function": {"name": tc["function"]["name"], "arguments": _parse_args(tc["function"].get("arguments"))}}
                for tc in m["tool_calls"]
            ]
        if m.get("role") == "tool":
            m = {"role": "tool", "content": m.get("content", ""), **({"tool_name": m["name"]} if m.get("name") else {})}
        out.append(m)
    return out


def split_thinking(text: str, explicit_reasoning: str = "") -> tuple[str, str]:
    """Separate `<think>...</think>` blocks from final assistant content."""
    text = text or ""
    extracted_thoughts: list[str] = []
    if explicit_reasoning:
        extracted_thoughts.append(explicit_reasoning.strip())

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            extracted_thoughts.append(inner)
        return ""

    cleaned = _THINK_BLOCK_RE.sub(_collect, text).strip()
    return cleaned, "\n\n".join(extracted_thoughts).strip()


def clean_json_text(raw: str) -> str:
    """Clean thinking tags, markdown fences, and stray prose around JSON payloads."""
    cleaned, _ = split_thinking(raw)
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        json.loads(cleaned)
        return cleaned
    except json.JSONDecodeError:
        pass

    # Attempt balanced object or array extraction when small models add commentary.
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        if start == -1:
            continue
        depth = 0
        in_str = False
        escape = False
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if escape:
                escape = False
                continue
            if ch == "\\" and in_str:
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start : idx + 1]
                    try:
                        json.loads(candidate)
                        return candidate
                    except json.JSONDecodeError:
                        break
    return cleaned


def _ollama_root_url(base_url: str) -> str:
    root = (base_url or "http://localhost:11434").rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return root.rstrip("/")


class UnifiedLLMClient:
    """Single completion client supporting local Ollama, Bedrock Mantle, and OpenAI-compatible APIs."""

    def __init__(self, config: LLMProviderConfig, timeout_seconds: float = 300.0) -> None:
        self.config = config
        self.timeout_seconds = timeout_seconds
        self._openai_client: OpenAI | None = None
        self._usage_lock = threading.Lock()
        self._usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 0.0}
        if config.provider != "ollama":
            self._openai_client = OpenAI(
                base_url=config.base_url.rstrip("/"),
                api_key=config.api_key or "empty",
                timeout=timeout_seconds,
            )

    def usage_snapshot(self) -> dict[str, float]:
        """Cumulative token usage for this client (used for cost reporting)."""
        with self._usage_lock:
            return dict(self._usage)

    def _record_usage(self, resp: LLMResponse) -> LLMResponse:
        with self._usage_lock:
            self._usage["calls"] += 1
            self._usage["prompt_tokens"] += resp.prompt_tokens
            self._usage["completion_tokens"] += resp.completion_tokens
            self._usage["latency_ms"] += resp.latency_ms
        return resp

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        response_format: dict[str, Any] | None = None,
        temperature_override: float | None = None,
        max_tokens_override: int | None = None,
        force_json: bool = False,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        temperature = (
            temperature_override if temperature_override is not None else self.config.temperature
        )
        max_tokens = (
            max_tokens_override if max_tokens_override is not None else self.config.max_output_tokens
        )

        if self.config.provider == "ollama":
            return self._record_usage(
                self._chat_ollama(
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,
                    force_json=force_json,
                    started_at=t0,
                    tools=tools,
                )
            )

        return self._record_usage(
            self._chat_openai_compatible(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                force_json=force_json,
                started_at=t0,
                tools=tools,
            )
        )

    def _chat_ollama(
        self,
        *,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        response_format: dict[str, Any] | None,
        force_json: bool,
        started_at: float,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        root = _ollama_root_url(self.config.base_url)
        think_flag = self.config.thinking_mode != "off"
        payload: dict[str, Any] = {
            "model": self.config.model_id,
            "messages": _ollama_messages(messages),
            "stream": False,
            "keep_alive": "30m",
            "think": think_flag,
            "options": {
                "num_ctx": int(self.config.num_ctx),
                "temperature": float(temperature),
                "top_p": float(self.config.top_p),
                "num_predict": int(max_tokens),
            },
        }
        want_json = force_json or (
            isinstance(response_format, dict)
            and response_format.get("type") in {"json_object", "json_schema"}
        )
        if want_json:
            payload["format"] = "json"
            payload["think"] = False
        if tools:
            payload["tools"] = tools

        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(f"{root}/api/chat", json=payload)
            if resp.status_code == 400 and "think" in payload:
                # Fallback for Ollama models that reject the `think` flag.
                payload.pop("think", None)
                resp = client.post(f"{root}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        msg = data.get("message") or {}
        raw_content = msg.get("content") or ""
        raw_thinking = msg.get("thinking") or ""
        content, reasoning = split_thinking(raw_content, raw_thinking)
        if want_json:
            content = clean_json_text(content)

        p_tok = int(data.get("prompt_eval_count") or 0)
        c_tok = int(data.get("eval_count") or 0)
        tool_calls = [
            {"id": f"call_{i}_{int(time.time() * 1000)}", "name": (tc.get("function") or {}).get("name", ""),
             "arguments": _parse_args((tc.get("function") or {}).get("arguments"))}
            for i, tc in enumerate(msg.get("tool_calls") or [])
        ]
        return LLMResponse(
            content=content,
            reasoning=reasoning,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            model=self.config.model_id,
            provider="ollama",
            latency_ms=round((time.perf_counter() - started_at) * 1000, 2),
            raw={"done_reason": data.get("done_reason"), "num_ctx": self.config.num_ctx},
            tool_calls=tool_calls,
        )

    def _chat_openai_compatible(
        self,
        *,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        response_format: dict[str, Any] | None,
        force_json: bool,
        started_at: float,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        assert self._openai_client is not None
        kwargs: dict[str, Any] = {
            "model": self.config.model_id,
            "messages": messages,
            "temperature": float(temperature),
            "top_p": float(self.config.top_p),
            "max_tokens": int(max_tokens),
        }
        want_json = force_json or (
            isinstance(response_format, dict)
            and response_format.get("type") in {"json_object", "json_schema"}
        )
        if response_format is not None:
            kwargs["response_format"] = response_format
        elif force_json:
            kwargs["response_format"] = {"type": "json_object"}
        if tools:
            kwargs["tools"] = tools

        if (
            self.config.provider == "bedrock_mantle"
            and self.config.thinking_mode == "budget"
            and self.config.reasoning_budget > 0
        ):
            kwargs["extra_body"] = {"reasoning_budget": int(self.config.reasoning_budget)}

        try:
            completion = self._openai_client.chat.completions.create(**kwargs)
        except Exception as exc:
            # Retry once without provider-specific extras/response_format if endpoint rejects them.
            if "extra_body" in kwargs or "response_format" in kwargs:
                kwargs.pop("extra_body", None)
                if "response_format" in str(exc).lower():
                    kwargs.pop("response_format", None)
                completion = self._openai_client.chat.completions.create(**kwargs)
            else:
                raise

        choice = completion.choices[0].message
        raw_content = choice.content or ""
        explicit_reasoning = getattr(choice, "reasoning_content", "") or ""
        content, reasoning = split_thinking(raw_content, explicit_reasoning)
        if want_json:
            content = clean_json_text(content)

        usage = completion.usage
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        t_tok = int(getattr(usage, "total_tokens", p_tok + c_tok) or (p_tok + c_tok))
        tool_calls = [
            {"id": tc.id, "name": tc.function.name, "arguments": _parse_args(tc.function.arguments)}
            for tc in (getattr(choice, "tool_calls", None) or [])
            if getattr(tc, "function", None) is not None
        ]
        return LLMResponse(
            tool_calls=tool_calls,
            content=content,
            reasoning=reasoning,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            model=self.config.model_id,
            provider=self.config.provider,
            latency_ms=round((time.perf_counter() - started_at) * 1000, 2),
            raw={"finish_reason": completion.choices[0].finish_reason},
        )


def discover_ollama_models(base_url: str = "http://localhost:11434") -> dict[str, Any]:
    """Query local Ollama `/api/tags` for installed models."""
    root = _ollama_root_url(base_url)
    try:
        with httpx.Client(timeout=4.0) as client:
            resp = client.get(f"{root}/api/tags")
            resp.raise_for_status()
            data = resp.json()
        models = [
            {
                "id": m.get("name"),
                "size_bytes": m.get("size", 0),
                "context_length": (m.get("details") or {}).get("context_length"),
                "parameter_size": (m.get("details") or {}).get("parameter_size"),
                "capabilities": m.get("capabilities", []),
            }
            for m in data.get("models", [])
        ]
        return {"reachable": True, "base_url": root, "models": models}
    except Exception as exc:
        return {"reachable": False, "base_url": root, "models": [], "error": str(exc)}


def discover_openai_models(base_url: str, api_key: str) -> dict[str, Any]:
    """Query an OpenAI-compatible `/models` endpoint (Bedrock Mantle or Cloud API)."""
    if not base_url or not api_key:
        return {"reachable": False, "base_url": base_url, "models": [], "error": "Missing base_url or api_key"}
    try:
        url = f"{base_url.rstrip('/')}/models"
        with httpx.Client(timeout=6.0) as client:
            resp = client.get(url, headers={"Authorization": f"Bearer {api_key}"})
            resp.raise_for_status()
            data = resp.json()
        models = [{"id": item.get("id")} for item in data.get("data", []) if item.get("id")]
        return {"reachable": True, "base_url": base_url, "models": models}
    except Exception as exc:
        return {"reachable": False, "base_url": base_url, "models": [], "error": str(exc)}


class ResilientMem0LLM:
    """Adapter conforming to Mem0's `LLMBase.generate_response` contract.

    Mem0 calls this for its native extraction pipeline. Routing through
    `UnifiedLLMClient` gives Mem0 the same provider support as chat (Ollama native
    `num_ctx`, Bedrock Mantle, OpenAI-compatible), strips `<think>` blocks, and
    repairs JSON that small models wrap in prose or code fences.
    Exceptions propagate so Mem0 raises `LLMError` instead of silently storing nothing.
    """

    def __init__(self, llm_client: UnifiedLLMClient) -> None:
        self.client = llm_client
        self.config = llm_client.config

    def generate_response(
        self,
        messages: list[dict[str, Any]],
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        **kwargs: Any,
    ) -> str:
        resp = self.client.chat(
            messages=messages,
            response_format=response_format,
            temperature_override=0.05,
        )
        return resp.content


def probe_providers(cfg: MemorySystemConfig, env_settings: dict[str, str] | None = None) -> dict[str, Any]:
    """Return reachability and available models across configured providers."""
    env = env_settings if env_settings is not None else load_env_settings()
    ollama_info = discover_ollama_models(env["ollama_base_url"])
    bedrock_info = {
        "configured": bool(env["bedrock_api_key"]),
        "base_url": env["bedrock_base_url"],
        "default_model": env["bedrock_model_id"],
    }
    active = cfg.resolved_chat_llm(env)
    return {
        "active_provider": active.provider,
        "active_model": active.model_id,
        "active_num_ctx": active.num_ctx,
        "ollama": ollama_info,
        "bedrock_mantle": bedrock_info,
    }
