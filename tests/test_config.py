"""Unit tests for .env loading, presets, and MemorySystemConfig hydration."""

from __future__ import annotations

from pathlib import Path

from agent_memory.config import (
    MemorySystemConfig,
    build_preset,
    load_env_settings,
    load_or_create_runtime_config,
    sanitize_config_for_ui,
)


def test_parse_informal_and_standard_env(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "api =  ABSK_TEST_SECRET_KEY_12345\n\nmodel id=nvidia.nemotron-super-3-120b\n",
        encoding="utf-8",
    )
    parsed = load_env_settings(env_file)
    assert parsed["bedrock_api_key"] == "ABSK_TEST_SECRET_KEY_12345"
    assert parsed["bedrock_model_id"] == "nvidia.nemotron-super-3-120b"
    assert parsed["bedrock_base_url"] == "https://bedrock-mantle.us-east-1.api.aws/v1"


def test_presets_and_num_ctx_sync(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("api = ABSK_DUMMY_987654\nmodel id=nvidia.nemotron-super-3-120b\n", encoding="utf-8")
    env = load_env_settings(env_file)

    tight = build_preset("local_08b_tight", env)
    assert tight.llm.provider == "ollama"
    assert tight.llm.model_id == "qwen3.5:0.8b"
    assert tight.context_budget.total_context_tokens == 2048
    assert tight.resolved_chat_llm(env).num_ctx == 2048

    bedrock = build_preset("bedrock_nemotron_16k", env)
    resolved = bedrock.resolved_chat_llm(env)
    assert resolved.provider == "bedrock_mantle"
    assert resolved.model_id == "nvidia.nemotron-super-3-120b"
    assert resolved.api_key == "ABSK_DUMMY_987654"
    assert resolved.num_ctx == 16384


def test_sanitize_masks_secrets(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("api = ABSK_SUPER_SECRET_TOKEN_XYZ\n", encoding="utf-8")
    env = load_env_settings(env_file)
    cfg = build_preset("bedrock_nemotron_16k", env)
    sanitized = sanitize_config_for_ui(cfg, env)
    assert sanitized["llm"]["api_key"] == ""
    assert "ABSK_SUPER" not in sanitized["llm"]["api_key_masked"]
    assert sanitized["llm"]["has_api_key"] is True


def test_runtime_config_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "runtime_config.json"
    env_file = tmp_path / ".env"
    env_file.write_text("api = ABSK_TEST\n", encoding="utf-8")

    cfg: MemorySystemConfig = load_or_create_runtime_config(cfg_path, env_file)
    assert cfg_path.exists()
    assert cfg.llm.provider == "bedrock_mantle"
    assert cfg.working.max_turns >= 6
