"""Configuration schemas, .env parsing, presets, and runtime config persistence."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_RUNTIME_CONFIG_PATH = DEFAULT_DATA_DIR / "runtime_config.json"

DEFAULT_SEMANTIC_PROMPT = """Extract concise, timeless factual memories about the user, their preferences, tools, projects, goals, or constraints.
Ignore small talk, greetings, and ephemeral filler.
Return strict JSON: {"facts": ["fact 1", "fact 2"]}. Return {"facts": []} if nothing durable was stated."""

DEFAULT_EPISODIC_PROMPT = """Summarize what happened in this interaction as a concise autobiographical episode including the context, action taken, and outcome or lesson learned.
Return strict JSON: {"facts": ["episode summary"]}. Return {"facts": []} if nothing meaningful occurred."""

DEFAULT_PROCEDURAL_PROMPT = """Extract reusable behavioral rules, workflows, formatting preferences, or step-by-step SOPs the user wants the agent to follow in future tasks.
Return strict JSON: {"facts": ["rule or SOP"]}. Return {"facts": []} if no reusable instruction was given."""


EMBEDDING_DIMS_CATALOG: dict[str, int] = {
    "BAAI/bge-small-en-v1.5": 384,
    "BAAI/bge-base-en-v1.5": 768,
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "all-MiniLM-L6-v2": 384,
    "multi-qa-MiniLM-L6-cos-v1": 384,
    "nomic-embed-text": 768,
    "nomic-embed-text:latest": 768,
    "mxbai-embed-large": 1024,
    "qwen3-embedding:0.6b": 1024,
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}


def load_env_settings(env_path: Path | str | None = None) -> dict[str, str]:
    """Parse standard and informal `.env` files without altering existing files.

    Supports both standard ``KEY=VALUE`` syntax and user-friendly keys such as
    ``api = ...`` and ``model id=...`` found in the workspace ``.env``.
    """
    path = Path(env_path) if env_path else (ROOT_DIR / ".env")
    parsed: dict[str, str] = {}

    if path.exists():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            raw_key, raw_val = line.split("=", 1)
            norm_key = raw_key.strip().lower().replace(" ", "_")
            value = raw_val.strip().strip('"').strip("'")
            if not value:
                continue
            parsed[norm_key] = value
            parsed[raw_key.strip()] = value

    def pick(*candidates: str, default: str = "") -> str:
        for key in candidates:
            if key in os.environ and os.environ[key].strip():
                return os.environ[key].strip()
            if key in parsed and parsed[key].strip():
                return parsed[key].strip()
            lowered = key.lower()
            if lowered in parsed and parsed[lowered].strip():
                return parsed[lowered].strip()
        return default

    bedrock_key = pick("BEDROCK_API_KEY", "AWS_BEARER_TOKEN_BEDROCK", "api")
    bedrock_model = pick("BEDROCK_MODEL_ID", "MODEL_ID", "model_id", default="nvidia.nemotron-super-3-120b")
    region = pick("AWS_REGION", "BEDROCK_REGION", default="us-east-1")
    bedrock_base = pick(
        "BEDROCK_BASE_URL",
        default=f"https://bedrock-mantle.{region}.api.aws/v1",
    )

    return {
        "bedrock_api_key": bedrock_key,
        "bedrock_model_id": bedrock_model,
        "bedrock_base_url": bedrock_base,
        "aws_region": region,
        "ollama_base_url": pick("OLLAMA_BASE_URL", default="http://localhost:11434/v1"),
        "ollama_model": pick("OLLAMA_MODEL", default="qwen3.5:0.8b"),
        "cloud_api_key": pick("CLOUD_API_KEY", "OPENAI_API_KEY", default=""),
        "cloud_base_url": pick("CLOUD_BASE_URL", "OPENAI_BASE_URL", default="https://api.openai.com/v1"),
        "cloud_model_id": pick("CLOUD_MODEL_ID", default="gpt-4o-mini"),
        "default_provider": pick("DEFAULT_LLM_PROVIDER", default="bedrock_mantle" if bedrock_key else "ollama"),
        "embedder_provider": pick("EMBEDDER_PROVIDER", default="fastembed"),
        "embedder_model": pick("EMBEDDER_MODEL", default="BAAI/bge-small-en-v1.5"),
        "storage_backend": pick("STORAGE_BACKEND", default="local"),
        "s3_bucket": pick("S3_BUCKET", default=""),
        "s3_prefix": pick("S3_PREFIX", default="agent-memory/"),
        "s3_region": pick("S3_REGION", default=region),
        "s3_endpoint_url": pick("S3_ENDPOINT_URL", default=""),
        "mlflow_tracking_uri": pick(
            "MLFLOW_TRACKING_URI",
            default=f"sqlite:///{(DEFAULT_DATA_DIR / 'mlflow.db').as_posix()}",
        ),
        "mlflow_experiment_name": pick("MLFLOW_EXPERIMENT_NAME", default="agent-memory-4-pillars"),
    }


def mask_secret(secret: str) -> str:
    """Return a safe display mask for API keys."""
    if not secret:
        return ""
    if len(secret) <= 10:
        return "***"
    return f"{secret[:6]}...{secret[-4:]}"


class LLMProviderConfig(BaseModel):
    """Runtime settings for an LLM provider (Ollama, Bedrock Mantle, or Cloud OpenAI-compatible)."""

    provider: Literal["ollama", "bedrock_mantle", "openai_compatible"] = "ollama"
    base_url: str = "http://localhost:11434/v1"
    api_key: str = ""
    model_id: str = "qwen3.5:0.8b"
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    max_output_tokens: int = Field(default=1024, ge=64, le=32768)
    num_ctx: int = Field(default=4096, ge=512, le=262144)
    thinking_mode: Literal["off", "auto", "budget"] = "off"
    reasoning_budget: int = Field(default=512, ge=0, le=32768)


class EmbedderConfig(BaseModel):
    """Embedding backend configuration with dimension resolution."""

    provider: Literal["fastembed", "ollama", "huggingface", "openai"] = "fastembed"
    model: str = "BAAI/bge-small-en-v1.5"
    base_url: str = ""
    api_key: str = ""
    embedding_dims: int = Field(default=384, ge=64, le=8192)

    @property
    def signature(self) -> str:
        safe_model = "".join(c if c.isalnum() else "_" for c in self.model.lower()).strip("_")
        return f"{self.provider}_{safe_model[:36]}_{self.embedding_dims}"


class ContextBudgetConfig(BaseModel):
    """Global context window and cross-layer token budget controls."""

    total_context_tokens: int = Field(default=4096, ge=512, le=262144)
    system_prompt_tokens: int = Field(default=350, ge=50, le=8192)
    overflow_strategy: Literal["priority_drop", "proportional_trim", "summarize_overflow"] = "priority_drop"
    layer_priority_order: list[str] = Field(
        default_factory=lambda: ["procedural", "working", "semantic", "episodic"]
    )
    prompt_section_order: list[str] = Field(
        default_factory=lambda: ["procedural", "semantic", "episodic", "working"]
    )
    sync_num_ctx_to_context_length: bool = True


class WorkingMemoryConfig(BaseModel):
    """Layer 1 (Working Memory) tuning controls."""

    enabled: bool = True
    max_turns: int = Field(default=6, ge=1, le=100)
    max_tokens: int = Field(default=1200, ge=64, le=65536)
    eviction_policy: Literal["consolidate_to_long_term", "summarize_and_evict", "fifo"] = (
        "consolidate_to_long_term"
    )
    auto_consolidate_on_overflow: bool = True
    include_scratchpad: bool = True
    mirror_to_mem0_run_id: bool = True


class EpisodicMemoryConfig(BaseModel):
    """Layer 2 (Episodic Memory) tuning controls."""

    enabled: bool = True
    top_k: int = Field(default=4, ge=1, le=50)
    max_tokens: int = Field(default=700, ge=64, le=32768)
    similarity_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    recency_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    decay_half_life_hours: float = Field(default=72.0, ge=0.5, le=8760.0)
    consolidation_trigger: Literal["every_n_turns", "on_session_end", "manual_only"] = "every_n_turns"
    consolidation_interval_turns: int = Field(default=4, ge=1, le=50)
    include_outcomes_and_timestamps: bool = True
    custom_extraction_prompt: str = DEFAULT_EPISODIC_PROMPT


class SemanticMemoryConfig(BaseModel):
    """Layer 3 (Semantic Memory) tuning controls."""

    enabled: bool = True
    top_k: int = Field(default=5, ge=1, le=50)
    max_tokens: int = Field(default=700, ge=64, le=32768)
    similarity_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    extraction_mode: Literal["auto_every_turn", "on_consolidation", "manual_only"] = "auto_every_turn"
    conflict_resolution_infer: bool = True
    min_fact_chars: int = Field(default=6, ge=1, le=200)
    custom_fact_extraction_prompt: str = DEFAULT_SEMANTIC_PROMPT
    custom_update_memory_prompt: str = ""


class ProceduralMemoryConfig(BaseModel):
    """Layer 4 (Procedural Memory) tuning controls."""

    enabled: bool = True
    top_k: int = Field(default=4, ge=1, le=50)
    max_tokens: int = Field(default=600, ge=64, le=32768)
    similarity_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    retrieval_mode: Literal["hybrid", "semantic_by_query", "always_include_pinned"] = "hybrid"
    auto_learn_from_feedback: bool = True
    infer_on_add: bool = False
    custom_rule_extraction_prompt: str = DEFAULT_PROCEDURAL_PROMPT


class StorageConfig(BaseModel):
    """Persistence & pluggable Object Store settings."""

    backend: Literal["local", "s3"] = "local"
    local_object_store_dir: str = str((DEFAULT_DATA_DIR / "object_store").as_posix())
    qdrant_base_dir: str = str((DEFAULT_DATA_DIR / "qdrant_db").as_posix())
    working_db_path: str = str((DEFAULT_DATA_DIR / "working_state.db").as_posix())
    s3_bucket: str = ""
    s3_prefix: str = "agent-memory/"
    s3_region: str = "us-east-1"
    s3_endpoint_url: str = ""
    auto_snapshot_on_write: bool = True


class ObservabilityConfig(BaseModel):
    """MLflow 3 tracking & dashboard settings."""

    mlflow_enabled: bool = True
    mlflow_tracking_uri: str = f"sqlite:///{(DEFAULT_DATA_DIR / 'mlflow.db').as_posix()}"
    mlflow_ui_url: str = "http://localhost:5000"
    experiment_name: str = "agent-memory-4-pillars"
    log_params_each_turn: bool = True


class MemorySystemConfig(BaseModel):
    """Top-level configuration object unifying models, context budgets, all 4 memory layers, and storage."""

    active_preset: str = "local_08b_balanced"
    llm: LLMProviderConfig = Field(default_factory=LLMProviderConfig)
    use_separate_extractor: bool = False
    extractor_llm: LLMProviderConfig = Field(
        default_factory=lambda: LLMProviderConfig(temperature=0.05, max_output_tokens=1024)
    )
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    context_budget: ContextBudgetConfig = Field(default_factory=ContextBudgetConfig)
    working: WorkingMemoryConfig = Field(default_factory=WorkingMemoryConfig)
    episodic: EpisodicMemoryConfig = Field(default_factory=EpisodicMemoryConfig)
    semantic: SemanticMemoryConfig = Field(default_factory=SemanticMemoryConfig)
    procedural: ProceduralMemoryConfig = Field(default_factory=ProceduralMemoryConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)

    def resolved_chat_llm(self, env_settings: dict[str, str] | None = None) -> LLMProviderConfig:
        """Return an LLMProviderConfig hydrated with `.env` defaults when fields are blank."""
        return _hydrate_llm(self.llm, self.context_budget, env_settings)

    def resolved_extractor_llm(self, env_settings: dict[str, str] | None = None) -> LLMProviderConfig:
        """Return the active Mem0 extraction LLM config (shared or split)."""
        source = self.extractor_llm if self.use_separate_extractor else self.llm
        hydrated = _hydrate_llm(source, self.context_budget, env_settings)
        # Keep extraction deterministic
        if not self.use_separate_extractor:
            hydrated = hydrated.model_copy(update={"temperature": min(hydrated.temperature, 0.1)})
        return hydrated


def _hydrate_llm(
    cfg: LLMProviderConfig,
    budget: ContextBudgetConfig,
    env_settings: dict[str, str] | None = None,
) -> LLMProviderConfig:
    env = env_settings if env_settings is not None else load_env_settings()
    data = cfg.model_dump()

    if cfg.provider == "ollama":
        if not data["base_url"] or "bedrock" in data["base_url"]:
            data["base_url"] = env["ollama_base_url"]
        if not data["model_id"] or data["model_id"].startswith("nvidia."):
            data["model_id"] = env["ollama_model"]
        if not data["api_key"]:
            data["api_key"] = "ollama"
    elif cfg.provider == "bedrock_mantle":
        if not data["base_url"] or "localhost:11434" in data["base_url"]:
            data["base_url"] = env["bedrock_base_url"]
        if not data["model_id"] or ":" in data["model_id"]:
            data["model_id"] = env["bedrock_model_id"]
        if not data["api_key"]:
            data["api_key"] = env["bedrock_api_key"]
    else:
        if not data["base_url"]:
            data["base_url"] = env["cloud_base_url"]
        if not data["model_id"]:
            data["model_id"] = env["cloud_model_id"]
        if not data["api_key"]:
            data["api_key"] = env["cloud_api_key"]

    if budget.sync_num_ctx_to_context_length:
        data["num_ctx"] = budget.total_context_tokens

    return LLMProviderConfig(**data)


def build_preset(preset_name: str, env_settings: dict[str, str] | None = None) -> MemorySystemConfig:
    """Create a named preset configuration hydrated from environment settings."""
    env = env_settings if env_settings is not None else load_env_settings()
    base = MemorySystemConfig(
        embedder=EmbedderConfig(
            provider=env["embedder_provider"],  # type: ignore[arg-type]
            model=env["embedder_model"],
            embedding_dims=EMBEDDING_DIMS_CATALOG.get(env["embedder_model"], 384),
        ),
        storage=StorageConfig(
            backend=env["storage_backend"],  # type: ignore[arg-type]
            s3_bucket=env["s3_bucket"],
            s3_prefix=env["s3_prefix"],
            s3_region=env["s3_region"],
            s3_endpoint_url=env["s3_endpoint_url"],
        ),
        observability=ObservabilityConfig(
            mlflow_tracking_uri=env["mlflow_tracking_uri"],
            experiment_name=env["mlflow_experiment_name"],
        ),
    )

    if preset_name == "local_08b_tight":
        base.active_preset = "local_08b_tight"
        base.llm = LLMProviderConfig(
            provider="ollama",
            base_url=env["ollama_base_url"],
            api_key="ollama",
            model_id=env["ollama_model"],
            temperature=0.2,
            max_output_tokens=512,
            num_ctx=2048,
            thinking_mode="off",
        )
        base.context_budget.total_context_tokens = 2048
        base.context_budget.system_prompt_tokens = 250
        base.working.max_turns = 4
        base.working.max_tokens = 600
        base.episodic.top_k = 2
        base.episodic.max_tokens = 300
        base.semantic.top_k = 3
        base.semantic.max_tokens = 350
        base.procedural.top_k = 2
        base.procedural.max_tokens = 250
        return base

    if preset_name == "ollama_gemma4_cloud":
        base.active_preset = "ollama_gemma4_cloud"
        base.llm = LLMProviderConfig(
            provider="ollama",
            base_url=env["ollama_base_url"],
            api_key="ollama",
            model_id="gemma4:31b-cloud",
            temperature=0.25,
            max_output_tokens=2048,
            num_ctx=16384,
            thinking_mode="off",
        )
        base.context_budget.total_context_tokens = 16384
        base.context_budget.system_prompt_tokens = 500
        base.working.max_turns = 10
        base.working.max_tokens = 3500
        base.episodic.top_k = 6
        base.episodic.max_tokens = 2000
        base.semantic.top_k = 8
        base.semantic.max_tokens = 2000
        base.procedural.top_k = 6
        base.procedural.max_tokens = 1200
        return base

    if preset_name == "bedrock_nemotron_16k":
        base.active_preset = "bedrock_nemotron_16k"
        base.llm = LLMProviderConfig(
            provider="bedrock_mantle",
            base_url=env["bedrock_base_url"],
            api_key="",  # hydrated dynamically from .env so secret isn't stored in runtime_config.json
            model_id=env["bedrock_model_id"],
            temperature=0.3,
            max_output_tokens=2048,
            num_ctx=16384,
            thinking_mode="budget",
            reasoning_budget=512,
        )
        base.context_budget.total_context_tokens = 16384
        base.context_budget.system_prompt_tokens = 500
        base.working.max_turns = 10
        base.working.max_tokens = 4000
        base.episodic.top_k = 6
        base.episodic.max_tokens = 2500
        base.semantic.top_k = 8
        base.semantic.max_tokens = 2500
        base.procedural.top_k = 6
        base.procedural.max_tokens = 1500
        return base

    if preset_name == "cloud_high_recall_32k":
        base.active_preset = "cloud_high_recall_32k"
        base.llm = LLMProviderConfig(
            provider="openai_compatible",
            base_url=env["cloud_base_url"],
            api_key="",
            model_id=env["cloud_model_id"],
            temperature=0.3,
            max_output_tokens=4096,
            num_ctx=32768,
            thinking_mode="auto",
        )
        base.context_budget.total_context_tokens = 32768
        base.context_budget.system_prompt_tokens = 600
        base.working.max_turns = 16
        base.working.max_tokens = 8000
        base.episodic.top_k = 10
        base.episodic.max_tokens = 5000
        base.semantic.top_k = 12
        base.semantic.max_tokens = 5000
        base.procedural.top_k = 8
        base.procedural.max_tokens = 2500
        return base

    # Default: local_08b_balanced
    base.active_preset = "local_08b_balanced"
    base.llm = LLMProviderConfig(
        provider="ollama",
        base_url=env["ollama_base_url"],
        api_key="ollama",
        model_id=env["ollama_model"],
        temperature=0.25,
        max_output_tokens=1024,
        num_ctx=4096,
        thinking_mode="off",
    )
    return base


LIST_PRESETS: dict[str, str] = {
    "local_08b_tight": "Local Ollama 0.8B • Tight 2K Context",
    "local_08b_balanced": "Local Ollama 0.8B • Balanced 4K Context",
    "ollama_gemma4_cloud": "Ollama Cloud (gemma4:31b-cloud) • 16K Context",
    "bedrock_nemotron_16k": "Bedrock Mantle (.env Nemotron 120B) • 16K Context",
    "cloud_high_recall_32k": "Custom Cloud API • High-Recall 32K Context",
}


def load_or_create_runtime_config(
    config_path: Path | str | None = None,
    env_path: Path | str | None = None,
) -> MemorySystemConfig:
    """Load persisted runtime config or create one matching `.env` defaults."""
    env = load_env_settings(env_path)
    path = Path(config_path) if config_path else DEFAULT_RUNTIME_CONFIG_PATH
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        return MemorySystemConfig.model_validate(raw)

    default_preset = (
        "bedrock_nemotron_16k"
        if env["default_provider"] == "bedrock_mantle"
        else "local_08b_balanced"
    )
    cfg = build_preset(default_preset, env)
    save_runtime_config(cfg, path)
    return cfg


def save_runtime_config(
    cfg: MemorySystemConfig,
    config_path: Path | str | None = None,
) -> Path:
    """Persist runtime config atomically without leaking env-sourced secrets."""
    path = Path(config_path) if config_path else DEFAULT_RUNTIME_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    tmp_path.replace(path)
    return path


def sanitize_config_for_ui(
    cfg: MemorySystemConfig,
    env_settings: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Return a JSON-safe config dict with masked API keys for UI rendering."""
    env = env_settings if env_settings is not None else load_env_settings()
    data = cfg.model_dump()
    for section in ("llm", "extractor_llm"):
        raw_key = data[section].get("api_key") or ""
        provider = data[section].get("provider")
        has_env_key = False
        if not raw_key and provider == "bedrock_mantle" and env["bedrock_api_key"]:
            has_env_key = True
            data[section]["api_key_masked"] = mask_secret(env["bedrock_api_key"]) + " (.env)"
        elif not raw_key and provider == "openai_compatible" and env["cloud_api_key"]:
            has_env_key = True
            data[section]["api_key_masked"] = mask_secret(env["cloud_api_key"]) + " (.env)"
        else:
            data[section]["api_key_masked"] = mask_secret(raw_key)
        data[section]["has_api_key"] = bool(raw_key or has_env_key or provider == "ollama")
        data[section]["api_key"] = ""
    return data
