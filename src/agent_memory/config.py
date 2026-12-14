"""Configuration schemas, .env parsing, presets, and runtime config persistence."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field, field_validator

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_RUNTIME_CONFIG_PATH = DEFAULT_DATA_DIR / "runtime_config.json"
DEFAULT_API_KEYS_PATH = DEFAULT_DATA_DIR / "api_keys.json"

# Env files read in order; later files only fill keys the earlier ones left unset.
# `.env` holds LLM credentials; `.env.infra` holds generated SeaweedFS/Qdrant credentials.
ENV_FILES = (".env", ".env.infra")

# Mem0's native additive extraction prompt is ~8.4K tokens before the conversation is
# appended, so the extraction model needs a much larger window than the chat budget.
MEM0_EXTRACTOR_MIN_CTX = 16384

# These are Mem0 `custom_instructions`: they steer *what* Mem0 extracts. Mem0's own
# system prompt defines the JSON output format, so these must not specify one.
DEFAULT_SEMANTIC_PROMPT = """Extract durable facts about the user: preferences, tools, tech stack, projects, team, location, goals, and constraints.
Write each fact as a short standalone sentence that names the subject (for example "User's primary database is PostgreSQL").
Ignore greetings, small talk, and anything that is only true for the current moment."""

DEFAULT_EPISODIC_PROMPT = """Record what happened as autobiographical episodes: the situation or problem, the action taken, and the outcome or lesson learned.
Write each episode as one sentence and keep concrete details such as error codes, parameter values, services, and dates.
Do not record timeless preferences or general facts here; only events and experiences."""

DEFAULT_PROCEDURAL_PROMPT = """Extract reusable instructions the user wants the assistant to follow in future tasks: response formatting rules, workflows, checklists, and step-by-step procedures.
Write each one as an imperative rule (for example "Always start answers with a 2-bullet TL;DR").
Ignore one-off requests that only apply to the current question."""

_LEGACY_PROMPT_MARKERS = ('{"facts"', "Return strict JSON")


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


def _parse_env_file(path: Path) -> dict[str, str]:
    """Parse standard and informal `KEY=VALUE` lines (keys may contain spaces)."""
    parsed: dict[str, str] = {}
    if not path.exists():
        return parsed
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        raw_key, raw_val = line.split("=", 1)
        norm_key = raw_key.strip().lower().replace(" ", "_")
        value = raw_val.strip().strip('"').strip("'")
        if not value:
            continue
        parsed.setdefault(norm_key, value)
        parsed.setdefault(raw_key.strip(), value)
    return parsed


def load_env_settings(env_path: Path | str | None = None) -> dict[str, str]:
    """Parse `.env` (+ `.env.infra`) without altering them.

    Supports both standard ``KEY=VALUE`` syntax and user-friendly keys such as
    ``api = ...`` and ``model id=...`` found in the workspace ``.env``.
    Process environment variables take precedence over file values.
    """
    if env_path:
        paths = [Path(env_path)]
        infra = Path(env_path).with_name(".env.infra")
        if infra != paths[0]:
            paths.append(infra)
    else:
        paths = [ROOT_DIR / name for name in ENV_FILES]

    parsed: dict[str, str] = {}
    for path in paths:
        for key, value in _parse_env_file(path).items():
            parsed.setdefault(key, value)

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
        # Object store (SeaweedFS speaks the S3 API, so it uses the s3 backend + endpoint URL).
        "storage_backend": pick("STORAGE_BACKEND", default="local"),
        "s3_bucket": pick("S3_BUCKET", default=""),
        "s3_prefix": pick("S3_PREFIX", default="agent-memory/"),
        "s3_region": pick("S3_REGION", default=region),
        "s3_endpoint_url": pick("S3_ENDPOINT_URL", default=""),
        "s3_access_key_id": pick("S3_ACCESS_KEY_ID", default=""),
        "s3_secret_access_key": pick("S3_SECRET_ACCESS_KEY", default=""),
        # Vector store
        "vector_backend": pick("VECTOR_BACKEND", default="qdrant_embedded"),
        "qdrant_url": pick("QDRANT_URL", default="http://localhost:6333"),
        "qdrant_api_key": pick("QDRANT_API_KEY", default=""),
        # Working memory
        "working_backend": pick("WORKING_BACKEND", default="sqlite"),
        "postgres_url": pick("POSTGRES_URL", default=""),
        # Auth
        "auth_enabled": pick("AUTH_ENABLED", default="true"),
        "api_keys_file": pick("API_KEYS_FILE", default=str(DEFAULT_API_KEYS_PATH)),
        "mlflow_tracking_uri": pick(
            "MLFLOW_TRACKING_URI",
            default=f"sqlite:///{(DEFAULT_DATA_DIR / 'mlflow.db').as_posix()}",
        ),
        "mlflow_experiment_name": pick("MLFLOW_EXPERIMENT_NAME", default="agent-memory-4-pillars"),
    }


def env_flag(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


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


def _migrate_legacy_prompt(value: str, default: str) -> str:
    """Replace pre-Mem0-native prompts that demanded a conflicting `{"facts": ...}` format."""
    if not value or not value.strip() or any(m in value for m in _LEGACY_PROMPT_MARKERS):
        return default
    return value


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

    @field_validator("custom_extraction_prompt", mode="before")
    @classmethod
    def _migrate_prompt(cls, v: Any) -> str:
        return _migrate_legacy_prompt(str(v or ""), DEFAULT_EPISODIC_PROMPT)


class SemanticMemoryConfig(BaseModel):
    """Layer 3 (Semantic Memory) tuning controls."""

    enabled: bool = True
    top_k: int = Field(default=5, ge=1, le=50)
    max_tokens: int = Field(default=700, ge=64, le=32768)
    similarity_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    extraction_mode: Literal["auto_every_turn", "on_consolidation", "manual_only"] = "auto_every_turn"
    # Mem0 2.x extraction is additive-only. When enabled, facts contradicted by newly
    # extracted ones are expired (hidden from retrieval, kept for audit) instead of deleted.
    supersede_conflicts: bool = Field(
        default=True,
        validation_alias=AliasChoices("supersede_conflicts", "conflict_resolution_infer"),
    )
    custom_fact_extraction_prompt: str = DEFAULT_SEMANTIC_PROMPT

    @field_validator("custom_fact_extraction_prompt", mode="before")
    @classmethod
    def _migrate_prompt(cls, v: Any) -> str:
        return _migrate_legacy_prompt(str(v or ""), DEFAULT_SEMANTIC_PROMPT)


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

    @field_validator("custom_rule_extraction_prompt", mode="before")
    @classmethod
    def _migrate_prompt(cls, v: Any) -> str:
        return _migrate_legacy_prompt(str(v or ""), DEFAULT_PROCEDURAL_PROMPT)


class ToolsConfig(BaseModel):
    """Agent tool use (file management in the object store)."""

    files_enabled: bool = True
    max_tool_rounds: int = Field(default=4, ge=1, le=10)
    read_max_chars: int = Field(default=6000, ge=500, le=100000)
    max_upload_mb: int = Field(default=25, ge=1, le=500)


class WritebackConfig(BaseModel):
    """How long-term memory extraction runs relative to the chat reply."""

    # "async": reply returns immediately; Mem0 extraction runs on a background worker
    # (like AgentCore's asynchronous long-term extraction). "sync": reply waits for it.
    mode: Literal["async", "sync"] = "async"
    max_queue: int = Field(default=256, ge=1, le=10000)
    max_retries: int = Field(default=1, ge=0, le=5)


class StorageConfig(BaseModel):
    """Persistence settings. Infra fields are overridden from env (see `apply_infra_env`)."""

    backend: Literal["local", "s3"] = "local"
    local_object_store_dir: str = str((DEFAULT_DATA_DIR / "object_store").as_posix())
    qdrant_base_dir: str = str((DEFAULT_DATA_DIR / "qdrant_db").as_posix())
    working_db_path: str = str((DEFAULT_DATA_DIR / "working_state.db").as_posix())
    s3_bucket: str = ""
    s3_prefix: str = "agent-memory/"
    s3_region: str = "us-east-1"
    s3_endpoint_url: str = ""
    s3_force_path_style: bool = True
    vector_backend: Literal["qdrant_server", "qdrant_embedded"] = "qdrant_embedded"
    qdrant_url: str = "http://localhost:6333"
    # Working memory: "sqlite" (original custom store, kept for rollback) or
    # "langgraph_postgres" (LangGraph PostgresSaver checkpointer). Connection URL comes from env.
    working_backend: Literal["sqlite", "langgraph_postgres"] = "sqlite"
    auto_snapshot_on_write: bool = True

    @property
    def object_store_label(self) -> str:
        if self.backend != "s3":
            return "local"
        return "seaweedfs" if self.s3_endpoint_url else "aws-s3"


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
        default_factory=lambda: LLMProviderConfig(temperature=0.05, max_output_tokens=2048)
    )
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    context_budget: ContextBudgetConfig = Field(default_factory=ContextBudgetConfig)
    working: WorkingMemoryConfig = Field(default_factory=WorkingMemoryConfig)
    episodic: EpisodicMemoryConfig = Field(default_factory=EpisodicMemoryConfig)
    semantic: SemanticMemoryConfig = Field(default_factory=SemanticMemoryConfig)
    procedural: ProceduralMemoryConfig = Field(default_factory=ProceduralMemoryConfig)
    writeback: WritebackConfig = Field(default_factory=WritebackConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)

    def resolved_chat_llm(self, env_settings: dict[str, str] | None = None) -> LLMProviderConfig:
        """Return an LLMProviderConfig hydrated with `.env` defaults when fields are blank."""
        return _hydrate_llm(self.llm, self.context_budget, env_settings)

    def resolved_extractor_llm(self, env_settings: dict[str, str] | None = None) -> LLMProviderConfig:
        """Return the active Mem0 extraction LLM config (shared or split)."""
        source = self.extractor_llm if self.use_separate_extractor else self.llm
        hydrated = _hydrate_llm(source, self.context_budget, env_settings)
        updates: dict[str, Any] = {
            # Mem0's extraction prompt alone is ~8.4K tokens; never inherit a small chat window.
            "num_ctx": max(hydrated.num_ctx, MEM0_EXTRACTOR_MIN_CTX),
            "max_output_tokens": max(hydrated.max_output_tokens, 2048),
            # Reasoning tokens are wasted on JSON extraction and can crowd out the answer.
            "thinking_mode": "off",
        }
        if not self.use_separate_extractor:
            updates["temperature"] = min(hydrated.temperature, 0.1)
        return hydrated.model_copy(update=updates)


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


def apply_infra_env(cfg: MemorySystemConfig, env: dict[str, str]) -> MemorySystemConfig:
    """Make env the source of truth for infrastructure endpoints (object store + vector DB).

    Infra is provisioned outside the app (docker compose), so the runtime config file and
    the UI must not be able to point the app at a different store than the one deployed.
    """
    backend = env.get("storage_backend", "local")
    cfg.storage.backend = backend if backend in ("local", "s3") else "local"  # type: ignore[assignment]
    cfg.storage.s3_bucket = env.get("s3_bucket", "")
    cfg.storage.s3_prefix = env.get("s3_prefix", "agent-memory/")
    cfg.storage.s3_region = env.get("s3_region", "us-east-1")
    cfg.storage.s3_endpoint_url = env.get("s3_endpoint_url", "")
    vb = env.get("vector_backend", "qdrant_embedded")
    cfg.storage.vector_backend = vb if vb in ("qdrant_server", "qdrant_embedded") else "qdrant_embedded"  # type: ignore[assignment]
    cfg.storage.qdrant_url = env.get("qdrant_url", "http://localhost:6333")
    wb = env.get("working_backend", "sqlite")
    cfg.storage.working_backend = wb if wb in ("sqlite", "langgraph_postgres") else "sqlite"  # type: ignore[assignment]
    return cfg


def build_preset(preset_name: str, env_settings: dict[str, str] | None = None) -> MemorySystemConfig:
    """Create a named preset configuration hydrated from environment settings."""
    env = env_settings if env_settings is not None else load_env_settings()
    base = MemorySystemConfig(
        embedder=EmbedderConfig(
            provider=env["embedder_provider"],  # type: ignore[arg-type]
            model=env["embedder_model"],
            embedding_dims=EMBEDDING_DIMS_CATALOG.get(env["embedder_model"], 384),
        ),
        observability=ObservabilityConfig(
            mlflow_tracking_uri=env["mlflow_tracking_uri"],
            experiment_name=env["mlflow_experiment_name"],
        ),
    )
    apply_infra_env(base, env)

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
        return apply_infra_env(MemorySystemConfig.model_validate(raw), env)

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
    data["embedder"]["api_key"] = ""
    data["storage"]["object_store_label"] = cfg.storage.object_store_label
    return data
