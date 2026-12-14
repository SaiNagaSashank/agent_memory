"""MLflow 3 GenAI tracing, experiment logging, and trace lookup helpers."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import mlflow

from agent_memory.config import MemorySystemConfig, ObservabilityConfig


class ObservabilityManager:
    """Wraps MLflow 3 GenAI tracing and hyperparameter logging safely."""

    def __init__(self, cfg: ObservabilityConfig) -> None:
        self.cfg = cfg
        self.enabled = cfg.mlflow_enabled
        self.experiment_id: str | None = None
        if self.enabled:
            self.configure(cfg)

    def configure(self, cfg: ObservabilityConfig) -> None:
        self.cfg = cfg
        self.enabled = cfg.mlflow_enabled
        if not self.enabled:
            return
        mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
        exp = mlflow.set_experiment(cfg.experiment_name)
        self.experiment_id = getattr(exp, "experiment_id", None)
        try:
            mlflow.openai.autolog()
        except Exception:
            # Autologging is optional if using Ollama native REST path or mocked tests.
            pass

    def span(self, name: str, span_type: str = "CHAIN", inputs: dict[str, Any] | None = None):
        """Return an MLflow trace span context manager or no-op when disabled."""
        if not self.enabled:
            return nullcontext(None)
        return mlflow.start_span(name=name, span_type=span_type)

    def get_last_trace_id(self) -> str | None:
        if not self.enabled:
            return None
        try:
            return mlflow.get_last_active_trace_id()
        except Exception:
            return None

    def trace_url(self, trace_id: str | None) -> str:
        base = (self.cfg.mlflow_ui_url or "http://localhost:5000").rstrip("/")
        if self.experiment_id and trace_id:
            return f"{base}/#/experiments/{self.experiment_id}/traces?selectedTraceId={trace_id}"
        if self.experiment_id:
            return f"{base}/#/experiments/{self.experiment_id}"
        return base

    def log_turn_experiment(
        self,
        cfg: MemorySystemConfig,
        metrics: dict[str, float],
        tags: dict[str, str] | None = None,
    ) -> str | None:
        """Log active memory hyperparameters and turn metrics into an MLflow Run."""
        if not self.enabled or not self.cfg.log_params_each_turn:
            return None
        try:
            chat_llm = cfg.resolved_chat_llm()
            params = {
                "preset": cfg.active_preset,
                "llm_provider": chat_llm.provider,
                "llm_model": chat_llm.model_id,
                "total_context_tokens": cfg.context_budget.total_context_tokens,
                "overflow_strategy": cfg.context_budget.overflow_strategy,
                "working_max_turns": cfg.working.max_turns,
                "working_max_tokens": cfg.working.max_tokens,
                "episodic_top_k": cfg.episodic.top_k,
                "episodic_decay_half_life_h": cfg.episodic.decay_half_life_hours,
                "semantic_top_k": cfg.semantic.top_k,
                "semantic_infer": cfg.semantic.conflict_resolution_infer,
                "procedural_top_k": cfg.procedural.top_k,
                "embedder": f"{cfg.embedder.provider}:{cfg.embedder.model}",
                "storage_backend": cfg.storage.backend,
            }
            with mlflow.start_run(run_name=f"turn-{chat_llm.model_id}", nested=False) as run:
                mlflow.log_params(params)
                mlflow.log_metrics(metrics)
                if tags:
                    mlflow.set_tags(tags)
                return run.info.run_id
        except Exception:
            return None
