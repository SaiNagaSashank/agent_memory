"""Four-part Cognitive Agent Memory platform built on open-source Mem0."""

import os

# Must be configured before importing `mem0` or `mlflow` so telemetry vector
# stores do not open duplicate local Qdrant locks on `~/.mem0/migrations_qdrant`.
os.environ.setdefault("MEM0_TELEMETRY", "False")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

__version__ = "0.1.0"
