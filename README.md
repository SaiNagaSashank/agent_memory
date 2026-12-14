# 4-Part Cognitive Agent Memory Studio (Mem0 + Ollama / Cloud APIs + MLflow 3)

A complete, observable implementation and interactive workbench demonstrating the **4 Cognitive Agent Memory Layers** using open-source **Mem0** (`mem0ai`), local **Qdrant** vector storage, **Local Ollama (`qwen3.5:0.8b`)**, **Amazon Bedrock Mantle** (from `.env`), or **any Cloud OpenAI-compatible API**.

## The 4 Cognitive Memory Pillars

| Memory Type | Cognitive Role | Mem0 & Storage Design |
|---|---|---|
| **1. Working Memory** | Active conversation buffer, current task goal, and JSON scratchpad | SQLite sliding window (`max_turns`, `max_tokens`) with configurable eviction (`consolidate_to_long_term`, `summarize_and_evict`, `fifo`) and optional Mem0 `run_id` mirroring |
| **2. Episodic Memory** | Autobiographical timeline of past sessions, incidents, and outcomes | Dedicated Mem0 Qdrant store scoped by `user_id` + `run_id` with exponential time-decay recency re-ranking |
| **3. Semantic Memory** | Timeless user facts, preferences, stack constraints, and domain truths | Dedicated Mem0 Qdrant store scoped by `user_id` using Mem0's LLM conflict reconciliation (`ADD`, `UPDATE`, `DELETE`, `NONE`) |
| **4. Procedural Memory** | Reusable rules, SOPs, checklists, and learned feedback behaviors | Dedicated Mem0 Qdrant store scoped by `agent_id` with automatic feedback rule distillation and hybrid pinned/semantic retrieval |

## Key Features

- **Pluggable Multi-Provider Routing:** Switch live between **Local Ollama (`qwen3.5:0.8b`)** (with `num_ctx` sync and `<think>` cleanup), **Amazon Bedrock Mantle** (`nvidia.nemotron-super-3-120b` from `.env`), **any Cloud OpenAI-compatible API**, or **Split Mode** (local chat + cloud extraction).
- **Full-Scale Live Memory Configurator:** Tune total context length, per-layer token caps, overflow strategies, `top_k`, similarity thresholds, episodic decay half-life, consolidation triggers, and custom Mem0 extraction prompts.
- **4-Page Interactive Dashboard (`http://127.0.0.1:8000`):**
  1. **Studio & Chat** — Live chat, layer ablation toggles, side-by-side ablation comparator, and 4 guided demo scenarios.
  2. **Live Data-Flow Monitor** — Real-time Server-Sent Events (SSE) pipeline visualization, context window diffs, and streaming mutation ledger.
  3. **Persistent & Episodic Store Explorer** — Inspect all stored Episodic timelines, Semantic facts, Procedural rules, Working SQLite sessions, and S3-layout object snapshots.
  4. **Memory & Model Configurator** — Live presets, parameter tuning, and provider switching.
- **Object-Store-Ready Persistence:** Uses `LocalObjectStore` (`./data/object_store/`) with an S3 key hierarchy today and includes a `boto3`-backed `S3ObjectStore` adapter for drop-in migration to S3 / MinIO later.
- **MLflow 3 GenAI Dashboard (`http://127.0.0.1:5000`):** Traces every memory lookup, context allocation, LLM call, and Mem0 writeback with logged memory hyperparameters.

## Quickstart

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Start both MLflow 3 (:5000) and Agent Memory Studio (:8000)
python scripts/start_dashboards.py
```

Or run the guided CLI demonstration:

```powershell
python scripts/run_cli_demo.py --preset local_08b_balanced
python scripts/run_cli_demo.py --preset bedrock_nemotron_16k
```

Run tests:

```powershell
.\.venv\Scripts\pytest.exe -v tests/
```
