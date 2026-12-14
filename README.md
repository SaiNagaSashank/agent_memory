# Agent Memory Studio: open-source agent memory on Mem0

A self-hosted proof of concept that replaces Amazon Bedrock AgentCore Memory with open-source
components, while still using Bedrock models (or Ollama / any OpenAI-compatible API) for chat.

| Concern | AgentCore Memory | This project |
|---|---|---|
| Short-term memory | Session events | **Working memory**: LangGraph `PostgresSaver` checkpointer (or the original SQLite store) |
| Long-term memory | Strategies: semantic, user preference, summary, episodic, custom | **Mem0** layers: semantic, episodic, procedural (native `Memory.add(infer=True)` with per-layer custom instructions) |
| Extraction timing | Asynchronous after `CreateEvent` | Asynchronous background writeback queue (or sync, configurable) |
| Vector index | Managed | **Qdrant** server |
| Object storage | Managed | **SeaweedFS** (S3 API): memory snapshots and audit log |
| Access control | IAM | API keys scoped to `user_id` / `agent_id` |
| Migration | — | `scripts/import_agentcore.py` copies AgentCore long-term records into Mem0 |

## Architecture

```
chat request ──► MemoryAgent
                  ├─ retrieve: Working (LangGraph/Postgres) + Episodic/Semantic/Procedural (Mem0 → Qdrant)
                  ├─ ContextBudgetAllocator: per-layer + total token limits
                  ├─ LLM (Bedrock Mantle / Ollama / OpenAI-compatible)
                  ├─ append turn to Working Memory (in the request)
                  └─ queue writeback ──► worker: Mem0 extraction → supersede contradicted facts
                                                 → snapshots + audit log to SeaweedFS
```

What Mem0 does and what this code adds:

- **Mem0:** extraction (its own prompt, steered by `custom_instructions`), hash dedup, entity
  linking, history, hybrid dense + BM25 search, scoping by `user_id` / `agent_id` / `run_id`,
  `expiration_date`, `delete_all`.
- **Added here:** Mem0 2.x only adds facts, so after each add the extractor LLM marks
  contradicted facts as superseded (expired via Mem0, kept for audit). Episodic results get a
  recency re-rank. Procedural rules are learned when the user says things like "from now on".
  Working memory and prompt assembly are outside Mem0's scope.

## Run it

Requirements: Docker Desktop, the project `.venv`, and LLM credentials in `.env`
(see `.env.example`).

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/setup_infra.py          # first run: add --migrate to copy existing local data
python scripts/start_dashboards.py
```

- Studio: http://127.0.0.1:8000 (sign in with an API key)
- MLflow traces and metrics: http://127.0.0.1:5000

`setup_infra.py` is idempotent. On first run it writes `.env.infra` with random credentials,
starts SeaweedFS, Qdrant and Postgres with docker compose, waits until they answer, and creates
an admin API key (printed once). `start_dashboards.py` refuses to start if a port is busy or a
service is unreachable, and tells you what to fix.

Stop: `Ctrl+C`, then `docker compose --env-file .env.infra down`. Do not add `-v`; it deletes the
data volumes.

## Configuration

| File | Holds | Committed |
|---|---|---|
| `.env` | LLM credentials (`api = ...`, `model id=...` or standard keys) | no |
| `.env.infra` | SeaweedFS, Qdrant, Postgres endpoints and credentials, backend switches | no |
| `data/runtime_config.json` | Memory tuning saved from the Studio UI | no |
| `data/api_keys.json` | SHA-256 hashes of API keys | no |

Infrastructure endpoints come only from env, so the UI cannot point the app at a store that
isn't deployed. Backend switches in `.env.infra` (restart after changing):

| Variable | Values | Rollback value |
|---|---|---|
| `STORAGE_BACKEND` | `s3` (SeaweedFS) / `local` | `local` |
| `VECTOR_BACKEND` | `qdrant_server` / `qdrant_embedded` | `qdrant_embedded` |
| `WORKING_BACKEND` | `langgraph_postgres` / `sqlite` | `sqlite` |

The local fallbacks still hold the data they had before migration.

## API keys

```powershell
python scripts/create_api_key.py --admin --name studio-admin
python scripts/create_api_key.py --name keos-team --user-ids alice,bob --agent-ids keos_agent
python scripts/create_api_key.py --list
python scripts/create_api_key.py --revoke <key_id>
```

Send keys as `X-API-Key` or `Authorization: Bearer`. A tenant key can only read and write the
users and agents it lists; other tenants' memories, jobs, events and objects return 404/403.
Config changes need an admin key. `DELETE /api/users/{user_id}` erases a user everywhere.

## Tools

| Command | Purpose |
|---|---|
| `python scripts/run_cli_demo.py --preset bedrock_nemotron_16k` | Run the four guided scenarios in the terminal |
| `python scripts/benchmark_memory.py [--price-in X --price-out Y]` | Recall, answer accuracy, stale facts, latency, tokens; report in `reports/` and MLflow |
| `python scripts/benchmark_memory.py --agentcore-memory-id <id>` | Same dataset against AgentCore for a side-by-side (needs IAM credentials) |
| `python scripts/import_agentcore.py --memory-id <id> --dry-run` | Import AgentCore long-term records into Mem0 (idempotent) |
| `python scripts/migrate_qdrant_to_server.py` | Copy embedded Qdrant data to the Qdrant server |
| `.\.venv\Scripts\pytest.exe -q tests` | Test suite |

The AgentCore importer was validated against the boto3 service model with botocore's Stubber,
not against a live AgentCore resource.

## Known limitations

- Mem0's extraction prompt is about 8.4K tokens, so the extractor always gets at least a 16K
  context window. Very small local models may extract poorly; use the Bedrock preset or Split
  Mode with a larger extractor.
- Mem0's history database is a local SQLite file per layer, so running several app instances
  still needs a shared history store.
- Services bind to `127.0.0.1` over plain HTTP. Put TLS in front before exposing them.
