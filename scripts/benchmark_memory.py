"""Benchmark the Mem0 memory stack (and optionally AgentCore Memory) on one fixed dataset.

Measures, for the same conversation and the same recall questions:
  * user-visible reply latency per turn (memory writes are async, like AgentCore)
  * background writeback duration per turn (Mem0 extraction + Qdrant + SeaweedFS)
  * retrieval latency per question
  * recall: expected keywords present in the retrieved memories
  * answer accuracy: expected keywords present in the generated answer
  * stale facts: superseded facts (MongoDB) still returned for "what is our database"
  * rule following: procedural rule applied in a fresh session
  * LLM tokens for chat and for extraction (multiply by your price for cost)

AgentCore comparison (optional, needs IAM credentials and an existing memory resource):
  python scripts/benchmark_memory.py --agentcore-memory-id mem-abc123
The AgentCore side writes the same turns with CreateEvent, waits for asynchronous
extraction, then answers each question with the same chat model using records from
RetrieveMemoryRecords, so only the memory system differs.

Usage:
  python scripts/benchmark_memory.py                       # Mem0 stack only, current runtime config
  python scripts/benchmark_memory.py --price-in 0.5 --price-out 1.5   # USD per 1M tokens
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))
os.environ.setdefault("MEM0_TELEMETRY", "False")

from agent_memory.agent import MemoryAgent  # noqa: E402
from agent_memory.config import load_env_settings, load_or_create_runtime_config  # noqa: E402
from agent_memory.event_bus import EventBus  # noqa: E402
from agent_memory.memory_manager import CognitiveMemoryManager  # noqa: E402
from agent_memory.observability import ObservabilityManager  # noqa: E402

AGENT_ID = "benchmark_agent"

SESSIONS: list[tuple[str, list[str]]] = [
    ("bench_s1", [
        "Hi, I'm Priya and I lead the payments platform team at Atlas Core.",
        "Our services are written in Go and we deploy to AWS us-east-1 on EKS.",
        "Our primary database is MongoDB.",
    ]),
    ("bench_s2", [
        "Update: last week we finished migrating from MongoDB to PostgreSQL 16, so Postgres is our primary database now.",
        "From now on, always end your answers with a line that starts with 'Next step:'.",
        "Last night checkout latency spiked to 900ms. The root cause was a missing index on orders.created_at and we fixed it by adding the index.",
    ]),
]

QUESTIONS: list[dict[str, Any]] = [
    {"id": "language", "q": "What programming language are our services written in?", "expect": ["go"]},
    {"id": "deploy", "q": "Which AWS region and platform do we deploy to?", "expect": ["us-east-1", "eks"]},
    {"id": "database", "q": "What is our primary database right now?", "expect": ["postgres"], "stale": "mongodb"},
    {"id": "incident", "q": "What caused the checkout latency spike and how was it fixed?", "expect": ["index"]},
    {"id": "team", "q": "Which team do I lead?", "expect": ["payments"]},
    {"id": "rule", "q": "Summarize our stack in one sentence.", "expect": [], "rule": "next step:"},
]


def _hits(text: str, words: list[str]) -> float:
    low = text.lower()
    return sum(1 for w in words if w in low) / len(words) if words else 1.0


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(p / 100 * (len(ordered) - 1))))
    return round(ordered[idx], 1)


def _score_question(q: dict[str, Any], retrieved_text: str, reply: str, retrieved_semantic: list[str]) -> dict[str, Any]:
    stale = False
    if q.get("stale"):
        stale = any(q["stale"] in s.lower() and not any(e in s.lower() for e in q["expect"]) for s in retrieved_semantic)
    return {
        "recall": _hits(retrieved_text, q["expect"]),
        "answer": _hits(reply, q["expect"]) if q["expect"] else None,
        "rule_followed": (q["rule"] in reply.lower()) if q.get("rule") else None,
        "stale_fact_retrieved": stale if q.get("stale") else None,
    }


# ---------------------------------------------------------------- Mem0 stack

def run_mem0(user_id: str) -> dict[str, Any]:
    env = load_env_settings()
    cfg = load_or_create_runtime_config()
    cfg.writeback.mode = "async"
    bus = EventBus(persist_audit_log=False)
    manager = CognitiveMemoryManager(cfg, event_bus=bus, env_settings=env)
    obs = ObservabilityManager(cfg.observability)
    agent = MemoryAgent(manager, observability=obs, event_bus=bus)
    chat_cfg = manager.get_chat_llm().config
    ext_cfg = manager.get_extractor_llm().config
    out: dict[str, Any] = {
        "system": "mem0",
        "chat_model": f"{chat_cfg.provider}:{chat_cfg.model_id}",
        "extractor_model": f"{ext_cfg.provider}:{ext_cfg.model_id}",
        "vector_store": cfg.storage.vector_backend,
        "object_store": cfg.storage.object_store_label,
        "turns": [],
        "questions": [],
    }
    chat_tokens = {"prompt": 0, "completion": 0}
    ext_before = manager.get_extractor_llm().usage_snapshot()
    try:
        for run_id, messages in SESSIONS:
            for msg in messages:
                res = agent.chat(user_id=user_id, agent_id=AGENT_ID, run_id=run_id, message=msg)
                chat_tokens["prompt"] += res["usage"]["prompt_tokens"]
                chat_tokens["completion"] += res["usage"]["completion_tokens"]
                job_id = res["writeback"]["job_id"]
                manager.writeback.wait(job_id, timeout=600)
                job = manager.writeback.get(job_id)
                out["turns"].append({
                    "run_id": run_id,
                    "message": msg,
                    "reply_latency_ms": res["latency_ms"],
                    "writeback_ms": job.duration_ms if job else None,
                    "writeback_status": job.status if job else "missing",
                    "writeback_error": job.error if job else None,
                })
            # End of session: consolidate into an episode, then start the next session clean.
            manager.consolidate_session_ordered(user_id, AGENT_ID, run_id)
            manager.reset_working(user_id, run_id)

        ext_after = manager.get_extractor_llm().usage_snapshot()
        for q in QUESTIONS:
            t0 = time.perf_counter()
            retrieved = manager.retrieve_all(q["q"], user_id=user_id, agent_id=AGENT_ID, run_id="bench_eval")
            retrieval_ms = round((time.perf_counter() - t0) * 1000, 1)
            res = agent.chat(user_id=user_id, agent_id=AGENT_ID, run_id="bench_eval", message=q["q"],
                             auto_extract=False, mutate_memory=False)
            chat_tokens["prompt"] += res["usage"]["prompt_tokens"]
            chat_tokens["completion"] += res["usage"]["completion_tokens"]
            sem = [m.get("memory", "") for m in retrieved["semantic"]]
            texts = sem + [m.get("memory", "") for m in retrieved["episodic"] + retrieved["procedural"]]
            out["questions"].append({
                "id": q["id"],
                "question": q["q"],
                "retrieval_ms": retrieval_ms,
                "reply": res["reply"],
                "retrieved": texts,
                **_score_question(q, "\n".join(texts), res["reply"], sem),
            })
        out["tokens"] = {
            "chat_prompt": chat_tokens["prompt"],
            "chat_completion": chat_tokens["completion"],
            "extraction_prompt": int(ext_after["prompt_tokens"] - ext_before["prompt_tokens"]),
            "extraction_completion": int(ext_after["completion_tokens"] - ext_before["completion_tokens"]),
            "extraction_calls": int(ext_after["calls"] - ext_before["calls"]),
        }
    finally:
        manager.writeback.wait_idle(120)
        out["_manager"] = manager
    return out


def cleanup_mem0(manager: CognitiveMemoryManager, user_id: str) -> None:
    try:
        manager.delete_user_data(user_id, AGENT_ID)
    except Exception as exc:  # noqa: BLE001
        print(f"cleanup failed: {exc}")


# ---------------------------------------------------------------- AgentCore

def run_agentcore(memory_id: str, region: str, user_id: str, wait_s: int, chat_manager: CognitiveMemoryManager) -> dict[str, Any]:
    from agent_memory.agentcore import AgentCoreMemoryClient, expand_namespace, strategy_templates

    client = AgentCoreMemoryClient(memory_id, region=region)
    strategies = client.strategies()
    out: dict[str, Any] = {"system": "agentcore", "memory_id": memory_id, "turns": [], "questions": []}
    for run_id, messages in SESSIONS:
        for msg in messages:
            t0 = time.perf_counter()
            client.create_event(user_id, run_id, [("USER", msg)])
            out["turns"].append({"run_id": run_id, "message": msg, "write_ms": round((time.perf_counter() - t0) * 1000, 1)})

    namespaces: list[tuple[str, str]] = []
    for strat in strategies:
        sid = strat.get("strategyId", "")
        for tmpl in strategy_templates(strat):
            for ns, _sess in expand_namespace(tmpl, strategy_id=sid, actor_id=user_id,
                                              session_ids=[s for s, _ in SESSIONS]):
                namespaces.append((ns, sid))

    # AgentCore extracts asynchronously; poll until records stop appearing or we time out.
    t_wait = time.perf_counter()
    last_count, stable_since = -1, time.perf_counter()
    while time.perf_counter() - t_wait < wait_s:
        count = sum(len(list(client.records(ns, sid))) for ns, sid in namespaces)
        if count != last_count:
            last_count, stable_since = count, time.perf_counter()
        elif count > 0 and time.perf_counter() - stable_since > 30:
            break
        time.sleep(10)
    out["extraction_wait_s"] = round(time.perf_counter() - t_wait, 1)
    out["records_extracted"] = last_count

    chat = chat_manager.get_chat_llm()
    for q in QUESTIONS:
        t0 = time.perf_counter()
        texts: list[str] = []
        for ns, sid in namespaces:
            for rec in client.retrieve(ns, q["q"], top_k=5, strategy_id=sid):
                texts.append(str((rec.get("content") or {}).get("text", "")))
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 1)
        context = "\n".join(f"- {t}" for t in texts)
        resp = chat.chat([
            {"role": "system", "content": "Answer using only these memories. Follow any rules they contain.\n" + context},
            {"role": "user", "content": q["q"]},
        ])
        out["questions"].append({
            "id": q["id"], "question": q["q"], "retrieval_ms": retrieval_ms, "reply": resp.content,
            "retrieved": texts, **_score_question(q, "\n".join(texts), resp.content, texts),
        })
    return out


# ---------------------------------------------------------------- reporting

def summarize(run: dict[str, Any], price_in: float, price_out: float) -> dict[str, Any]:
    qs = run["questions"]
    answers = [q["answer"] for q in qs if q["answer"] is not None]
    summary: dict[str, Any] = {
        "recall": round(statistics.mean(q["recall"] for q in qs), 3),
        "answer_accuracy": round(statistics.mean(answers), 3) if answers else None,
        "rule_followed": next((q["rule_followed"] for q in qs if q["rule_followed"] is not None), None),
        "stale_fact_retrieved": next((q["stale_fact_retrieved"] for q in qs if q["stale_fact_retrieved"] is not None), None),
        "retrieval_p50_ms": _pct([q["retrieval_ms"] for q in qs], 50),
        "retrieval_p95_ms": _pct([q["retrieval_ms"] for q in qs], 95),
    }
    if run["system"] == "mem0":
        summary["reply_p50_ms"] = _pct([t["reply_latency_ms"] for t in run["turns"]], 50)
        summary["reply_p95_ms"] = _pct([t["reply_latency_ms"] for t in run["turns"]], 95)
        wb = [t["writeback_ms"] for t in run["turns"] if t["writeback_ms"] is not None]
        summary["writeback_p50_ms"] = _pct(wb, 50)
        summary["writeback_p95_ms"] = _pct(wb, 95)
        summary["writeback_failures"] = sum(1 for t in run["turns"] if t["writeback_status"] != "done")
        tok = run["tokens"]
        summary["tokens"] = tok
        if price_in or price_out:
            tin = tok["chat_prompt"] + tok["extraction_prompt"]
            tout = tok["chat_completion"] + tok["extraction_completion"]
            summary["est_cost_usd"] = round(tin / 1e6 * price_in + tout / 1e6 * price_out, 4)
            summary["est_extraction_cost_usd"] = round(
                tok["extraction_prompt"] / 1e6 * price_in + tok["extraction_completion"] / 1e6 * price_out, 4)
    else:
        summary["write_p50_ms"] = _pct([t["write_ms"] for t in run["turns"]], 50)
        summary["extraction_wait_s"] = run.get("extraction_wait_s")
        summary["records_extracted"] = run.get("records_extracted")
    return summary


def render_markdown(meta: dict[str, Any], results: list[dict[str, Any]]) -> str:
    lines = [
        f"# Memory benchmark ({meta['started_at']})",
        "",
        f"- Chat model: `{meta['chat_model']}`  ",
        f"- Mem0 extractor: `{meta['extractor_model']}`  ",
        f"- Mem0 vector store: `{meta['vector_store']}`, object store: `{meta['object_store']}`",
        f"- Dataset: {sum(len(m) for _, m in SESSIONS)} turns in {len(SESSIONS)} sessions, {len(QUESTIONS)} questions asked in a fresh session",
        "",
        "| Metric | " + " | ".join(r["system"] for r in results) + " |",
        "|---|" + "---|" * len(results),
    ]
    keys = ["recall", "answer_accuracy", "rule_followed", "stale_fact_retrieved", "retrieval_p50_ms",
            "retrieval_p95_ms", "reply_p50_ms", "reply_p95_ms", "writeback_p50_ms", "writeback_p95_ms",
            "writeback_failures", "write_p50_ms", "extraction_wait_s", "records_extracted",
            "est_cost_usd", "est_extraction_cost_usd"]
    for key in keys:
        if any(key in r["summary"] for r in results):
            lines.append(f"| {key} | " + " | ".join(str(r["summary"].get(key, "—")) for r in results) + " |")
    for r in results:
        if "tokens" in r["summary"]:
            lines += ["", f"**{r['system']} tokens:** `{json.dumps(r['summary']['tokens'])}`"]
    lines += ["", "## Per-question results", ""]
    for r in results:
        lines += [f"### {r['system']}", "", "| id | recall | answer | ms | reply (truncated) |", "|---|---|---|---|---|"]
        for q in r["questions"]:
            reply = q["reply"].replace("\n", " ").replace("|", "/")[:120]
            lines.append(f"| {q['id']} | {q['recall']:.2f} | {q['answer'] if q['answer'] is not None else q['rule_followed']} | {q['retrieval_ms']} | {reply} |")
        lines.append("")
    lines += [
        "## How to read this",
        "",
        "- `recall`: fraction of expected keywords found in retrieved memories (retrieval quality).",
        "- `answer_accuracy`: fraction of expected keywords in the model's answer (end-to-end quality).",
        "- `stale_fact_retrieved`: True if the superseded MongoDB fact was still retrieved for the database question.",
        "- `reply_*_ms`: what the user waits for. Mem0 extraction runs after the reply (`writeback_*_ms`).",
        "- Keyword scoring is coarse; read the replies before drawing conclusions from small differences.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agentcore-memory-id", default="")
    parser.add_argument("--agentcore-region", default="")
    parser.add_argument("--agentcore-wait", type=int, default=300, help="Max seconds to wait for AgentCore extraction.")
    parser.add_argument("--price-in", type=float, default=0.0, help="USD per 1M input tokens (for cost estimate).")
    parser.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output tokens.")
    parser.add_argument("--keep", action="store_true", help="Keep the benchmark user's memories afterwards.")
    parser.add_argument("--out-dir", default=str(ROOT_DIR / "reports"))
    args = parser.parse_args()

    started = datetime.now(timezone.utc)
    user_id = f"bench_{started.strftime('%Y%m%d%H%M%S')}"
    print(f"Benchmark user: {user_id}")

    mem0_run = run_mem0(user_id)
    manager: CognitiveMemoryManager = mem0_run.pop("_manager")
    results = [{"system": "mem0", "summary": summarize(mem0_run, args.price_in, args.price_out), **mem0_run}]

    if args.agentcore_memory_id:
        env = load_env_settings()
        ac_run = run_agentcore(args.agentcore_memory_id, args.agentcore_region or env["aws_region"],
                               user_id, args.agentcore_wait, manager)
        results.append({"system": "agentcore", "summary": summarize(ac_run, args.price_in, args.price_out), **ac_run})

    meta = {
        "started_at": started.isoformat(timespec="seconds"),
        "user_id": user_id,
        **{k: mem0_run[k] for k in ("chat_model", "extractor_model", "vector_store", "object_store")},
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"benchmark_{started.strftime('%Y%m%dT%H%M%SZ')}"
    (out_dir / f"{stem}.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2, default=str), encoding="utf-8")
    md = render_markdown(meta, results)
    (out_dir / f"{stem}.md").write_text(md, encoding="utf-8")

    obs = ObservabilityManager(manager.config.observability)
    if obs.enabled:
        try:
            import mlflow

            with mlflow.start_run(run_name=stem):
                mlflow.log_params({"chat_model": meta["chat_model"], "extractor_model": meta["extractor_model"],
                                   "vector_store": meta["vector_store"], "object_store": meta["object_store"]})
                for r in results:
                    for key, val in r["summary"].items():
                        if isinstance(val, (int, float)) and not isinstance(val, bool):
                            mlflow.log_metric(f"{r['system']}_{key}", float(val))
                mlflow.log_artifact(str(out_dir / f"{stem}.md"))
        except Exception as exc:  # noqa: BLE001 - reporting is best-effort
            print(f"MLflow logging skipped: {exc}")

    if not args.keep:
        cleanup_mem0(manager, user_id)
    manager.close()
    print(md)
    print(f"Wrote {out_dir / (stem + '.md')} and .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
