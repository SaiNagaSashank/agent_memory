"""Import long-term memory records from Amazon Bedrock AgentCore Memory into Mem0.

Requires AWS credentials (IAM, not a Bedrock API key) with:
  bedrock-agentcore:GetMemory, ListActors, ListSessions, ListMemoryRecords

Examples:
  python scripts/import_agentcore.py --memory-id mem-abc123 --dry-run
  python scripts/import_agentcore.py --memory-id mem-abc123 --region us-east-1
  python scripts/import_agentcore.py --memory-id mem-abc123 --actors customer-1,customer-2 --user-prefix keos:

Strategy -> layer mapping (override with --map TYPE=layer):
  SEMANTIC, USER_PREFERENCE, CUSTOM -> semantic
  SUMMARIZATION, EPISODIC           -> episodic
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))
os.environ.setdefault("MEM0_TELEMETRY", "False")

from agent_memory.agentcore import AgentCoreImporter, AgentCoreMemoryClient  # noqa: E402
from agent_memory.config import load_env_settings, load_or_create_runtime_config  # noqa: E402
from agent_memory.memory_manager import CognitiveMemoryManager  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--memory-id", required=True, help="AgentCore Memory resource id.")
    parser.add_argument("--region", default=None, help="AWS region (default: AWS_REGION or us-east-1).")
    parser.add_argument("--actors", default="", help="Comma-separated actorIds to import (default: all).")
    parser.add_argument("--user-prefix", default="", help="Prefix added to actorId to form the Mem0 user_id.")
    parser.add_argument("--agent-id", default="agentcore_import", help="agent_id for records mapped to procedural.")
    parser.add_argument("--map", action="append", default=[], metavar="TYPE=layer",
                        help="Override strategy mapping, e.g. --map CUSTOM=procedural.")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Scan and count without writing to Mem0.")
    args = parser.parse_args()

    overrides = {}
    for item in args.map:
        stype, _, layer = item.partition("=")
        if layer not in ("semantic", "episodic", "procedural"):
            parser.error(f"--map {item}: layer must be semantic, episodic, or procedural")
        overrides[stype.strip().upper()] = layer

    env = load_env_settings()
    cfg = load_or_create_runtime_config()
    manager = CognitiveMemoryManager(cfg, env_settings=env)
    try:
        client = AgentCoreMemoryClient(args.memory_id, region=args.region or env["aws_region"])
        importer = AgentCoreImporter(manager, client, agent_id=args.agent_id, user_prefix=args.user_prefix,
                                     layer_overrides=overrides)
        actors = [a.strip() for a in args.actors.split(",") if a.strip()] or None
        report = importer.run(dry_run=args.dry_run, actor_ids=actors, max_records=args.max_records)
    finally:
        manager.close()
    print(json.dumps(report.to_dict(), indent=2, default=str))
    return 1 if report.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
