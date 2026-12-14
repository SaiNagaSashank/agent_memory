"""Create or list API keys for the Agent Memory API.

Examples:
  python scripts/create_api_key.py --admin --name studio-admin
  python scripts/create_api_key.py --name keos-team-a --user-ids alice,bob --agent-ids keos_agent
  python scripts/create_api_key.py --list
  python scripts/create_api_key.py --revoke 1a2b3c4d

The raw key is printed once. Only its SHA-256 hash is stored (data/api_keys.json).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from agent_memory.auth import ApiKeyRegistry  # noqa: E402
from agent_memory.config import load_env_settings  # noqa: E402


def _csv(value: str) -> list[str] | str:
    value = value.strip()
    if value == "*":
        return "*"
    return [v.strip() for v in value.split(",") if v.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="studio-admin", help="Label for the key.")
    parser.add_argument("--admin", action="store_true", help="Full access, including config and all users.")
    parser.add_argument("--user-ids", default="", help="Comma-separated user_ids this key may act for, or '*'.")
    parser.add_argument("--agent-ids", default="", help="Comma-separated agent_ids this key may act for, or '*'.")
    parser.add_argument("--list", action="store_true", help="List existing keys (hashes are never shown).")
    parser.add_argument("--revoke", metavar="KEY_ID", help="Revoke a key by its key_id (see --list).")
    args = parser.parse_args()

    registry = ApiKeyRegistry(load_env_settings()["api_keys_file"])
    if args.list:
        for rec in registry.list_keys():
            print(rec)
        return 0
    if args.revoke:
        ok = registry.revoke(args.revoke)
        print(f"Revoked {args.revoke}" if ok else f"No active key with key_id {args.revoke}")
        return 0 if ok else 1

    if not args.admin and not (args.user_ids or args.agent_ids):
        parser.error("Tenant keys need --user-ids and/or --agent-ids (or pass --admin).")

    raw_key, record = registry.create_key(
        args.name,
        role="admin" if args.admin else "tenant",
        user_ids="*" if args.admin else _csv(args.user_ids),
        agent_ids="*" if args.admin else _csv(args.agent_ids),
    )
    print(f"Created key {record['key_id']} ({record['role']}) -> {registry.path}")
    print(f"API key (shown once, store it securely):\n  {raw_key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
