"""API-key authentication and tenant scoping for the memory API.

Each API key maps to a principal that may act only for an explicit set of
``user_id`` and ``agent_id`` values (or ``*`` for all). The server derives
memory scope from the key, so a caller can no longer read another user's
memory by changing ``user_id`` in the request body.

Keys are stored as SHA-256 hashes in ``data/api_keys.json``; the raw key is
shown once at creation time and never written to disk.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

KEY_PREFIX = "am_"


def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _scope(values: Iterable[str] | str | None) -> frozenset[str] | None:
    """``None`` means unrestricted (``*``)."""
    if values is None or values == "*":
        return None
    vals = [v.strip() for v in values if v and v.strip()]
    if "*" in vals:
        return None
    return frozenset(vals)


@dataclass(frozen=True)
class Principal:
    key_id: str
    name: str
    role: str  # "admin" | "tenant"
    user_ids: frozenset[str] | None
    agent_ids: frozenset[str] | None

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def can_user(self, user_id: str) -> bool:
        return self.is_admin or self.user_ids is None or user_id in self.user_ids

    def can_agent(self, agent_id: str) -> bool:
        return self.is_admin or self.agent_ids is None or agent_id in self.agent_ids

    def can_see_event(self, event: dict[str, Any]) -> bool:
        if self.is_admin:
            return True
        uid, aid = event.get("user_id") or "", event.get("agent_id") or ""
        if not uid and not aid:
            return False  # global/config events are admin-only
        return (bool(uid) and self.can_user(uid)) or (bool(aid) and self.can_agent(aid))

    def can_see_object_key(self, key: str) -> bool:
        if self.is_admin:
            return True
        parts = key.lstrip("/").split("/")
        if len(parts) >= 2 and parts[0] == "users":
            return self.can_user(parts[1])
        if len(parts) >= 2 and parts[0] == "agents":
            return self.can_agent(parts[1])
        return False

    def to_public(self) -> dict[str, Any]:
        return {
            "key_id": self.key_id,
            "name": self.name,
            "role": self.role,
            "user_ids": "*" if self.user_ids is None else sorted(self.user_ids),
            "agent_ids": "*" if self.agent_ids is None else sorted(self.agent_ids),
        }


# Used when AUTH_ENABLED=false (local development and tests).
AUTH_DISABLED_PRINCIPAL = Principal("auth-disabled", "auth disabled", "admin", None, None)


class ApiKeyRegistry:
    """File-backed key registry. Reloads automatically when the file changes."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._mtime: float | None = None
        self._records: list[dict[str, Any]] = []

    def _load_locked(self) -> None:
        try:
            mtime = self.path.stat().st_mtime
        except FileNotFoundError:
            self._records, self._mtime = [], None
            return
        if mtime == self._mtime:
            return
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self._records = [r for r in data.get("keys", []) if isinstance(r, dict) and r.get("key_sha256")]
        self._mtime = mtime

    def has_keys(self) -> bool:
        with self._lock:
            self._load_locked()
            return any(not r.get("revoked") for r in self._records)

    def verify(self, raw_key: str | None) -> Principal | None:
        if not raw_key or not raw_key.startswith(KEY_PREFIX):
            return None
        digest = _hash_key(raw_key)
        with self._lock:
            self._load_locked()
            match = None
            # Compare against every record so timing doesn't reveal which prefix matched.
            for rec in self._records:
                if hmac.compare_digest(rec["key_sha256"], digest) and not rec.get("revoked"):
                    match = rec
        if match is None:
            return None
        return Principal(
            key_id=match.get("key_id", digest[:8]),
            name=match.get("name", ""),
            role="admin" if match.get("role") == "admin" else "tenant",
            user_ids=_scope(match.get("user_ids", [])),
            agent_ids=_scope(match.get("agent_ids", [])),
        )

    def create_key(
        self,
        name: str,
        *,
        role: str = "tenant",
        user_ids: list[str] | str = (),
        agent_ids: list[str] | str = (),
    ) -> tuple[str, dict[str, Any]]:
        if role not in ("admin", "tenant"):
            raise ValueError("role must be 'admin' or 'tenant'")
        raw_key = KEY_PREFIX + secrets.token_urlsafe(32)
        digest = _hash_key(raw_key)
        record = {
            "key_id": digest[:8],
            "name": name,
            "role": role,
            "user_ids": "*" if user_ids == "*" else list(user_ids),
            "agent_ids": "*" if agent_ids == "*" else list(agent_ids),
            "key_sha256": digest,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self._load_locked()
            records = [*self._records, record]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"keys": records}, indent=2), encoding="utf-8")
            tmp.replace(self.path)
            self._mtime = None
        return raw_key, {k: v for k, v in record.items() if k != "key_sha256"}

    def revoke(self, key_id: str) -> bool:
        with self._lock:
            self._load_locked()
            found = False
            for rec in self._records:
                if rec.get("key_id") == key_id and not rec.get("revoked"):
                    rec["revoked"] = True
                    rec["revoked_at"] = datetime.now(timezone.utc).isoformat()
                    found = True
            if found:
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps({"keys": self._records}, indent=2), encoding="utf-8")
                tmp.replace(self.path)
                self._mtime = None
            return found

    def list_keys(self) -> list[dict[str, Any]]:
        with self._lock:
            self._load_locked()
            return [{k: v for k, v in r.items() if k != "key_sha256"} for r in self._records]
