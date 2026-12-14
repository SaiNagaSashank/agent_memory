"""Pluggable object-store persistence layer (Local S3-style store today, S3/MinIO later)."""

from __future__ import annotations

import hashlib
import json
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent_memory.config import StorageConfig


@dataclass
class StoredObjectMeta:
    """Metadata describing a persisted object record."""

    key: str
    size_bytes: int
    updated_at: str
    etag: str
    backend: str


class ObjectStoreBackend(ABC):
    """Abstract interface allowing seamless switching from local filesystem to S3/MinIO."""

    backend_name: str = "abstract"

    @abstractmethod
    def put_json(self, key: str, payload: Any) -> StoredObjectMeta:
        """Store JSON-serializable payload under ``key``."""

    @abstractmethod
    def get_json(self, key: str) -> Any | None:
        """Load JSON payload from ``key`` or return ``None`` if missing."""

    @abstractmethod
    def append_jsonl(self, key: str, record: dict[str, Any]) -> StoredObjectMeta:
        """Append a JSON line record to ``key``."""

    @abstractmethod
    def read_jsonl(self, key: str, limit: int = 200) -> list[dict[str, Any]]:
        """Read up to the last ``limit`` JSONL records from ``key``."""

    @abstractmethod
    def list_objects(self, prefix: str = "") -> list[StoredObjectMeta]:
        """List stored object metadata matching ``prefix``."""

    @abstractmethod
    def delete_object(self, key: str) -> bool:
        """Delete an object by key."""

    @abstractmethod
    def get_stats(self) -> dict[str, Any]:
        """Return summary statistics for the active storage backend."""


class LocalObjectStore(ObjectStoreBackend):
    """Local disk backend using an S3-compatible key layout (`users/...`, `agents/...`)."""

    backend_name = "local_object_store"

    def __init__(self, root_dir: Path | str) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _resolve_key(self, key: str) -> Path:
        clean = key.lstrip("/").replace("\\", "/")
        target = (self.root_dir / clean).resolve()
        if not str(target).startswith(str(self.root_dir.resolve())):
            raise ValueError(f"Unsafe object key outside store root: {key}")
        return target

    @staticmethod
    def _meta_for_bytes(key: str, data: bytes, updated_at: str | None = None) -> StoredObjectMeta:
        ts = updated_at or datetime.now(timezone.utc).isoformat()
        etag = hashlib.sha256(data).hexdigest()[:16]
        return StoredObjectMeta(
            key=key.lstrip("/").replace("\\", "/"),
            size_bytes=len(data),
            updated_at=ts,
            etag=etag,
            backend="local_object_store",
        )

    def put_json(self, key: str, payload: Any) -> StoredObjectMeta:
        target = self._resolve_key(key)
        encoded = json.dumps(payload, indent=2, ensure_ascii=False, default=str).encode("utf-8")
        with self._lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_bytes(encoded)
            tmp.replace(target)
        return self._meta_for_bytes(key, encoded)

    def get_json(self, key: str) -> Any | None:
        target = self._resolve_key(key)
        if not target.exists():
            return None
        return json.loads(target.read_text(encoding="utf-8"))

    def append_jsonl(self, key: str, record: dict[str, Any]) -> StoredObjectMeta:
        target = self._resolve_key(key)
        line = (json.dumps(record, ensure_ascii=False, default=str) + "\n").encode("utf-8")
        with self._lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("ab") as fh:
                fh.write(line)
            size = target.stat().st_size
            mtime = datetime.fromtimestamp(target.stat().st_mtime, tz=timezone.utc).isoformat()
        return StoredObjectMeta(
            key=key.lstrip("/").replace("\\", "/"),
            size_bytes=size,
            updated_at=mtime,
            etag=hashlib.sha256(line).hexdigest()[:16],
            backend=self.backend_name,
        )

    def read_jsonl(self, key: str, limit: int = 200) -> list[dict[str, Any]]:
        target = self._resolve_key(key)
        if not target.exists():
            return []
        lines = target.read_text(encoding="utf-8").splitlines()
        items: list[dict[str, Any]] = []
        for raw in lines[-limit:]:
            raw = raw.strip()
            if not raw:
                continue
            try:
                items.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
        return items

    def list_objects(self, prefix: str = "") -> list[StoredObjectMeta]:
        clean_prefix = prefix.lstrip("/").replace("\\", "/")
        results: list[StoredObjectMeta] = []
        if not self.root_dir.exists():
            return results
        for path in sorted(self.root_dir.rglob("*")):
            if not path.is_file() or path.name.endswith(".tmp"):
                continue
            rel = path.relative_to(self.root_dir).as_posix()
            if clean_prefix and not rel.startswith(clean_prefix):
                continue
            stat = path.stat()
            data = path.read_bytes()
            ts = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
            results.append(self._meta_for_bytes(rel, data, updated_at=ts))
        return results

    def delete_object(self, key: str) -> bool:
        target = self._resolve_key(key)
        if target.exists() and target.is_file():
            target.unlink()
            return True
        return False

    def get_stats(self) -> dict[str, Any]:
        objects = self.list_objects()
        total_bytes = sum(o.size_bytes for o in objects)
        return {
            "backend": self.backend_name,
            "root": str(self.root_dir),
            "object_count": len(objects),
            "total_bytes": total_bytes,
            "s3_migration_ready": True,
        }


class S3ObjectStore(ObjectStoreBackend):
    """Amazon S3 / MinIO / R2 object-store adapter sharing the exact key layout."""

    backend_name = "s3"

    def __init__(
        self,
        bucket: str,
        prefix: str = "agent-memory/",
        region: str = "us-east-1",
        endpoint_url: str = "",
        s3_client: Any = None,
    ) -> None:
        if not bucket:
            raise ValueError("S3ObjectStore requires a non-empty bucket name.")
        self.bucket = bucket
        self.prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""
        self.region = region
        self.endpoint_url = endpoint_url
        if s3_client is not None:
            self._client = s3_client
        else:
            import boto3

            kwargs: dict[str, Any] = {"region_name": region}
            if endpoint_url:
                kwargs["endpoint_url"] = endpoint_url
            self._client = boto3.client("s3", **kwargs)
        self._lock = threading.Lock()

    def _full_key(self, key: str) -> str:
        clean = key.lstrip("/").replace("\\", "/")
        return f"{self.prefix}{clean}"

    def put_json(self, key: str, payload: Any) -> StoredObjectMeta:
        body = json.dumps(payload, indent=2, ensure_ascii=False, default=str).encode("utf-8")
        full_key = self._full_key(key)
        resp = self._client.put_object(
            Bucket=self.bucket,
            Key=full_key,
            Body=body,
            ContentType="application/json",
        )
        etag = str(resp.get("ETag", "")).strip('"') or hashlib.sha256(body).hexdigest()[:16]
        return StoredObjectMeta(
            key=key.lstrip("/"),
            size_bytes=len(body),
            updated_at=datetime.now(timezone.utc).isoformat(),
            etag=etag,
            backend=self.backend_name,
        )

    def get_json(self, key: str) -> Any | None:
        full_key = self._full_key(key)
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=full_key)
            return json.loads(resp["Body"].read().decode("utf-8"))
        except Exception as exc:
            code = getattr(getattr(exc, "response", None), "get", lambda *_: None)("Error", {})
            if isinstance(code, dict) and code.get("Code") in {"NoSuchKey", "404"}:
                return None
            if "NoSuchKey" in str(exc):
                return None
            raise

    def append_jsonl(self, key: str, record: dict[str, Any]) -> StoredObjectMeta:
        with self._lock:
            existing = self.read_jsonl(key, limit=2000)
            existing.append(record)
            body = "\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in existing) + "\n"
            encoded = body.encode("utf-8")
            full_key = self._full_key(key)
            resp = self._client.put_object(
                Bucket=self.bucket,
                Key=full_key,
                Body=encoded,
                ContentType="application/x-ndjson",
            )
            etag = str(resp.get("ETag", "")).strip('"') or hashlib.sha256(encoded).hexdigest()[:16]
            return StoredObjectMeta(
                key=key.lstrip("/"),
                size_bytes=len(encoded),
                updated_at=datetime.now(timezone.utc).isoformat(),
                etag=etag,
                backend=self.backend_name,
            )

    def read_jsonl(self, key: str, limit: int = 200) -> list[dict[str, Any]]:
        full_key = self._full_key(key)
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=full_key)
            text = resp["Body"].read().decode("utf-8")
        except Exception as exc:
            if "NoSuchKey" in str(exc):
                return []
            raise
        items: list[dict[str, Any]] = []
        for raw in text.splitlines()[-limit:]:
            raw = raw.strip()
            if raw:
                items.append(json.loads(raw))
        return items

    def list_objects(self, prefix: str = "") -> list[StoredObjectMeta]:
        search_prefix = self._full_key(prefix)
        paginator = self._client.get_paginator("list_objects_v2")
        items: list[StoredObjectMeta] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=search_prefix):
            for obj in page.get("Contents", []):
                full_key = obj["Key"]
                rel = full_key[len(self.prefix) :] if full_key.startswith(self.prefix) else full_key
                lm = obj.get("LastModified")
                ts = lm.isoformat() if hasattr(lm, "isoformat") else datetime.now(timezone.utc).isoformat()
                items.append(
                    StoredObjectMeta(
                        key=rel,
                        size_bytes=int(obj.get("Size", 0)),
                        updated_at=ts,
                        etag=str(obj.get("ETag", "")).strip('"'),
                        backend=self.backend_name,
                    )
                )
        return items

    def delete_object(self, key: str) -> bool:
        self._client.delete_object(Bucket=self.bucket, Key=self._full_key(key))
        return True

    def get_stats(self) -> dict[str, Any]:
        objects = self.list_objects()
        return {
            "backend": self.backend_name,
            "bucket": self.bucket,
            "prefix": self.prefix,
            "region": self.region,
            "endpoint_url": self.endpoint_url or "aws-s3",
            "object_count": len(objects),
            "total_bytes": sum(o.size_bytes for o in objects),
            "s3_migration_ready": True,
        }


def create_object_store(cfg: StorageConfig) -> ObjectStoreBackend:
    """Instantiate the configured persistent object-store backend."""
    if cfg.backend == "s3" and cfg.s3_bucket:
        return S3ObjectStore(
            bucket=cfg.s3_bucket,
            prefix=cfg.s3_prefix,
            region=cfg.s3_region,
            endpoint_url=cfg.s3_endpoint_url,
        )
    return LocalObjectStore(cfg.local_object_store_dir)
