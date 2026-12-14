"""Pluggable object-store persistence layer: local disk or any S3 API (SeaweedFS, AWS S3, MinIO)."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import threading
import time
import uuid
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
    content_type: str = ""


def _guess_type(key: str) -> str:
    return mimetypes.guess_type(key)[0] or "application/octet-stream"


class ObjectStoreBackend(ABC):
    """Abstract interface allowing seamless switching from local filesystem to S3-compatible stores."""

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

    @abstractmethod
    def put_bytes(self, key: str, data: bytes, content_type: str = "") -> StoredObjectMeta:
        """Store raw bytes (any file type) under ``key``."""

    @abstractmethod
    def get_bytes(self, key: str) -> bytes | None:
        """Load raw bytes from ``key`` or return ``None`` if missing."""

    def head(self, key: str) -> StoredObjectMeta | None:
        """Metadata for one object, or ``None`` if it doesn't exist."""
        clean = key.lstrip("/")
        for meta in self.list_objects(clean):
            if meta.key == clean:
                return meta
        return None

    def copy_object(self, src_key: str, dst_key: str) -> StoredObjectMeta:
        data = self.get_bytes(src_key)
        if data is None:
            raise KeyError(src_key)
        return self.put_bytes(dst_key, data, _guess_type(src_key))

    def flush(self) -> None:
        """Persist any buffered writes. No-op for unbuffered backends."""

    def close(self) -> None:
        self.flush()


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

    def put_bytes(self, key: str, data: bytes, content_type: str = "") -> StoredObjectMeta:
        target = self._resolve_key(key)
        with self._lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(target)
        meta = self._meta_for_bytes(key, data)
        meta.content_type = content_type or _guess_type(key)
        return meta

    def get_bytes(self, key: str) -> bytes | None:
        target = self._resolve_key(key)
        return target.read_bytes() if target.is_file() else None

    def head(self, key: str) -> StoredObjectMeta | None:
        target = self._resolve_key(key)
        if not target.is_file():
            return None
        stat = target.stat()
        return StoredObjectMeta(
            key=key.lstrip("/").replace("\\", "/"),
            size_bytes=stat.st_size,
            updated_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            etag="",
            backend=self.backend_name,
            content_type=_guess_type(key),
        )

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
            ts = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
            # Etag from size+mtime: hashing every file on each listing is too slow once PDFs are stored.
            etag = hashlib.sha256(f"{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:16]
            results.append(StoredObjectMeta(key=rel, size_bytes=stat.st_size, updated_at=ts, etag=etag,
                                            backend=self.backend_name, content_type=_guess_type(rel)))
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
            "label": "local",
            "root": str(self.root_dir),
            "object_count": len(objects),
            "total_bytes": total_bytes,
            "reachable": True,
        }


def _is_missing_key_error(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        code = str((response.get("Error") or {}).get("Code", ""))
        if code in {"NoSuchKey", "404", "NotFound"}:
            return True
    return "NoSuchKey" in str(exc) or "Not Found" in str(exc)


class S3ObjectStore(ObjectStoreBackend):
    """S3 API adapter (SeaweedFS, AWS S3, MinIO, R2) sharing the local key layout.

    JSONL "appends" are stored as immutable segment objects under ``<key>.d/`` because
    S3 has no append operation. Records are buffered and flushed every
    ``segment_max_records`` records or ``segment_max_age_s`` seconds, so a busy event
    stream costs one PUT per segment instead of a GET+PUT of an ever-growing object.
    """

    backend_name = "s3"

    def __init__(
        self,
        bucket: str,
        prefix: str = "agent-memory/",
        region: str = "us-east-1",
        endpoint_url: str = "",
        s3_client: Any = None,
        *,
        access_key_id: str = "",
        secret_access_key: str = "",
        force_path_style: bool = True,
        ensure_bucket: bool = True,
        segment_max_records: int = 50,
        segment_max_age_s: float = 5.0,
    ) -> None:
        if not bucket:
            raise ValueError("S3ObjectStore requires a non-empty bucket name.")
        self.bucket = bucket
        self.prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""
        self.region = region
        self.endpoint_url = endpoint_url
        self.label = "seaweedfs" if endpoint_url else "aws-s3"
        self.segment_max_records = segment_max_records
        self.segment_max_age_s = segment_max_age_s
        self._buffers: dict[str, list[dict[str, Any]]] = {}
        self._buffer_started: dict[str, float] = {}
        self._lock = threading.RLock()
        if s3_client is not None:
            self._client = s3_client
        else:
            import boto3
            from botocore.config import Config

            kwargs: dict[str, Any] = {
                "region_name": region,
                "config": Config(
                    signature_version="s3v4",
                    s3={"addressing_style": "path" if force_path_style else "auto"},
                    retries={"max_attempts": 3, "mode": "standard"},
                    connect_timeout=5,
                    read_timeout=30,
                ),
            }
            if endpoint_url:
                kwargs["endpoint_url"] = endpoint_url
            if access_key_id and secret_access_key:
                kwargs["aws_access_key_id"] = access_key_id
                kwargs["aws_secret_access_key"] = secret_access_key
            self._client = boto3.client("s3", **kwargs)
            if ensure_bucket:
                self._ensure_bucket()

    def _ensure_bucket(self) -> None:
        from botocore.exceptions import ClientError

        try:
            self._client.head_bucket(Bucket=self.bucket)
        except ClientError as exc:
            code = str((exc.response.get("Error") or {}).get("Code", ""))
            if code not in {"404", "NoSuchBucket", "NotFound"}:
                raise
            params: dict[str, Any] = {"Bucket": self.bucket}
            if self.region and self.region != "us-east-1" and not self.endpoint_url:
                params["CreateBucketConfiguration"] = {"LocationConstraint": self.region}
            self._client.create_bucket(**params)

    def _full_key(self, key: str) -> str:
        clean = key.lstrip("/").replace("\\", "/")
        if ".." in clean.split("/"):
            raise ValueError(f"Unsafe object key: {key}")
        return f"{self.prefix}{clean}"

    def _rel_key(self, full_key: str) -> str:
        return full_key[len(self.prefix) :] if self.prefix and full_key.startswith(self.prefix) else full_key

    def _put_bytes(self, key: str, body: bytes, content_type: str) -> StoredObjectMeta:
        resp = self._client.put_object(
            Bucket=self.bucket,
            Key=self._full_key(key),
            Body=body,
            ContentType=content_type,
        )
        etag = str(resp.get("ETag", "")).strip('"') or hashlib.sha256(body).hexdigest()[:16]
        return StoredObjectMeta(
            key=key.lstrip("/"),
            size_bytes=len(body),
            updated_at=datetime.now(timezone.utc).isoformat(),
            etag=etag,
            backend=self.backend_name,
        )

    def _get_bytes(self, key: str) -> bytes | None:
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=self._full_key(key))
        except Exception as exc:
            if _is_missing_key_error(exc):
                return None
            raise
        return resp["Body"].read()

    def put_json(self, key: str, payload: Any) -> StoredObjectMeta:
        body = json.dumps(payload, indent=2, ensure_ascii=False, default=str).encode("utf-8")
        return self._put_bytes(key, body, "application/json")

    def put_bytes(self, key: str, data: bytes, content_type: str = "") -> StoredObjectMeta:
        meta = self._put_bytes(key, data, content_type or _guess_type(key))
        meta.content_type = content_type or _guess_type(key)
        return meta

    def get_bytes(self, key: str) -> bytes | None:
        return self._get_bytes(key)

    def head(self, key: str) -> StoredObjectMeta | None:
        try:
            resp = self._client.head_object(Bucket=self.bucket, Key=self._full_key(key))
        except Exception as exc:
            if _is_missing_key_error(exc) or "404" in str(exc):
                return None
            raise
        lm = resp.get("LastModified")
        return StoredObjectMeta(
            key=key.lstrip("/"),
            size_bytes=int(resp.get("ContentLength", 0)),
            updated_at=lm.isoformat() if hasattr(lm, "isoformat") else datetime.now(timezone.utc).isoformat(),
            etag=str(resp.get("ETag", "")).strip('"'),
            backend=self.backend_name,
            content_type=str(resp.get("ContentType") or _guess_type(key)),
        )

    def copy_object(self, src_key: str, dst_key: str) -> StoredObjectMeta:
        # Server-side copy: the file bytes never pass through the app.
        self._client.copy_object(
            Bucket=self.bucket,
            Key=self._full_key(dst_key),
            CopySource={"Bucket": self.bucket, "Key": self._full_key(src_key)},
        )
        meta = self.head(dst_key)
        if meta is None:
            raise KeyError(dst_key)
        return meta

    def get_json(self, key: str) -> Any | None:
        raw = self._get_bytes(key)
        return None if raw is None else json.loads(raw.decode("utf-8"))

    # ---------------- segmented JSONL ----------------

    @staticmethod
    def _segment_dir(key: str) -> str:
        return key.lstrip("/") + ".d/"

    def _flush_key_locked(self, key: str) -> None:
        records = self._buffers.pop(key, [])
        self._buffer_started.pop(key, None)
        if not records:
            return
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        seg_key = f"{self._segment_dir(key)}{ts}-{uuid.uuid4().hex[:8]}.jsonl"
        body = "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in records)
        self._put_bytes(seg_key, body.encode("utf-8"), "application/x-ndjson")

    def append_jsonl(self, key: str, record: dict[str, Any]) -> StoredObjectMeta:
        with self._lock:
            buf = self._buffers.setdefault(key, [])
            buf.append(record)
            started = self._buffer_started.setdefault(key, time.monotonic())
            if len(buf) >= self.segment_max_records or time.monotonic() - started >= self.segment_max_age_s:
                self._flush_key_locked(key)
        return StoredObjectMeta(
            key=key.lstrip("/"),
            size_bytes=0,
            updated_at=datetime.now(timezone.utc).isoformat(),
            etag="",
            backend=self.backend_name,
        )

    def read_jsonl(self, key: str, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            buffered = list(self._buffers.get(key, []))
        segments = sorted(
            (m.key for m in self.list_objects(self._segment_dir(key))),
            reverse=True,
        )
        collected: list[list[dict[str, Any]]] = []
        count = len(buffered)
        for seg in segments:
            if count >= limit:
                break
            raw = self._get_bytes(seg)
            if raw is None:
                continue
            rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
            collected.append(rows)
            count += len(rows)
        # Legacy single-object JSONL written by older versions.
        if count < limit:
            raw = self._get_bytes(key)
            if raw is not None:
                rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
                collected.append(rows)
        ordered: list[dict[str, Any]] = []
        for rows in reversed(collected):
            ordered.extend(rows)
        ordered.extend(buffered)
        return ordered[-limit:]

    def flush(self) -> None:
        with self._lock:
            for key in list(self._buffers):
                self._flush_key_locked(key)

    # ---------------- listing ----------------

    def list_objects(self, prefix: str = "") -> list[StoredObjectMeta]:
        search_prefix = self._full_key(prefix) if prefix else self.prefix
        paginator = self._client.get_paginator("list_objects_v2")
        items: list[StoredObjectMeta] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=search_prefix):
            for obj in page.get("Contents", []):
                lm = obj.get("LastModified")
                ts = lm.isoformat() if hasattr(lm, "isoformat") else datetime.now(timezone.utc).isoformat()
                rel = self._rel_key(obj["Key"])
                items.append(
                    StoredObjectMeta(
                        key=rel,
                        size_bytes=int(obj.get("Size", 0)),
                        updated_at=ts,
                        etag=str(obj.get("ETag", "")).strip('"'),
                        backend=self.backend_name,
                        content_type=_guess_type(rel),
                    )
                )
        return items

    def delete_object(self, key: str) -> bool:
        self._client.delete_object(Bucket=self.bucket, Key=self._full_key(key))
        return True

    def get_stats(self) -> dict[str, Any]:
        base = {
            "backend": self.backend_name,
            "label": self.label,
            "bucket": self.bucket,
            "prefix": self.prefix,
            "region": self.region,
            "endpoint_url": self.endpoint_url or "aws-s3",
        }
        try:
            objects = self.list_objects()
        except Exception as exc:  # noqa: BLE001 - stats must not break health checks
            return {**base, "reachable": False, "error": str(exc), "object_count": 0, "total_bytes": 0}
        return {
            **base,
            "reachable": True,
            "object_count": len(objects),
            "total_bytes": sum(o.size_bytes for o in objects),
        }


def create_object_store(cfg: StorageConfig, env_settings: dict[str, str] | None = None) -> ObjectStoreBackend:
    """Instantiate the configured object store. Credentials come from env, never from config."""
    if cfg.backend == "s3":
        if not cfg.s3_bucket:
            raise ValueError("STORAGE_BACKEND=s3 requires S3_BUCKET to be set.")
        env = env_settings or {}
        return S3ObjectStore(
            bucket=cfg.s3_bucket,
            prefix=cfg.s3_prefix,
            region=cfg.s3_region,
            endpoint_url=cfg.s3_endpoint_url,
            access_key_id=env.get("s3_access_key_id", ""),
            secret_access_key=env.get("s3_secret_access_key", ""),
            force_path_style=cfg.s3_force_path_style,
        )
    return LocalObjectStore(cfg.local_object_store_dir)
