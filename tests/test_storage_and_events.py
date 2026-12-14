"""Tests for LocalObjectStore, S3ObjectStore adapter, and EventBus."""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path
from typing import Any

from agent_memory.config import StorageConfig
from agent_memory.event_bus import EventBus
from agent_memory.storage import LocalObjectStore, S3ObjectStore, create_object_store


class _FakeS3Client:
    """In-memory fake boto3 S3 client verifying object-store key parity."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str = "") -> dict[str, str]:
        self.objects[f"{Bucket}/{Key}"] = Body
        return {"ETag": '"fakeetag123"'}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        full = f"{Bucket}/{Key}"
        if full not in self.objects:
            raise KeyError("NoSuchKey")
        return {"Body": BytesIO(self.objects[full])}

    def delete_object(self, Bucket: str, Key: str) -> None:
        self.objects.pop(f"{Bucket}/{Key}", None)

    def get_paginator(self, name: str):
        client = self

        class _Paginator:
            def paginate(self, Bucket: str, Prefix: str = ""):
                contents = []
                for k, v in client.objects.items():
                    b, rel = k.split("/", 1)
                    if b == Bucket and rel.startswith(Prefix):
                        contents.append({"Key": rel, "Size": len(v), "ETag": '"fake"'})
                return [{"Contents": contents}]

        return _Paginator()


def test_local_object_store_crud_and_jsonl(tmp_path: Path) -> None:
    store = LocalObjectStore(tmp_path / "obj")
    meta = store.put_json("users/alice/semantic/snapshot.json", {"facts": ["likes python"]})
    assert meta.key == "users/alice/semantic/snapshot.json"
    assert store.get_json("users/alice/semantic/snapshot.json") == {"facts": ["likes python"]}

    store.append_jsonl("events/audit_log.jsonl", {"event": "add", "id": 1})
    store.append_jsonl("events/audit_log.jsonl", {"event": "update", "id": 2})
    rows = store.read_jsonl("events/audit_log.jsonl", limit=10)
    assert [r["id"] for r in rows] == [1, 2]

    listed = store.list_objects("users/alice/")
    assert len(listed) == 1
    assert store.delete_object("users/alice/semantic/snapshot.json") is True
    assert store.get_json("users/alice/semantic/snapshot.json") is None


def test_s3_object_store_parity() -> None:
    fake_s3 = _FakeS3Client()
    s3_store = S3ObjectStore(bucket="mem-bucket", prefix="prod/", s3_client=fake_s3)
    s3_store.put_json("users/bob/episodic/run1.json", {"summary": "deployed app"})
    assert s3_store.get_json("users/bob/episodic/run1.json") == {"summary": "deployed app"}
    s3_store.append_jsonl("events/audit_log.jsonl", {"ok": True})
    assert s3_store.read_jsonl("events/audit_log.jsonl") == [{"ok": True}]
    assert len(s3_store.list_objects("users/bob/")) == 1
    assert s3_store.get_stats()["backend"] == "s3"


def test_create_object_store_factory(tmp_path: Path) -> None:
    cfg = StorageConfig(backend="local", local_object_store_dir=str(tmp_path / "local_obj"))
    store = create_object_store(cfg)
    assert isinstance(store, LocalObjectStore)


def test_event_bus_history_and_sse_stream(tmp_path: Path) -> None:
    store = LocalObjectStore(tmp_path / "obj")
    bus = EventBus(object_store=store)

    async def _run() -> None:
        received = []

        async def _consume() -> None:
            async for ev in bus.subscribe():
                received.append(ev.event_type)
                if len(received) == 2:
                    break

        task = asyncio.create_task(_consume())
        await asyncio.sleep(0.02)
        bus.emit("turn_received", "input", "User sent query")
        bus.emit("mem0_mutation", "semantic", "Added preference")
        await asyncio.wait_for(task, timeout=1.0)
        assert received == ["turn_received", "mem0_mutation"]

    asyncio.run(_run())
    assert len(bus.history()) == 2
    assert len(store.read_jsonl("events/audit_log.jsonl")) == 2
