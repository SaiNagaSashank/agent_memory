"""Copy memories from embedded (on-disk) Qdrant into the Qdrant server.

Embedded layout:  data/qdrant_db/<embedder-signature>/<layer>/  collection mem0_<layer>
Server layout:    collection mem0_<layer>__<embedder-signature>

Collections are created through Mem0's own Qdrant adapter, so they get the same
dense + BM25 sparse vectors and payload indexes that Mem0 creates itself.
Point ids are preserved, so re-running the script is idempotent (upsert).

Usage:
  python scripts/migrate_qdrant_to_server.py            # migrate
  python scripts/migrate_qdrant_to_server.py --dry-run  # only count
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))
os.environ.setdefault("MEM0_TELEMETRY", "False")

from agent_memory.config import load_env_settings, load_or_create_runtime_config  # noqa: E402

LAYERS = ("working", "episodic", "semantic", "procedural")


def _dense_vector(vector):
    if isinstance(vector, dict):
        for value in vector.values():
            if isinstance(value, list):
                return value
        return None
    return vector


def migrate(*, dry_run: bool = False, log=print) -> dict[str, int]:
    from mem0.utils.lemmatization import lemmatize_for_bm25
    from mem0.vector_stores.qdrant import Qdrant
    from qdrant_client import QdrantClient

    env = load_env_settings()
    cfg = load_or_create_runtime_config()
    base = Path(cfg.storage.qdrant_base_dir)
    url = env["qdrant_url"]
    api_key = env["qdrant_api_key"] or None
    totals: dict[str, int] = {}
    if not base.exists():
        log(f"No embedded Qdrant data at {base}; nothing to migrate.")
        return totals

    for sig_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        for layer in LAYERS:
            layer_dir = sig_dir / layer
            if not layer_dir.is_dir():
                continue
            source = QdrantClient(path=str(layer_dir))
            try:
                for col in source.get_collections().collections:
                    if col.name.endswith("_entities"):
                        continue  # Mem0 rebuilds entity links on write; they are derived data.
                    info = source.get_collection(col.name)
                    params = info.config.params.vectors
                    dims = params.size if hasattr(params, "size") else next(iter(params.values())).size
                    target_name = f"mem0_{layer}__{sig_dir.name}"
                    count = source.count(col.name).count
                    log(f"{sig_dir.name}/{layer}: {col.name} ({count} points, dim={dims}) -> {target_name}")
                    if dry_run or count == 0:
                        totals[target_name] = count
                        continue
                    target = Qdrant(collection_name=target_name, embedding_model_dims=dims, url=url, api_key=api_key)
                    moved, offset = 0, None
                    while True:
                        points, offset = source.scroll(
                            col.name, limit=128, offset=offset, with_payload=True, with_vectors=True
                        )
                        vectors, payloads, ids = [], [], []
                        for pt in points:
                            vec = _dense_vector(pt.vector)
                            if vec is None:
                                continue
                            payload = dict(pt.payload or {})
                            if payload.get("data") and not payload.get("text_lemmatized"):
                                payload["text_lemmatized"] = lemmatize_for_bm25(payload["data"])
                            vectors.append(vec)
                            payloads.append(payload)
                            ids.append(str(pt.id))
                        if ids:
                            target.insert(vectors=vectors, payloads=payloads, ids=ids)
                            moved += len(ids)
                        if offset is None:
                            break
                    target.client.close()
                    totals[target_name] = moved
                    log(f"  migrated {moved} point(s)")
            finally:
                source.close()
    return totals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    totals = migrate(dry_run=args.dry_run)
    print(f"Done: {sum(totals.values())} point(s) across {len(totals)} collection(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
