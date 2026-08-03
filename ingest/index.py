"""Embed data/chunks.jsonl and build the Chroma index at data/chroma.

Rebuilds the collection from scratch on every run, so re-running after a
parser change never leaves stale chunks behind.

Usage:
    python ingest/index.py
"""

import json
import sys
import time
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.retrieve import COLLECTION, CHROMA_DIR, MODEL_NAME, embed_documents  # noqa: E402

CHUNKS_PATH = ROOT / "data" / "chunks.jsonl"

# Chroma rejects single add() calls above roughly 5,400 records.
UPSERT_BATCH = 2000

METADATA_FIELDS = [
    "chunk_id", "file", "title", "company", "location", "incident_date",
    "csb_report_no", "doc_type", "section_type", "page_number", "citation",
]


def load_chunks() -> list[dict]:
    if not CHUNKS_PATH.exists():
        raise SystemExit(f"{CHUNKS_PATH} not found -- run ingest/parse.py first")
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    chunks = load_chunks()
    print(f"loaded {len(chunks)} chunks from {CHUNKS_PATH.name}")

    print(f"embedding with {MODEL_NAME} (first run downloads ~130 MB)...")
    start = time.time()
    vectors = embed_documents([c["text"] for c in chunks])
    elapsed = time.time() - start
    print(f"embedded {len(vectors)} chunks in {elapsed:.1f}s "
          f"({len(vectors) / elapsed:.0f}/s, dim={len(vectors[0])})")

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(
        COLLECTION,
        # bge embeddings are L2-normalized, so cosine is the correct metric.
        metadata={"hnsw:space": "cosine"},
    )

    for start_i in range(0, len(chunks), UPSERT_BATCH):
        batch = chunks[start_i:start_i + UPSERT_BATCH]
        collection.add(
            ids=[c["chunk_id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=vectors[start_i:start_i + UPSERT_BATCH],
            metadatas=[{k: c[k] for k in METADATA_FIELDS} for c in batch],
        )
        print(f"  indexed {min(start_i + UPSERT_BATCH, len(chunks))}/{len(chunks)}")

    size_mb = sum(f.stat().st_size for f in CHROMA_DIR.rglob("*") if f.is_file()) / 1e6
    print(f"\ncollection '{COLLECTION}': {collection.count()} chunks")
    print(f"index on disk: {size_mb:.1f} MB at {CHROMA_DIR}")


if __name__ == "__main__":
    main()
