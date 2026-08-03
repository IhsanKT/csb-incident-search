"""Shared retrieval layer.

The indexer, the eval harness, and the Streamlit app all go through this
module so they cannot drift apart -- an eval that embeds queries differently
from the UI is measuring the wrong system.

Retrieval is hybrid: a dense vector search for meaning plus BM25 for exact
terms, fused with reciprocal rank fusion. Dense search alone is weak on the
things process safety questions actually contain -- chemical names, equipment
tags, CAS numbers, report numbers -- because a rare token contributes little
to a 384-dimension average. BM25 matches those exactly. Both toggles default
to on; the eval turns them off to reproduce the baseline.
"""

import json
import re
from pathlib import Path

import chromadb
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

from rag.pagefilter import CONTENT

ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = ROOT / "data" / "chroma"
CHUNKS_PATH = ROOT / "data" / "chunks.jsonl"
COLLECTION = "csb_reports"

# 384 dimensions, ~130 MB on disk, runs on CPU via ONNX. Chosen over
# sentence-transformers because Streamlit Community Cloud caps memory at
# roughly 1 GB and torch alone does not fit.
MODEL_NAME = "BAAI/bge-small-en-v1.5"

# How many candidates each retriever contributes before fusion. Wider than k
# so a result ranked poorly by one method can still be rescued by the other.
CANDIDATE_POOL = 30
# Reciprocal rank fusion constant. 60 is the value from the original paper and
# is deliberately large: it flattens the curve so a single method cannot
# dominate purely by being confident about its top hit.
RRF_K = 60

_model: TextEmbedding | None = None
_collection = None
_bm25: BM25Okapi | None = None
_bm25_chunks: list[dict] | None = None


def get_model() -> TextEmbedding:
    global _model
    if _model is None:
        _model = TextEmbedding(model_name=MODEL_NAME)
    return _model


def get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = client.get_collection(COLLECTION)
    return _collection


def tokenize(text: str) -> list[str]:
    # Keep digits and hyphens joined: "2008-3-I-FL" and "ERPG-2" are single
    # meaningful terms, and splitting them destroys the exact match BM25 is
    # here to provide.
    return re.findall(r"[a-z0-9][a-z0-9\-]*", text.lower())


def get_bm25() -> tuple[BM25Okapi, list[dict]]:
    global _bm25, _bm25_chunks
    if _bm25 is None:
        with open(CHUNKS_PATH, encoding="utf-8") as f:
            _bm25_chunks = [json.loads(line) for line in f]
        _bm25 = BM25Okapi([tokenize(c["text"]) for c in _bm25_chunks])
    return _bm25, _bm25_chunks


def embed_documents(texts: list[str], batch_size: int = 128) -> list[list[float]]:
    return [v.tolist() for v in get_model().embed(texts, batch_size=batch_size)]


def embed_query(text: str) -> list[float]:
    # bge models expect an instruction prefix on queries but not on passages.
    # fastembed's query_embed applies the right one for the model.
    return list(get_model().query_embed(text))[0].tolist()


def _to_hit(text: str, meta: dict, score: float | None = None) -> dict:
    return {
        "text": text,
        "citation": meta["citation"],
        "title": meta["title"],
        "file": meta["file"],
        "page_number": meta["page_number"],
        "doc_type": meta["doc_type"],
        "section_type": meta.get("section_type"),
        "chunk_id": meta.get("chunk_id"),
        "score": score,
    }


def _matches(meta: dict, doc_type: str | None, file: str | None,
             drop_filler: bool) -> bool:
    if doc_type and meta.get("doc_type") != doc_type:
        return False
    if file and meta.get("file") != file:
        return False
    if drop_filler and meta.get("section_type", CONTENT) != CONTENT:
        return False
    return True


def _dense_candidates(question: str, n: int, where: dict | None) -> list[dict]:
    result = get_collection().query(
        query_embeddings=[embed_query(question)],
        n_results=n,
        where=where or None,
    )
    return [
        _to_hit(doc, meta, round(1 - dist, 4))
        for doc, meta, dist in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


def _sparse_candidates(question: str, n: int, doc_type: str | None,
                       file: str | None, drop_filler: bool) -> list[dict]:
    bm25, chunks = get_bm25()
    scores = bm25.get_scores(tokenize(question))
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    out = []
    for i in order:
        chunk = chunks[i]
        if not _matches(chunk, doc_type, file, drop_filler):
            continue
        out.append(_to_hit(chunk["text"], chunk, round(float(scores[i]), 3)))
        if len(out) >= n:
            break
    return out


def search(question: str, k: int = 5, doc_type: str | None = None,
           file: str | None = None, hybrid: bool = True,
           drop_filler: bool = True) -> list[dict]:
    """Return the k best chunks for a question, best first.

    doc_type filters to "incident" or "hazard_study". Use it when a question
    names a specific incident, so the 308 chunks of general CSB guidance in
    the reactive hazard study cannot crowd out the actual investigation.

    drop_filler excludes covers, contents pages, and bibliographies. Those
    pages restate the report title, so an embedding model scores them highly
    against any question about that incident while containing no finding.
    """
    where: dict = {}
    if doc_type:
        where["doc_type"] = doc_type
    if file:
        where["file"] = file
    if drop_filler:
        where["section_type"] = CONTENT

    if not hybrid:
        return _dense_candidates(question, k, where)

    dense = _dense_candidates(question, CANDIDATE_POOL, where)
    sparse = _sparse_candidates(question, CANDIDATE_POOL, doc_type, file, drop_filler)

    # Reciprocal rank fusion: each list votes by position, not by raw score,
    # so cosine similarity and BM25 -- which are on incomparable scales --
    # can be combined without normalizing either one.
    fused: dict[str, dict] = {}
    for ranking in (dense, sparse):
        for rank, hit in enumerate(ranking, start=1):
            key = hit["chunk_id"] or f"{hit['file']}#{hit['page_number']}#{hit['text'][:40]}"
            entry = fused.setdefault(key, {"hit": hit, "rrf": 0.0})
            entry["rrf"] += 1 / (RRF_K + rank)

    ordered = sorted(fused.values(), key=lambda e: e["rrf"], reverse=True)[:k]
    results = []
    for entry in ordered:
        hit = dict(entry["hit"])
        hit["score"] = round(entry["rrf"], 5)
        results.append(hit)
    return results


def format_context(hits: list[dict]) -> str:
    """Lay out retrieved chunks for an LLM prompt, citation attached to each."""
    return "\n\n".join(
        f"[{i}] {h['citation']}\n{h['text']}" for i, h in enumerate(hits, 1)
    )
