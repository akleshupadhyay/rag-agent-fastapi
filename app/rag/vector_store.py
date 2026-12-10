# app/rag/vector_store.py
"""RAG Step 4 — STORE: save chunk vectors + text + metadata in ChromaDB."""
from functools import lru_cache

import chromadb

from app.config import settings


@lru_cache(maxsize=1)
def get_collection():
    """Open (or create) the Chroma collection once and reuse it."""
    client = chromadb.PersistentClient(path=settings.CHROMA_DIR)
    return client.get_or_create_collection(
        name=settings.COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )

def add_chunks(chunks: list[dict], embeddings: list[list[float]]) -> None:
    """Save chunks with their vectors. 'upsert' = insert new OR update existing."""
    get_collection().upsert(
        ids=[c["id"] for c in chunks],
        embeddings=embeddings,
        documents=[c["text"] for c in chunks],
        metadatas=[{"source": c["source"], "page": c["page"]} for c in chunks],
    )


def delete_source(source: str) -> None:
    """Remove all chunks that came from one file (used before re-uploading it)."""
    get_collection().delete(where={"source": source})

def get_stats() -> dict:
    """How many chunks are stored, and from which files."""
    collection = get_collection()
    metadatas = collection.get(include=["metadatas"])["metadatas"]
    sources = sorted({m["source"] for m in metadatas})
    return {"total_chunks": collection.count(), "sources": sources}
    