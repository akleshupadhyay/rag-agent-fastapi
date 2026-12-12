# app/rag/embedder.py
"""RAG Step 3 — EMBED: turn text into vectors (lists of numbers) that capture meaning."""
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.config import settings

import logging

logger = logging.getLogger(__name__)

@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load the embedding model ONCE and reuse it (loading takes a few seconds)."""
    # print(f"Loading embedding model: {settings.EMBEDDING_MODEL} ...")
    logger.info("Loading embedding model: %s", settings.EMBEDDING_MODEL)
    return SentenceTransformer(settings.EMBEDDING_MODEL)

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Turn many texts into vectors in one go (batching is much faster than one by one)."""
    model = get_model()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def embed_query(query: str) -> list[float]:
    """Turn a single question into a vector."""
    return embed_texts([query])[0]

def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Vectors are normalized, so the dot product equals cosine similarity."""
    return sum(x * y for x, y in zip(a, b))


if __name__ == "__main__":
    # Quick manual test: python -m app.rag.embedder
    question = "How many vacation days do I get?"
    sentences = [
        "New employees receive 18 days of paid leave per year.",
        "Passwords must be at least 14 characters long.",
        "The office canteen opens at 8:00 AM.",
    ]
    q_vec = embed_query(question)
    s_vecs = embed_texts(sentences)

    print(f"\nEach vector has {len(q_vec)} numbers. First 5: {[round(x, 3) for x in q_vec[:5]]}")
    print(f"\nQuestion: {question}\n")
    for sentence, vec in zip(sentences, s_vecs):
        print(f"  {cosine_similarity(q_vec, vec):.3f}  ←  {sentence}")