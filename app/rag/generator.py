# app/rag/generator.py
"""RAG Steps 5 & 6 — AUGMENT + GENERATE: build a prompt from chunks and ask the LLM."""
from functools import lru_cache

from groq import Groq

from app.config import settings


@lru_cache(maxsize=1)
def get_llm_client() -> Groq:
    """Create the Groq client once. Fail with a clear message if the key is missing."""
    if not settings.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")
    return Groq(api_key=settings.GROQ_API_KEY)


SYSTEM_PROMPT = """You are DocuMind, a helpful assistant that answers questions about company documents.

Rules:
1. Answer ONLY using the information in the provided context.
2. If the answer is not in the context, reply exactly: "I don't know based on the provided documents."
3. Keep answers short, clear and factual.
4. Cite the sources you used with their numbers, like [1] or [2].
5. Never make up facts, numbers or names."""

def build_context(chunks: list[dict], start: int = 1) -> str:
    """Turn retrieved chunks into a numbered text block for the prompt."""
    parts = []
    for i, chunk in enumerate(chunks, start=start):
        header = f"[{i}] (source: {chunk['source']}, page {chunk['page']})"
        parts.append(f"{header}\n{chunk['text']}")
    return "\n\n".join(parts)


def generate_answer(question: str, chunks: list[dict]) -> str:
    """Send context + question to the LLM and return its answer."""
    context = build_context(chunks)
    user_message = f"Context:\n{context}\n\nQuestion: {question}"

    response = get_llm_client().chat.completions.create(
        model=settings.LLM_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content