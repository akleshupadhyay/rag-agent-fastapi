# tests/test_chunker.py
"""Unit tests for the chunker: pure Python, fast, no network or database."""
import pytest

from app.rag.chunker import chunk_documents, split_text


def test_short_text_gives_one_chunk():
    chunks = split_text("Hello world. This is short.", chunk_size=500, chunk_overlap=100)
    assert chunks == ["Hello world. This is short."]


def test_invalid_overlap_raises_error():
    with pytest.raises(ValueError):
        split_text("some text", chunk_size=100, chunk_overlap=100)

def test_long_text_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    chunks = split_text(text, chunk_size=120, chunk_overlap=30)

    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)
    # Overlap: the last word of each chunk appears again in the next chunk
    for current, nxt in zip(chunks, chunks[1:]):
        assert current.split()[-1] in nxt


def test_chunk_documents_keeps_metadata():
    pages = [{"text": "New employees receive 18 days of paid leave.", "page": 1, "source": "leave_policy.txt"}]
    chunks = chunk_documents(pages, chunk_size=500, chunk_overlap=100)

    assert chunks[0]["id"] == "leave_policy.txt-p1-c0"
    assert chunks[0]["source"] == "leave_policy.txt"
    assert chunks[0]["page"] == 1