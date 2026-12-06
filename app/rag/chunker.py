# app/rag/chunker.py
"""RAG Step 2 — CHUNK: split long text into small, overlapping pieces."""


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into chunks of ~chunk_size characters with overlap.
    Tries to end chunks at a sentence end ('. ') or a space, never mid-word."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    text = " ".join(text.split())  # collapse extra spaces/newlines into single spaces
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # If we're not at the end, move 'end' back to a clean boundary
        if end < len(text):
            last_period = text.rfind(". ", start, end)
            if last_period > start + chunk_size // 2:
                end = last_period + 1          # cut right after the full stop
            else:
                last_space = text.rfind(" ", start, end)
                if last_space > start:
                    end = last_space           # at least don't cut a word in half

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break                               # we've reached the end — done

        # Step back by 'chunk_overlap' to create the overlap...
        next_start = end - chunk_overlap
        # ...but begin at a word boundary, not mid-word
        space = text.find(" ", next_start, end)
        if space != -1:
            next_start = space + 1
        start = max(next_start, start + 1)      # always move forward (no infinite loop!)

    return chunks


def chunk_documents(pages: list[dict], chunk_size: int, chunk_overlap: int) -> list[dict]:
    """Turn loaded pages into chunks, keeping source/page metadata on every chunk."""
    all_chunks = []
    for page in pages:
        pieces = split_text(page["text"], chunk_size, chunk_overlap)
        for i, piece in enumerate(pieces):
            all_chunks.append({
                "id": f"{page['source']}-p{page['page']}-c{i}",
                "text": piece,
                "source": page["source"],
                "page": page["page"],
            })
    return all_chunks


if __name__ == "__main__":
    # Quick manual test: python -m app.rag.chunker
    sample = open("sample_docs/leave_policy.txt", encoding="utf-8").read()
    for i, chunk in enumerate(split_text(sample, chunk_size=120, chunk_overlap=30), start=1):
        print(f"--- Chunk {i} ({len(chunk)} chars) ---\n{chunk}\n")