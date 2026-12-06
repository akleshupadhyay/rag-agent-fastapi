# app/rag/loader.py
"""RAG Step 1 — LOAD: read files and extract plain text with metadata."""
from pathlib import Path

from pypdf import PdfReader


def load_pdf(file_path: Path) -> list[dict]:
    """Extract text from each page of a PDF."""
    reader = PdfReader(file_path)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():  # skip empty pages (blank or image-only)
            pages.append({"text": text, "page": page_number, "source": file_path.name})
    return pages


def load_txt(file_path: Path) -> list[dict]:
    """A .txt file has no pages, so we treat it as one page."""
    text = file_path.read_text(encoding="utf-8")
    return [{"text": text, "page": 1, "source": file_path.name}]


def load_document(file_path: Path) -> list[dict]:
    """Pick the right loader based on file extension."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(file_path)
    if suffix == ".txt":
        return load_txt(file_path)
    raise ValueError(f"Unsupported file type: {suffix}")