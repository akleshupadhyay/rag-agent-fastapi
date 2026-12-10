# app/main.py
import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.config import settings
from app.rag.loader import load_document
#from app.schemas import HealthResponse, UploadResponse
from app.rag.chunker import chunk_documents

from app.rag.embedder import embed_texts
from app.rag.vector_store import add_chunks, delete_source, get_stats
from app.schemas import HealthResponse, StatsResponse, UploadResponse


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="A RAG AI agent: upload documents and ask questions about them.",
)

# Make sure the upload folder exists when the app starts
DATA_DIR = Path(settings.DATA_DIR)
DATA_DIR.mkdir(exist_ok=True)

@app.get("/")
def root():
    """Welcome message."""
    return {"message": "Welcome to DocuMind 🧠 — visit /docs to try the API"}


@app.get("/health", response_model=HealthResponse)
def health_check():
    """Simple check that the server is running and config is loaded."""
    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        groq_key_loaded=settings.GROQ_API_KEY is not None,
    )

@app.get("/about")
def root():
    """Welcome message."""
    return {"project": "DocuMind", "author": "Aklesh upadhyay"}


@app.post("/upload", response_model=UploadResponse)
def upload_document(file: UploadFile = File(...)):
    """Upload a PDF/TXT file, save it, and extract its text."""
    # 1. Validate the file type
    suffix = Path(file.filename).suffix.lower()
    if suffix not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {settings.ALLOWED_EXTENSIONS}",
        )

    # 2. Save the file safely into the data/ folder
    save_path = DATA_DIR / Path(file.filename).name
    with save_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # 3. Extract the text
    pages = load_document(save_path)
    if not pages:
        raise HTTPException(
            status_code=422,
            detail="No text found in this file. It may be a scanned/image-only PDF.",
        )
    # 4. Split into chunks
    chunks = chunk_documents(pages, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
    # 5. Embed all chunks, then store them (replacing any old version of this file)
    embeddings = embed_texts([c["text"] for c in chunks])
    delete_source(save_path.name)
    add_chunks(chunks, embeddings)
    # 5. Return a summary
    return UploadResponse(
        filename=save_path.name,
        pages=len(pages),
        characters=sum(len(p["text"]) for p in pages),
        chunks=len(chunks),
        preview=pages[0]["text"][:300],
    )


@app.get("/stats", response_model=StatsResponse)
def stats():
    """Show what's inside the vector database."""
    return StatsResponse(**get_stats())


@app.delete("/documents/{filename}")
def delete_document(filename: str):
    """Remove all chunks of one file from the vector database."""
    before = get_stats()["total_chunks"]
    delete_source(filename)
    removed = before - get_stats()["total_chunks"]

    if removed == 0:
        raise HTTPException(status_code=404, detail=f"No document named '{filename}' found")
    return {"deleted": filename, "chunks_removed": removed}