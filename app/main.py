# app/main.py
import groq
from fastapi import Request
from fastapi.responses import JSONResponse
import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.config import settings
from app.rag.loader import load_document
#from app.schemas import HealthResponse, UploadResponse
from app.rag.chunker import chunk_documents

from app.rag.embedder import embed_query, embed_texts
from app.rag.vector_store import add_chunks, delete_source, get_stats, search
from app.schemas import (
    HealthResponse,
    SearchRequest,
    SearchResponse,
    StatsResponse,
    UploadResponse,
    AskRequest,
    AskResponse,
    ChatRequest,
    ChatResponse,
)
from app.rag.generator import generate_answer
from app.rag.agent import run_agent,CHAT_SESSIONS

import logging
from pypdf.errors import PdfReadError
from app.logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="A RAG AI agent: upload documents and ask questions about them.",
)

# Make sure the upload folder exists when the app starts
DATA_DIR = Path(settings.DATA_DIR)
DATA_DIR.mkdir(exist_ok=True)
@app.exception_handler(groq.AuthenticationError)
async def groq_auth_error(request: Request, exc: groq.AuthenticationError):
    logger.error("Groq rejected the API key (401). Check GROQ_API_KEY in .env")
    return JSONResponse(status_code=502, content={"detail": "AI service authentication failed. The server's API key is invalid."})


@app.exception_handler(groq.RateLimitError)
async def groq_rate_limit(request: Request, exc: groq.RateLimitError):
    logger.warning("Groq rate limit hit (429)")
    return JSONResponse(status_code=429, content={"detail": "Too many requests to the AI service. Please wait a minute and try again."})


@app.exception_handler(groq.APIConnectionError)
async def groq_connection_error(request: Request, exc: groq.APIConnectionError):
    logger.error("Could not connect to Groq: %s", exc)
    return JSONResponse(status_code=503, content={"detail": "Could not reach the AI service. Check the internet connection."})


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    logger.exception("Unexpected error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Something went wrong on our side. Please try again."})

    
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

    # 3. Extract the text (with friendly errors for broken files)
    try:
        pages = load_document(save_path)
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="This text file is not UTF-8 encoded. Re-save it as UTF-8 and try again.")
    except PdfReadError:
        raise HTTPException(status_code=400, detail="Could not read this PDF. It may be corrupted or not a real PDF.")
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
    logger.info("Uploaded %s: %d page(s), %d chunk(s)", save_path.name, len(pages), len(chunks))
    # 6. Return a summary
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

@app.post("/search", response_model=SearchResponse)
def search_documents(request: SearchRequest):
    """Semantic search: find the chunks most similar in meaning to the query."""
    query_vector = embed_query(request.query)
    results = search(query_vector, top_k=request.top_k)
    return SearchResponse(query=request.query, results=results)


@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    """Full RAG: retrieve relevant chunks, then let the LLM answer from them."""
    # 1. Retrieve
    query_vector = embed_query(request.question)
    chunks = search(query_vector, top_k=request.top_k)

    # 2. No documents at all? Don't waste an LLM call.
    if not chunks:
        return AskResponse(
            question=request.question,
            answer="No documents have been uploaded yet. Please upload a file first.",
            sources=[],
        )

    # 3. Augment + Generate
    logger.info("Ask: %r → top score %.2f from %s", request.question, chunks[0]["score"], chunks[0]["source"])
    answer = generate_answer(request.question, chunks)
    return AskResponse(question=request.question, answer=answer, sources=chunks)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Agent chat: the LLM decides when to search documents, and remembers the conversation."""
    result = run_agent(request.session_id, request.message)
    return ChatResponse(session_id=request.session_id, **result)

@app.get("/chat/{session_id}/history")
def chat_history(session_id: str):
    """Debug helper: show what the agent remembers for this session."""
    return {"session_id": session_id, "messages": CHAT_SESSIONS.get(session_id, [])}