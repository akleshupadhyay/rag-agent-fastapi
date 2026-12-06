# app/main.py
"""Entry point of the API. Run with: uvicorn app.main:app --reload"""
from fastapi import FastAPI

from app.config import settings
from app.schemas import HealthResponse

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="A RAG AI agent: upload documents and ask questions about them.",
)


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