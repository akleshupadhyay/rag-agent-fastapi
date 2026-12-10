# app/schemas.py
"""Pydantic models: define the exact shape of data going in/out of the API."""
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    groq_key_loaded: bool  # True/False only — we NEVER return the key itself


class UploadResponse(BaseModel):
    filename: str
    pages: int          # pages that contained text
    characters: int     # total characters extracted
    preview: str        # first 300 characters, so we can eyeball the result
    chunks: int         # number of chunks created

class StatsResponse(BaseModel):
    total_chunks: int
    sources: list[str]