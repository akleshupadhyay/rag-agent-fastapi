# app/schemas.py
"""Pydantic models: define the exact shape of data going in/out of the API."""
from pydantic import BaseModel, Field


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

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, examples=["How many vacation days do I get?"])
    top_k: int = Field(default=4, ge=1, le=20)


class SearchResult(BaseModel):
    text: str
    source: str
    page: int
    score: float


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["How many vacation days do I get?"])
    top_k: int = Field(default=4, ge=1, le=10)


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SearchResult]   # the chunks the answer was based on

class ChatRequest(BaseModel):
    session_id: str = Field(default="default", examples=["aklesh-1"])
    message: str = Field(..., min_length=1, examples=["Hi! How many leave days do I get?"])


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    tools_used: list[str]          # shows the agent's decisions — great for learning/debugging
    sources: list[SearchResult]