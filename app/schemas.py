# app/schemas.py
"""Pydantic models: define the exact shape of data going in/out of the API."""
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    groq_key_loaded: bool  # True/False only — we NEVER return the key itself