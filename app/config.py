# app/config.py
"""Central place for app settings. Reads secrets from the .env file."""
import os

from dotenv import load_dotenv

# Read the .env file and load its values into environment variables
load_dotenv()


class Settings:
    APP_NAME: str = "DocuMind RAG Agent"
    APP_VERSION: str = "0.1.0"
    GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")
    DATA_DIR: str = "data"                       # where uploaded files are saved
    ALLOWED_EXTENSIONS: tuple[str, ...] = (".pdf", ".txt")
    CHUNK_SIZE: int = 500       # max characters per chunk
    CHUNK_OVERLAP: int = 100    # characters repeated between neighbouring chunks
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    CHROMA_DIR: str = "chroma_db"           # folder where the vector DB is saved
    COLLECTION_NAME: str = "documents"      # like a "table" name inside Chroma
# Create ONE settings object that the whole app imports
settings = Settings()