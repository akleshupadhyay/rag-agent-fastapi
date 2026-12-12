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
    TOP_K: int = 4      # how many chunks to retrieve per question
    LLM_MODEL: str = "openai/gpt-oss-120b"
    LLM_TEMPERATURE: float = 0.1     # low = factual and consistent
    MAX_HISTORY_MESSAGES: int = 10   # memory: how many past messages to keep per session
    MAX_AGENT_STEPS: int = 3         # safety: max tool-calling rounds per question
# Create ONE settings object that the whole app imports
settings = Settings()