# tests/conftest.py
"""Shared test setup. pytest loads this file automatically."""
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.config import settings
from app.rag import vector_store


@pytest.fixture
def client(tmp_path, monkeypatch):
    """A test client whose uploads + vector DB live in a temporary folder."""
    monkeypatch.setattr(settings, "CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(main, "DATA_DIR", tmp_path / "data")
    (tmp_path / "data").mkdir()
    vector_store.get_collection.cache_clear()   # forget the real DB connection

    yield TestClient(main.app)

    vector_store.get_collection.cache_clear()   # clean up after the test