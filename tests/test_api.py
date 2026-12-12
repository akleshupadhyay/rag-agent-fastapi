# tests/test_api.py
"""API tests: call the endpoints like a real user would, using a temporary database."""
from pathlib import Path

import app.main as main

SAMPLE = Path("sample_docs/leave_policy.txt")


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_rejects_unsupported_file_type(client):
    response = client.post("/upload", files={"file": ("notes.md", b"# hello", "text/markdown")})
    assert response.status_code == 400


def test_ask_with_no_documents(client):
    response = client.post("/ask", json={"question": "How many leave days?"})
    assert response.status_code == 200
    assert "No documents" in response.json()["answer"]

def upload_sample(client):
    with SAMPLE.open("rb") as f:
        return client.post("/upload", files={"file": (SAMPLE.name, f, "text/plain")})


def test_upload_then_search_finds_the_right_document(client):
    assert upload_sample(client).status_code == 200
    assert client.get("/stats").json()["total_chunks"] == 1

    response = client.post("/search", json={"query": "How many vacation days do I get?", "top_k": 1})
    assert response.json()["results"][0]["source"] == "leave_policy.txt"


def test_ask_returns_answer_and_sources_without_calling_groq(client, monkeypatch):
    upload_sample(client)

    def fake_generate_answer(question, chunks):
        return "You get 18 days [1]."

    monkeypatch.setattr(main, "generate_answer", fake_generate_answer)

    body = client.post("/ask", json={"question": "How many leave days?"}).json()
    assert body["answer"] == "You get 18 days [1]."
    assert body["sources"][0]["source"] == "leave_policy.txt"