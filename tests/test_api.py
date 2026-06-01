import pytest
from src.agent import rag_app
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_health_check():
    # Not implemented health check, but let's test a simple query
    pass

def test_query_endpoint():
    response = client.post("/query", json={"query": "What is the capital of Japan?", "prompt_version": "v1"})
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "Tokyo" in data["answer"]
    assert data["status"] in ["success", "fallback", "hallucination"]
