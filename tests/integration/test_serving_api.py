"""Integration tests for the FastAPI serving layer."""

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.serving.app import create_app  # noqa: E402


@pytest.fixture
def client():
    """Create a FastAPI test client."""
    app = create_app()
    return TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        """Test that /health returns 200."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "model_loaded" in data
        assert "version" in data

    def test_metrics_returns_200(self, client):
        """Test that /metrics returns 200."""
        response = client.get("/metrics")
        assert response.status_code == 200


class TestPredictEndpoint:
    def test_predict_without_model_returns_503(self, client):
        """Test that /predict returns 503 when no model is loaded."""
        response = client.post(
            "/predict",
            json={"question": "What is diabetes?", "use_rag": False},
        )
        assert response.status_code == 503

    def test_predict_invalid_request(self, client):
        """Test that invalid request returns 422."""
        response = client.post("/predict", json={})
        assert response.status_code == 422


class TestExplainEndpoint:
    def test_explain_without_rag_returns_503(self, client):
        """Test that /explain returns 503 when RAG not available."""
        response = client.post(
            "/explain",
            json={"question": "What is diabetes?"},
        )
        assert response.status_code == 503
