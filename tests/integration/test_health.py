"""Smoke-test the public health endpoint without network access."""

from fastapi.testclient import TestClient

from contextflux.gateway.app import app


def test_health() -> None:
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
