"""API-level tests using FastAPI's TestClient with an isolated run store."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from backend.api.routes import get_store
from backend.app import app
from backend.storage.run_store import RunStore


@pytest.fixture
def client(tmp_path):
    store = RunStore(str(tmp_path / "runs"))
    app.dependency_overrides[get_store] = lambda: store
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def payload(sample_dataset_path):
    with open(sample_dataset_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return {"dataset_name": data["dataset_name"], "test_cases": data["test_cases"],
            "config": {"k_values": [1, 3, 5]}}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_metric_definitions(client):
    r = client.get("/api/metrics/definitions")
    assert r.status_code == 200
    names = {m["name"] for m in r.json()}
    assert {"Recall@K", "Precision@K", "MRR", "NDCG@K"} <= names


def test_evaluate_and_fetch_and_history(client, payload):
    r = client.post("/api/evaluate", json=payload)
    assert r.status_code == 201, r.text
    run = r.json()
    run_id = run["run_id"]
    assert run["summary"]["num_cases"] == 4

    r2 = client.get(f"/api/results/{run_id}")
    assert r2.status_code == 200
    assert r2.json()["run_id"] == run_id

    r3 = client.get("/api/history")
    assert r3.status_code == 200
    assert any(item["run_id"] == run_id for item in r3.json())


def test_results_not_found(client):
    assert client.get("/api/results/run_missing").status_code == 404


def test_evaluate_rejects_empty_cases(client):
    r = client.post("/api/evaluate", json={"test_cases": []})
    assert r.status_code == 422


@pytest.mark.parametrize("method", ["get", "post"])
@pytest.mark.parametrize("fmt,ctype", [
    ("json", "application/json"),
    ("csv", "text/csv"),
    ("html", "text/html"),
])
def test_export_formats(client, payload, fmt, ctype, method):
    # Export must work over GET (the dashboard links to it via an <a download>
    # anchor) as well as POST (kept for backward compatibility).
    run_id = client.post("/api/evaluate", json=payload).json()["run_id"]
    r = getattr(client, method)(f"/api/export/{run_id}?format={fmt}")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith(ctype)
    assert "attachment" in r.headers["content-disposition"]
    assert len(r.content) > 0
