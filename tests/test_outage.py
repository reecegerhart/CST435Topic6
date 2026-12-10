"""Supabase-outage and cold-start paths for the service."""
from api import db


def _boom(*a, **k):
    raise ConnectionError("supabase down")


def test_predict_still_answers_but_says_it_was_not_logged(client, monkeypatch):
    monkeypatch.setattr(db, "insert_prediction", _boom)
    r = client.post("/predict", json={"text": "goal"})
    assert r.status_code == 200
    body = r.json()
    assert body["logged"] is False and body["prediction_id"] is None
    assert "NOT logged" in body["warning"]


def test_healthz_degraded_when_supabase_down(client, monkeypatch):
    monkeypatch.setattr(db, "ping", lambda: False)
    body = client.get("/healthz").json()
    assert body["status"] == "degraded" and body["supabase"] is False


def test_experiments_503_when_store_down(client, monkeypatch):
    monkeypatch.setattr(db, "list_experiments", _boom)
    assert client.get("/experiments").status_code == 503


def test_benchmark_503_when_data_layer_down(client, monkeypatch):
    monkeypatch.setattr(db, "fetch_documents", _boom)
    assert client.post("/benchmark", json={"n": 5}).status_code == 503


def test_predict_503_with_retry_after_while_model_loading(client):
    from api.registry import registry
    registry.status, registry.finetuned = "loading", None
    r = client.post("/predict", json={"text": "goal"})
    assert r.status_code == 503 and r.headers["retry-after"] == "10"
    assert r.json()["detail"]["error"] == "model_not_ready"
    assert client.get("/healthz").json()["status"] == "warming"
