"""Shared fixtures. Tests run with NO cloud access, NO torch and NO model weights:
the data layer is an in-memory fake and the two predictors are tiny keyword stubs.
The live-Supabase round-trip test is skipped unless real credentials are present.
"""
from __future__ import annotations

import os

import pytest

from shared.scenario import CLASS_NAMES


class FakePredictor:
    """Keyword classifier standing in for a model; `skill` sets how often it is right."""

    KEYWORDS = {"goal": 1, "match": 1, "stock": 2, "market": 2, "laptop": 3, "software": 3, "minister": 0, "talks": 0}

    def __init__(self, fallback: int = 0, confidence: float = 0.9, blind: bool = False):
        self.fallback, self.confidence, self.blind = fallback, confidence, blind

    def predict(self, text: str) -> dict:
        label = self.fallback if self.blind else next(
            (v for k, v in self.KEYWORDS.items() if k in text.lower()), self.fallback)
        rest = (1 - self.confidence) / (len(CLASS_NAMES) - 1)
        probs = [self.confidence if i == label else rest for i in range(len(CLASS_NAMES))]
        return {"label": label, "class_name": CLASS_NAMES[label], "confidence": self.confidence,
                "probabilities": dict(zip(CLASS_NAMES, probs))}


FT_EXP = {"id": 7, "name": "lr5e-5_e3_bs16", "kind": "fine_tune", "base_model": "base", "is_deployed": True,
          "dataset_name": "ag_news", "val_macro_f1": 0.9, "test_macro_f1": 0.89}
ZS_EXP = {"id": 1, "name": "zero_shot_baseline", "kind": "zero_shot", "base_model": "base",
          "dataset_name": "ag_news", "val_macro_f1": 0.6, "test_macro_f1": 0.58}

DOCS = [
    {"id": 1, "text": "The goal in the match came late.", "label": 1, "split": "test", "char_len": 32},
    {"id": 2, "text": "Stock market rallied on earnings.", "label": 2, "split": "test", "char_len": 33},
    {"id": 3, "text": "New laptop software released today.", "label": 3, "split": "test", "char_len": 35},
    {"id": 4, "text": "The minister held talks abroad.", "label": 0, "split": "test", "char_len": 31},
]


@pytest.fixture
def store():
    return {"predictions": [], "experiments": [dict(FT_EXP), dict(ZS_EXP)], "documents": list(DOCS)}


@pytest.fixture
def client(monkeypatch, store):
    """TestClient with in-memory data layer and stub models."""
    monkeypatch.setenv("FLEET_SKIP_MODEL_LOAD", "1")
    monkeypatch.setenv("HASH_SALT", "test-salt")
    from fastapi.testclient import TestClient

    from api import db
    from api.main import app
    from api.registry import registry

    def insert_prediction(row):
        row = {**row, "id": len(store["predictions"]) + 1}
        store["predictions"].append(row)
        return row

    def insert_predictions(rows):
        for r in rows:
            insert_prediction(r)
        return len(rows)

    def summary():
        out = {}
        for kind in ("fine_tuned", "zero_shot"):
            lat = [p["latency_ms"] for p in store["predictions"] if p["model_kind"] == kind]
            out[kind] = {"n": len(lat), "mean_latency_ms": sum(lat) / len(lat) if lat else None}
        return out

    monkeypatch.setattr(db, "ping", lambda: True)
    monkeypatch.setattr(db, "insert_prediction", insert_prediction)
    monkeypatch.setattr(db, "insert_predictions", insert_predictions)
    monkeypatch.setattr(db, "prediction_summary", summary)
    monkeypatch.setattr(db, "list_experiments", lambda: [dict(e) for e in store["experiments"]])
    monkeypatch.setattr(db, "fetch_documents", lambda split=None, limit=None: store["documents"][:limit])
    monkeypatch.setattr(db, "get_deployed_experiment", lambda: store["experiments"][0])
    monkeypatch.setattr(db, "get_zero_shot_experiment", lambda base=None: store["experiments"][1])

    registry.finetuned, registry.zero_shot = FakePredictor(confidence=0.95), FakePredictor(fallback=2, confidence=0.5, blind=True)
    registry.ft_experiment, registry.zs_experiment = dict(FT_EXP), dict(ZS_EXP)
    registry.status, registry.error = "ready", None
    with TestClient(app) as c:
        c.store = store
        yield c
    registry.finetuned = registry.zero_shot = registry.ft_experiment = registry.zs_experiment = None
    registry.status = "not_loaded"


def has_supabase_creds() -> bool:
    return bool(os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_KEY"))
