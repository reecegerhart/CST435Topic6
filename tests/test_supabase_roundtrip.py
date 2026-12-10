"""Live Supabase round-trip. Skipped unless SUPABASE_URL + SUPABASE_SERVICE_KEY are set.

    SUPABASE_URL=... SUPABASE_SERVICE_KEY=... pytest tests/test_supabase_roundtrip.py

Uses a throwaway experiment + prediction and deletes them afterwards.
"""
import pytest

from tests.conftest import has_supabase_creds

pytestmark = pytest.mark.skipif(not has_supabase_creds(), reason="No live Supabase credentials in environment.")


def test_experiment_and_prediction_roundtrip():
    from api import db

    assert db.ping()
    exp = db.insert_experiment({"name": "pytest-roundtrip", "kind": "fine_tune", "base_model": "test",
                                "dataset_name": "test", "test_macro_f1": 0.5})
    try:
        pred = db.insert_prediction({
            "experiment_id": exp["id"], "model_kind": "fine_tuned", "source": "api",
            "text_sha256": "0" * 64, "text_len": 3, "predicted_label": 1, "class_name": "Sports",
            "confidence": 0.9, "needs_review": False, "latency_ms": 1.0})
        assert pred["experiment_id"] == exp["id"]
        assert any(e["id"] == exp["id"] for e in db.list_experiments())
        assert db.prediction_summary()["fine_tuned"]["n"] >= 1
    finally:
        db.get_client().table("experiments").delete().eq("id", exp["id"]).execute()  # cascades to predictions


def test_documents_have_no_cross_split_duplicates():
    from api import db

    seen = {}
    for split in ("train", "val", "test"):
        for d in db.fetch_documents(split=split):
            assert d["text"] not in seen, f"leak between {seen.get(d['text'])} and {split}"
            seen[d["text"]] = split
