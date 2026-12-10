"""Schema tests: the API contract between the three clouds."""
import pytest
from pydantic import ValidationError

from shared.schemas import BenchmarkRequest, Experiment, PredictRequest, PredictResponse


def test_predict_request_rejects_empty_and_oversized():
    with pytest.raises(ValidationError):
        PredictRequest(text="")
    with pytest.raises(ValidationError):
        PredictRequest(text="x" * 2001)
    assert PredictRequest(text="ok").source == "api"


def test_predict_request_rejects_unknown_source():
    with pytest.raises(ValidationError):
        PredictRequest(text="ok", source="hacker")


def test_predict_response_has_required_audit_fields():
    required = {"prediction_id", "experiment_id", "model_kind", "label", "class_name", "confidence",
                "probabilities", "needs_review", "latency_ms", "text_sha256", "logged"}
    assert required <= set(PredictResponse.model_fields)
    assert "text" not in PredictResponse.model_fields  # raw text is never echoed or stored


def test_experiment_carries_ci_for_every_headline_metric():
    f = Experiment.model_fields
    for metric in ("val_macro_f1", "val_accuracy", "test_macro_f1", "test_accuracy", "delta_f1"):
        assert f"{metric}_ci_low" in f and f"{metric}_ci_high" in f


def test_benchmark_request_bounds():
    with pytest.raises(ValidationError):
        BenchmarkRequest(n=0)
    with pytest.raises(ValidationError):
        BenchmarkRequest(n=10_000)
