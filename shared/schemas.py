"""Pydantic request/response models: the contract between the three clouds."""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

MAX_TEXT_CHARS = 2000


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    source: str = Field("api", pattern="^(api|try_it)$", description="Where the call came from.")


class PredictResponse(BaseModel):
    prediction_id: Optional[int] = Field(None, description="predictions.id; null if logging failed.")
    experiment_id: Optional[int] = Field(None, description="experiments.id of the run that served this.")
    experiment_name: Optional[str] = None
    model_kind: str = Field(..., description="fine_tuned | zero_shot")
    label: int
    class_name: str
    confidence: float
    probabilities: Dict[str, float]
    needs_review: bool = Field(..., description="True when confidence is below the review threshold.")
    latency_ms: float = Field(..., description="Server-side inference time (tokenise + forward).")
    text_sha256: str
    logged: bool = Field(..., description="True when the prediction row was written to Supabase.")
    warning: Optional[str] = None


class Experiment(BaseModel):
    id: int
    name: str
    kind: str
    base_model: str
    dataset_name: str
    seed: Optional[int] = None
    hyperparams: Optional[dict] = None
    n_train: Optional[int] = None
    n_val: Optional[int] = None
    n_test: Optional[int] = None
    val_macro_f1: Optional[float] = None
    val_macro_f1_ci_low: Optional[float] = None
    val_macro_f1_ci_high: Optional[float] = None
    val_accuracy: Optional[float] = None
    val_accuracy_ci_low: Optional[float] = None
    val_accuracy_ci_high: Optional[float] = None
    test_macro_f1: Optional[float] = None
    test_macro_f1_ci_low: Optional[float] = None
    test_macro_f1_ci_high: Optional[float] = None
    test_accuracy: Optional[float] = None
    test_accuracy_ci_low: Optional[float] = None
    test_accuracy_ci_high: Optional[float] = None
    delta_f1: Optional[float] = None
    delta_f1_ci_low: Optional[float] = None
    delta_f1_ci_high: Optional[float] = None
    train_seconds: Optional[float] = None
    eval_latency_ms: Optional[float] = None
    n_params: Optional[int] = None
    is_deployed: bool = False
    checkpoint_path: Optional[str] = None
    git_sha: Optional[str] = None
    created_at: Optional[datetime] = None


class Health(BaseModel):
    status: str = Field(..., description="ok | warming | degraded")
    model_loaded: bool
    supabase: bool
    detail: Optional[str] = None


class Version(BaseModel):
    git_sha: str
    torch_version: Optional[str] = None
    supabase_project_ref: Optional[str] = None
    deployed_experiment_id: Optional[int] = None
    deployed_experiment_name: Optional[str] = None


class ClassesResponse(BaseModel):
    classes: List[str]
    n_classes: int


class MetricsResponse(BaseModel):
    deployed: Optional[Experiment] = None
    zero_shot: Optional[Experiment] = None
    predictions_logged: Dict[str, int] = {}
    mean_logged_latency_ms: Dict[str, Optional[float]] = {}


class BenchmarkRequest(BaseModel):
    n: int = Field(50, ge=1, le=200, description="Fixed batch: the first n test-split documents.")


class ModelBench(BaseModel):
    model_kind: str
    experiment_id: Optional[int]
    n: int
    total_ms: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    accuracy: float


class BenchmarkResponse(BaseModel):
    n: int
    avg_chars: float
    fine_tuned: ModelBench
    zero_shot: ModelBench
    assumptions: dict
    scenario: dict
    costs: dict
    logged: bool
