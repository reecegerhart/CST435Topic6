"""FastAPI model service -- Cloud #2 (Render.com).

Serves the DEPLOYED fine-tuned checkpoint and the zero-shot baseline, logs every
prediction to Supabase (hash only, never raw text), and exposes the experiment
leaderboard from the experiment store.

Endpoints: /predict /predict_zero_shot /experiments /benchmark /metrics /classes
           /healthz /version
"""
from __future__ import annotations

import os
import subprocess
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api import db
from api.config import load_config
from api.registry import registry
from shared.cost import CostAssumptions, project
from shared.data import text_sha256
from shared.scenario import CLASS_NAMES, N_CLASSES
from shared.schemas import (
    BenchmarkRequest, BenchmarkResponse, ClassesResponse, Experiment, Health,
    MetricsResponse, ModelBench, PredictRequest, PredictResponse, Version,
)

SORTABLE = {
    "val_macro_f1", "test_macro_f1", "val_accuracy", "test_accuracy",
    "delta_f1", "train_seconds", "eval_latency_ms", "created_at",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.environ.get("FLEET_SKIP_MODEL_LOAD"):
        registry.ensure_loading()
    yield


app = FastAPI(
    title="FineTuneFleet API",
    description="A fine-tuned small LLM as a service, with a zero-shot baseline and an experiment store.",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("ALLOWED_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ helpers
def _git_sha() -> str:
    if os.environ.get("RENDER_GIT_COMMIT"):
        return os.environ["RENDER_GIT_COMMIT"][:7]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def _project_ref() -> Optional[str]:
    url = os.environ.get("SUPABASE_URL", "")
    return url.split("//", 1)[1].split(".", 1)[0] if url.startswith("https://") else None


def _exp(row: dict) -> Experiment:
    """Row -> Experiment, letting model defaults fill columns that are NULL."""
    return Experiment(**{k: row[k] for k in Experiment.model_fields if row.get(k) is not None})


def _hash(text: str) -> str:
    """Salted SHA-256. Set HASH_SALT on Render so short texts cannot be dictionary-guessed."""
    return text_sha256(text, os.environ.get("HASH_SALT", ""))


def _require_ready() -> None:
    """503 + Retry-After while the model is loading so clients can tell 'warming' from 'down'."""
    if not os.environ.get("FLEET_SKIP_MODEL_LOAD"):
        registry.ensure_loading()
    if not registry.ready:
        state = registry.status
        detail = {"error": "model_not_ready", "state": state, "reason": registry.error}
        raise HTTPException(status_code=503, detail=detail, headers={"Retry-After": "10"})


def _serve(kind: str, req: PredictRequest) -> PredictResponse:
    _require_ready()
    model = registry.finetuned if kind == "fine_tuned" else registry.zero_shot
    exp = registry.ft_experiment if kind == "fine_tuned" else registry.zs_experiment
    review_threshold = load_config()["inference"]["review_threshold"]

    t0 = time.perf_counter()
    out = model.predict(req.text)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    sha = _hash(req.text)
    needs_review = out["confidence"] < review_threshold
    prediction_id, logged, warning = None, False, None
    if exp is None:
        warning = f"No {kind} row in experiments; prediction could not be linked or logged."
    else:
        try:
            row = db.insert_prediction({
                "experiment_id": exp["id"], "model_kind": kind, "source": req.source,
                "text_sha256": sha, "text_len": len(req.text),
                "predicted_label": out["label"], "class_name": out["class_name"],
                "confidence": out["confidence"], "needs_review": needs_review,
                "latency_ms": latency_ms,
            })
            prediction_id, logged = row.get("id"), True
        except Exception as e:  # noqa: BLE001 - fail open but say so
            warning = f"Prediction served but NOT logged (data layer unavailable: {type(e).__name__})."
    return PredictResponse(
        prediction_id=prediction_id,
        experiment_id=exp["id"] if exp else None,
        experiment_name=exp["name"] if exp else None,
        model_kind=kind, needs_review=needs_review, latency_ms=latency_ms,
        text_sha256=sha, logged=logged, warning=warning, **out,
    )


# ---------------------------------------------------------------- prediction
@app.post("/predict", response_model=PredictResponse, tags=["prediction"])
def predict(req: PredictRequest) -> PredictResponse:
    """Classify with the DEPLOYED fine-tuned checkpoint. Logs hash + output, never the text."""
    return _serve("fine_tuned", req)


@app.post("/predict_zero_shot", response_model=PredictResponse, tags=["prediction"])
def predict_zero_shot(req: PredictRequest) -> PredictResponse:
    """Zero-shot baseline for the SAME input /predict serves."""
    return _serve("zero_shot", req)


# --------------------------------------------------------------- leaderboard
@app.get("/experiments", response_model=list[Experiment], tags=["experiments"])
def experiments(sort_by: str = "val_macro_f1", descending: bool = True) -> list[Experiment]:
    """The experiment leaderboard, read from the experiment store."""
    if sort_by not in SORTABLE:
        raise HTTPException(422, f"sort_by must be one of {sorted(SORTABLE)}")
    try:
        rows = db.list_experiments()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"experiment store unavailable: {type(e).__name__}")
    present = [r for r in rows if r.get(sort_by) is not None]
    absent = [r for r in rows if r.get(sort_by) is None]
    present.sort(key=lambda r: r[sort_by], reverse=descending)
    return [_exp(r) for r in present + absent]


# --------------------------------------------------------- cost & latency
@app.post("/benchmark", response_model=BenchmarkResponse, tags=["experiments"])
def benchmark(req: BenchmarkRequest) -> BenchmarkResponse:
    """Run a FIXED batch (first n test documents) through both models; report server-side latency."""
    import numpy as np

    _require_ready()
    cfg = load_config()
    try:
        docs = db.fetch_documents(split="test", limit=min(req.n, cfg["benchmark"]["max_n"]))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"data layer unavailable: {type(e).__name__}")
    if not docs:
        raise HTTPException(404, "no test documents in the data layer; run training/prepare_data.py")

    thr = cfg["inference"]["review_threshold"]
    benches, log_rows = {}, []
    for kind, model, exp in (
        ("fine_tuned", registry.finetuned, registry.ft_experiment),
        ("zero_shot", registry.zero_shot, registry.zs_experiment),
    ):
        lats, correct = [], 0
        for d in docs:
            t0 = time.perf_counter()
            out = model.predict(d["text"])
            lat = (time.perf_counter() - t0) * 1000.0
            lats.append(lat)
            correct += int(out["label"] == d["label"])
            if exp is not None:
                log_rows.append({
                    "experiment_id": exp["id"], "model_kind": kind, "source": "benchmark",
                    "text_sha256": _hash(d["text"]), "text_len": len(d["text"]),
                    "predicted_label": out["label"], "class_name": out["class_name"],
                    "confidence": out["confidence"], "needs_review": out["confidence"] < thr,
                    "latency_ms": lat,
                })
        benches[kind] = ModelBench(
            model_kind=kind, experiment_id=exp["id"] if exp else None, n=len(docs),
            total_ms=float(sum(lats)), mean_ms=float(np.mean(lats)),
            p50_ms=float(np.percentile(lats, 50)), p95_ms=float(np.percentile(lats, 95)),
            accuracy=correct / len(docs),
        )
    try:
        db.insert_predictions(log_rows)
        logged = True
    except Exception:  # noqa: BLE001
        logged = False

    avg_chars = float(np.mean([len(d["text"]) for d in docs]))
    assumptions = CostAssumptions(**cfg["cost"])
    scen = cfg["scenario"]
    return BenchmarkResponse(
        n=len(docs), avg_chars=avg_chars, fine_tuned=benches["fine_tuned"], zero_shot=benches["zero_shot"],
        assumptions=assumptions.as_dict(), scenario=scen,
        costs=project(scen["volume_per_day"], avg_chars, benches["fine_tuned"].mean_ms, assumptions),
        logged=logged,
    )


@app.get("/metrics", response_model=MetricsResponse, tags=["ops"])
def metrics() -> MetricsResponse:
    """Headline metrics of the deployed model + live counters from the predictions table."""
    dep, zs = registry.ft_experiment, registry.zs_experiment
    counts, lats = {}, {}
    try:
        if dep is None:
            dep = db.get_deployed_experiment()
            zs = db.get_zero_shot_experiment(dep["base_model"]) if dep else None
        for kind, s in db.prediction_summary().items():
            counts[kind], lats[kind] = s["n"], s["mean_latency_ms"]
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"data layer unavailable: {type(e).__name__}")
    return MetricsResponse(deployed=_exp(dep) if dep else None, zero_shot=_exp(zs) if zs else None,
                           predictions_logged=counts, mean_logged_latency_ms=lats)


# ------------------------------------------------------------------- meta/ops
@app.get("/classes", response_model=ClassesResponse, tags=["meta"])
def classes() -> ClassesResponse:
    return ClassesResponse(classes=CLASS_NAMES, n_classes=N_CLASSES)


@app.get("/healthz", response_model=Health, tags=["ops"])
def healthz() -> Health:
    """Liveness. 'warming' = process is up but the model is still loading (cold start)."""
    if not os.environ.get("FLEET_SKIP_MODEL_LOAD"):
        registry.ensure_loading()
    supabase_ok = db.ping()
    if registry.ready and supabase_ok:
        return Health(status="ok", model_loaded=True, supabase=True)
    if registry.status in ("loading", "not_loaded"):
        return Health(status="warming", model_loaded=False, supabase=supabase_ok,
                      detail="Model is loading (cold start).")
    return Health(status="degraded", model_loaded=registry.ready, supabase=supabase_ok,
                  detail=registry.error or ("Supabase unreachable" if not supabase_ok else None))


@app.get("/version", response_model=Version, tags=["ops"])
def version() -> Version:
    try:
        import torch
        tv: Optional[str] = torch.__version__
    except Exception:
        tv = None
    dep = registry.ft_experiment
    return Version(git_sha=_git_sha(), torch_version=tv, supabase_project_ref=_project_ref(),
                   deployed_experiment_id=dep["id"] if dep else None,
                   deployed_experiment_name=dep["name"] if dep else None)
