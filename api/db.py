"""Supabase persistence for the API tier (service-role key, server-side only).

All Supabase access for the service goes through this module. The Streamlit tier
never imports it: it has its own read-only anon-key query for `experiments`.

Env vars (local .env and the Render dashboard):
    SUPABASE_URL          https://<project-ref>.supabase.co
    SUPABASE_SERVICE_KEY  the service-role key (SECRET, server-side only)
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

_client = None
CHECKPOINT_BUCKET = "checkpoints"
PAGE = 1000


def get_client():
    """Lazily create and cache a Supabase client."""
    global _client
    if _client is None:
        from supabase import create_client

        _client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])
    return _client


def ping() -> bool:
    try:
        get_client().table("experiments").select("id").limit(1).execute()
        return True
    except Exception:
        return False


# ------------------------------------------------------------------ documents
def insert_documents(rows: List[dict], batch: int = 500) -> int:
    n = 0
    for i in range(0, len(rows), batch):
        chunk = rows[i : i + batch]
        get_client().table("documents").insert(chunk).execute()
        n += len(chunk)
    return n


def clear_documents() -> None:
    get_client().table("documents").delete().gte("id", 0).execute()


def fetch_documents(split: Optional[str] = None, limit: Optional[int] = None) -> List[dict]:
    """Return documents (id, text, label, split, ...) ordered by id, paginated."""
    out: List[dict] = []
    start = 0
    while True:
        q = get_client().table("documents").select("id,text,label,label_name,split,char_len").order("id")
        if split:
            q = q.eq("split", split)
        end = start + PAGE - 1
        if limit is not None:
            end = min(end, limit - 1)
        rows = q.range(start, end).execute().data
        out.extend(rows)
        start += PAGE
        if len(rows) < PAGE or (limit is not None and len(out) >= limit):
            break
    return out[:limit] if limit else out


# ---------------------------------------------------------------- experiments
def insert_experiment(row: dict) -> dict:
    return get_client().table("experiments").insert(row).execute().data[0]


def list_experiments() -> List[dict]:
    resp = (
        get_client().table("experiments")
        .select("*").order("created_at", desc=True).execute()
    )
    return resp.data


def get_experiment(experiment_id: int) -> Optional[dict]:
    resp = get_client().table("experiments").select("*").eq("id", experiment_id).limit(1).execute()
    return resp.data[0] if resp.data else None


def get_deployed_experiment() -> Optional[dict]:
    resp = (
        get_client().table("experiments").select("*")
        .eq("is_deployed", True).eq("kind", "fine_tune").limit(1).execute()
    )
    return resp.data[0] if resp.data else None


def get_zero_shot_experiment(base_model: Optional[str] = None) -> Optional[dict]:
    q = get_client().table("experiments").select("*").eq("kind", "zero_shot")
    if base_model:
        q = q.eq("base_model", base_model)
    resp = q.order("created_at", desc=True).limit(1).execute()
    return resp.data[0] if resp.data else None


def set_deployed(experiment_id: int, checkpoint_path: str) -> None:
    """Make exactly one experiment the deployed one (old flag cleared first: unique index)."""
    c = get_client()
    c.table("experiments").update({"is_deployed": False}).eq("is_deployed", True).execute()
    c.table("experiments").update(
        {"is_deployed": True, "checkpoint_path": checkpoint_path}
    ).eq("id", experiment_id).execute()


# ------------------------------------------------------------------- storage
def upload_checkpoint(object_path: str, data: bytes) -> None:
    get_client().storage.from_(CHECKPOINT_BUCKET).upload(
        object_path, data, {"content-type": "application/gzip", "upsert": "true"}
    )


def download_checkpoint(object_path: str) -> bytes:
    return get_client().storage.from_(CHECKPOINT_BUCKET).download(object_path)


# --------------------------------------------------------------- predictions
def insert_prediction(row: dict) -> dict:
    return get_client().table("predictions").insert(row).execute().data[0]


def insert_predictions(rows: List[dict]) -> int:
    if rows:
        get_client().table("predictions").insert(rows).execute()
    return len(rows)


def prediction_summary() -> Dict[str, dict]:
    """Per model_kind: total logged count and mean latency over the latest 1000 rows."""
    c = get_client()
    out: Dict[str, dict] = {}
    for kind in ("fine_tuned", "zero_shot"):
        resp = (
            c.table("predictions").select("latency_ms", count="exact")
            .eq("model_kind", kind).order("created_at", desc=True).limit(1000).execute()
        )
        lat = [r["latency_ms"] for r in resp.data]
        out[kind] = {
            "n": int(resp.count if resp.count is not None else len(lat)),
            "mean_latency_ms": (sum(lat) / len(lat)) if lat else None,
        }
    return out
