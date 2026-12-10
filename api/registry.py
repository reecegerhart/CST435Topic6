"""Model registry: loads the DEPLOYED checkpoint + zero-shot baseline in the background.

Loading runs in a thread so /healthz answers immediately on a cold start. States:
    not_loaded -> loading -> ready | error
If loading failed (e.g. Supabase was down), a later /healthz call retries after a
cool-down, so the service recovers on its own without a redeploy.
"""
from __future__ import annotations

import io
import os
import tarfile
import threading
import time
from typing import Optional

from api import db
from api.config import load_config
from shared.scenario import CLASS_NAMES, LABEL_DESCRIPTIONS

RETRY_AFTER_SECONDS = 30
MODEL_CACHE = os.environ.get("MODEL_CACHE_DIR", "/tmp/fleet_models")


class ModelRegistry:
    def __init__(self) -> None:
        self.status = "not_loaded"
        self.error: Optional[str] = None
        self.finetuned = None
        self.zero_shot = None
        self.ft_experiment: Optional[dict] = None
        self.zs_experiment: Optional[dict] = None
        self._lock = threading.Lock()
        self._last_attempt = 0.0

    @property
    def ready(self) -> bool:
        return self.status == "ready" and self.finetuned is not None and self.zero_shot is not None

    def ensure_loading(self) -> None:
        """Start a load if none is running; retry after errors with a cool-down."""
        with self._lock:
            if self.status in ("loading", "ready"):
                return
            if self.status == "error" and time.time() - self._last_attempt < RETRY_AFTER_SECONDS:
                return
            self.status = "loading"
            self._last_attempt = time.time()
        threading.Thread(target=self._load_safely, daemon=True).start()

    def _load_safely(self) -> None:
        try:
            self.load()
            self.status, self.error = "ready", None
        except Exception as e:  # noqa: BLE001 - surfaced via /healthz
            self.status, self.error = "error", f"{type(e).__name__}: {e}"

    def load(self) -> None:
        from api.inference import FineTunedPredictor, ZeroShotPredictor

        cfg = load_config()
        exp = db.get_deployed_experiment()
        if exp is None:
            raise RuntimeError(
                "No deployed experiment. Run training/run_sweep.py then training/publish_best.py."
            )
        model_dir = os.environ.get("CHECKPOINT_DIR") or self._fetch_checkpoint(exp)
        base = exp["base_model"]
        inf = cfg["inference"]
        ft = FineTunedPredictor(model_dir, CLASS_NAMES, inf["max_len"])
        zs = ZeroShotPredictor(base, CLASS_NAMES, LABEL_DESCRIPTIONS, inf["max_len"],
                               inf["zero_shot_temperature"])
        ft.predict("warm-up"), zs.predict("warm-up")
        self.ft_experiment = exp
        self.zs_experiment = db.get_zero_shot_experiment(base)
        self.finetuned, self.zero_shot = ft, zs

    @staticmethod
    def _fetch_checkpoint(exp: dict) -> str:
        path = exp.get("checkpoint_path")
        if not path:
            raise RuntimeError(f"experiment {exp['id']} has no checkpoint_path; run publish_best.py")
        target = os.path.join(MODEL_CACHE, str(exp["id"]))
        if not os.path.isdir(target):
            os.makedirs(target, exist_ok=True)
            blob = db.download_checkpoint(path)
            with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
                tar.extractall(target, filter="data") if hasattr(tarfile, "data_filter") else tar.extractall(target)
        return target


registry = ModelRegistry()
