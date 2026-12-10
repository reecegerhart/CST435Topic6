"""HTTP client for the FastAPI tier with failure classification. No Streamlit import.

Every call returns an ApiResult; nothing here raises to the caller. The `kind` tells
the UI WHAT failed so it can say what to do next:

    ok            2xx response
    cold_start    the service is probably waking up (timeout / 502 / 503 / 504 / model_not_ready)
    outage        cannot reach the service at all, or it stayed down past the wake window
    client_error  4xx -- the request itself was rejected
    server_error  5xx that is not a cold start
"""
from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import requests

COLD_STATUSES = {502, 503, 504}


@dataclass
class ApiResult:
    ok: bool
    kind: str = "ok"
    status: Optional[int] = None
    data: Any = None
    detail: str = ""
    elapsed_ms: float = 0.0


def _detail(resp: requests.Response) -> str:
    try:
        body = resp.json()
        d = body.get("detail", body) if isinstance(body, dict) else body
        return d if isinstance(d, str) else json.dumps(d)
    except Exception:
        return resp.text[:200]


class ServiceClient:
    def __init__(self, base_url: str, session: Optional[requests.Session] = None):
        self.base = base_url.rstrip("/")
        self.http = session or requests.Session()

    def request(self, method: str, path: str, timeout: float = 20.0, **kw) -> ApiResult:
        t0 = time.perf_counter()
        try:
            resp = self.http.request(method, f"{self.base}{path}", timeout=timeout, **kw)
        except requests.exceptions.Timeout:
            return ApiResult(False, "cold_start", detail="request timed out", elapsed_ms=_ms(t0))
        except requests.exceptions.ConnectionError as e:
            return ApiResult(False, "outage", detail=f"cannot connect ({type(e).__name__})", elapsed_ms=_ms(t0))
        except requests.exceptions.RequestException as e:
            return ApiResult(False, "outage", detail=type(e).__name__, elapsed_ms=_ms(t0))
        elapsed = _ms(t0)
        if resp.ok:
            try:
                return ApiResult(True, "ok", resp.status_code, resp.json(), elapsed_ms=elapsed)
            except ValueError:
                return ApiResult(False, "server_error", resp.status_code, detail="non-JSON response", elapsed_ms=elapsed)
        detail = _detail(resp)
        if resp.status_code in COLD_STATUSES:
            return ApiResult(False, "cold_start", resp.status_code, detail=detail, elapsed_ms=elapsed)
        if 400 <= resp.status_code < 500:
            return ApiResult(False, "client_error", resp.status_code, detail=detail, elapsed_ms=elapsed)
        return ApiResult(False, "server_error", resp.status_code, detail=detail, elapsed_ms=elapsed)

    def get(self, path: str, **kw) -> ApiResult:
        return self.request("GET", path, **kw)

    def post(self, path: str, payload: dict, timeout: float = 60.0) -> ApiResult:
        return self.request("POST", path, timeout=timeout, json=payload)

    def health(self, timeout: float = 10.0) -> ApiResult:
        """ok only when the model is loaded AND Supabase is reachable."""
        r = self.get("/healthz", timeout=timeout)
        if r.ok and r.data.get("status") != "ok":
            state = r.data.get("status")
            kind = "cold_start" if state == "warming" else "server_error"
            return ApiResult(False, kind, r.status, r.data, r.data.get("detail") or state or "", r.elapsed_ms)
        return r

    def wait_until_ready(
        self, max_wait: float = 90.0, interval: float = 5.0,
        on_tick: Optional[Callable[[float, ApiResult], None]] = None,
        sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
    ) -> ApiResult:
        """Poll /healthz through a cold start. Returns the last health result.

        Returns immediately on `ok` or on an unambiguous outage (connection refused).
        A cold start that outlasts max_wait is reclassified as an outage.
        """
        start = clock()
        while True:
            h = self.health()
            if on_tick:
                on_tick(clock() - start, h)
            if h.ok or h.kind in ("outage", "client_error"):
                return h
            if clock() - start + interval > max_wait:
                return ApiResult(False, "outage", h.status, h.data,
                                 f"still not ready after {int(clock() - start)}s ({h.detail})", h.elapsed_ms)
            sleep(interval)


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


# --------------------------------------------------------------- user messages
def explain(result: ApiResult, what: str) -> tuple[str, str]:
    """(what failed, what to do next) in plain language for a non-technical reader."""
    d = f" ({result.detail})" if result.detail else ""
    if result.kind == "cold_start":
        return (f"The prediction service is waking up, so {what} did not complete{d}.",
                "This is normal after a period of inactivity on the free hosting tier. "
                "Wait about a minute -- the status light in the sidebar turns green by itself -- then try again.")
    if result.kind == "outage":
        return (f"The prediction service could not be reached, so {what} did not run{d}.",
                "Nothing is being shown as a live result. Check the service URL in the app's secrets and the "
                "Render dashboard; the other tabs that read the experiment store still work.")
    if result.kind == "client_error":
        return (f"The service rejected the request for {what}{d}.",
                "Check the input (it must be 1-2000 characters) and try again.")
    return (f"The service hit an internal error during {what}{d}.",
            "Try again in a moment. If it keeps failing, the service logs on Render will say why.")


# ------------------------------------------------------------ key-tier guard
def jwt_role(key: str) -> Optional[str]:
    """Return the `role` claim of a legacy Supabase JWT key ('anon' / 'service_role'), else None."""
    try:
        payload = key.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        return json.loads(base64.urlsafe_b64decode(payload)).get("role")
    except Exception:
        return None


def is_service_role_key(key: str) -> bool:
    """True if `key` looks like a privileged key. The UI tier refuses to run with one."""
    return key.startswith("sb_secret_") or jwt_role(key) == "service_role"
