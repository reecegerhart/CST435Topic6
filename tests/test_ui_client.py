"""UI error handling: cold start vs outage classification, recovery, and user messages."""
import requests

from ui.service_client import ApiResult, ServiceClient, explain, is_service_role_key, jwt_role


class Resp:
    def __init__(self, status, body):
        self.status_code, self._b = status, body
        self.ok = 200 <= status < 300
        self.text = str(body)
    def json(self):
        return self._b


class Sess:
    """Scripted session: each item is a Resp or an exception to raise."""
    def __init__(self, script):
        self.script = list(script)
    def request(self, method, url, timeout=None, **kw):
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return item


OK = {"status": "ok", "model_loaded": True, "supabase": True}


def test_timeout_is_cold_start_connection_refused_is_outage():
    assert ServiceClient("http://x", Sess([requests.exceptions.ReadTimeout()])).get("/p").kind == "cold_start"
    assert ServiceClient("http://x", Sess([requests.exceptions.ConnectionError()])).get("/p").kind == "outage"


def test_503_model_not_ready_is_cold_start_but_422_is_client_error():
    assert ServiceClient("http://x", Sess([Resp(503, {"detail": {"error": "model_not_ready"}})])).get("/p").kind == "cold_start"
    assert ServiceClient("http://x", Sess([Resp(422, {"detail": "bad"})])).post("/p", {}).kind == "client_error"
    assert ServiceClient("http://x", Sess([Resp(500, {"detail": "boom"})])).get("/p").kind == "server_error"


def test_health_warming_is_cold_start_degraded_is_server_error():
    warm = Resp(200, {"status": "warming", "model_loaded": False, "supabase": True, "detail": "loading"})
    assert ServiceClient("http://x", Sess([warm])).health().kind == "cold_start"
    deg = Resp(200, {"status": "degraded", "model_loaded": False, "supabase": False, "detail": "db"})
    assert ServiceClient("http://x", Sess([deg])).health().kind == "server_error"


def test_wait_until_ready_recovers_after_cold_start_without_reload():
    sess = Sess([requests.exceptions.ReadTimeout(), Resp(503, {"detail": "x"}), Resp(200, OK)])
    t = {"now": 0.0}
    res = ServiceClient("http://x", sess).wait_until_ready(
        max_wait=60, interval=5, sleep=lambda s: t.__setitem__("now", t["now"] + s), clock=lambda: t["now"])
    assert res.ok


def test_cold_start_that_never_ends_becomes_an_outage():
    t = {"now": 0.0}
    res = ServiceClient("http://x", Sess([requests.exceptions.ReadTimeout()])).wait_until_ready(
        max_wait=20, interval=5, sleep=lambda s: t.__setitem__("now", t["now"] + s), clock=lambda: t["now"])
    assert not res.ok and res.kind == "outage"


def test_connection_refused_fails_fast_without_waiting():
    calls = []
    res = ServiceClient("http://x", Sess([requests.exceptions.ConnectionError()])).wait_until_ready(
        max_wait=60, sleep=lambda s: calls.append(s))
    assert res.kind == "outage" and calls == []


def test_messages_say_what_failed_and_what_to_do():
    for kind in ("cold_start", "outage", "client_error", "server_error"):
        what, todo = explain(ApiResult(False, kind, detail="d"), "this prediction")
        assert what and todo and "Traceback" not in what
    assert "waking" in explain(ApiResult(False, "cold_start"), "x")[0]
    assert "could not be reached" in explain(ApiResult(False, "outage"), "x")[0]


def _jwt(role):
    import base64, json
    enc = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")  # noqa: E731
    return f"{enc({'alg': 'HS256'})}.{enc({'role': role})}.sig"


def test_service_role_key_detection():
    assert jwt_role(_jwt("anon")) == "anon"
    assert is_service_role_key(_jwt("service_role"))
    assert is_service_role_key("sb_secret_abc")
    assert not is_service_role_key(_jwt("anon")) and not is_service_role_key("sb_publishable_abc")
