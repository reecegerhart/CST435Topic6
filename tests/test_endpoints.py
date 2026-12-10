"""Service endpoints, happy path: /healthz /version /classes /predict /predict_zero_shot /experiments
/metrics /benchmark -- and the logging/privacy invariants."""


def test_healthz_ok(client):
    body = client.get("/healthz").json()
    assert body["status"] == "ok" and body["model_loaded"] and body["supabase"]


def test_version_and_classes(client):
    v = client.get("/version").json()
    assert v["deployed_experiment_id"] == 7 and "git_sha" in v
    c = client.get("/classes").json()
    assert c["n_classes"] == 4 and "Sports" in c["classes"]


def test_predict_logs_row_joined_to_serving_experiment(client):
    r = client.post("/predict", json={"text": "A late goal won the match.", "source": "try_it"})
    assert r.status_code == 200
    body = r.json()
    assert body["class_name"] == "Sports" and body["logged"] and body["prediction_id"] == 1
    row = client.store["predictions"][0]
    assert row["experiment_id"] == 7 and row["model_kind"] == "fine_tuned" and row["source"] == "try_it"
    assert row["latency_ms"] >= 0


def test_zero_shot_same_input_logged_to_baseline_row(client):
    text = "A late goal won the match."
    ft = client.post("/predict", json={"text": text}).json()
    zs = client.post("/predict_zero_shot", json={"text": text}).json()
    assert ft["text_sha256"] == zs["text_sha256"]            # same input
    assert zs["model_kind"] == "zero_shot" and zs["experiment_id"] == 1
    assert [p["experiment_id"] for p in client.store["predictions"]] == [7, 1]


def test_raw_text_is_never_persisted(client):
    secret = "Confidential merger rumour about Acme stock"
    client.post("/predict", json={"text": secret})
    stored = str(client.store["predictions"])
    assert secret not in stored and "Acme" not in stored
    row = client.store["predictions"][0]
    assert len(row["text_sha256"]) == 64 and row["text_len"] == len(secret)


def test_low_confidence_flags_needs_review(client):
    r = client.post("/predict_zero_shot", json={"text": "something vague"}).json()  # stub conf 0.5 < 0.6
    assert r["needs_review"] is True
    assert client.post("/predict", json={"text": "something vague"}).json()["needs_review"] is False


def test_invalid_input_rejected(client):
    assert client.post("/predict", json={"text": ""}).status_code == 422
    assert client.post("/predict", json={}).status_code == 422


def test_experiments_leaderboard_sorted_and_validated(client):
    rows = client.get("/experiments", params={"sort_by": "test_macro_f1"}).json()
    assert [r["name"] for r in rows] == ["lr5e-5_e3_bs16", "zero_shot_baseline"]
    assert client.get("/experiments", params={"sort_by": "DROP TABLE"}).status_code == 422


def test_metrics_reports_live_counters(client):
    client.post("/predict", json={"text": "goal"})
    m = client.get("/metrics").json()
    assert m["predictions_logged"]["fine_tuned"] == 1 and m["deployed"]["id"] == 7


def test_benchmark_runs_fixed_batch_and_costs_it(client):
    b = client.post("/benchmark", json={"n": 4}).json()
    assert b["n"] == 4 and b["fine_tuned"]["accuracy"] == 1.0 and b["zero_shot"]["accuracy"] < 1.0
    assert b["fine_tuned"]["mean_ms"] >= 0 and "frontier_input_usd_per_mtok" in b["assumptions"]
    assert b["costs"]["frontier_monthly"] > b["costs"]["service_monthly"]
    assert sum(p["source"] == "benchmark" for p in client.store["predictions"]) == 8
