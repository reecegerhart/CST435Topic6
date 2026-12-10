# FineTuneFleet + FleetDeck — a fine-tuned LLM as a service

**Pitch.** *Harbor Lantern News* (a regional newsroom; replace with the customer in your brief) receives about
12,000 wire stories a day and wants each routed to the right desk — World, Sports, Business, Sci/Tech. We fine-tune
a small 22M-parameter language model on labelled stories, serve it behind an API, and put it next to a **zero-shot**
baseline so the customer can see — with confidence intervals, latency and an estimated dollar comparison —
whether the fine-tuned model is **cheaper, faster, and good enough**. Stories the model is unsure about are flagged
for a human editor.

- **FineTuneFleet** = the service: corpus → fine-tuning sweep → experiment store → deployed best checkpoint (FastAPI).
- **FleetDeck** = the Streamlit dashboard: Concepts · Try It · Experiment Leaderboard · Cost & Latency · Model Card.

## Live deployment URLs (fill in after deploying)

| Tier | Platform | URL |
|------|----------|-----|
| **UI** (FleetDeck) | Streamlit Community Cloud | `https://<your-app>.streamlit.app` |
| **API** (FineTuneFleet) | Render.com | `https://<your-api>.onrender.com`  (`/docs` for the OpenAPI page) |
| **Data** | Supabase | `https://<your-project-ref>.supabase.co` |

## Architecture — and why three clouds matter for fine-tuning

```mermaid
flowchart LR
  subgraph T["Offline: your laptop / Colab"]
    L[prepare_data.py] --> S[run_sweep.py<br/>zero-shot + 4 seeded fine-tunes]
    S --> P[publish_best.py]
  end
  subgraph C1["Cloud 1 · Streamlit Community Cloud"]
    UI[FleetDeck UI<br/>no weights · no SQL writes · anon key]
  end
  subgraph C2["Cloud 2 · Render.com"]
    API[FastAPI<br/>/predict /predict_zero_shot<br/>/experiments /benchmark /metrics<br/>/healthz /version]
  end
  subgraph C3["Cloud 3 · Supabase"]
    DB[(documents<br/>experiments<br/>predictions)]
    ST[(Storage: checkpoint)]
  end
  L -- service key --> DB
  S -- service key --> DB
  P -- service key --> ST
  UI -- HTTPS JSON --> API
  UI -- anon key, SELECT experiments only --> DB
  API -- service key --> DB
  API -- download best checkpoint --> ST
```

**Why the separation matters here (not just in general):**
1. **Training and serving have opposite resource profiles.** Fine-tuning needs minutes of heavy compute, once per experiment; serving needs a small always-warm CPU process. Training runs offline and only *publishes* a checkpoint, so a sweep never competes with live traffic.
2. **The experiment store outlives any one deployment.** Every run — baseline, all configs, Trainer logs, seeds, git sha — sits in Supabase. Redeploying or replacing the API cannot lose the evidence behind the leaderboard, and the deployed model is always traceable to one `experiments` row (`predictions.experiment_id`).
3. **A dashboard that can't touch weights or write SQL can't corrupt results.** The UI holds only the anon key, which can `SELECT` from `experiments` and nothing else. Only the API holds the service-role key.
4. **Failure is local.** A sleeping API (free-tier cold start) leaves the leaderboard and model card working; a paused database leaves predictions working but flagged "not logged".

## Tier boundary and secrets (Streamlit tier)

| Tier | Holds | Never holds |
|---|---|---|
| **Streamlit** | `API_URL`, `SUPABASE_URL`, `SUPABASE_ANON_KEY` — read from the **Streamlit secrets manager** (`st.secrets`) | the service-role key, model weights, torch/transformers, any SQL write |
| **Render** | `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`, `HASH_SALT` as service environment variables | — |
| **Repository** | `.env.example`, `secrets.toml.example` (placeholders only) | any real key (`.env` and `secrets.toml` are git-ignored) |

**No model weights load and no SQL is written in the Streamlit tier.** This is supported by the code, not just stated:
- `ui/app.py` imports no `torch`/`transformers`; `ui/requirements.txt` lists neither.
- Its only database access is one PostgREST `select` on `experiments` using the anon key; Row Level Security gives anon no other table and no write.
- At start-up the app **refuses to run** if it is handed a service-role key (JWT `role` claim or `sb_secret_` prefix) or a `SUPABASE_SERVICE_KEY` secret.
- `tests/test_ui_boundary.py` fails the build if any of this regresses.

## Reproduce end to end

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env                       # fill in SUPABASE_URL, SUPABASE_SERVICE_KEY, HASH_SALT

# 1. Supabase: paste db/migrations/001_init.sql into the SQL Editor and Run (tables, RLS, storage bucket).
python -m training.prepare_data            # corpus -> documents (+ reports/data_stats.json)
python -m training.run_sweep               # zero-shot + 4 configs -> experiments, training_logs/, reports/sweep_results.json
python -m training.publish_best            # best by VALIDATION macro-F1 -> Storage, marked is_deployed
python -m training.export_sweep_table      # reports/sweep_table.md  (paste below)

pytest                                     # no GPU / weights / cloud needed
uvicorn api.main:app --port 8000           # local API
cp ui/.streamlit/secrets.toml.example ui/.streamlit/secrets.toml
streamlit run ui/app.py
```

**Deploy:** Render → *New → Blueprint* from this repo (`render.yaml`), set the three secrets. Streamlit Community Cloud →
*New app*, main file `ui/app.py`, paste the three keys into *Settings → Secrets*. Commit `training_logs/` and `reports/`.

## Dataset preparation and split discipline

Full detail in [`DATASET_CARD.md`](DATASET_CARD.md). Summary:
- Public AG News sample (4,000 stories, stratified), loaded into `documents` by a seeded loader with `split` labels: **70 / 15 / 15** train / validation / test.
- **Cleaning:** HTML entities decoded, URLs and backslash artefacts removed, whitespace collapsed, rows < 20 chars dropped.
- **Tokenization:** the base model's WordPiece tokenizer, lower-cased, `max_length=128`, dynamic padding.
- **Leakage prevention:** de-duplication on a normalised key *before* the split; stratified seeded split; `check_no_leakage` assertion; `UNIQUE(text_sha256)` in the database. Validation selects the epoch and the deployed config; test is only ever reported.
- Class balance and length distributions: `reports/data_stats.json` (summary pasted in the dataset card).

## Fine-tuning workflow and experiment store

- Base: `sentence-transformers/all-MiniLM-L6-v2`; Hugging Face `Trainer`, AdamW, linear warm-up/decay, best epoch kept by validation macro-F1.
- **Four configurations** (`api/configs/default.yaml → sweep`): two learning rates × schedule lengths, a larger-batch run, and a head-only (frozen encoder) run. **Seeded** (`set_seed`, `seed`, `data_seed`).
- Every run — and the zero-shot baseline — is a row in `experiments` (hyperparameters, seed, git sha, val/test metrics with 95% CIs, Δ vs zero-shot with CI, train time, latency, Trainer log).
- **Trainer logs are checked in** under `training_logs/` (one JSON per run).
- The best configuration by validation macro-F1 is the one deployed behind FastAPI; `GET /experiments` returns the leaderboard from the store.

### Hyperparameter sweep (sourced from `experiments`)

> Paste the output of `python -m training.export_sweep_table` here after running the sweep.

```
(paste reports/sweep_table.md)
```

## Zero-shot baseline and Δ-improvement

- Baseline: the same encoder with **no task training** — nearest label description by cosine similarity (`ZeroShotPredictor`). Stored as `experiments` row `zero_shot_baseline`.
- Metrics: **macro-F1** (headline; every desk counts equally) and accuracy, each with a **95% percentile bootstrap CI** (2,000 resamples, seeded).
- Δ-improvement: **paired bootstrap** of macro-F1(fine-tuned) − macro-F1(zero-shot) on the same test stories; "better" is claimed only when the interval excludes 0 (enforced by `tests/test_beats_baseline.py`).
- `/predict_zero_shot` returns the baseline's output for the same input `/predict` serves; the **Try It** tab shows both side by side with each one's latency.

## Cost-and-quality story

The **Cost & Latency** tab posts a fixed batch (first *n* test stories) to both models, reports server-side latency
(mean / p50 / p95), and compares our monthly cost with an **estimated** frontier-LLM bill. All assumptions (token
prices, prompt overhead, characters per token, instance cost, utilization) are in `api/configs/default.yaml`, printed
beside the result, and editable in the UI. They are illustrative, **not quotes** — update them to current pricing.

> After running the benchmark, paste your figures here (latency, estimated frontier cost, headline metric with CI) and the
> engineering recommendation — see `REFLECTION.md`.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/predict` | Fine-tuned (deployed) prediction; logs to `predictions` |
| `POST` | `/predict_zero_shot` | Zero-shot baseline for the same input; logs to `predictions` |
| `GET` | `/experiments` | Leaderboard from the experiment store (`sort_by`, `descending`) |
| `POST` | `/benchmark` | Fixed-batch latency + cost projection |
| `GET` | `/metrics` | Deployed model's headline metrics + live prediction counters |
| `GET` | `/classes` | Desk labels |
| `GET` | `/healthz` | `ok` / `warming` (cold start) / `degraded` |
| `GET` | `/version` | git sha, torch version, project ref, deployed experiment |

Every prediction row carries `experiment_id` — the run that served it — so any answer can be traced to hyperparameters, seed and metrics.
Verify in the Supabase SQL editor: `select model_kind, source, count(*) from predictions group by 1,2;` and
`select p.id, e.name from predictions p join experiments e on e.id = p.experiment_id order by p.id desc limit 10;`.

## Error handling and graceful degradation (dashboard)

- Service calls never raise to the page: failures are classified as **cold start**, **outage**, client error or server error (`ui/service_client.py`) and shown as *what failed* + *what to do next*.
- **Cold start vs outage:** a timeout, 502/503/504, or `/healthz = warming` is treated as the free tier waking up; the app polls for up to 90 s with a visible progress box. Connection refused, or a "cold start" that outlasts 90 s, is reported as an outage.
- A sidebar status light re-checks every 10 s, so the dashboard **recovers without a page reload** once the service answers.
- Results shown are only from the call just made (time-stamped); the previous result is cleared on every new request, and no prediction is cached or invented. If one model fails, the other still renders and the failed side says so.
- The leaderboard and model card read Supabase directly, so they stay usable when the API is asleep; if Supabase fails, they say so instead of showing old numbers.
- Service side: 503 + `Retry-After` while the model loads; if the data layer is down a prediction is still served but returned with `logged: false` and an explicit warning.

## Data persisted / not persisted

| Persisted | Where | Notes |
|---|---|---|
| Public training corpus (text, label, split, hash) | `documents` | Public benchmark data, not customer data |
| Run hyperparameters, seeds, metrics + CIs, Trainer log, git sha | `experiments` | Anon-readable (read-only) |
| Per prediction: **salted SHA-256 of the text**, text length, predicted class, confidence, latency, `needs_review`, serving `experiment_id`, source | `predictions` | Not readable with the anon key |
| Best checkpoint (fp16) | Storage bucket `checkpoints` | Private |

| **Not** persisted | |
|---|---|
| The text a user types, pastes, or sends to `/predict` | Not in any table, log line, or response echo |
| IP addresses, user identities | Not collected by the application |

**Privacy statement — raw text vs hashes.** Served text is hashed with SHA-256 and a secret per-deployment salt (`HASH_SALT`),
and only the hash and length are stored. A hash lets us count repeats and join to outputs without keeping the story.
It is not encryption: without the salt, short or guessable inputs could in principle be confirmed by hashing candidates,
which is why the salt is a secret on the API tier only.

## Ethics: bias, misuse, persistence, stewardship

- **Realistic risk — bias and distribution shift.** The model learned topic labels from one news corpus and period. Coverage of some regions or communities may be thinner, so errors may not fall evenly across stories. *Mitigation built in:* `needs_review` — any prediction with confidence < 0.60 is flagged for a human editor (threshold in `api/configs/default.yaml`), shown in the UI and stored in `predictions` so the flagged share can be audited. Also: check per-class errors on the customer's own labelled data before relying on any number here.
- **Realistic risk — misuse.** Reuse as automatic moderation, profiling, or ranking of sources; or auto-publishing routes without review. The model card names these as out of scope.
- **Persistence stance.** We persist hashes and model outputs, never user text (see above).
- **Christian-worldview reflection on stewardship.** A fine-tuned model is entrusted work, not a finished product: *"The earth is the LORD's and the fullness thereof"* (Ps. 24:1) frames our tools and data as held in trust, and Genesis 2:15 ("to work it and keep it") joins making with keeping. Keeping here means: not hoarding readers' text (we store hashes, not stories); building the human-review path into the service rather than leaving it to good intentions; and publishing the uncertainty and the baseline beside the headline number (Prov. 11:1 — *a just weight is his delight*). A model that quietly routes thousands of stories a day exerts influence over what editors see; stewardship means staying accountable for it after the demo, which is why the service flags its own doubt. See `REFLECTION.md` for the personal reflection.

## Tests and CI

`pytest` (no weights or cloud needed — stub predictors and an in-memory data layer):

| Category | Files |
|---|---|
| Schema | `test_schema.py` |
| Regression (hand-computed metrics, bootstrap, cost) | `test_metrics.py`, `test_cost.py`, `test_data.py` |
| **Behavioral — fine-tuned beats zero-shot** | `test_beats_baseline.py` (reads committed `reports/sweep_results.json`; requires CI of Δ to exclude 0) |
| Supabase round-trip (live; auto-skips without credentials) | `test_supabase_roundtrip.py` |
| Happy path (all endpoints, logging, privacy) | `test_endpoints.py` |
| **Outage path** (Supabase down, model loading, cold start) | `test_outage.py`, `test_ui_client.py` |
| Leaderboard presentation, tier boundary | `test_leaderboard.py`, `test_ui_boundary.py`, `test_sweep_integrity.py` |

GitHub Actions (`.github/workflows/ci.yml`) runs the suite on every push. Add `SUPABASE_URL` / `SUPABASE_SERVICE_KEY` as repository secrets to run the live round-trip in CI.

## Model card and dataset card

[`MODEL_CARD.md`](MODEL_CARD.md) (rendered live in the Model Card tab) · [`DATASET_CARD.md`](DATASET_CARD.md)

## Team, contributions and walkthroughs (fill in)

| Member | Individual contribution | Video walkthrough |
|---|---|---|
| `<name>` | `<what you built / decided / debugged, with files or commits>` | `<link>` |
| `<name>` | `<…>` | `<link>` |

Deployment reflection (customer answer, presentation decision, worldview): [`REFLECTION.md`](REFLECTION.md).

## Rubric map

| Requirement | Where |
|---|---|
| Objectives comparison (MLM/CLM/span/contrastive, LaTeX, matrix, when zero-shot wins) | Concepts tab — `ui/concepts.py` |
| Corpus in `documents` with splits, documented | `training/prepare_data.py`, `DATASET_CARD.md` |
| ≥3 seeded configs persisted; best deployed; `GET /experiments` | `run_sweep.py`, `publish_best.py`, `api/main.py` |
| Zero-shot row, Δ with bootstrap CI, `/predict_zero_shot`, side-by-side | `shared/metrics.py`, Try It tab |
| Cost & quality story with numbers | Cost & Latency tab, README, `REFLECTION.md` |
| Three-cloud deploy, tabs, architecture diagram | this README, `render.yaml`, `ui/app.py` |
| Tests + CI + Trainer logs | `tests/`, `.github/workflows/ci.yml`, `training_logs/` |
| Documentation (pitch, URLs, cards, persisted/not, privacy, sweep table) | README, cards |
| Ethics + Christian-worldview stewardship | README § Ethics |
