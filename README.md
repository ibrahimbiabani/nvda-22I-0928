# nvda-22I-0928: NVDA Market Intelligence (MLOps open lab)

A self-operating ML service that predicts whether NVIDIA (NVDA) will close higher on the next
trading session, submits the prediction automatically to the instructor's replay API, monitors
data quality and drift, and retrains and promotes models under a fixed quality gate.

Assignment spec: [hammadmajeed/mlops_fall_26_open_lab](https://github.com/hammadmajeed/mlops_fall_26_open_lab)

> This README is updated as each step is completed. See the [Work log](#work-log) for the full
> step-by-step breakdown of the work.

## Contents

- [Live demo (public URL)](#live-demo-public-url)
- [Quick start](#quick-start)
- [Testing](#testing)
- [Training](#training)
- [Architecture](#architecture)
- [Endpoints and agent states](#endpoints-and-agent-states)
- [Limitations](#limitations)
- [Repository map](#repository-map)
- [Work log](#work-log)

## Live demo (public URL)

**https://nvda-22i-0928.eastasia.azurecontainer.io/**

The service runs publicly on Azure Container Instances for instructor review, planned for one week
from 2026-12-05. It is served over HTTPS with a Let's Encrypt certificate; plain HTTP redirects to
HTTPS.

- **Opening the link in a browser** shows a dashboard: the latest prediction, the agent status and the
  endpoints. It also opens a **"Connect to your market API" pop-up**.
- **Connecting the instructor's server:**
  1. Enter **only the market API base URL** (without `/v1`). Everything else is optional, under
     "Advanced": a bearer token (sent only if given, for a server that requires one) and a session ID
     (if empty, it is read from the server).
  2. The service calls `GET /v1/session` and takes the session ID from the answer.
  3. It then switches itself from offline to **replay** mode, with no restart and no shell access, and
     runs exactly as if it had booted in replay mode: warm-up, polling, validation, drift checks, one
     prediction or justified abstention per event, receipts and evidence.
- **What can change:** only connection settings. Thresholds and the quality gate stay frozen in code.
- **Until someone connects**, it runs in offline mode and shows an inference on the latest
  development bar. It never contacts any market API.

| What | URL |
|---|---|
| Dashboard and connect pop-up (browser) | https://nvda-22i-0928.eastasia.azurecontainer.io/ |
| Latest prediction envelope | https://nvda-22i-0928.eastasia.azurecontainer.io/prediction/latest |
| Health / readiness | [/health](https://nvda-22i-0928.eastasia.azurecontainer.io/health), [/ready](https://nvda-22i-0928.eastasia.azurecontainer.io/ready) |
| Agent status | https://nvda-22i-0928.eastasia.azurecontainer.io/agent/status |
| Prometheus metrics | https://nvda-22i-0928.eastasia.azurecontainer.io/metrics |
| Interactive API docs | https://nvda-22i-0928.eastasia.azurecontainer.io/docs |
| Connect via API instead of the pop-up | `POST /connect` with JSON `{"market_api_url": "..."}` (`market_api_token`, `session_id` optional) |

- **Safety of the public connect form** ([src/nvda/connect.py](src/nvda/connect.py)):
  - no access code on the demo (`CONNECT_OPEN=1`), so the instructor needs only his URL. To stop a
    stranger from holding the service, a later successful connect **replaces** the current one: the
    old listener finishes its iteration and retires (`test_url_only_connect_discovers_session_and_can_be_replaced`).
    Setting `CONNECT_ACCESS_CODE` turns the code requirement back on;
  - the URL must be http(s), without `/v1`, and must not resolve to private, loopback or link-local
    addresses (this blocks probing of the cloud metadata endpoint);
  - the token is never logged or traced; it is saved only in a 0600 file inside the container so a
    restart can re-apply the connection;
  - the app port is not public; only the HTTPS front door is.
- **How it starts:** the CI-published GHCR image, plus a Caddy HTTPS sidecar
  ([deploy/azure-aci.yaml](deploy/azure-aci.yaml)). At start-up the app downloads the DVC-tracked
  dataset anonymously from the Azure DVC remote, checks its md5 against `dvc.lock`, then trains, gates
  and promotes a model.
- **Restarts and state:** the restart policy is `Always`, with liveness and readiness probes. There is
  no persistent volume, so a restart retrains deterministically from the same data.
- **Slack from the live link:** this single-container deployment has no Prometheus or Alertmanager, so
  the app posts to `#nvda-alerts` itself ([src/nvda/notify.py](src/nvda/notify.py),
  `SLACK_DIRECT_NOTIFY=1`). It posts on new drift alerts (with KS statistics), model promoted, candidate
  rejected, retrain blocked or failed, data-quality failures, submission failures, and replay
  connected or finished. When the instructor connects his server, drift and retraining therefore show
  up in Slack automatically. The webhook is an Azure secure env var, never in Git.
- **Monitoring:** the full monitoring stack (Grafana, Prometheus, Alertmanager to Slack, MLflow UI) runs
  with `docker compose up` (Quick start). There, Slack alerts come from Alertmanager rules, and direct
  notify is off so nothing is sent twice. Its evidence is in [evidence/runtime/](evidence/runtime/)
  and [evidence/alerting/](evidence/alerting/).

## Quick start

```bash
cp .env.example .env            # set ROLL_NO; SLACK_WEBHOOK_URL is a private runtime secret
pip install dvc && dvc pull     # data from Azure Blob (anonymous read), or use the instructor CSV
docker compose up --build -d    # app :8000, MLflow :5000, Prometheus :9090, Alertmanager :9093, Grafana :3000
curl localhost:8000/ready       # 200 once a model is loaded (trains on first boot if none exists)
```

- **Offline** (`DATA_MODE=offline`): uses `DATASET_PATH` only. It never contacts the instructor API.
- **Mode selection when `DATA_MODE` is unset:** replay if `MARKET_API_URL`, `MARKET_API_TOKEN` and
  `SESSION_ID` are all set, otherwise offline. An instructor `.env` with only the connection details
  therefore starts the listener automatically.
- **Replay** (`DATA_MODE=replay` + `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID`, `ROLL_NO`): the
  listener starts automatically on boot. If any of these is missing, the app exits with a clear
  configuration error.
- **Local rehearsal against my mock of the instructor API:**
  1. Set `DATA_MODE=replay`, `MARKET_API_URL=http://mock-market:9000`, `MARKET_API_TOKEN=dev-token` and
     `SESSION_ID=mock-01` in `.env`.
  2. Run `docker compose --profile mock up -d`.
- **Stop without losing state:** `docker compose down`. Named volumes `evidence`, `models` and `mlruns`
  are kept.

## Testing

```bash
docker compose exec app make test      # inside the deployment
# or locally: pip install -r requirements.txt && make test
```

There are 46 tests: data validation (every malformed type), date and label leakage, prediction contract,
duplicates and idempotence (including a restart), promotion, rejection and fallback, API endpoints, and
an end-to-end agent run against the mock API (faults, drift, retrain). CI runs them on every push.

## Training

```bash
docker compose exec app make train     # trains on DATASET_PATH; gate -> register -> promote; MLflow run
docker compose exec app make export-evidence && docker compose cp app:/evidence/. ./evidence/runtime/
```

In replay, retraining is automatic on drift and uses the currently visible data (see DECISIONS.md §4).

## Architecture

```
            instructor API (replay only)                     Slack #nvda-alerts
                 ▲ GET /v1/session, /v1/bars                       ▲
                 │ POST /v1/predictions, /v1/agent-events          │
┌────────────────┼──────────────── docker compose ────────────────┼──────────────┐
│  app (:8000)   │                                                 │              │
│  ├─ agent loop: poll → FETCH → VALIDATE → DRIFT_CHECK → PREDICT/ABSTAIN → SUBMIT│
│  │   └─ retrain thread: TRAIN → QUALITY_CHECK → PROMOTE/REJECT   alertmanager   │
│  ├─ SQLite store (decisions, receipts, evidence outbox)          ▲ (:9093)      │
│  ├─ file registry (nvda-vN + production.json)                    │              │
│  └─ FastAPI: /health /ready /prediction/latest /metrics /agent/status          │
│        │ /metrics                                                │              │
│        ▼                                                         │              │
│  prometheus (:9090) ── alert rules ──────────────────────────────┘              │
│        ▼                                                                         │
│  grafana (:3000, provisioned "NVDA Market Intelligence — Operations")            │
│  mlflow UI (:5000) ◄── sqlite:////mlruns/mlflow.db + artifacts (shared volume)   │
│  mock-market (:9000, profile "mock", development only)                           │
└──────────────────────────────────────────────────────────────────────────────────┘
 volumes: evidence (jsonl traces, raw snapshots, state DB) · models · mlruns · prometheus · grafana
 data: ./data (DVC; remote = Azure Blob nvda22i0928/dvc)
```

## Endpoints and agent states

| Endpoint | Response |
|---|---|
| `GET /health` | `{"status":"ok","roll_no":...}` |
| `GET /ready` | 200 `{"ready":true,"model_version":...}` or 503 |
| `GET /prediction/latest` | last attempted envelope, or 404 |
| `GET /metrics` | Prometheus exposition (required metrics + extras) |
| `GET /agent/status` | `roll_no, last_event_id, state, last_action, model_version, drift_detected, last_receipt_id` (+ `mode`, `retraining`, `evidence_outbox_pending`) |

**States:**
- `STARTING`: booting.
- `OFFLINE_READY` / `OFFLINE_NO_MODEL`: offline mode.
- `WAITING`: replay warm-up.
- `PROCESSING`: handling an OPEN event.
- `SUBMITTED`: the current event has an accepted receipt.
- `CLOSED`, `FINISHED`: the matching server phases.
- `ERROR_CONFIG`: 401/403 or session mismatch.
- `ERROR_POLL`: transient poll failure.

**Actions** (`last_action`): FETCH, VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK,
PROMOTE, REJECT, PREDICT, SUBMIT, ABSTAIN, ERROR.

## Limitations

- This is a simulated research service, not investment advice. No real trading, and no guarantee of
  returns.
- Next-day direction of a single stock is close to random. The model's edge over the 60-day base rate
  is small (about 1–2% lower Brier on hold-outs). Probabilities are deliberately shrunk toward the base
  rate, so most forecasts sit near 50–60%.
- **Data availability:** only NVDA OHLCV is available; there are no news, fundamentals or other assets.
  If the `as_of` bar is malformed, the service abstains rather than guessing.
- **Drift sensitivity:** the KS tests need about 10–15 shifted sessions in a 20-session window to fire
  at α = 1e-4, so short-lived anomalies may not trigger retraining. Volume z-scores adapt within about
  20 sessions.
- Retraining after drift has little post-shift data at first. The quality gate may reject such
  candidates, and the incumbent keeps serving.
- **Mock rehearsal skill:** on 19 clean mock events (Step 10) the model's Brier was 0.2708 vs the
  baseline's 0.2578. It forecast UP throughout a 47%-up window. The sample is far too small to
  measure skill, and the thresholds were not tuned on it.
- The development data ends on 2018-02-07 (S&P 500 5-year file). Replay behaviour beyond it depends on
  the instructor's adjustment basis.

## Repository map

| Path | Purpose |
|---|---|
| [PLAN.md](PLAN.md) / [DECISIONS.md](DECISIONS.md) | Initial plan and its evolution / alternatives, policy rationale, risks, debugging |
| [src/nvda/](src/nvda/) | Service: data, features, model, lifecycle, registry, drift, agent, API, metrics |
| [src/mockmarket/](src/mockmarket/) | My mock of the instructor API (development and tests only) |
| [tests/](tests/) | pytest suite |
| [compose.yaml](compose.yaml), [Dockerfile](Dockerfile), [Makefile](Makefile) | Deployment |
| [monitoring/](monitoring/) | Prometheus rules, Alertmanager → Slack, Grafana provisioning and dashboard |
| [.github/workflows/ci.yml](.github/workflows/ci.yml) | Tests + DVC pull, then build and publish to GHCR |
| [dvc.yaml](dvc.yaml), [dvc.lock](dvc.lock), [.dvc/](.dvc/) | Data pipeline and versions |
| [k8s/](k8s/) | Kubernetes bonus manifests |
| [deploy/azure-aci.yaml](deploy/azure-aci.yaml) | Public demo deployment (Azure Container Instances) |
| [evidence/](evidence/) | Model and data manifests, MLflow run export, registry manifests; [evidence/runtime/](evidence/runtime/) holds the Compose replay traces, receipts, rehearsal scoring; [evidence/alerting/](evidence/alerting/) holds Slack delivery |
| [prompts.jsonl](prompts.jsonl) | AI interaction log |
| [submission.json](submission.json) / [challenge.md](challenge.md) | Submission metadata / individual exercise |

---

## Work log

Each step records what was done, why, how it was verified, and the commit that contains it.

### Step 1: Repository setup and initial plan

**What**
- Read the assignment spec (student pack v2.0) and listed the required deliverables:
  REST API, agent, DVC, MLflow, Docker Compose, GitHub Actions + GHCR, Prometheus/Grafana/
  Alertmanager → Slack, pytest, and the required docs/evidence files.
- Created the local repository and connected it to `github.com/ibrahimbiabani/nvda-22I-0928`.
- Wrote [PLAN.md](PLAN.md): architecture, component choices, modes, a 240-minute timeline,
  risks and open questions. This is committed **first** so the initial plan is visible in Git history.
- Added `.gitignore` (excludes `.env`, runtime state, raw data handled by DVC) and
  `.env.example` with every required key from the spec plus documented optional ones.
- Started `prompts.jsonl` (AI usage log, required by the spec).

**Why (justification)**
- The rubric awards marks for an initial plan in Git history and for incremental, traceable
  commits, so planning comes before any code.

**Challenges**
- **Windows line endings.** Git on Windows rewrites line endings, which can break shell scripts in
  Linux containers and change hashes. `.gitattributes` forces LF from the first commits.

**Verification**
- `git log` shows the plan as the first commit; `.env` is ignored (`git check-ignore .env`).

**Next:** data ingestion, validation, and DVC snapshots once the development CSV is available.

### Step 2: Data ingestion, validation and canonical hashing

**What**
- Profiled the supplied CSV. It is a multi-ticker S&P 500 file (`all_stocks_5yr.csv`, 505 tickers,
  extra `Name` column). The NVDA subset has 1,259 sessions (2013-02-08 → 2018-02-07): sorted, unique
  dates, no blanks, no OHLC violations, 54% UP transitions, 12 ties.
- [scripts/extract_nvda.py](scripts/extract_nvda.py): reproducible extraction of NVDA rows with
  exactly `date,open,high,low,close,volume`, copied verbatim (no cleaning), plus a manifest with source
  and output SHA-256 and the validation summary.
- [src/nvda/data.py](src/nvda/data.py):
  - `load_csv_records`: loads raw bars and keeps bad values so the validator can see them.
  - `validate_bars`: contract rules. Each failure is recorded as an issue and the row is excluded,
    never repaired. Checks: ISO date, finite positive prices, `low ≤ open/close ≤ high`, integer
    non-negative volume (zero allowed), no dates after `as_of`, identical duplicates collapsed, and
    conflicting duplicates drop the whole date. Out-of-order input is flagged.
  - `snapshot_sha256`: the spec's canonical JSON hash (`sort_keys`, compact separators,
    `allow_nan=False`, stable date sort). Returns `None` if the snapshot can't be serialised.

**Why (justification)**
- **Exclude, never repair.** The spec forbids fabricating observations, so a malformed row is recorded
  as an issue and excluded rather than imputed.
- **Conflicting duplicates drop the whole date.** There is no way to know which version is true, so
  keeping either would be a guess.
- **Hash follows the spec exactly.** The canonical-JSON hash uses the spec's reference `json.dumps`
  call, so `data_sha256` in each submission can be checked by the instructor byte for byte.
- **Verbatim extraction with a manifest.** The NVDA subset is copied without cleaning and its
  provenance (source and output SHA-256) is reproducible.

**Challenges**
- **The CSV wasn't NVDA-only.** It is a 505-ticker S&P 500 file with an extra `Name` column, not the
  six-column NVDA file the spec describes. I confirmed with the user that filtering NVDA was intended,
  then made the filter a versioned, hashed pipeline step instead of a manual edit.
- **Malformed inputs had to be imagined, not observed.** The development data is clean, so the
  validator was built from the contract's failure list (null close, duplicate date, negative volume,
  invalid OHLC) and tested with synthetic bad rows.

**Verification**
- [tests/test_data.py](tests/test_data.py): 23 tests covering every malformed-row type (null/NaN/string
  close, negative price, negative/fractional volume, bad OHLC, bad dates, missing fields), duplicates,
  future rows, sorting, CSV loading, and hash equality with the spec's reference `json.dumps` call.

### Step 3: DVC versioning with an online remote

**What**
- `dvc init`; raw CSV tracked with `dvc add` ([data/raw/all_stocks_5yr.csv.dvc](data/raw/all_stocks_5yr.csv.dvc)).
- [dvc.yaml](dvc.yaml) stage `extract_nvda` (deps: raw CSV, script, validator; param
  `snapshot.end_date`; output `data/nvda.csv`; metrics `evidence/data_manifest.json`).
- **Snapshot v1** (initial training snapshot): `end_date: 2017-08-31` → 1,150 rows, md5
  `567e4acd…`, sha256 `d2028ab0…` (see `dvc.lock` and `evidence/data_manifest.json`).
- **First remote (temporary):** an orphan `dvc-storage` branch of this repo, read over
  raw.githubusercontent.com. It was used while Azure access was being set up and later replaced
  (see Step 6).

**Why (justification)**
- **Snapshots from one parameter.** Both snapshots come from one raw file through a single parameter
  (`snapshot.end_date`), so v1 (initial) and v2 (changed) are reproducible with `dvc repro` and differ
  only by that parameter.
- **Online remote.** The spec requires accessible storage, and graders and CI must be able to
  `dvc pull` without my machine.

**Challenges**
- **No cloud storage at first.** The university Azure directory belonged to another project, account
  creation was slow, and DagsHub registration was closed. To keep moving, I used a temporary GitHub
  branch as the remote and migrated to Azure Blob in Step 6. The user rejected the repo-as-storage
  approach as a final answer.

**Verification**
- `dvc push` uploaded 2 objects. `curl` on the raw URL of the v1 object returned HTTP 200 with
  50,282 bytes, matching `dvc.lock`.

### Step 4: Features, model selection, quality gate and model registry

**What**
- [src/nvda/features.py](src/nvda/features.py): 13 past-only features (log returns 1/2/5/10/20d, rolling
  volatility 5/20d, high-low range, open-close body, SMA gaps, volume z-score vs prior 20 days, 20-day
  UP rate). Label = next close strictly higher (ties → DOWN); the last row is never labelled.
- [src/nvda/model.py](src/nvda/model.py): candidates (logistic regression C ∈ {0.01, 0.1, 1}, small
  HistGradientBoosting). Expanding-window walk-forward (5 folds) on the first 85%, then a final check on
  the last 15% chronological hold-out, which is never used for selection.
  - **Served probability** = `(1-λ)·baseline + λ·model`, where baseline is the instructor's causal UP
    rate over the last 60 transitions and λ is tuned on walk-forward folds. λ = 0 reproduces the
    baseline exactly, so the model only moves away from it with out-of-sample evidence.
- [src/nvda/policy.py](src/nvda/policy.py): all drift, retrain and gate thresholds, frozen in code
  (not configurable via env).
- [src/nvda/lifecycle.py](src/nvda/lifecycle.py): train → quality gate → promote or reject, logged to MLflow.
  - **Gate** (all must pass, on the most recent 60 labelled rows, with the candidate re-fitted only on
    data before them): finite probabilities in [0, 1]; Brier ≤ 1.02 × baseline Brier; Brier ≤ incumbent
    Brier + 0.005.
  - Blocked (and recorded) if there are fewer than 300 safe labelled rows.
  - If no model is serving yet and the gate fails, a λ = 0 baseline-equivalent model is deployed as
    the fallback.
- [src/nvda/registry.py](src/nvda/registry.py): immutable versions (`nvda-vN`) with SHA-256 manifests,
  atomic `production.json` pointer with history, hash-verified loading, fallback to the previous version
  if the artifact is corrupt, and rollback.
- [src/nvda/train.py](src/nvda/train.py) (`make train`) writes `evidence/model_manifest.json`.

**Results on snapshot v1** (1,150 rows, through 2017-08-31):

| | Walk-forward Brier | Hold-out Brier (2016-12-29 → 2017-08-30, n=169) | Hold-out accuracy |
|---|---|---|---|
| Causal baseline (60-day UP rate) | 0.2510 | 0.2541 | 0.509 |
| Logistic regression C=0.01, λ=0.5 (selected) | **0.2484** | **0.2492** | **0.538** |
| Logistic regression C=0.1 / C=1 | 0.2491 / 0.2494 | not evaluated | not evaluated |
| HistGradientBoosting (small) | 0.2496 | not evaluated | not evaluated |

The edge over the baseline is small (about 2% lower Brier), as expected for daily direction. The gate
passed and `nvda-v1` was promoted.

**Why (justification)**
- **Brier score as the primary metric.** Grading scores probability skill as Brier against a causal
  60-label baseline. Accuracy alone would ignore calibration.
- **Walk-forward validation.** Random K-fold leaks the future into training. Expanding-window folds plus
  an untouched final hold-out mimic live use.
- **Small logistic regression.** It is CPU-cheap, stable on about 1,000 rows, and it won walk-forward
  selection over gradient boosting, which overfit.
- **Shrinkage toward the baseline (λ).** Next-day direction is close to random, so the model only moves
  away from the baseline as far as out-of-sample evidence supports. λ = 0 doubles as a safe fallback.
- **Gate thresholds:**
  - 1.02 × baseline tolerates noise on a 60-row window without accepting clearly worse models;
  - incumbent + 0.005 prevents churn to a model that isn't better;
  - 300 labelled rows minimum keeps fits stable.

**Challenges**
- **The signal is weak** (about a 2% Brier improvement). Rather than over-claim, I built the system to
  degrade to the baseline safely: shrinkage, the gate, and the λ = 0 fallback.
- **Gradient boosting overfit** the small dataset in walk-forward. It was kept as a candidate so
  selection could reject it on evidence rather than by assumption.

**Verification**
- [tests/test_leakage.py](tests/test_leakage.py): tampering with rows after t leaves features and
  predictions unchanged; `trained_through ≤ as_of`; the last row is never in the training frame.
- [tests/test_lifecycle.py](tests/test_lifecycle.py):
  - initial promotion and reload with hash check;
  - **a deliberately overfit candidate is rejected and the incumbent keeps serving**;
  - blocked when data is insufficient;
  - baseline fallback when no model is serving;
  - corrupt artifact falls back to the previous version;
  - rollback.
- `pytest`: **35 passed**.

### Step 5: Operational agent, drift detection, REST API and mock instructor API

**What**
- [src/nvda/agent.py](src/nvda/agent.py): a deterministic policy agent that calls real tools and traces
  every call to `agent_events.jsonl` (and the central evidence outbox in replay mode).
  - **WAITING:** warm-up fetch, load the model. If the serving model was trained past the visible
    history, it is retrained on visible data only.
  - **OPEN:** FETCH, then verify `session_id/event_id/as_of` (a mismatch is discarded and re-polled),
    save the raw snapshot (never overwritten), VALIDATE, settle matured labels, DRIFT_CHECK, then
    PREDICT or ABSTAIN, persist the payload, and SUBMIT.
  - **CLOSED:** only an identical retry, to recover a receipt. **FINISHED:** settle the final labels,
    keep delivering evidence until the cutoff.
  - **Abstention codes:** `INVALID_DATA` (latest bar malformed), `MODEL_UNAVAILABLE` (no model, or a
    model trained after `as_of`), `INSUFFICIENT_DATA`. There is no abstention for ordinary uncertainty.
- [src/nvda/store.py](src/nvda/store.py) (SQLite, WAL, `synchronous=FULL`): payload stored **before** the
  first POST, insert-once per `(session_id, event_id)`, receipt only on 200/201 `ACCEPTED`, durable
  evidence outbox.
- **Submission policy:** retry the *same* payload on transport errors, 429 and 5xx (honouring `Retry-After`)
  until the deadline. Don't retry 401/403/409/422.
- [src/nvda/drift.py](src/nvda/drift.py):
  - **Data drift:** two-sample KS on |return|, high-low range and volume z-score (last 20 valid
    sessions vs the serving model's last 250 training rows), α = 1e-4.
  - **Performance drift:** model Brier > baseline Brier + 0.03 on ≥ 15 matured labels.
  - A new alert (outside a 5-event cooldown) triggers **RETRAIN_REQUESTED** in a background thread, so
    polling continues. A blocked attempt (fewer than 300 safe labelled rows) is stored and resumed
    automatically.
- **Drift threshold calibration** on real NVDA history (188 windows, 2014–2018):

  | α | Alarms on unmodified history | Injected 2.5× volatility | Injected 4× volume |
  |---|---|---|---|
  | 1e-3 | 17 / 188 (9%) | detected (p < 1e-6) | detected (p ≈ 2e-6) |
  | **1e-4 (chosen)** | **5 / 188 (2.7%)**, 4 in genuine regimes (Feb 2016, Jan–Feb 2017) | detected | detected |

- [src/nvda/api.py](src/nvda/api.py): `/health`, `/ready` (503 until a model is loaded), `/prediction/latest`,
  `/metrics`, `/agent/status`. [src/nvda/metrics.py](src/nvda/metrics.py) defines all required metrics plus extras.
- [src/mockmarket/server.py](src/mockmarket/server.py): my own mock of the instructor contract, for
  development only. It covers the phases, bearer auth, 201/200/409 idempotency, 422 schema checks and
  evidence, plus scenarios `faults` (null close, repaired bar, conflicting duplicate, negative volume),
  `shift` (3× volatility, 4× volume) and `flaky` (random 503 + `Retry-After`).

**Why (justification)**
- **Deterministic tool-calling policy rather than an LLM.** The spec allows it, and it is reproducible,
  needs no paid keys, and every decision is auditable in the trace.
- **Payload stored before POST, inserted once per event (SQLite WAL).** This is what makes "exactly one
  accepted decision per event" survive crashes and restarts.
- **KS tests on |return|, range and volume z-score.** The spec says the instructor may shift volatility
  or volume. KS is non-parametric and needs no distribution assumption.
- **α = 1e-4.** Calibrated on history to about a 2.7% false-alarm rate, against 9% at 1e-3. That keeps
  spurious retrains rare while still catching injected 2.5× volatility and 4× volume.
- **Retraining in a background thread.** The spec says to poll even while training runs.
- **My own mock of the instructor API.** No live API exists during development, and the spec asks for
  a student-built mock of the contract.

**Challenges (bugs found and fixed while testing)**
- MLflow 3 refuses the file-based store. Logging had silently failed (by design, tracking errors don't
  crash the service). **Fix:** SQLite backend with artifacts on the same volume. Verified that
  the run ID and the model, manifest and selection artifacts are recorded.
- Leakage risk: a model trained on the full CSV would have been used for a replay starting earlier. **Fix:**
  warm-up realignment, and a model with `trained_through > as_of` is never used.
- Drift wasn't detected in a short replay (only 6 shifted sessions in the 20-session window). This is
  intended conservative behaviour, so the test replay was lengthened instead of loosening α.

**Verification**
- [tests/test_agent_e2e.py](tests/test_agent_e2e.py) runs the real agent against the mock over HTTP for a
  16-event replay with faults and a shift:
  - 16 accepted records and a payload contract check on each one;
  - repeated polls create no new decision, and a restart keeps the same payload and receipt;
  - a flaky 503 is retried with the identical payload; a conflicting resubmission gets 409;
  - `INVALID_DATA` on a null close, then a prediction after the repair;
  - drift DETECTED, then RETRAIN_REQUESTED, QUALITY_CHECK and PROMOTE/REJECT;
  - labels settled, evidence delivered with receipts, and no token in the logs.
- Replay mode without credentials fails clearly; offline mode never builds an API client.
- `pytest`: **41 passed**.

### Step 6: DVC remote on Azure Blob Storage (provisioned with the Azure CLI)

**What**
- Installed the Azure CLI, signed in (`az login`, then MFA via a claims challenge), selected my own
  Azure for Students subscription and registered the `Microsoft.Storage` provider.
- `az group create -n rg-nvda`. The first `az storage account create` in `centralindia` was refused by
  the subscription's allowed-regions policy. Reading the policy assignment showed the permitted regions
  (eastasia, indiasouthcentral, malaysiawest, koreacentral, austriaeast), so I created storage account
  **`nvda22i0928` in `eastasia`** (Standard_LRS, StorageV2, TLS 1.2, HTTPS only, blob public access allowed).
- `az storage container create -n dvc --public-access blob`: anonymous read for blobs only (no listing).
- [.dvc/config](.dvc/config): default remote `azure-public` = `https://nvda22i0928.blob.core.windows.net/dvc`
  (DVC HTTP remote over the container's public blob URL, read-only and anonymous). The push credential (connection string) is only in the gitignored
  `.dvc/config.local` as remote `azure-push`. It was written there directly from `az` and never printed.
- `dvc push -r azure-push` uploaded both objects (raw CSV and NVDA v1). The temporary GitHub branch
  remote was then removed.

**Why (justification)**
- **Azure Blob.** The user chose Azure as an allowed student cloud service, after rejecting the
  repo-as-storage approach.
- **Anonymous blob-only read.** Graders and CI can pull with no credentials, while listing and writes
  stay private.
- **Push credential kept local.** It lives only in the gitignored `.dvc/config.local` and was never
  printed.

**Challenges**
- **Setup took about 45 minutes.** Directory switching, MFA (a claims challenge in the CLI) and the
  subscription's allowed-region policy (`centralindia` refused) all slowed it down.
- **Anonymous Azure read failed in CI.** See the bug below.

**Verification**
- Anonymous `curl` (no credentials): v1 snapshot → HTTP 200, 50,282 bytes; raw CSV → HTTP 200,
  29,580,549 bytes. Both equal the sizes in `dvc.lock` / `.dvc`.
- **Bug found by CI:** the first design used DVC's Azure remote with `allow_anonymous_login = true`. On a
  clean runner it tried `DefaultAzureCredential` and failed instead of falling back to anonymous access.
  **Fix:** the read remote became a DVC HTTP remote on the same public container (writes still use
  `azure-push`). Verified with a fresh `git clone` and no `config.local`: `dvc pull data/nvda.csv`
  fetched v2 (1,259 rows).
- CI job `test` runs `dvc pull data/nvda.csv` on a clean GitHub runner with no secrets.

**How to retrieve the data:** `pip install dvc && dvc pull`. For any revision:
`git checkout <rev> && dvc pull`.

### Step 7: Docker Compose deployment, CI/CD to GHCR, Kubernetes bonus

**What**
- [compose.yaml](compose.yaml) runs app (8000), MLflow UI (5000), Prometheus (9090), Alertmanager (9093) and
  Grafana (3000), plus an optional `mock-market` profile. It uses named volumes (`evidence`, `models`,
  `mlruns`, `prometheus`, `alertmanager`, `grafana`) and environment-only configuration (`.env`).
- **Slack secret:** the Alertmanager config uses `api_url_file`, and the webhook is written from
  `$SLACK_WEBHOOK_URL` into a tmpfs file at container start. It is never in Git or the config file.
- [.github/workflows/ci.yml](.github/workflows/ci.yml):
  - **`test` job:** `make test`, then an anonymous `dvc pull` from Azure.
  - **`image` job:** Buildx, then a push to **GHCR** with `GITHUB_TOKEN` (tags `sha-<short>`, `main`,
    `latest`, semver on `v*` tags), then a smoke test of the published image.
- **Slow lab network (~60–110 KB/s):** a `BASE_IMAGE` build argument lets the local build start from the
  already-cached `ghcr.io/mlflow/mlflow:v3.18.0` (Python 3.11). CI and graders use the default
  `python:3.11-slim`.
- [k8s/](k8s/) (bonus, Docker Desktop cluster): Deployment `nvda-api` in offline mode with readiness
  (`/ready`) and liveness (`/health`) probes, a ConfigMap for config and data, a NodePort Service
  (30800) and an HPA (2–5 replicas at 70% CPU). The replay listener is deliberately kept to one
  replica, since multiple listeners would submit duplicates.

**Why (justification)**
- **Named volumes.** `docker compose down` keeps evidence, models and MLflow state, as the spec requires.
- **Slack webhook via `api_url_file` written from env at start.** The secret never appears in Git, the
  config or the dashboards.
- **CI builds and publishes only after tests pass.** The image uses `GITHUB_TOKEN`, so no registry
  secrets are stored. Tags are `sha-*`, `main`, `latest` and semver on tags.
- **K8s scales only the stateless offline API.** Several replay listeners would submit duplicate
  decisions.

**Challenges**
- **Very slow lab network (about 60–110 KB/s).** The first full build stalled for over an hour. I
  switched the app to `mlflow-skinny` and added a `BASE_IMAGE` argument to reuse a cached Python 3.11
  image locally. CI still uses `python:3.11-slim`.
- **A `sed` edit inserted a literal `\n` into the Dockerfile (twice).** I switched to exact-match
  editing.
- **No metrics-server on Docker Desktop**, so the HPA can't read CPU. Scaling was demonstrated with
  `kubectl scale` and documented honestly.

**Bugs found and fixed**
- **CI:** anonymous Azure DVC read failed (see Step 6). Fixed with the HTTP read remote, and CI went
  green.
- **Compose:** the app and the MLflow UI migrated the same SQLite DB at the same time ("duplicate column
  name"), so the bootstrap run was not logged. **Fix:** an MLflow healthcheck, the app
  `depends_on: mlflow: service_healthy (required: false)`, and MLflow logging retried with backoff.
  Verified that the run `nvda-v1` is visible in the MLflow UI with `stage=production`.
- The bootstrap run was recorded with data version `bootstrap`. It now records the DVC md5 from
  `dvc.lock` and the dataset hash.

**Verification**
- **CI** run on `d821f20`: test ✅, image ✅, published `ghcr.io/ibrahimbiabani/nvda-22i-0928:{main,latest,sha-d821f20}`.
  An anonymous GHCR manifest fetch returned HTTP 200, so the image is public.
- **Compose:**
  - all 5 services up, app and MLflow `healthy`;
  - `/health`, `/ready` (200, `nvda-v1`), `/agent/status` (`OFFLINE_READY`), `/prediction/latest`
    (404 before the first attempt) and `/metrics` (all required names) all correct;
  - Prometheus targets `nvda-app` up with 6 alert rules loaded;
  - Grafana auto-provisioned the "NVDA Market Intelligence — Operations" dashboard (14 panels);
  - `docker compose exec app make test` gave **43 passed** inside the deployment.
- **Kubernetes:** 2 pods passed readiness, were scaled to 4, all Running, and the NodePort answered
  ([evidence/k8s/scaling.txt](evidence/k8s/scaling.txt)). The HPA reports CPU `<unknown>` because
  Docker Desktop has no metrics-server, so scaling was demonstrated manually with `kubectl scale`.

### Step 8: Full replay rehearsal in Compose against the mock instructor API

**What**
- Switched `.env` to replay mode against the `mock-market` profile (`MOCK_SCENARIO=faults,shift`,
  20 events, 10 s per event, start 2017-08-31). The volatility/volume shift begins at event 4 and a
  malformed bar is injected at event 3. Afterwards `.env` was switched back to offline mode.
- Exported everything the run produced to [evidence/runtime/](evidence/runtime/): agent trace, delivery
  receipts, predictions, MLflow run export, registry manifests and `production.json`, a `/metrics`
  snapshot, the final `/agent/status` and the mock's server-side state.

**Why (justification)**
- **Rehearsal on the real Compose stack.** Unit tests alone can't show the deployed stack running the
  whole lifecycle unattended, so I rehearsed with the real stack against the mock before the
  instructor's replay.
- **Scenarios mirror the spec:** malformed and repaired bars, a conflicting duplicate, and a
  volatility/volume shift.

**Challenges**
- **The leakage guard had to realign the model first.** The bootstrap model was trained through 2018,
  past the replay's 2017 start.
- **Drift fired 13 events after the shift began.** This is the cost of the strict α; see Observation.

**Results (20 events)**
- **Predictions:** 19 accepted plus 1 abstention. Event 3 had a null close, so the agent abstained
  (`ABSTAIN`) instead of predicting on a bad bar. 20 of 20 submissions were accepted.
- **Leakage guard:** the bootstrap model `nvda-v1` was trained through 2018-02-07, beyond the replay's
  first `as_of` (2017-08-31). The agent retrained on visible data only and promoted `nvda-v2`
  (trigger `warmup_cutoff_alignment`) before the first submission.
- **Drift → retrain → gate → promote (event 17):**
  - KS drift on `range_hl`: statistic 0.498, p = 9.7e-5, below α = 1e-4. `vol_z20` was close at
    p = 4e-4; `abs_ret_1` p = 0.17.
  - `RETRAIN_REQUESTED`, then `QUALITY_CHECK` **PASS** on the last 60 labelled rows
    (2017-06-30 → 2017-09-25):

    | Model | Brier |
    |---|---|
    | candidate | 0.2548 |
    | baseline | 0.2498 (limit 1.02 × baseline = 0.2548) |
    | incumbent | 0.2533 (limit incumbent + 0.005 = 0.2583) |

  - `PROMOTE` moved `nvda-v2` (sha `ddbfd4c7…`) to `nvda-v3` (sha `f7f078aa…`). The cooldown prevented
    repeat retrains while drift persisted through events 18–20.
- **Evidence delivery:** 109 of 109 evidence records posted to the evidence endpoint (HTTP 201, 0 errors,
  outbox empty at the end). The mock's server-side log has the same 109 actions.
- **End state:** session phase `FINISHED`, agent `FINISHED`, production model `nvda-v3`. After switching
  back to offline mode, `/ready` returned `{"ready": true, "model_version": "nvda-v3"}`.

**Observation**
- Drift fired 13 events after the shift began, because a 20-session KS window needs roughly 13 shifted
  sessions to reach p < 1e-4. That is the price of the false-alarm calibration from Step 5 (5 of 188
  alarms on clean history instead of 17 of 188). It is noted under Limitations.

### Step 9: Slack alerting delivered end to end

**What**
- **Workspace:** created the Slack workspace **NVDA MLOps 22I-0928** with channel `#nvda-alerts`, and
  invited the instructors (hammad.majeed@nu.edu.pk, abdullahbin.zahid@isb.nu.edu.pk).
- **Webhook:** created a Slack app `nvda-alertmanager` with an incoming webhook to `#nvda-alerts`. The
  URL lives only in the local `.env`, and Alertmanager reads it from a tmpfs `api_url_file` at start-up.
  It is not in Git, the config or the evidence.
- **Live incident test:** stopped the app container, so Prometheus `up{job="nvda-app"} == 0`. After the
  1-minute `for:` window, **NVDAAppDown** fired, Alertmanager routed it to Slack, and the message
  appeared in `#nvda-alerts`. Restarting the app sent the **resolved** message (`send_resolved: true`).

**Why (justification)**
- **A real incident instead of a synthetic alert.** Stopping the app container exercises the true
  path from Prometheus scrape to rule to Alertmanager to Slack. Posting straight to Alertmanager would
  skip it.
- **`send_resolved: true`.** On-call staff see when an incident ends.

**Challenges**
- **Slack sign-up was rate-limited** ("you're going too fast") on both emails. It was solved via the
  desktop app.
- **The channel name `nvda-alerts` already existed** from an earlier attempt, so I reused it.
- **The first delivery check showed an empty webhook.** The `.env` edit hadn't been saved. I validated
  the value's format with a regex instead of ever printing it.

**Verification**
- Screenshot of `#nvda-alerts` with both messages: [evidence/alerting/slack_nvda_alerts.png](evidence/alerting/slack_nvda_alerts.png).
- Alertmanager counters: `alertmanager_notifications_total{integration="slack"} 2` (firing and
  resolved), all `..._failed_total{integration="slack"}` = 0
  ([evidence/alerting/slack_delivery.txt](evidence/alerting/slack_delivery.txt)).
- Earlier, during the replay, `NVDADataQualityFailure` fired when the malformed event-3 bar was
  rejected. Delivery failed then only because the webhook had not been configured yet.
- After the test the app came back ready (`nvda-v3`), and all 6 rules show `ok`/`inactive`.

### Step 10: Verification against the instructor specification and rubric

**What**
- Re-read the instructor README section by section and checked each requirement against the running
  system and the committed evidence, rather than against my own docs.
- Access for the instructors:
  - the Slack workspace has both instructors as members, auto-joined to `#nvda-alerts`;
  - the GitHub repo is public, with collaborator invites sent to both instructors.

**Why (justification)**
- **Grading is on executed behaviour, not claims.** So I audited against the instructor's text and the
  running system, not against my own docs.

**Challenges**
- **Rehearsal skill was below the baseline on 19 events.** It was tempting to retune, but tuning on 19
  events is overfitting, so the result is reported and the policy left frozen.

**Gaps found and fixed**

| Gap (spec reference) | Fix | Proof |
|---|---|---|
| Retraining evidence must include the **trigger evidence ID**, data version and label cutoff | Each trace record now carries its `evidence_id`. `RETRAIN_REQUESTED.trigger.evidence_id` points to the exact `DRIFT_CHECK`, and `data_version`/`data_sha256` were added | e2e test asserts the link |
| `make train` must use **currently visible data during replay** | Replay mode rebuilds history from archived API snapshots (latest authoritative, malformed rows excluded, never past `as_of`) | New leakage test. Run in deployment: label cutoff 2017-10-02 = final visible date |
| Instructor `.env` may hold only `ROLL_NO`/URL/token/session | An unset `DATA_MODE` auto-selects replay only with full connection details; an explicit `offline` never calls the API | New config test |
| Deployed model must be identifiable in MLflow | Promotion archives the superseded run, so exactly one run has `stage=production` | Lifecycle test plus [exports](evidence/runtime/exports/mlflow_runs.json): v1/v2 archived, v3 production, v4 rejected |

**Live rejection demo in the deployment**
- `make train` in replay mode produced candidate `nvda-v4`.
- Its Brier was 0.2557. It passed the baseline check (≤ 1.02 × 0.2518) but failed the incumbent check
  (0.2493 + 0.005), so `REJECT` was recorded and `nvda-v3` keeps serving.
- Together with Step 8's promotion, both gate outcomes are shown on the real stack, not only in unit
  tests.

**Rehearsal scoring**
- Results ([evidence/runtime/rehearsal_scoring.json](evidence/runtime/rehearsal_scoring.json)), using the
  instructor's rule (60-label causal baseline clipped to [0.05, 0.95], invalid-data event excluded):
  - coverage 19/19;
  - accuracy 0.474, balanced accuracy 0.500;
  - Brier 0.2708 vs baseline 0.2578.
- The model forecast UP every time. Reported honestly and not tuned on (n = 19).

**Checked and already compliant**
- **Contract:** every prediction payload, `predictions.jsonl`, `agent_events.jsonl` and
  `agent_receipts.jsonl` record has exactly the contract keys.
  - Evidence envelopes are at most 1.5 KB, and evidence IDs are unique and ≤ 128 chars.
  - `direction` matches `probability_up > 0.5`, and `trained_through ≤ as_of` on all 19 predictions.
- **Metrics:** all six required metrics (with label sets) are exposed. The Grafana dashboard covers data
  quality, drift, submissions, latency and model lifecycle.
- **Client handling:** 401/403/409/422 are not retried; 429/503 respect `Retry-After` within the
  deadline; evidence delivery continues after FINISHED until `evidence_deadline_utc`.
- **Raw snapshots** are archived per event and never overwritten (`/evidence/raw/<session>/`).
- **Hygiene and repo files:**
  - `.env.example` has all required keys, and `.env` and `.dvc/config.local` are ignored;
  - no secrets in tracked files (scanned for Slack, Azure and GitHub token patterns);
  - `submission.json` has all required keys with existing paths;
  - `prompts.jsonl` entries have all required keys;
  - the initial plan is the first commit.
- **Tests:** 45 pass locally and inside the deployment (`docker compose exec app make test`).

**Still open:** `challenge.md`. The individualized exercise is issued by the instructor during the lab.

### Step 11: Slack delivery for every alert scenario (drift, data quality, submissions, rejection)

**What**
- Step 9 only exercised app down and up. To cover the rest, I ran a 30-event replay
  (`MOCK_SCENARIO=faults,shift,flaky`, session `mock-03`) on the Compose stack with the Slack webhook
  configured, and let the alert rules fire from real metrics.

**Why (justification)**
- The rubric asks for a configured data-quality or drift alert actually delivered to Slack, and for
  automatic drift-triggered retraining.
- One realistic run that triggers every rule from genuine app metrics proves the whole chain (metric,
  rule, Alertmanager, Slack) better than hand-posted test alerts would.

**Results** ([evidence/alerting/scenario_alerts.txt](evidence/alerting/scenario_alerts.txt), [evidence/runtime/mock-03_summary.json](evidence/runtime/mock-03_summary.json))

| Alert (severity) | Real cause in the replay | Slack |
|---|---|---|
| NVDADataQualityFailure (warning) | evt-0003 null close (abstained `INVALID_DATA`), evt-0006 negative volume in an earlier row | delivered |
| NVDASubmissionFailures (critical) | 5 injected HTTP 503s on prediction POSTs, all retried with the identical payload | delivered |
| NVDADriftDetected (warning) | KS drift from evt-0017 after the volatility ×3 / volume ×4 shift | delivered |
| NVDACandidateRejected (info) | Drift retrain at evt-0022 failed the gate (Brier 0.2546 > 0.2493 + 0.005) | delivered |
| NVDAAppDown (critical) | Container stopped and restarted (Step 9) | firing and resolved |

- Alertmanager Slack counter: 8 notifications, **0 failed**.
- **Lifecycle in the same run, fully automatic:**
  1. The warm-up realignment promoted v6.
  2. Drift at evt-0017: retrain, gate PASS, promoted **v7**.
  3. Drift at evt-0022 (after the 5-event cooldown): gate FAIL, **REJECT**, so v7 kept serving.
  4. Drift at evt-0027: gate PASS, promoted **v9**.
- **Decisions:** 29 predictions and 1 justified abstention. 30 of 30 were accepted despite the 503s.
  167 evidence records were delivered.

**Challenges: a real bug found by this run**
- The first attempt (session `mock-02`) abstained `MODEL_UNAVAILABLE` on every event.
- The warm-up flag was stored globally, so a second session on the same volumes skipped its warm-up.
  The model, trained past the session's start, was correctly blocked by the leakage guard, but it was
  never realigned.
- This would also have hit the graded session after any rehearsal on the same volumes.
- **Fix:** all replay state (warm-up, event sequence, cooldown, pending retrain) is keyed by
  `SESSION_ID`. A regression test fails on the old code and passes on the new. The rerun as `mock-03`
  is the run reported above.

### Step 12: Public deployment for instructor review (Azure Container Instances)

**What**
- Deployed the CI-published image to Azure Container Instances in `eastasia` (resource group
  `rg-nvda`, 1 vCPU / 1.5 GB) from [deploy/azure-aci.yaml](deploy/azure-aci.yaml).
- Public URL: **https://nvda-22i-0928.eastasia.azurecontainer.io** (see [Live demo](#live-demo-public-url)).
- **Offline inference:** at start-up in offline mode the service now publishes an inference on the
  latest valid dataset bar at `/prediction/latest`. It is not submitted, `target_date` is null because
  the next session is only ever given by the server, and `trained_through ≤ as_of`.
- Added a `/` index that lists the endpoints. FastAPI's `/docs` gives an interactive view.

**Why (justification)**
- The instructor needs to inspect the running application and its inference for about a week, without
  access to my laptop.
- **Azure Container Instances:** one resource, in the already-provisioned student subscription and an
  allowed region. It pulls the public GHCR image with no registry secret.
- **Offline mode:** a public endpoint can never submit to, or call, the instructor API.
- **Data from the DVC remote** (md5-verified against `dvc.lock`) rather than baked into the image, so
  the deployed model's data lineage is the same versioned snapshot as everywhere else.

**Challenges**
- The `Microsoft.ContainerInstance` provider was not registered on the subscription; I registered it
  with the CLI.
- Before this change, offline mode never predicted, so a fresh deployment's `/prediction/latest`
  returned 404 and there would have been no inference to inspect.
- There is no persistent volume on Container Instances. A restart retrains deterministically from the
  same md5-checked data; this trade-off is documented.

**Verification**
- [evidence/deploy/public_endpoints.txt](evidence/deploy/public_endpoints.txt) shows `/health` 200,
  `/ready` 200 (`nvda-v1`), `/agent/status` `OFFLINE_READY`, and `/prediction/latest` (as of 2018-02-07,
  UP, p = 0.587, with model and data hashes). `/metrics` and `/docs` return 200.
- **Teardown after the review week:** `az container delete -g rg-nvda -n nvda-22i-0928 --yes`.

### Step 13: Browser connect pop-up on the live link (instructor runs replay against his own server)

**What**
- `GET /` in a browser serves a dashboard ([src/nvda/static/index.html](src/nvda/static/index.html))
  that opens a connect pop-up while the service is offline. API clients still get JSON (`/info`).
- `POST /connect` ([src/nvda/api.py](src/nvda/api.py)) calls `Agent.connect_replay`, which:
  1. validates the inputs;
  2. verifies the session with an authenticated `GET /v1/session` (wrong token → 401/403, session
     mismatch → refused);
  3. switches the running service to replay;
  4. starts the same listener and evidence loops used when booting in replay mode.
- The live deployment gained an HTTPS front door (a Caddy sidecar with a Let's Encrypt certificate).
  Only ports 80/443 are public.

**Why (justification)**
- The instructor can point the deployed service at his server from a browser, with no SSH, no Compose
  and no redeploy.
- The spec allows connection configuration to change after the freeze, but not thresholds or policy.
  The form can therefore only set URL, token and session.
- The listener path is reused rather than duplicated, so connecting via the form behaves exactly like
  booting with `DATA_MODE=replay`. That includes per-session warm-up, the leakage guard and
  exactly-once submission.
- **Security on a public URL:**
  - an access code stops strangers redirecting the service or submitting under my roll number;
  - the private/link-local block prevents server-side request forgery against Azure's metadata
    endpoint;
  - HTTPS protects the instructor's token in transit.

**Challenges**
- **Scanners arrived within minutes.** The Caddy logs showed automated scanners (`l9scan`, `ip-aio`)
  probing the new address almost immediately, which confirmed that an unguarded form would have been
  abused.
- **The first deploy left HTTP port 8000 public** next to HTTPS. I redeployed with only 80/443 exposed.
- **Azure's `httpGet` probes reported healthy `200` responses as failures** and killed the app once
  during start-up. That would have interrupted a running replay. I switched to `exec` probes (the
  same check as the Docker `HEALTHCHECK`) with a 120 s initial delay.
- **The first `exec` probe was itself broken.** ACI splits exec arguments at commas, so the one-liner
  `urlopen('http://localhost:8000/health', timeout=5)` reached Python cut in half and failed with a
  `SyntaxError`. Every liveness check failed, and the platform killed the app about 4.5 minutes after
  each start, so the live link returned 502. The "0 restarts" I first recorded was read too early,
  before the first liveness failure could land. The fix is a comma-free command
  (`import urllib.request as u; u.urlopen('http://localhost:8000/health')`), with the timeout moved
  to the probe's own `timeoutSeconds`. I re-checked restarts well past the probe window (see
  `evidence/deploy/public_endpoints.txt`).

**Verification**
- **Tests** (`test_web_connect_switches_offline_service_to_replay`, `test_connect_guards`):
  - a wrong code, wrong token, wrong session or a URL with `/v1` is refused and changes nothing;
  - the correct input connects and the listener submits automatically;
  - a second connect is refused;
  - the token appears in no trace;
  - loopback, metadata and private IPs are blocked;
  - the lock-out works.
- **Local rehearsal:** the Compose app connected through `POST /connect` to the mock (session
  `mock-04`). Warm-up realigned the model (nvda-v10), then evt-0001 to evt-0004 were submitted
  automatically with receipts.
- **Live:** over HTTPS, `/info` reports `connect_enabled: true`. A wrong access code returns 403, and
  `http://169.254.169.254` with the correct code returns 400 (blocked).

### Step 14: Slack notifications from the public deployment

**What:** [src/nvda/notify.py](src/nvda/notify.py) posts actionable agent events to Slack when
`SLACK_DIRECT_NOTIFY=1`. This is enabled only on the Azure deployment, which has no Alertmanager.

**Why (justification)**
- With the connect pop-up, the instructor can run his replay against the Azure link, so drift and
  retraining must reach Slack from there too.
- Messages fire only on *new actionable* alerts (`retrain_requested`), not on every event while drift
  persists, to avoid flooding the channel.
- Posting runs in a background thread and is best-effort, so Slack can never delay or block a
  prediction.

**Challenges**
- **Avoiding double alerts.** The Compose stack already alerts through Alertmanager, so direct notify is
  opt-in and left off there.
- **Certificate budget.** Every redeploy re-issues the HTTPS certificate (Let's Encrypt allows 5
  identical certificates per week), so redeploys were batched. The probe fix in Step 13 needed a 5th,
  which uses up the week's budget. A further redeploy within the week would have to change the
  hostname.

**Verification**
- **Test** `test_direct_slack_notifier_messages_and_gating`: off by default; drift, promote, reject and
  data-quality events produce messages; cooldown-suppressed drift, routine checks and accepted
  submissions don't.
- **Live:** the Azure app booted, trained and promoted `nvda-v1`, which posted "Model promoted" to
  `#nvda-alerts` from Azure. The app logs show no Slack errors.
