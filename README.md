# nvda-22I-0928: NVDA Market Intelligence (MLOps open lab)

A self-operating ML service that predicts whether NVIDIA (NVDA) will close higher on the next
trading session, submits the prediction automatically to the instructor's replay API, monitors
data quality and drift, and retrains and promotes models under a fixed quality gate.

Assignment spec: [hammadmajeed/mlops_fall_26_open_lab](https://github.com/hammadmajeed/mlops_fall_26_open_lab)

> **Status:** in progress. This README is updated as each step is completed. See the
> [Work log](#work-log) for the full step-by-step breakdown.

## Contents

- [Quick start](#quick-start) _(filled in once Compose is ready)_
- [Testing](#testing) _(TBD)_
- [Training](#training) _(TBD)_
- [Architecture](#architecture)
- [Limitations](#limitations)
- [Repository map](#repository-map)
- [Work log](#work-log)

## Quick start

_To be completed once the Docker Compose stack exists._

## Testing

_TBD: `make test` inside the app container._

## Training

_TBD: `make train` inside the app container._

## Architecture

See [PLAN.md](PLAN.md) §2 for the planned architecture. This section will describe the
implemented system once built.

## Limitations

- This is a simulated research service, not investment advice. No real trading.
- Next-day direction of a single stock is close to random; probabilities are deliberately
  conservative (shrunk toward the historical base rate). No guarantee of returns.
- _More to be added as the system is built (data availability, drift sensitivity, etc.)._

## Repository map

| Path | Purpose |
|---|---|
| [PLAN.md](PLAN.md) | Initial plan and its evolution |
| [.env.example](.env.example) | All runtime configuration keys (no secrets) |
| [prompts.jsonl](prompts.jsonl) | AI interaction log |
| _more as they are added_ | |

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

**Why**
- The rubric awards marks for an initial plan in Git history and for incremental, traceable
  commits, so planning comes before any code.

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

**Bugs found and fixed while testing**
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
