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
- **Online remote:** the `dvc-storage` branch of this repo holds the DVC cache. The default remote reads
  it from `https://raw.githubusercontent.com/ibrahimbiabani/nvda-22I-0928/dvc-storage`, with no
  credentials needed.
- **Snapshot v1** (initial training snapshot): `end_date: 2017-08-31` → 1,150 rows, md5
  `567e4acd…`, sha256 `d2028ab0…` (see `dvc.lock` and `evidence/data_manifest.json`).

**Why GitHub for storage:** Azure and DagsHub were tried first. DagsHub registration was closed, and an
Azure account couldn't be created within the lab time. GitHub raw HTTPS needs no extra account and is
publicly readable by graders and CI.

**Verification**
- `dvc push` uploaded 2 objects. `curl` on the raw URL of the v1 object returned HTTP 200 with
  50,282 bytes, matching `dvc.lock`.

**How to retrieve the data:** `pip install dvc && dvc pull` (any revision: `git checkout <rev> && dvc pull`).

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
