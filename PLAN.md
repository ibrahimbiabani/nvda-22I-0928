# PLAN — NVDA Market Intelligence (initial plan, v1)

> This is the **initial plan**, committed before any implementation. Later changes are
> appended in the "Plan evolution" section at the bottom (never rewritten), so Git
> history shows how the plan changed.

## 1. Goal

A self-operating ML service that, for every OPEN replay event, fetches the visible NVDA
daily bars, validates them, checks for drift, predicts `P(close[t+1] > close[t])`, and
submits exactly one prediction (or a justified abstention) to the instructor API before the
deadline. It retrains automatically when drift is detected, and only promotes candidates
that pass a fixed quality gate.

## 2. Architecture (planned)

```
                    ┌───────────────────── docker compose ─────────────────────┐
 instructor API ◄──►│ app (FastAPI :8000 + background agent loop)              │
 (replay only)      │   ├─ data/      ingest, normalise, validate, hash        │
                    │   ├─ features/  past-only features + labels              │
                    │   ├─ model/     train, walk-forward eval, registry, gate │
                    │   ├─ drift/     PSI on features + matured-label Brier    │
                    │   ├─ agent/     policy + tools + traces + durable store  │
                    │   └─ api/       /health /ready /prediction/latest        │
                    │                 /metrics /agent/status                   │
                    │ mlflow (tracking UI, file/sqlite backend, volume)        │
                    │ prometheus ─► alertmanager ─► Slack                      │
                    │ grafana (provisioned dashboard)                          │
                    │ mock-market (profile: mock), a fake instructor API       │
                    └──────────────────────────────────────────────────────────┘
 volumes: evidence (jsonl logs, snapshots, receipts), models, mlruns, grafana, prometheus
```

## 3. Component plan and initial choices

| Area | Initial choice | Why |
|---|---|---|
| Language/runtime | Python 3.11 in `python:3.11-slim` | Stable wheels for sklearn/mlflow/dvc; CPU only |
| Data validation | Own validator (pandas): schema, finite, positive prices, OHLC consistency, integer non-negative volume, unique ascending dates, `date <= as_of` | Contract-specific rules, easy to test |
| Snapshot hashing | Canonical JSON exactly as the spec's reference `json.dumps(...)` → SHA-256 | Required `data_sha256` |
| Features | Past-only: log returns (1/2/5/10/20d), rolling volatility (5/20d), high-low range, close vs SMA(10/20), volume z-score (20d), day-of-week | Uses only info through t |
| Label | `1 if close[t+1] > close[t] else 0` (ties → 0); last row has no label | Spec definition |
| Models | Baseline (historical UP rate, last 60 labels, clipped [0.05,0.95]) vs L2 logistic regression vs HistGradientBoosting | Baseline = instructor scoring rule; LR is well-calibrated and robust |
| Evaluation | Expanding-window walk-forward (TimeSeriesSplit + gap), metrics: Brier (primary), log-loss, accuracy, balanced accuracy, ROC-AUC | Past-only; Brier is the graded metric |
| Probability safety | Shrink model probability toward the baseline rate (fixed blend weight chosen on validation) and clip | Daily direction is close to random; avoid overconfident Brier blow-ups |
| Experiment tracking | MLflow: params, metrics, data hash + DVC rev, model artifact, tags `stage=candidate/production` | Lineage + promotion record |
| Model registry | Local file registry: `models/<version>/model.joblib + manifest.json`, `models/production.json` pointer, previous pointer kept for rollback | Simple, reloadable, works offline |
| Data versioning | DVC with a packaged local remote in the repo: snapshot v1 (initial training cut) and v2 (changed/extended snapshot) | Reproducible retrieval without cloud creds |
| Drift | (a) Data drift: PSI of key features (returns, volatility, log-volume) for recent window vs training reference; (b) Performance drift: rolling Brier on matured labels vs the baseline, with a minimum sample size | Separates data-quality failures from statistical drift |
| Retraining policy | Any new actionable drift alert → RETRAIN_REQUESTED → train on all valid visible data → quality gate → promote or reject; blocked if too few valid labelled rows, retried later automatically | Mandatory response |
| Quality gate | Candidate must: produce finite probabilities in [0,1]; beat or match the baseline Brier on a recent hold-out; not be worse than the incumbent on the same hold-out beyond a small tolerance | Measurable and fixed in code |
| Agent | Deterministic policy engine with explicit tools: FETCH, VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE/REJECT, PREDICT, SUBMIT, ABSTAIN | Spec accepts a policy with real tool calls; no LLM needed |
| Durable state | SQLite in the evidence volume: per-event payload + receipt, evidence outbox | Exactly one accepted decision per event across restarts |
| Submissions | Persist envelope → POST → retry same envelope on 429/503/timeout within deadline (Retry-After honoured); 401/403/409/422 logged, not blindly retried | Idempotence contract |
| Central evidence | Outbox for `/v1/agent-events`, drained in the background until the evidence cutoff | Never delays predictions |
| REST API | FastAPI + `prometheus_client` | Required endpoints + metrics |
| Monitoring | Prometheus scrape, Alertmanager → Slack (webhook injected from env at runtime, never committed), Grafana provisioned dashboard | Required |
| CI/CD | GitHub Actions: lint + pytest → docker build → push to GHCR (`GITHUB_TOKEN`) on main with sha + semver tags | No registry secrets in source |
| Tests | pytest: data validation, leakage/date checks, prediction contract, duplicate/idempotence, promotion/rejection/fallback, mock-API agent end-to-end | Rubric list |
| Bonus | Minikube manifests with probes + HPA/replica scaling if time permits | +5 |

## 4. Modes

- `DATA_MODE=offline`: uses `DATASET_PATH` CSV only. Never contacts the instructor API. The agent
  can be exercised against the local **mock market** service, which simulates the contract.
- `DATA_MODE=replay`: requires `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID`, `ROLL_NO`;
  fails fast with a clear error if any are missing. Listener starts automatically on boot.

## 5. Timeline (240 minutes)

| Minutes | Work |
|---|---|
| 0–20 | Repo, plan, README work log, `.env.example`, `.gitignore` |
| 20–50 | Data ingest + validation + hashing + DVC snapshots v1/v2, with tests |
| 50–90 | Features, labels, walk-forward evaluation, model selection, MLflow runs, registry |
| 90–140 | Agent: client, policy loop, durable store, submissions, evidence outbox, mock server |
| 140–160 | Drift + retrain + quality gate + promotion/rollback, with tests |
| 160–185 | FastAPI endpoints + Prometheus metrics; Dockerfile + compose |
| 185–210 | Prometheus/Alertmanager/Grafana configs, Slack alert evidence |
| 210–225 | GitHub Actions CI + GHCR publish |
| 225–240 | DECISIONS.md, challenge.md, submission.json, evidence export, final checks |

## 6. Known risks

| Risk | Mitigation |
|---|---|
| Next-day direction is close to a coin flip, so the model may not beat the baseline | Shrink toward the base rate; gate against the baseline; report honestly |
| Malformed replay bars (null close, duplicates, negative volume, bad OHLC) | Validator; drop/abstain rather than fabricate; keep the raw snapshot |
| Corrected earlier bars in later snapshots | Treat the latest snapshot as authoritative for its dates; keep raw snapshots per event |
| Restart mid-event | SQLite store of payload before POST; identical retry recovers receipt |
| Retraining blocks polling | Retrain in a worker thread; poll loop continues |
| Slack webhook leakage | Inject from env at container start; `.env` gitignored |
| Local machine has no `make` / Python 3.14 | All commands run inside the Docker image; Makefile used in container + CI |

## 7. Open questions

- Roll number is `22I-0928` (repo `nvda-22I-0928`). It is supplied via `.env` / `submission.json`
  only, never hardcoded in source.
- Development CSV location: to be placed at `data/nvda.csv` (DVC tracked, mounted at `/data/nvda.csv`).

---

## Plan evolution

_(Changes appended here with timestamp and reason.)_

### 2026-12-05: development dataset is multi-ticker
- The supplied file is `all_stocks_5yr.csv` (505 S&P 500 tickers, 2013-02-08 to 2018-02-07,
  extra `Name` column), not an NVDA-only CSV. **Change:** a DVC stage (`extract_nvda`) filters
  `Name == NVDA` into `data/nvda.csv` with exactly the contract columns (1,259 rows). Other
  tickers are not used, because the replay API serves NVDA only.
- NVDA rows profiled: sorted, unique dates, no blanks, no OHLC violations, 54% UP transitions,
  12 ties (counted as DOWN).

### 2026-12-05: DVC remote must be online
- **Change:** the planned packaged local remote was replaced by an online remote. Azure Blob and
  DagsHub were tried first, but account creation was blocked or too slow for the lab clock.
  **Final choice:** a dedicated orphan branch `dvc-storage` in this GitHub repo holds the DVC
  content-addressed cache. The default remote `github` reads it over HTTPS
  (`raw.githubusercontent.com`), so graders and CI can run `dvc pull` without credentials. Pushing
  goes through a local worktree of that branch (`github-push`, in `.dvc/config.local`), then `git push`.
- Snapshot versioning via `params.yaml: snapshot.end_date`: v1 = through 2017-08-31 (1,150 rows),
  v2 = full history through 2018-02-07.

### 2026-12-05: DVC remote moved to Azure Blob Storage
- The GitHub-branch remote worked, but storing data inside the code repository was a workaround, not
  real object storage. Once the Azure for Students subscription was active, I provisioned it with the
  Azure CLI:
  - resource group `rg-nvda`;
  - storage account `nvda22i0928` in `eastasia` (the subscription policy only allows eastasia,
    indiasouthcentral, malaysiawest, koreacentral and austriaeast; centralindia was refused);
  - container `dvc` with anonymous *blob* read.
- **DVC remotes:** `azure-public` is the default, an HTTP remote on the public blob URL, so graders and
  CI pull with no credentials. (The Azure remote's `allow_anonymous_login` did not fall back to anonymous
  access on a clean runner; see the README Step 6 bug note.) `azure-push` uses the account connection string, stored only in the gitignored
  `.dvc/config.local`.
- The `dvc-storage` branch and its remote were deleted after both objects were verified on Azure
  (anonymous HTTPS GET returned 200 with sizes equal to `dvc.lock`).

### 2026-12-05: slow network and lighter images
- Measured about 60 KB/s download, so a full `mlflow` install (pyarrow, matplotlib, flask) was impractical.
  The app image now uses `mlflow-skinny` with `sqlalchemy` and `alembic` (a tracking client on a SQLite
  backend). The MLflow UI service uses the official `ghcr.io/mlflow/mlflow` image.

### 2026-12-05: verification against the instructor specification
- Audited every requirement and rubric line of the instructor README against the code and evidence.
  This added four fixes (see DECISIONS.md §8, items 7–8): an evidence-ID link from retrain to drift,
  `make train` on replay-visible data, `DATA_MODE` auto-detection from instructor credentials, and
  archiving superseded MLflow runs.
- Left for the lab: the individualized exercise (`challenge.md`), issued by the instructor during the lab.

### 2026-12-05: public demo and alert-scenario coverage
- Added a public read-only deployment (Azure Container Instances, offline mode) so the instructor can
  inspect inference for a week. Offline start-up now publishes an inference on the latest dataset bar
  at `/prediction/latest`.
- Ran a second scenario replay (`faults,shift,flaky`, 30 events) to show Slack delivery for every
  alert type, not only app down/up. This found and fixed the per-session warm-up bug (DECISIONS.md §8,
  item 9).
