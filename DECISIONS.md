# DECISIONS: alternatives, policy rationale, risks and debugging

All thresholds below are **frozen in source** in [src/nvda/policy.py](src/nvda/policy.py) (and
`LAMBDA_GRID` / `P_CLIP` in [src/nvda/model.py](src/nvda/model.py)). None are read from the
environment, so runtime settings cannot change decision criteria during replay.

## 1. Problem framing and model

| Decision | Chosen | Alternatives considered | Why |
|---|---|---|---|
| Target | `y_t = 1[close_{t+1} > close_t]`, ties → 0 | Return regression, then threshold | Matches the scoring rule exactly; probability output is graded by Brier |
| Primary metric | Brier score | Accuracy, AUC, log-loss | Grading uses Brier relative to a fixed causal baseline. Accuracy, balanced accuracy, AUC and log-loss are reported too |
| Features | 13 past-only features (returns 1–20d, volatility 5/20d, range, body, SMA gaps, volume z-score, 20d UP rate) | Technical indicator libraries, other tickers from the raw file | Only NVDA OHLCV is available in replay. Simple, scale-free features survive price-level changes and splits |
| Model family | L2 logistic regression (C=0.01 selected) | HistGradientBoosting, RF, LSTM | On walk-forward folds, logistic regression had the lowest Brier (0.2484 vs HGB 0.2496). It is CPU-cheap (a ~1 s retrain fits a 90 s event window), stable and calibrated |
| Probability shrinkage | `p = (1-λ)·baseline_60 + λ·p_model`, λ ∈ {0, .25, .5, .75, 1} tuned on walk-forward | Platt/isotonic calibration | Daily direction is near-random, so overconfident probabilities are punished by Brier. λ = 0 reproduces the instructor baseline exactly, so the model only deviates with out-of-sample evidence. λ = 0.5 was selected |
| Probability clip | [0.02, 0.98] | none | Bounds the worst-case Brier loss per event |
| Evaluation | Expanding walk-forward (5 folds, min 250 train rows) on the first 85%, then a final check on the last 15%, which is never used for selection | Random K-fold (leaks future), single split | Respects time order. The last training label date equals the first test date, which is observable at prediction time |

**Results** (snapshot v1 → v2): walk-forward Brier 0.2484 vs baseline 0.2510; hold-out 0.2492 vs 0.2541
(v1) and 0.2457 vs 0.2492, accuracy 0.573 (v2). The edge is small and honest: this is a weak signal,
not a trading system.

## 2. Data validation policy

- Rows are **rejected, never repaired**: bad dates, non-finite/non-positive prices, OHLC inconsistency,
  negative/fractional volume, future dates (> `as_of`), and conflicting duplicates (all copies of the date
  dropped). Identical duplicates collapse to one, and the issue is still reported.
- The latest snapshot is authoritative for the dates it covers. Earlier dates come from the
  development history (see `history.py`). A bar the snapshot marks malformed is not replaced by an older
  valid copy.
- **Abstain** with `INVALID_DATA` only if the `as_of` bar itself is unusable. Malformed earlier rows are
  excluded and the agent still predicts. `MODEL_UNAVAILABLE` if no model is loaded or its
  `trained_through > as_of`. `INSUFFICIENT_DATA` if fewer than 23 valid rows. There is no abstention
  for ordinary uncertainty.
- Data-quality failures are counted separately (`nvda_data_validation_failures_total`) and **excluded
  before drift is computed**, so malformed data is not treated as statistical drift.

## 3. Drift and bias policy

| Parameter | Value | Rationale |
|---|---|---|
| Data-drift test | Two-sample KS on `|ret_1|`, `range_hl`, `vol_z20` | Non-parametric; sensitive to the scale shifts the instructor may inject (volatility, volume). Level-free features avoid flagging normal price trends |
| Recent window / minimum | 20 sessions / 15 | About one trading month; enough power for large shifts |
| Reference | Last 250 rows of the serving model's training data (stored in the model) | "Has the world moved away from what this model learned?" It resets after retraining |
| α per feature | **1e-4**, alert if ≥ 1 feature fires | Calibrated on 188 rolling windows of real NVDA history: α = 1e-3 → 17 alarms (9%); α = 1e-4 → 5 alarms (2.7%), 4 of them in genuine volatility regimes (Feb 2016, Jan–Feb 2017). Injected 2.5× volatility and 4× volume shifts are detected at p ≤ 2e-6 |
| Performance drift ("bias") | Model Brier > baseline Brier + 0.03 on the last 20 matured labels (minimum 15) | Detects systematic error relative to the causal baseline. Labels mature only when the next valid bar is visible |
| New actionable alert | Drift detected and ≥ 5 events since the last retrain attempt | Avoids retrain storms while one shift persists. Every new alert triggers retraining |

## 4. Retraining, quality gate, promotion and fallback

- **Trigger:** every new actionable alert produces RETRAIN_REQUESTED, then a background thread, so
  polling and submissions continue during training.
- **Minimum data:** 300 safe labelled rows. Otherwise the attempt is recorded as `TRAIN/BLOCKED`, the
  trigger is persisted, and it resumes automatically on a later event once enough data exists.
- **Gate:** the candidate recipe is re-fitted on data whose labels all precede the hold-out. The hold-out
  is the most recent 60 labelled rows, and the candidate must pass all of:
  1. finite probabilities in [0, 1];
  2. Brier ≤ **1.02 ×** causal-baseline Brier (no materially worse than the graded baseline);
  3. Brier ≤ incumbent Brier **+ 0.005** on the same rows (don't replace a working model with a worse one;
     the tolerance allows for noise on 60 rows).
- **Promote:** the passing candidate is re-fitted on all visible labelled data, saved as an immutable
  `nvda-vN` with SHA-256, the production pointer is updated atomically, the model is reloaded and
  verified as serving, and the MLflow run is tagged `stage=production`.
- **Reject:** the incumbent keeps serving; the candidate is kept with `stage=rejected`, and the MLflow
  run is tagged `stage=rejected`.
- **Fallback:**
  - If the production artifact fails its hash check, the registry falls back through the promotion
    history.
  - If no model exists and the first candidate fails, a λ = 0 model (exactly the baseline) is deployed.
  - `Registry.rollback()` restores the previous version.
- **Demonstrated in tests:** a successful promotion, and a rejection of a deliberately overfit candidate
  ([tests/test_lifecycle.py](tests/test_lifecycle.py)); drift → retrain end to end
  ([tests/test_agent_e2e.py](tests/test_agent_e2e.py)).

## 5. Submission reliability

- The payload is persisted in SQLite **before** the first POST; insert-once per `(session_id, event_id)`.
  After a restart, the stored payload is re-sent unchanged.
- Retry the same payload on transport errors, 429 and 5xx (honouring `Retry-After`) until 0.5 s before the
  deadline. Don't retry 401/403 (config), 409 (closed/conflict) or 422 (contract). Each attempt is
  logged to `predictions.jsonl`.
- Accepted only with HTTP 200/201 and `status: ACCEPTED`.
- Central evidence goes through a durable outbox drained by a separate thread, so it never delays a
  prediction, and continues until `evidence_deadline_utc`.

## 6. Infrastructure choices

| Area | Chosen | Alternatives / notes |
|---|---|---|
| DVC remote | Azure Blob (`nvda22i0928/dvc`): HTTP remote for anonymous reads, `azure://` remote with key (local only) for pushes | DagsHub (registration closed), GitHub orphan branch (used temporarily, then removed) |
| MLflow backend | SQLite + file artifacts on a volume; UI from the official image | File store, which MLflow 3 rejects; logging silently failed until this was found |
| App image | `python:3.11-slim` + `mlflow-skinny` | Full `mlflow` was too heavy for the ~60 KB/s lab network |
| Agent | Deterministic policy + tool calls | LLM agent (not needed; no paid keys allowed) |
| Slack secret | Injected from env into a tmpfs file at Alertmanager start (`api_url_file`) | Templating the config (risks committing the secret) |

## 7. Risks

| Risk | Mitigation |
|---|---|
| Model doesn't beat the baseline on replay | Shrinkage toward the baseline, a gate against the baseline, and the λ = 0 fallback |
| Injected malformed bars | Validator, abstention only for an unusable `as_of` bar, raw snapshots preserved |
| Restart mid-event | Insert-once store, identical re-send, receipt recovery |
| Retraining overruns the event window | Background thread; polling continues |
| Using a model trained on future data | Warm-up realignment; never predict with `trained_through > as_of` |
| Secret leakage | `.env`, `.dvc/config.local` gitignored; the token is never logged (checked in tests) |
| Slow network during lab | Lighter image; cached MLflow image reused |

## 8. Debugging log (see also README work log)

1. **CRLF corruption risk.** Git on Windows converts line endings. Added `.gitattributes`
   (`eol=lf`) and wrote the DVC metrics file with `newline="\n"` so `dvc.lock` hashes match fresh checkouts.
2. **MLflow 3 rejected the file store.** Found because the e2e test log showed a warning even though
   training "succeeded". Switched to SQLite with an explicit artifact root, and verified the run ID and
   artifacts.
3. **Drift not detected in a short replay.** Only 6 shifted rows were in the 20-row window. Kept
   α = 1e-4 (calibrated) and lengthened the test instead.
4. **Leakage via a model trained past replay `as_of`.** Found while designing the mock (a replay starting
   in 2017 against a model trained through 2018). Added warm-up realignment and a hard guard.
5. **Azure region policy.** `centralindia` was refused. Read the policy assignment's
   `listOfAllowedLocations` and used `eastasia`.
6. **DVC anonymous Azure read failed in CI.** `allow_anonymous_login` still went through
   `DefaultAzureCredential` and errored. Switched the read remote to DVC HTTP over the public blob URL,
   and verified with a fresh clone.
7. **Spec audit: four gaps found and fixed.** I re-read the instructor README requirement by requirement
   against the code and evidence:
   - `RETRAIN_REQUESTED` lacked the trigger **evidence ID** and data version. Every trace record now
     carries its central `evidence_id`, and the retrain trigger references the exact `DRIFT_CHECK` record.
     The e2e test asserts the link.
   - **`make train` ignored replay visibility.** During replay it now rebuilds history from the archived
     API snapshots, with the latest snapshot authoritative and malformed rows excluded, so it never
     trains past `as_of`. Covered by a new test, and run inside the deployment: candidate nvda-v4 was
     rejected by the gate (Brier 0.2557 > incumbent 0.2493 + 0.005).
   - **`DATA_MODE` default.** With the old default, an instructor `.env` holding only URL, token and
     session would have started in offline mode and submitted nothing. Now an unset `DATA_MODE`
     auto-selects replay only when all three are present. An explicit `offline` still never contacts
     the API.
   - **MLflow lineage.** Superseded models kept `stage=production`. Promotion now archives the previous
     run, so exactly one run is marked production.
8. **Rehearsal skill check (not tuned on).** On the 19 clean mock events the model's Brier was 0.2708
   against the baseline's 0.2578. It predicted UP every time, during a period with a 47% up-rate. With
   n = 19 this is noise-level, so I did not retune thresholds on it. Doing so would overfit a tiny
   window, and the frozen policy is chosen from walk-forward folds.
9. **The warm-up flag was global, not per session (found in replay #2).** A second mock session on the
   same volumes skipped its warm-up. The serving model had been trained past that session's start, so
   the leakage guard correctly abstained (`MODEL_UNAVAILABLE`) on every event, but nothing realigned the
   model. The same would have happened to the graded session after any rehearsal on the same volumes.
   **Fix:** warm-up, event sequence, cooldown and pending-retrain keys are now scoped to `SESSION_ID`.
   A regression test fails on the old code and passes on the new.
10. **Public demo platform.** I chose Azure Container Instances over Container Apps and over Kubernetes
    on a cloud provider. It is one resource, uses the already-registered Azure for Students
    subscription in an allowed region, and pulls the public GHCR image with no registry secret. It runs
    offline mode only, so a public endpoint can never submit to the instructor API. The cost is about 1
    vCPU and 1.5 GB for a week. The trade-off is no persistent volume, accepted because a restart
    retrains deterministically from the md5-checked DVC data.
11. **A runtime connect form instead of a redeploy for the instructor's replay.** The spec permits
    connection-configuration changes after the freeze. A browser form lets the instructor start replay
    on the live service without shell access. Alternatives rejected:
    - a redeploy with new env vars, which needs my Azure access;
    - an unauthenticated form, abusable on a public URL (scanners appeared within minutes).
    
    The form is guarded by an access code, an SSRF block on private and link-local addresses, an
    authenticated session check before switching, and HTTPS. It cannot touch thresholds or policy.
