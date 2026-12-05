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
