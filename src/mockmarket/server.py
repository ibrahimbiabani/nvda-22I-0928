"""Student-built mock of the instructor market API (contract v1/v2) for local
development and tests ONLY. Never used against the real service.

Replays rows of the development CSV after MOCK_START_DATE as OPEN events.
Scenarios (MOCK_SCENARIO, comma separated):
  clean   - valid bars only
  faults  - event 3: latest close null; event 4: repaired; event 5: duplicate
            conflicting row; event 6: negative volume in an earlier row
  shift   - from event MOCK_SHIFT_AT: returns x3 volatility, volume x4
  flaky   - 30% of POST /v1/predictions return 503 (Retry-After: 1)
Advance mode: automatic (MOCK_EVENT_SECONDS / MOCK_GAP_SECONDS) or manual
(MOCK_MANUAL=1, POST /mock/advance).
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import random
import threading
import time
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


def _ts(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = []
        for r in csv.DictReader(fh):
            rows.append({"date": r["date"], "open": float(r["open"]), "high": float(r["high"]),
                         "low": float(r["low"]), "close": float(r["close"]), "volume": int(r["volume"])})
    return rows


class MockMarket:
    def __init__(self, rows: list[dict], start_date: str, n_events: int, token: str, session_id: str,
                 scenario: str = "clean", shift_at: int = 4, poll_seconds: int = 2,
                 event_seconds: float = 20, gap_seconds: float = 4, manual: bool = False, seed: int = 0):
        self.rows = rows
        self.start = max(i for i, r in enumerate(rows) if r["date"] <= start_date)
        self.n_events = min(n_events, len(rows) - self.start - 2)
        self.token, self.session_id = token, session_id
        self.scenario = set(scenario.split(","))
        self.shift_at, self.poll = shift_at, poll_seconds
        self.event_seconds, self.gap_seconds = event_seconds, gap_seconds
        self.manual = manual
        self.rng = random.Random(seed)
        self.lock = threading.RLock()
        self.phase, self.idx, self.deadline = "WAITING", 0, None
        self.predictions: dict[tuple, dict] = {}
        self.evidence: dict[tuple, dict] = {}
        self.log: list[dict] = []
        self.shifted = self._apply_shift(copy.deepcopy(rows)) if "shift" in self.scenario else rows

    # ---- data -------------------------------------------------------------
    def _apply_shift(self, rows):
        k0 = self.start + self.shift_at
        prev_close_orig = rows[k0 - 1]["close"]
        prev_close_new = prev_close_orig
        for k in range(k0, len(rows)):
            r = rows[k]
            orig_prev = self.rows[k - 1]["close"]
            ret = (r["close"] / orig_prev - 1) * 3.0
            scale = prev_close_new * (1 + ret) / r["close"]
            for c in ("open", "high", "low", "close"):
                r[c] = round(r[c] * scale, 4)
            mid_hi, mid_lo = max(r["open"], r["close"]), min(r["open"], r["close"])
            r["high"] = round(mid_hi + (r["high"] - mid_hi) * 3, 4)
            r["low"] = round(max(0.01, mid_lo - (mid_lo - r["low"]) * 3), 4)
            r["volume"] = int(r["volume"] * 4)
            prev_close_new = r["close"]
        return rows

    def as_of_index(self) -> int:
        return self.start + self.idx

    def visible(self, limit: int) -> list[dict]:
        end = self.as_of_index() if self.phase != "WAITING" else self.start
        bars = copy.deepcopy(self.shifted[: end + 1][-limit:])
        if "faults" in self.scenario and self.phase != "WAITING":
            e = self.idx
            if e == 3:
                bars[-1]["close"] = None
            if e == 5:
                dup = dict(bars[-2]); dup["close"] = round(dup["close"] * 1.01, 4)
                bars.insert(len(bars) - 1, dup)
            if e == 6:
                bars[-5]["volume"] = -100
        return bars

    def event_id(self) -> str | None:
        return f"evt-{self.idx:04d}" if self.phase in ("OPEN", "CLOSED") else None

    # ---- state machine ------------------------------------------------------
    def advance(self) -> dict:
        with self.lock:
            if self.phase == "WAITING":
                self.phase, self.idx = "OPEN", 1
            elif self.phase == "OPEN":
                self.phase = "CLOSED"
            elif self.phase == "CLOSED":
                if self.idx >= self.n_events:
                    self.phase = "FINISHED"
                    self.idx += 1  # final target-day bar becomes visible
                else:
                    self.phase, self.idx = "OPEN", self.idx + 1
            self.deadline = time.time() + self.event_seconds if self.phase == "OPEN" else None
            return self.session()

    def run_auto(self, wait_seconds: float) -> None:
        time.sleep(wait_seconds)
        while self.phase != "FINISHED":
            self.advance()
            time.sleep(self.event_seconds if self.phase == "OPEN" else self.gap_seconds)

    def session(self) -> dict:
        with self.lock:
            ph = self.phase
            as_of = None if ph == "WAITING" else self.shifted[min(self.as_of_index(), len(self.rows) - 1)]["date"]
            if ph == "FINISHED":
                as_of = self.shifted[min(self.start + self.idx, len(self.rows) - 1)]["date"]
            nxt = self.shifted[self.as_of_index() + 1]["date"] if ph in ("OPEN", "CLOSED") else None
            return {"session_id": self.session_id, "symbol": "NVDA", "mode": "REPLAY", "phase": ph,
                    "as_of": as_of, "next_session": nxt, "event_id": self.event_id(),
                    "deadline_utc": _ts(self.deadline) if self.deadline else None,
                    "poll_seconds": self.poll,
                    "evidence_deadline_utc": _ts(time.time() + 600) if ph == "FINISHED" else None}


def create_app(m: MockMarket) -> FastAPI:
    app = FastAPI(title="mock market (development only)")

    def err(code: int, ec: str, msg: str, headers=None):
        return JSONResponse({"error_code": ec, "message": msg}, status_code=code, headers=headers)

    def auth(req: Request):
        if req.headers.get("authorization") != f"Bearer {m.token}":
            return err(401, "UNAUTHORIZED", "invalid credentials")
        return None

    @app.get("/v1/session")
    def session(req: Request):
        return auth(req) or m.session()

    @app.get("/v1/bars")
    def bars(req: Request, limit: int = 750):
        if (a := auth(req)):
            return a
        if not 1 <= limit <= 1500:
            return err(422, "INVALID_LIMIT", "limit must be 1-1500")
        s = m.session()
        return {"session_id": m.session_id, "event_id": s["event_id"], "as_of": s["as_of"], "bars": m.visible(limit)}

    @app.post("/v1/predictions")
    async def predictions(req: Request):
        if (a := auth(req)):
            return a
        if "flaky" in m.scenario and m.rng.random() < 0.3:
            return err(503, "UNAVAILABLE", "try again", {"Retry-After": "1"})
        try:
            p = await req.json()
        except Exception:  # noqa: BLE001
            return err(422, "INVALID_JSON", "body is not JSON")
        required = ["schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date",
                    "status", "direction", "probability_up", "model_version", "model_sha256", "trained_through",
                    "data_sha256", "drift_detected", "reason_code"]
        missing = [k for k in required if k not in p]
        if missing:
            return err(422, "SCHEMA", f"missing {missing}")
        if p["status"] == "PREDICTED":
            pu = p["probability_up"]
            if not isinstance(pu, (int, float)) or not 0 <= pu <= 1 or p["direction"] != ("UP" if pu > 0.5 else "DOWN"):
                return err(422, "SCHEMA", "probability/direction invalid")
            if p["trained_through"] and p["as_of"] and p["trained_through"] > p["as_of"]:
                return err(422, "SCHEMA", "trained_through after as_of")
        elif p["status"] == "ABSTAINED":
            if p["direction"] is not None or p["probability_up"] is not None:
                return err(422, "SCHEMA", "abstention must have null direction/probability")
        else:
            return err(422, "SCHEMA", "bad status")
        if p["session_id"] != m.session_id:
            return err(403, "IDENTITY", "session mismatch")
        key = (p["roll_no"], p["event_id"])
        body = json.dumps(p, sort_keys=True)
        with m.lock:
            if key in m.predictions:
                prev = m.predictions[key]
                if prev["body"] == body:
                    return JSONResponse(prev["receipt"], status_code=200)
                return err(409, "CONFLICT", "conflicting duplicate")
            s = m.session()
            if s["phase"] != "OPEN" or p["event_id"] != s["event_id"]:
                return err(409, "CLOSED", "event closed or stale")
            if p["as_of"] != s["as_of"] or p["target_date"] != s["next_session"]:
                return err(422, "DATES", "as_of/target_date mismatch")
            rec = {"receipt_id": hashlib.md5(body.encode()).hexdigest(), "accepted_at": _ts(time.time()),
                   "status": "ACCEPTED"}
            m.predictions[key] = {"body": body, "receipt": rec, "payload": p}
        return JSONResponse(rec, status_code=201)

    @app.post("/v1/agent-events")
    async def agent_events(req: Request):
        if (a := auth(req)):
            return a
        raw = await req.body()
        if len(raw) > 64 * 1024:
            return err(413, "TOO_LARGE", "max 64 KiB")
        p = json.loads(raw)
        req_keys = ["schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc",
                    "action", "outcome", "model_version", "details"]
        if any(k not in p for k in req_keys) or not isinstance(p["details"], dict) or not p["evidence_id"]:
            return err(422, "SCHEMA", "bad evidence")
        key = (p["roll_no"], p["evidence_id"])
        body = json.dumps(p, sort_keys=True)
        with m.lock:
            if key in m.evidence:
                prev = m.evidence[key]
                return JSONResponse(prev["receipt"], 200) if prev["body"] == body else err(409, "CONFLICT", "reuse")
            rec = {"receipt_id": hashlib.md5(body.encode()).hexdigest(), "accepted_at": _ts(time.time()),
                   "status": "ACCEPTED"}
            m.evidence[key] = {"body": body, "receipt": rec, "payload": p}
        return JSONResponse(rec, status_code=201)

    @app.post("/mock/advance")
    def advance():
        return m.advance()

    @app.get("/mock/state")
    def state():
        return {"session": m.session(),
                "predictions": [v["payload"] for v in m.predictions.values()],
                "evidence_actions": [v["payload"]["action"] for v in m.evidence.values()]}

    return app


def main() -> None:
    import uvicorn

    rows = _load(os.environ.get("MOCK_DATASET", "/data/nvda_full.csv"))
    m = MockMarket(
        rows, start_date=os.environ.get("MOCK_START_DATE", "2017-08-31"),
        n_events=int(os.environ.get("MOCK_EVENTS", "12")), token=os.environ.get("MOCK_TOKEN", "dev-token"),
        session_id=os.environ.get("MOCK_SESSION_ID", "mock-01"), scenario=os.environ.get("MOCK_SCENARIO", "faults,shift"),
        shift_at=int(os.environ.get("MOCK_SHIFT_AT", "4")), poll_seconds=int(os.environ.get("MOCK_POLL_SECONDS", "2")),
        event_seconds=float(os.environ.get("MOCK_EVENT_SECONDS", "20")),
        gap_seconds=float(os.environ.get("MOCK_GAP_SECONDS", "4")), manual=os.environ.get("MOCK_MANUAL") == "1")
    if not m.manual:
        threading.Thread(target=m.run_auto, args=(float(os.environ.get("MOCK_WAIT_SECONDS", "20")),), daemon=True).start()
    uvicorn.run(create_app(m), host="0.0.0.0", port=int(os.environ.get("MOCK_PORT", "9000")), log_level="warning")


if __name__ == "__main__":
    main()
