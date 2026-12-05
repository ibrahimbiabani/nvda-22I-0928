"""Persistent JSON Lines evidence: agent events, prediction attempts, central receipts.

File names and required fields follow the spec:
  predictions.jsonl     timestamp_utc, roll_no, session_id, event_id, attempt_no, payload,
                        http_status, receipt, error
  agent_events.jsonl    timestamp_utc, roll_no, session_id, event_id, action, outcome,
                        model_version, details
  agent_receipts.jsonl  payload, http_status, receipt, timestamp_utc, error
Bearer tokens never pass through this module.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ACTIONS = {"FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK",
           "PROMOTE", "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR"}


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")[:-4] + "Z"


def utcnow_s() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class JsonlWriter:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, obj: dict[str, Any]) -> None:
        line = json.dumps(obj, ensure_ascii=False, default=str, allow_nan=False)
        with self._lock, self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
            fh.flush()


class Tracer:
    """Writes agent events locally and hands central-evidence envelopes to an
    optional ``central`` callable (the evidence outbox) in replay mode."""

    def __init__(self, evidence: Path, roll_no: str, session_id: str | None,
                 central: Callable[[dict[str, Any]], None] | None):
        self.evidence = Path(evidence)
        self.roll_no = roll_no
        self.session_id = session_id
        self.central = central
        self.notify = None  # optional SlackNotifier (public deployment without Alertmanager)
        self.events = JsonlWriter(self.evidence / "agent_events.jsonl")
        self.predictions = JsonlWriter(self.evidence / "predictions.jsonl")
        self.receipts = JsonlWriter(self.evidence / "agent_receipts.jsonl")
        self._seq = 0
        self._lock = threading.Lock()
        self.last_action: str | None = None

    def event(self, event_id: str | None, action: str, outcome: str, details: dict[str, Any],
              model_version: str | None = None) -> dict[str, Any]:
        if action not in ACTIONS:
            raise ValueError(f"unknown action {action}")
        with self._lock:
            self._seq += 1
            seq = self._seq
        # evidence_id is assigned up front so the local trace and later evidence (e.g. a retrain
        # trigger) can reference the exact central evidence record.
        evidence_id = f"{(event_id or 'session')}-{action.lower()}-{seq:05d}-{utcnow_s()}"[:128]
        rec = {
            "timestamp_utc": utcnow(), "roll_no": self.roll_no, "session_id": self.session_id,
            "event_id": event_id, "action": action, "outcome": outcome,
            "model_version": model_version, "details": _jsonable(details), "evidence_id": evidence_id,
        }
        self.events.write(rec)
        self.last_action = action
        if self.notify is not None:
            self.notify(rec)
        if self.central is not None:
            self.central({
                "schema_version": "1.0", "roll_no": self.roll_no, "session_id": self.session_id,
                "event_id": event_id,
                "evidence_id": evidence_id,
                "timestamp_utc": utcnow_s(), "action": action, "outcome": outcome,
                "model_version": model_version, "details": _shrink(rec["details"]),
            })
        return rec

    def prediction_attempt(self, event_id: str, attempt_no: int, payload: dict, http_status: int | None,
                           receipt: dict | None, error: str | None) -> None:
        self.predictions.write({
            "timestamp_utc": utcnow(), "roll_no": self.roll_no, "session_id": self.session_id,
            "event_id": event_id, "attempt_no": attempt_no, "payload": payload,
            "http_status": http_status, "receipt": receipt, "error": error,
        })

    def evidence_receipt(self, payload: dict, http_status: int | None, receipt: dict | None,
                         error: str | None) -> None:
        self.receipts.write({"payload": payload, "http_status": http_status, "receipt": receipt,
                             "timestamp_utc": utcnow(), "error": error})


def _jsonable(obj: Any) -> Any:
    """Round-trip through JSON, turning NaN/inf into None so lines stay valid JSON."""
    def fix(o):
        if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
            return None
        if isinstance(o, dict):
            return {str(k): fix(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [fix(v) for v in o]
        if hasattr(o, "item"):  # numpy scalars
            return fix(o.item())
        return o
    return json.loads(json.dumps(fix(obj), default=str))


def _shrink(details: dict, limit: int = 48_000) -> dict:
    """Keep central evidence below the 64 KiB request cap."""
    s = json.dumps(details, default=str)
    if len(s) <= limit:
        return details
    keep = {k: v for k, v in details.items() if len(json.dumps(v, default=str)) < 2_000}
    keep["truncated"] = True
    return keep
