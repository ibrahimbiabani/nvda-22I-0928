"""Durable agent state in SQLite (on the evidence volume).

Guarantees across restarts:
  * one decision per (session_id, event_id): the exact payload is stored BEFORE
    the first POST and is the only payload ever sent for that event;
  * receipts are attached only on HTTP 200/201 with an ACCEPTED body;
  * the central-evidence outbox survives restarts and is drained idempotently.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from .tracing import utcnow

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
  session_id TEXT NOT NULL, event_id TEXT NOT NULL, as_of TEXT, target_date TEXT,
  payload TEXT NOT NULL, status TEXT NOT NULL,          -- PENDING | ACCEPTED | FAILED
  receipt TEXT, attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT,
  p_model REAL, p_baseline REAL, y INTEGER, settled_utc TEXT,
  created_utc TEXT NOT NULL, updated_utc TEXT NOT NULL,
  PRIMARY KEY (session_id, event_id)
);
CREATE TABLE IF NOT EXISTS outbox (
  evidence_id TEXT PRIMARY KEY, payload TEXT NOT NULL, status TEXT NOT NULL,  -- PENDING | ACCEPTED | FAILED
  receipt TEXT, attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT, created_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL);
"""


class Store:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript(SCHEMA)
        self.lock = threading.RLock()

    # ---------------- decisions ----------------
    def get_decision(self, session_id: str, event_id: str) -> dict[str, Any] | None:
        with self.lock:
            row = self.db.execute("SELECT * FROM decisions WHERE session_id=? AND event_id=?",
                                  (session_id, event_id)).fetchone()
            cols = [d[0] for d in self.db.execute("SELECT * FROM decisions LIMIT 0").description]
        if not row:
            return None
        d = dict(zip(cols, row))
        d["payload"] = json.loads(d["payload"])
        d["receipt"] = json.loads(d["receipt"]) if d["receipt"] else None
        return d

    def create_decision(self, session_id: str, event_id: str, payload: dict, as_of: str | None,
                        target_date: str | None, p_model: float | None, p_baseline: float | None) -> dict:
        """Insert-once. If a decision already exists the stored one wins (restart safety)."""
        now = utcnow()
        with self.lock:
            self.db.execute(
                "INSERT OR IGNORE INTO decisions (session_id,event_id,as_of,target_date,payload,status,"
                "p_model,p_baseline,created_utc,updated_utc) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (session_id, event_id, as_of, target_date, json.dumps(payload, sort_keys=True),
                 "PENDING", p_model, p_baseline, now, now))
        return self.get_decision(session_id, event_id)

    def record_attempt(self, session_id: str, event_id: str, status: str, receipt: dict | None, error: str | None):
        with self.lock:
            self.db.execute(
                "UPDATE decisions SET attempts=attempts+1, status=?, receipt=COALESCE(?, receipt), last_error=?, "
                "updated_utc=? WHERE session_id=? AND event_id=?",
                (status, json.dumps(receipt) if receipt else None, error, utcnow(), session_id, event_id))

    def unsettled(self, session_id: str) -> list[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT event_id, as_of, target_date, p_model, p_baseline FROM decisions "
                "WHERE session_id=? AND y IS NULL AND as_of IS NOT NULL AND target_date IS NOT NULL",
                (session_id,)).fetchall()
        return [dict(zip(("event_id", "as_of", "target_date", "p_model", "p_baseline"), r)) for r in rows]

    def settle(self, session_id: str, event_id: str, y: int) -> None:
        with self.lock:
            self.db.execute("UPDATE decisions SET y=?, settled_utc=? WHERE session_id=? AND event_id=?",
                            (int(y), utcnow(), session_id, event_id))

    def matured(self, session_id: str) -> list[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT event_id, as_of, p_model, p_baseline, y FROM decisions WHERE session_id=? AND y IS NOT NULL "
                "ORDER BY as_of", (session_id,)).fetchall()
        return [dict(zip(("event_id", "as_of", "p_model", "p_baseline", "y"), r)) for r in rows]

    def counts(self, session_id: str) -> dict[str, int]:
        with self.lock:
            rows = self.db.execute("SELECT status, COUNT(*) FROM decisions WHERE session_id=? GROUP BY status",
                                   (session_id,)).fetchall()
        return {s: n for s, n in rows}

    # ---------------- evidence outbox ----------------
    def enqueue_evidence(self, payload: dict) -> None:
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO outbox (evidence_id,payload,status,created_utc) VALUES (?,?,?,?)",
                            (payload["evidence_id"], json.dumps(payload, sort_keys=True), "PENDING", utcnow()))

    def pending_evidence(self, limit: int = 50) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT payload, attempts FROM outbox WHERE status='PENDING' "
                                   "ORDER BY created_utc LIMIT ?", (limit,)).fetchall()
        return [{"payload": json.loads(p), "attempts": a} for p, a in rows]

    def mark_evidence(self, evidence_id: str, status: str, receipt: dict | None, error: str | None) -> None:
        with self.lock:
            self.db.execute("UPDATE outbox SET status=?, receipt=?, last_error=?, attempts=attempts+1 "
                            "WHERE evidence_id=?", (status, json.dumps(receipt) if receipt else None, error, evidence_id))

    def outbox_pending_count(self) -> int:
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM outbox WHERE status='PENDING'").fetchone()[0]

    # ---------------- key/value ----------------
    def get(self, k: str, default: Any = None) -> Any:
        with self.lock:
            row = self.db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else default

    def put(self, k: str, v: Any) -> None:
        with self.lock:
            self.db.execute("INSERT INTO kv (k,v) VALUES (?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                            (k, json.dumps(v, default=str)))
