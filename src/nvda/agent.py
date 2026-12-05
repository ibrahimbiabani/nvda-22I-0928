"""Operational agent: a deterministic decision policy that calls tools.

Tools: FETCH (bars), VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED/TRAIN/QUALITY_CHECK/
PROMOTE/REJECT (lifecycle), PREDICT/ABSTAIN, SUBMIT. Every tool call is traced to
agent_events.jsonl and (replay) the central evidence outbox.

Agent states exposed on /agent/status:
  STARTING, OFFLINE_READY, WAITING, PROCESSING, SUBMITTED, CLOSED, FINISHED,
  ERROR_CONFIG, ERROR_POLL
"""
from __future__ import annotations

import dataclasses
import json
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from . import metrics as M
from . import policy
from .client import MarketClient, retry_after_seconds
from .config import Settings
from .connect import ConnectError, load_connection, save_connection, validate_connection
from .data import load_csv_records, snapshot_sha256, validate_bars
from .drift import data_drift, performance_drift
from .features import MIN_HISTORY, rolling_baseline, training_frame
from .history import merge_history
from .notify import SlackNotifier
from .lifecycle import train_and_maybe_promote
from .registry import Registry
from .store import Store
from .tracing import Tracer, utcnow

log = logging.getLogger("nvda.agent")
SYMBOL = "NVDA"


def _parse_ts(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


class Agent:
    def __init__(self, settings: Settings, client: MarketClient | None = None):
        self.s = settings
        self.evidence = Path(settings.evidence_path)
        self.store = Store(self.evidence / "agent_state.db")
        self.client = client or (MarketClient(settings.market_api_url, settings.market_api_token)
                                 if settings.replay else None)
        self.tracer = Tracer(self.evidence, settings.roll_no, settings.session_id or None,
                             central=self.store.enqueue_evidence if settings.replay else None)
        self.tracer.notify = SlackNotifier.from_env(settings.roll_no)
        self.registry = Registry(settings.models_path)
        self.model = None
        self.model_sha: str | None = None
        self.model_lock = threading.RLock()
        self.retrain_thread: threading.Thread | None = None
        self.stop = threading.Event()
        self.state = "STARTING"
        self.last_event_id: str | None = None
        self.drift_detected = False
        self.last_receipt_id: str | None = None
        self.last_payload: dict | None = self.store.get("last_payload")
        self.history: pd.DataFrame | None = None
        self.evidence_deadline: float | None = None
        self._connect_lock = threading.Lock()
        self._poll_lock = threading.Lock()  # one poll iteration at a time; a reconnect waits for it
        self._gen = 0                       # listener generation: a newer connect retires older listeners
        self._evidence_started = False

    # ------------------------------------------------------------------ model
    @property
    def model_version(self) -> str | None:
        return getattr(self.model, "version", None)

    def ready(self) -> bool:
        return self.model is not None

    def load_model(self) -> bool:
        loaded = self.registry.load_production()
        with self.model_lock:
            if loaded:
                self.model, self.model_sha, man = loaded
                M.MODEL_INFO.info({"version": man["version"], "sha256": man["model_sha256"],
                                   "trained_through": man["trained_through"], "candidate": man["candidate"]})
                prod = self.registry.production() or {}
                ts = _parse_ts(prod.get("promoted_utc"))
                if ts:
                    M.MODEL_PROMOTED_TS.set(ts)
        M.READY.set(1 if self.model else 0)
        return self.model is not None

    def _load_dev_history(self) -> None:
        p = Path(self.s.dataset_path)
        if p.exists():
            self.history = validate_bars(load_csv_records(p)).clean

    def ensure_model(self, bars_clean: pd.DataFrame | None = None, data_sha: str | None = None) -> None:
        if self.load_model():
            return
        from_dataset = bars_clean is None or not len(bars_clean)
        df = self.history if from_dataset else bars_clean
        if df is None or df.empty:
            log.warning("no model and no data to train on")
            return
        data_version = "warmup-snapshot"
        if from_dataset:
            from .train import dvc_data_version
            data_version = dvc_data_version(Path(self.s.dataset_path)) or f"file:{Path(self.s.dataset_path).name}"
            data_sha = data_sha or snapshot_sha256(load_csv_records(self.s.dataset_path))
        res = train_and_maybe_promote(
            df, self.registry, trigger={"type": "bootstrap_no_model", "dataset": str(self.s.dataset_path)},
            data_sha256=data_sha, data_version=data_version, mlflow_uri=self.s.mlflow_tracking_uri,
            emit=lambda a, o, d: self.tracer.event(None, a, o, d, model_version=None))
        M.RETRAINS.labels(outcome=res["outcome"]).inc()
        self.load_model()

    def offline_forecast(self) -> dict | None:
        """Offline inference on the latest valid dataset bar, exposed at /prediction/latest.

        Local inspection only: it is never submitted (offline mode has no client). target_date is
        null because the next trading session is only ever supplied by the server, never computed.
        """
        if self.model is None or self.history is None or len(self.history) <= MIN_HISTORY:
            return None
        records = load_csv_records(self.s.dataset_path)
        as_of = self.history["date"].iloc[-1]
        with self.model_lock:
            model, sha = self.model, self.model_sha
        if model.trained_through > as_of:
            return None
        p = round(model.predict_latest(self.history), 6)
        payload = {
            "schema_version": "1.0", "roll_no": self.s.roll_no, "session_id": None, "event_id": None,
            "symbol": SYMBOL, "as_of": as_of, "target_date": None, "status": "PREDICTED",
            "direction": "UP" if p > 0.5 else "DOWN", "probability_up": p,
            "model_version": model.version, "model_sha256": sha, "trained_through": model.trained_through,
            "data_sha256": snapshot_sha256(records), "drift_detected": False, "reason_code": "OK",
        }
        self.tracer.event(None, "PREDICT", payload["direction"], {
            "mode": "offline", "probability_up": p, "baseline": float(rolling_baseline(self.history).iloc[-1]),
            "lambda": getattr(model, "lam", None), "submitted": False}, model.version)
        self.last_payload = payload
        M.LAST_PROB.set(p)
        return payload

    def _k(self, name: str) -> str:
        """Per-session store key: a new replay session must not inherit warm-up, cooldown or
        pending-retrain state from an earlier session kept on the same persistent volume."""
        return f"{self.s.session_id or 'offline'}:{name}"

    # ------------------------------------------------------------------ status
    def status(self) -> dict[str, Any]:
        return {"roll_no": self.s.roll_no, "last_event_id": self.last_event_id, "state": self.state,
                "last_action": self.tracer.last_action, "model_version": self.model_version,
                "drift_detected": self.drift_detected, "last_receipt_id": self.last_receipt_id,
                "mode": self.s.data_mode, "retraining": bool(self.retrain_thread and self.retrain_thread.is_alive()),
                "evidence_outbox_pending": self.store.outbox_pending_count()}

    # ------------------------------------------------------------------ loops
    def connect_replay(self, market_api_url: str, market_api_token: str = "", session_id: str = "") -> dict:
        """Switch the running service to replay mode against an instructor API.

        Connection configuration only (allowed after freeze): thresholds and policy are untouched.
        Only the base URL is required. The URL is validated (scheme, no /v1, no private/link-local
        hosts unless explicitly allowed); ``GET /v1/session`` is called with the bearer token if one
        was given, and the session ID is taken from the server's answer (a supplied ID must match).
        A later successful connect replaces the current one, so nobody can hold the slot: the old
        listener finishes its current iteration and retires; the normal listener then starts
        exactly as if the service had booted in replay mode.
        """
        with self._connect_lock:
            url, token, sid = validate_connection(market_api_url, market_api_token, session_id)
            client = MarketClient(url, token)
            status, body, _ = client.session()
            if status in (401, 403):
                raise ConnectError(f"instructor API rejected the credentials (HTTP {status})" if token else
                                   f"this market API requires a bearer token (HTTP {status}): enter it under Advanced")
            if status != 200 or not isinstance(body, dict):
                raise ConnectError(f"GET /v1/session failed (HTTP {status})")
            server_sid = body.get("session_id")
            if not isinstance(server_sid, str) or not server_sid.strip() or len(server_sid) > 128:
                raise ConnectError("GET /v1/session did not report a session_id")
            if sid and server_sid != sid:
                raise ConnectError(f"session mismatch: server reports {server_sid!r}")
            sid = server_sid
            res = {"mode": "replay", "session_id": sid, "phase": body.get("phase"), "event_id": body.get("event_id")}
            if self.s.replay and (url, token, sid) == (self.s.market_api_url, self.s.market_api_token, self.s.session_id):
                return {**res, "note": "already connected"}  # idempotent: no second listener
            replaced = self.s.session_id if self.s.replay else None
            with self._poll_lock:  # never swap the connection in the middle of a poll iteration
                self._gen += 1
                gen = self._gen
                self.s = dataclasses.replace(self.s, data_mode="replay", market_api_url=url,
                                             market_api_token=token, session_id=sid)
                self.client = client
                self.tracer.session_id = sid
                self.tracer.central = self.store.enqueue_evidence
                self.last_payload = None  # the offline forecast is not a replay prediction
                self.evidence_deadline = None
            self.tracer.event(None, "FETCH", "CONNECTED", {"market_api_url": url, "phase": body.get("phase"),
                                                           "source": "web_connect_form", "replaced_session": replaced},
                              self.model_version)
            save_connection(self.evidence, url, token, sid)
            threading.Thread(target=self._listen, args=(gen,), name="agent", daemon=True).start()
            if not self._evidence_started:
                self._evidence_started = True
                threading.Thread(target=self._evidence_loop, name="evidence", daemon=True).start()
            return res

    def start(self) -> None:
        threading.Thread(target=self._main, name="agent", daemon=True).start()
        if self.s.replay:
            self._evidence_started = True
            threading.Thread(target=self._evidence_loop, name="evidence", daemon=True).start()

    def _main(self) -> None:
        try:
            self._load_dev_history()
            self.ensure_model()
        except Exception as e:  # noqa: BLE001
            log.exception("startup failed")
            self.tracer.event(None, "ERROR", "STARTUP_FAILED", {"error": str(e)}, self.model_version)
        if not self.s.replay:
            self.state = "OFFLINE_READY" if self.model else "OFFLINE_NO_MODEL"
            log.info("offline mode: central API is never contacted")
            try:
                self.offline_forecast()
            except Exception as e:  # noqa: BLE001
                self.tracer.event(None, "ERROR", "OFFLINE_FORECAST_FAILED", {"error": str(e)}, self.model_version)
            saved = load_connection(self.evidence)
            if saved:  # re-apply a connection made through the web form before a restart
                try:
                    self.connect_replay(**saved)
                except ConnectError as e:
                    log.warning("saved connection not re-applied: %s", e)
            return
        self._listen()

    def _listen(self, gen: int | None = None) -> None:
        gen = self._gen if gen is None else gen
        self.state = "WAITING"
        while not self.stop.is_set() and gen == self._gen:
            interval = self.s.poll_seconds
            try:
                with self._poll_lock:
                    if gen != self._gen:  # replaced by a newer connect while waiting
                        break
                    interval = self.poll_once() or interval
            except Exception as e:  # noqa: BLE001 - never let the listener die
                log.exception("poll iteration failed")
                M.POLL_ERRORS.inc()
                self.tracer.event(self.last_event_id, "ERROR", "POLL_EXCEPTION", {"error": f"{type(e).__name__}: {e}"},
                                  self.model_version)
            self.stop.wait(max(1, interval))

    def poll_once(self) -> int | None:
        status, sess, headers = self.client.session()
        if status != 200 or not isinstance(sess, dict):
            M.POLL_ERRORS.inc()
            self.state = "ERROR_POLL" if status not in (401, 403) else "ERROR_CONFIG"
            log.warning("session poll failed: %s %s", status, sess)
            if status == 429:
                return int(retry_after_seconds(headers, self.s.poll_seconds))
            return None
        poll = sess.get("poll_seconds") or self.s.poll_seconds
        if sess.get("session_id") != self.s.session_id:
            self.state = "ERROR_CONFIG"
            log.error("session id mismatch: server=%s configured=%s", sess.get("session_id"), self.s.session_id)
            return poll
        if sess.get("evidence_deadline_utc"):
            self.evidence_deadline = _parse_ts(sess["evidence_deadline_utc"])
        phase = sess.get("phase")
        if phase == "WAITING":
            self._warmup()
            self.state = "WAITING"
        elif phase == "OPEN":
            self._handle_open(sess)
        elif phase == "CLOSED":
            self._recover_pending(sess)
            self.state = "CLOSED"
        elif phase == "FINISHED":
            if self.state != "FINISHED":
                self._finish(sess)
            self.state = "FINISHED"
            return max(poll, 30)
        return poll

    # ------------------------------------------------------------------ phases
    def _warmup(self) -> None:
        if self.store.get(self._k("warmup_done")):
            return
        status, body, _ = self.client.bars(self.s.bars_limit)
        if status == 200 and isinstance(body, dict) and isinstance(body.get("bars"), list):
            rep = validate_bars(body["bars"])
            self._save_raw("warmup", body)
            self.tracer.event(None, "FETCH", "WARMUP", {"rows": len(body["bars"]), "valid": rep.n_valid})
            last_visible = rep.clean["date"].iloc[-1] if len(rep.clean) else None
            hist = self.history
            if hist is not None and last_visible:
                hist = hist[hist["date"] <= last_visible]  # never keep rows beyond what the server shows
            if hist is None or hist.empty:
                self.history = rep.clean
            else:
                self.history = merge_history(hist, rep.clean, rep.clean["date"].iloc[0] if len(rep.clean) else None)
            sha = snapshot_sha256(body["bars"])
            if self.model is None:
                self.ensure_model(self.history, sha)
            elif last_visible and self.model.trained_through > last_visible:
                # Serving model saw data later than the replay's visible history: retrain on
                # visible data only so trained_through <= as_of for every event.
                res = train_and_maybe_promote(
                    self.history, self.registry, trigger={"type": "warmup_cutoff_alignment",
                                                          "old_trained_through": self.model.trained_through,
                                                          "visible_through": last_visible},
                    data_sha256=sha, data_version=f"warmup:{self.s.session_id}", mlflow_uri=self.s.mlflow_tracking_uri,
                    emit=lambda a, o, d: self.tracer.event(None, a, o, d, self.model_version))
                M.RETRAINS.labels(outcome=res["outcome"]).inc()
                self.load_model()
            self.store.put(self._k("warmup_done"), True)

    def _handle_open(self, sess: dict) -> None:
        eid = sess.get("event_id")
        if not eid:
            return
        dec = self.store.get_decision(self.s.session_id, eid)
        if dec is None:
            self.process_event(sess)
        elif dec["status"] == "PENDING":
            # restart or earlier transient failure: resend the identical stored payload
            self._submit(dec["payload"], sess)
        else:
            self.state = "SUBMITTED"

    def _recover_pending(self, sess: dict) -> None:
        # An identical retry of a stored payload may recover its receipt after close.
        eid = self.last_event_id
        if eid:
            dec = self.store.get_decision(self.s.session_id, eid)
            if dec and dec["status"] == "PENDING" and dec["attempts"] > 0:
                self._submit(dec["payload"], sess, single=True)

    def _finish(self, sess: dict) -> None:
        status, body, _ = self.client.bars(self.s.bars_limit)
        if status == 200 and isinstance(body, dict) and isinstance(body.get("bars"), list):
            self._save_raw("final", body)
            rep = validate_bars(body["bars"], as_of=body.get("as_of"))
            self._settle(rep.clean)
        self.tracer.event(None, "FETCH", "FINISHED", {"as_of": sess.get("as_of"),
                                                      "counts": self.store.counts(self.s.session_id)},
                          self.model_version)

    # ------------------------------------------------------------------ event
    def process_event(self, sess: dict) -> None:
        t0 = time.perf_counter()
        eid, as_of, target = sess["event_id"], sess.get("as_of"), sess.get("next_session")
        self.state, self.last_event_id = "PROCESSING", eid
        mv = self.model_version

        # FETCH + identity verification
        status, body, _ = self.client.bars(self.s.bars_limit)
        if status != 200 or not isinstance(body, dict):
            self.tracer.event(eid, "FETCH", "FAILED", {"http_status": status, "body": body}, mv)
            M.POLL_ERRORS.inc()
            return  # retried on next poll; no decision stored yet
        ident = {k: body.get(k) for k in ("session_id", "event_id", "as_of")}
        expected = {"session_id": self.s.session_id, "event_id": eid, "as_of": as_of}
        if ident != expected:
            self.tracer.event(eid, "FETCH", "IDENTITY_MISMATCH", {"received": ident, "expected": expected}, mv)
            return  # discard and re-poll
        raw_bars = body.get("bars") if isinstance(body.get("bars"), list) else []
        raw_ref = self._save_raw(eid, body)
        data_sha = snapshot_sha256(raw_bars)
        self.tracer.event(eid, "FETCH", "OK", {"rows": len(raw_bars), "as_of": as_of, "raw_snapshot": raw_ref,
                                               "data_sha256": data_sha}, mv)

        # VALIDATE
        rep = validate_bars(raw_bars, as_of=as_of)
        summary = rep.summary()
        M.INVALID_ROWS.set(rep.n_invalid_rows)
        if rep.issues:
            M.VALIDATION_FAILURES.inc()
        self.tracer.event(eid, "VALIDATE", "PASS" if rep.ok else "FAIL", summary, mv)

        # settle matured labels, build training history
        self._settle(rep.clean)
        first = rep.clean["date"].iloc[0] if len(rep.clean) else None
        merged = merge_history(self.history, rep.clean, first)

        # DRIFT_CHECK (always, on validated data only)
        drift = self._drift_check(eid, merged, data_sha, mv)

        # decide
        reason, p, p_base = "OK", None, None
        if not rep.latest_valid():
            reason = "INVALID_DATA"
        elif self.model is None or (as_of and self.model.trained_through > as_of):
            reason = "MODEL_UNAVAILABLE"  # never use a model fitted on data after as_of
        elif len(merged) < MIN_HISTORY + 1:
            reason = "INSUFFICIENT_DATA"
        else:
            try:
                with self.model_lock:
                    model, sha = self.model, self.model_sha
                p = round(model.predict_latest(merged), 6)
                p_base = float(rolling_baseline(merged).iloc[-1])
            except Exception as e:  # noqa: BLE001
                reason = "INSUFFICIENT_DATA"
                self.tracer.event(eid, "ERROR", "PREDICT_FAILED", {"error": str(e)}, mv)
        with self.model_lock:
            model, sha = self.model, self.model_sha
        payload = {
            "schema_version": "1.0", "roll_no": self.s.roll_no, "session_id": self.s.session_id,
            "event_id": eid, "symbol": SYMBOL, "as_of": as_of, "target_date": target,
            "status": "PREDICTED" if reason == "OK" else "ABSTAINED",
            "direction": ("UP" if p > 0.5 else "DOWN") if reason == "OK" else None,
            "probability_up": p if reason == "OK" else None,
            "model_version": getattr(model, "version", None), "model_sha256": sha,
            "trained_through": getattr(model, "trained_through", None),
            "data_sha256": data_sha, "drift_detected": bool(drift), "reason_code": reason,
        }
        if reason == "OK":
            self.tracer.event(eid, "PREDICT", payload["direction"], {"probability_up": p, "baseline": p_base,
                                                                      "lambda": getattr(model, "lam", None)},
                              payload["model_version"])
        else:
            self.tracer.event(eid, "ABSTAIN", reason, {"validation": summary, "valid_rows": len(merged)},
                              payload["model_version"])

        dec = self.store.create_decision(self.s.session_id, eid, payload, as_of, target,
                                         p if reason == "OK" else None, p_base)
        self.last_payload = dec["payload"]
        self.store.put("last_payload", self.last_payload)
        M.LAST_PROB.set(p if p is not None else float("nan"))
        self._submit(dec["payload"], sess)
        M.LATENCY.observe(time.perf_counter() - t0)
        M.EVENTS.labels(result=payload["status"]).inc()
        M.LAST_EVENT_TS.set(time.time())

    # ------------------------------------------------------------------ submit
    def _submit(self, payload: dict, sess: dict, single: bool = False) -> None:
        eid = payload["event_id"]
        deadline = _parse_ts(sess.get("deadline_utc")) or (time.time() + 60)
        attempt = self.store.get_decision(self.s.session_id, eid)["attempts"]
        backoff = 1.0
        while True:
            attempt += 1
            status, body, headers = self.client.post_prediction(payload)
            ok = status in (200, 201) and isinstance(body, dict) and body.get("status") == "ACCEPTED"
            err = None if ok else f"http {status}: {body.get('error_code') if isinstance(body, dict) else body}"
            self.tracer.prediction_attempt(eid, attempt, payload, status, body if isinstance(body, dict) else None, err)
            if ok:
                self.store.record_attempt(self.s.session_id, eid, "ACCEPTED", body, None)
                if status == 201 or self.store.get(f"counted:{eid}") is None:
                    M.PREDICTIONS.labels(status=payload["status"]).inc()
                    self.store.put(f"counted:{eid}", True)
                self.last_receipt_id = body.get("receipt_id")
                self.state = "SUBMITTED"
                self.tracer.event(eid, "SUBMIT", "ACCEPTED", {"http_status": status, "receipt": body,
                                                              "attempt_no": attempt}, payload["model_version"])
                return
            M.SUBMISSION_FAILURES.inc()
            transient = status is None or status in (429, 500, 502, 503, 504)
            final = not transient
            self.store.record_attempt(self.s.session_id, eid, "FAILED" if final else "PENDING", None, err)
            wait = retry_after_seconds(headers, backoff) if status in (429, 503) else backoff
            if final or single or time.time() + wait >= deadline - 0.5:
                self.tracer.event(eid, "SUBMIT", "REJECTED" if final else "GAVE_UP",
                                  {"http_status": status, "error": body, "attempt_no": attempt,
                                   "note": "not retried: config/contract/conflict error" if final else "deadline"},
                                  payload["model_version"])
                return
            time.sleep(wait)
            backoff = min(backoff * 2, 5.0)

    # ------------------------------------------------------------------ drift & retrain
    def _drift_check(self, eid: str, merged: pd.DataFrame, data_sha: str | None, mv: str | None) -> bool:
        ref = getattr(self.model, "reference", {}) if self.model else {}
        dd = data_drift(merged, ref)
        pdr = performance_drift(self.store.matured(self.s.session_id))
        detected = bool(dd.get("detected") or pdr.get("detected"))
        self.drift_detected = detected
        M.DRIFT.set(1 if detected else 0)
        M.PERF_DRIFT.set(1 if pdr.get("detected") else 0)
        M.DRIFT_STAT.set(dd.get("statistic", 0.0))
        ps = [f["p_value"] for f in dd.get("features", {}).values()]
        M.DRIFT_MIN_P.set(min(ps) if ps else 1.0)
        if pdr.get("sufficient"):
            M.ROLLING_BRIER.labels(who="model").set(pdr["model_brier"])
            M.ROLLING_BRIER.labels(who="baseline").set(pdr["baseline_brier"])

        seq = (self.store.get(self._k("event_seq"), 0) or 0) + 1
        self.store.put(self._k("event_seq"), seq)
        last_attempt = self.store.get(self._k("last_retrain_seq"))
        pending = self.store.get(self._k("retrain_pending"))
        busy = bool(self.retrain_thread and self.retrain_thread.is_alive())
        new_alert = detected and (last_attempt is None or seq - last_attempt >= policy.RETRAIN_COOLDOWN_EVENTS)
        action = "none"
        if new_alert and not busy:
            action = "retrain_requested"
        elif new_alert and busy:
            action = "retrain_already_running"
        elif pending and not busy and len(training_frame(merged)) >= policy.RETRAIN_MIN_LABELED_ROWS:
            action = "resume_blocked_retrain"
        elif detected:
            action = "suppressed_cooldown"
        details = {"data_drift": dd, "performance_drift": pdr, "event_seq": seq, "decision": action,
                   "cooldown_events": policy.RETRAIN_COOLDOWN_EVENTS}
        drift_rec = self.tracer.event(eid, "DRIFT_CHECK", "DETECTED" if detected else "NOT_DETECTED", details, mv)

        if action in ("retrain_requested", "resume_blocked_retrain"):
            trigger = {"type": "drift" if action == "retrain_requested" else "resume_blocked",
                       "event_id": eid, "evidence_id": drift_rec["evidence_id"],
                       "drift_check_timestamp": drift_rec["timestamp_utc"],
                       "data_drift_detected": dd.get("detected"), "performance_drift_detected": pdr.get("detected"),
                       "statistic": dd.get("statistic"), "previous_pending": pending}
            self.tracer.event(eid, "RETRAIN_REQUESTED", action.upper(), {
                "trigger": trigger, "label_cutoff": merged["date"].iloc[-1],
                "data_version": f"snapshot:{self.s.session_id}:{eid}", "data_sha256": data_sha}, mv)
            self.store.put(self._k("last_retrain_seq"), seq)
            self.retrain_thread = threading.Thread(target=self._retrain, args=(trigger, merged.copy(), data_sha, eid),
                                                   name="retrain", daemon=True)
            self.retrain_thread.start()
        return detected

    def _retrain(self, trigger: dict, data: pd.DataFrame, data_sha: str | None, eid: str) -> None:
        try:
            res = train_and_maybe_promote(
                data, self.registry, trigger=trigger, data_sha256=data_sha,
                data_version=f"snapshot:{self.s.session_id}:{eid}", mlflow_uri=self.s.mlflow_tracking_uri,
                emit=lambda a, o, d: self.tracer.event(eid, a, o, d, self.model_version))
        except Exception as e:  # noqa: BLE001
            res = {"outcome": "failed", "error": str(e)}
            self.tracer.event(eid, "ERROR", "RETRAIN_EXCEPTION", {"error": str(e)}, self.model_version)
        M.RETRAINS.labels(outcome=res["outcome"]).inc()
        self.store.put(self._k("retrain_pending"), trigger if res["outcome"] == "blocked" else None)
        if res["outcome"] == "promoted":
            self.load_model()
            self._export_model_manifest()

    def _settle(self, clean: pd.DataFrame) -> None:
        closes = dict(zip(clean["date"], clean["close"]))
        for d in self.store.unsettled(self.s.session_id):
            a, b = closes.get(d["as_of"]), closes.get(d["target_date"])
            if a is not None and b is not None:
                self.store.settle(self.s.session_id, d["event_id"], int(b > a))
        M.MATURED.set(len(self.store.matured(self.s.session_id)))

    # ------------------------------------------------------------------ evidence
    def _evidence_loop(self) -> None:
        backoff = 1.0
        while not self.stop.is_set():
            if self.evidence_deadline and time.time() > self.evidence_deadline:
                self.stop.wait(30)
                continue
            items = self.store.pending_evidence()
            M.OUTBOX.set(self.store.outbox_pending_count())
            if not items:
                self.stop.wait(2)
                continue
            for it in items:
                payload = it["payload"]
                status, body, headers = self.client.post_evidence(payload)
                ok = status in (200, 201) and isinstance(body, dict) and body.get("status") == "ACCEPTED"
                err = None if ok else f"http {status}: {body}"
                self.tracer.evidence_receipt(payload, status, body if isinstance(body, dict) else None, err)
                if ok:
                    self.store.mark_evidence(payload["evidence_id"], "ACCEPTED", body, None)
                    backoff = 1.0
                elif status in (400, 401, 403, 409, 413, 422):
                    self.store.mark_evidence(payload["evidence_id"], "FAILED", body if isinstance(body, dict) else None, err)
                    M.EVIDENCE_FAILURES.inc()
                else:
                    M.EVIDENCE_FAILURES.inc()
                    self.stop.wait(retry_after_seconds(headers, backoff) if status == 429 else backoff)
                    backoff = min(backoff * 2, 30)
                    break

    # ------------------------------------------------------------------ helpers
    def _save_raw(self, name: str, body: Any) -> str:
        d = self.evidence / "raw" / (self.s.session_id or "offline")
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{name}.json"
        if p.exists():  # never overwrite the original received snapshot
            p = d / f"{name}.{int(time.time() * 1000)}.json"
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(body, fh, ensure_ascii=False, default=str)
        return str(p.relative_to(self.evidence).as_posix())

    def _export_model_manifest(self) -> None:
        try:
            from .train import write_model_manifest
            write_model_manifest(self.evidence, self.registry)
        except Exception as e:  # noqa: BLE001
            log.warning("manifest export failed: %s", e)
