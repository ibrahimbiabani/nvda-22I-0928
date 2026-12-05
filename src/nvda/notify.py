"""Direct Slack notifications for deployments without Alertmanager (the public Azure demo).

The Compose stack alerts through Prometheus -> Alertmanager -> Slack. The single-container public
deployment has no Prometheus, so with ``SLACK_DIRECT_NOTIFY=1`` and ``SLACK_WEBHOOK_URL`` set, the
agent posts the same operational events straight to Slack. It is off by default so the Compose
stack never double-notifies. Posting is asynchronous and best-effort: it can never block or fail
a prediction. Only event names, versions and measured values are sent, never tokens.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Any

import requests

log = logging.getLogger(__name__)


def _drift_text(d: dict) -> str | None:
    if d.get("decision") not in ("retrain_requested", "resume_blocked_retrain"):
        return None  # only a new actionable alert, not every event while drift persists
    dd, pd_ = d.get("data_drift") or {}, d.get("performance_drift") or {}
    feats = [f"{k} (KS {v.get('statistic')}, p={v.get('p_value'):.2g})"
             for k, v in (dd.get("features") or {}).items() if v.get("detected")]
    parts = []
    if feats:
        parts.append("data drift on " + ", ".join(feats) + f", alpha={dd.get('alpha')}")
    if pd_.get("detected"):
        parts.append(f"performance drift: model Brier {pd_.get('model_brier'):.4f} vs baseline {pd_.get('baseline_brier'):.4f}")
    return ":warning: *Drift detected*: " + ("; ".join(parts) or "see trace") + ". Automatic retraining requested."


def message_for(action: str, outcome: str, details: dict[str, Any]) -> str | None:
    if action == "DRIFT_CHECK" and outcome == "DETECTED":
        return _drift_text(details)
    if action == "VALIDATE" and outcome == "FAIL":
        return f":rotating_light: *Data-quality failure*: malformed bars rejected {details.get('issue_counts', '')}"
    if action == "PROMOTE":
        return (f":white_check_mark: *Model promoted*: {details.get('old_version')} -> {details.get('new_version')} "
                f"({details.get('reason')}); serving verified: {details.get('serving_verified')}")
    if action == "REJECT":
        return ":no_entry: *Retrained candidate rejected* by the quality gate; incumbent model keeps serving."
    if action == "TRAIN" and outcome in ("BLOCKED", "FAILED"):
        return f":hourglass: *Retraining {outcome.lower()}*: {details.get('reason') or details.get('error') or ''}"
    if action == "SUBMIT" and outcome != "ACCEPTED":
        return f":x: *Prediction submission {outcome.lower()}*: HTTP {details.get('http_status')}"
    if action == "FETCH" and outcome in ("CONNECTED", "FINISHED"):
        return f":satellite: *Replay {outcome.lower()}*" + (f" (phase {details.get('phase')})" if details.get("phase") else "")
    if action == "ERROR" and outcome in ("RETRAIN_EXCEPTION", "STARTUP_FAILED"):
        return f":boom: *{outcome}*: {details.get('error', '')}"
    return None


class SlackNotifier:
    def __init__(self, webhook: str | None, roll_no: str):
        self.webhook = (webhook or "").strip()
        self.roll_no = roll_no

    @classmethod
    def from_env(cls, roll_no: str) -> "SlackNotifier | None":
        if os.environ.get("SLACK_DIRECT_NOTIFY", "") != "1" or not os.environ.get("SLACK_WEBHOOK_URL", "").strip():
            return None
        return cls(os.environ["SLACK_WEBHOOK_URL"], roll_no)

    def __call__(self, rec: dict[str, Any]) -> None:
        try:
            text = message_for(rec["action"], rec["outcome"], rec.get("details") or {})
        except Exception:  # noqa: BLE001 - formatting must never break tracing
            text = f"{rec['action']} {rec['outcome']}"
        if not text:
            return
        ctx = f"[{self.roll_no} | session {rec.get('session_id') or 'offline'} | {rec.get('event_id') or '-'} | model {rec.get('model_version') or '-'}]"
        threading.Thread(target=self._post, args=(f"{text}\n{ctx}",), daemon=True).start()

    def _post(self, text: str) -> None:
        try:
            requests.post(self.webhook, json={"text": text}, timeout=5)
        except requests.RequestException as e:
            log.warning("slack notify failed: %s", type(e).__name__)
