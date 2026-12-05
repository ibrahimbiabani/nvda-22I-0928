"""HTTP client for the instructor market API (replay mode only).

Never logs the bearer token. Returns (status, body, headers); transport errors
return status None so callers can apply the retry policy."""
from __future__ import annotations

import logging
from typing import Any

import requests

log = logging.getLogger(__name__)


class MarketClient:
    def __init__(self, base_url: str, token: str, timeout: float = 10.0):
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.s = requests.Session()
        self.s.headers.update({"Accept": "application/json"})
        if token:  # optional: an open instructor server needs no bearer token
            self.s.headers["Authorization"] = f"Bearer {token}"

    def _req(self, method: str, path: str, **kw) -> tuple[int | None, Any, dict]:
        url = f"{self.base}/v1{path}"
        try:
            r = self.s.request(method, url, timeout=kw.pop("timeout", self.timeout), **kw)
        except requests.RequestException as e:
            return None, {"error_code": "TRANSPORT", "message": type(e).__name__}, {}
        try:
            body = r.json()
        except ValueError:
            body = {"error_code": "NON_JSON", "message": r.text[:200]}
        return r.status_code, body, dict(r.headers)

    def session(self):
        return self._req("GET", "/session")

    def bars(self, limit: int):
        return self._req("GET", "/bars", params={"limit": limit})

    def post_prediction(self, payload: dict):
        return self._req("POST", "/predictions", json=payload)

    def post_evidence(self, payload: dict):
        return self._req("POST", "/agent-events", json=payload)


def retry_after_seconds(headers: dict, default: float) -> float:
    v = headers.get("Retry-After") or headers.get("retry-after")
    try:
        return max(0.0, float(v)) if v is not None else default
    except ValueError:
        return default
