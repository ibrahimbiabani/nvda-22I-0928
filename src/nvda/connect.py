"""Runtime connection to an instructor market API (used by the web connect form).

Only connection configuration can change at runtime: URL, token and session. Drift and quality
thresholds stay frozen in ``policy.py``.

Safety on a public deployment:
* the form requires an access code (``CONNECT_ACCESS_CODE``) unless the deployment opts into open
  access (``CONNECT_OPEN=1``, URL-only connect); with neither, the endpoint is disabled;
* only the base URL is required: the session ID is read from the server's ``GET /v1/session`` and
  the bearer token is optional (sent only when given);
* the URL must be http(s), without ``/v1``, and must not resolve to a private, loopback, link-local
  or reserved address unless ``ALLOW_PRIVATE_MARKET_URL=1`` (local Compose with the mock);
* the token is stored only in a 0600 file on the evidence volume and never logged or traced.
"""
from __future__ import annotations

import hmac
import ipaddress
import json
import os
import socket
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

CONN_FILE = "runtime_connection.json"


class ConnectError(ValueError):
    pass


def validate_connection(url: str, token: str, session_id: str) -> tuple[str, str, str]:
    url, token, session_id = (url or "").strip().rstrip("/"), (token or "").strip(), (session_id or "").strip()
    if not url:
        raise ConnectError("the market API base URL is required")
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ConnectError("market API URL must start with http:// or https://")
    if u.path.rstrip("/").endswith("/v1"):
        raise ConnectError("give the base URL without /v1")
    if len(token) > 512 or len(session_id) > 128 or any(c.isspace() for c in token + session_id):
        raise ConnectError("token or session ID has an invalid format")
    if os.environ.get("ALLOW_PRIVATE_MARKET_URL", "") != "1":
        try:
            infos = socket.getaddrinfo(u.hostname, u.port or (443 if u.scheme == "https" else 80))
        except socket.gaierror as e:
            raise ConnectError(f"cannot resolve host {u.hostname!r}") from e
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                raise ConnectError("private, loopback and link-local addresses are not allowed")
    return url, token, session_id


class AccessGuard:
    """Constant-time access-code check with a simple lock-out against guessing."""

    def __init__(self, code: str | None, max_failures: int = 10, lockout_s: int = 600, open_access: bool = False):
        self.code = (code or "").strip()
        self.open_access = open_access and not self.code  # a configured code always wins
        self.max_failures, self.lockout_s = max_failures, lockout_s
        self.failures, self.locked_until = 0, 0.0
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.code) or self.open_access

    @property
    def code_required(self) -> bool:
        return bool(self.code)

    def check(self, supplied: str | None) -> tuple[bool, str]:
        with self._lock:
            if not self.enabled:
                return False, "connecting is disabled on this deployment (no access code configured)"
            if self.open_access:
                return True, "open"
            if time.time() < self.locked_until:
                return False, "too many failed attempts; try again later"
            if hmac.compare_digest((supplied or "").strip().encode(), self.code.encode()):
                self.failures = 0
                return True, "ok"
            self.failures += 1
            if self.failures >= self.max_failures:
                self.locked_until, self.failures = time.time() + self.lockout_s, 0
            return False, "invalid access code"


def save_connection(evidence: Path, url: str, token: str, session_id: str) -> None:
    p = Path(evidence) / CONN_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"market_api_url": url, "market_api_token": token, "session_id": session_id}),
                   encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, p)


def load_connection(evidence: Path) -> dict | None:
    p = Path(evidence) / CONN_FILE
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return {k: d[k] for k in ("market_api_url", "market_api_token", "session_id")}
    except (OSError, ValueError, KeyError, TypeError):
        return None
