"""Student-hosted REST API (port 8000)."""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .agent import Agent
from .connect import AccessGuard, ConnectError

PAGE = Path(__file__).with_name("static") / "index.html"


def create_app(agent: Agent, access_code: str | None = None, open_access: bool | None = None) -> FastAPI:
    app = FastAPI(title="NVDA market intelligence", version="1.0")
    guard = AccessGuard(access_code if access_code is not None else os.environ.get("CONNECT_ACCESS_CODE"),
                        open_access=open_access if open_access is not None else os.environ.get("CONNECT_OPEN") == "1")

    def info() -> dict:
        return {"service": "NVDA market intelligence", "roll_no": agent.s.roll_no, "mode": agent.s.data_mode,
                "session_id": agent.s.session_id or None, "connect_enabled": guard.enabled,
                "access_code_required": guard.code_required,
                "endpoints": ["/health", "/ready", "/prediction/latest", "/metrics", "/agent/status", "/docs",
                              "POST /connect"],
                "note": "Simulated research service, not investment advice."}

    @app.get("/")
    def index(request: Request):
        # browsers get the dashboard with the connect pop-up; API clients get JSON
        if "text/html" in request.headers.get("accept", ""):
            return HTMLResponse(PAGE.read_text(encoding="utf-8"))
        return info()

    @app.get("/info")
    def info_json():
        return info()

    @app.post("/connect")
    async def connect(request: Request):
        try:
            body = await request.json()
            assert isinstance(body, dict)
        except Exception:  # noqa: BLE001
            return JSONResponse({"error_code": "INVALID_BODY", "message": "JSON object expected"}, status_code=422)
        ok, why = guard.check(body.get("access_code"))
        if not ok:
            return JSONResponse({"error_code": "FORBIDDEN", "message": why}, status_code=403)
        try:
            res = agent.connect_replay(body.get("market_api_url", ""), body.get("market_api_token", ""),
                                       body.get("session_id", ""))
        except ConnectError as e:
            return JSONResponse({"error_code": "CONNECT_FAILED", "message": str(e)}, status_code=400)
        return {"status": "CONNECTED", **res}

    @app.get("/health")
    def health():
        return {"status": "ok", "roll_no": agent.s.roll_no}

    @app.get("/ready")
    def ready():
        ok = agent.ready()
        return JSONResponse({"ready": ok, "model_version": agent.model_version}, status_code=200 if ok else 503)

    @app.get("/prediction/latest")
    def latest():
        if not agent.last_payload:
            return JSONResponse({"error_code": "NOT_FOUND", "message": "no prediction attempted yet"}, status_code=404)
        return agent.last_payload

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/agent/status")
    def status():
        return agent.status()

    return app
