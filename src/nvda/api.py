"""Student-hosted REST API (port 8000)."""
from __future__ import annotations

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .agent import Agent


def create_app(agent: Agent) -> FastAPI:
    app = FastAPI(title="NVDA market intelligence", version="1.0")

    @app.get("/")
    def index():
        return {"service": "NVDA market intelligence", "roll_no": agent.s.roll_no, "mode": agent.s.data_mode,
                "endpoints": ["/health", "/ready", "/prediction/latest", "/metrics", "/agent/status", "/docs"],
                "note": "Simulated research service, not investment advice."}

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
