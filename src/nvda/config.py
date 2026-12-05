"""Runtime configuration from environment variables (connection settings only).

Decision thresholds live in ``policy.py`` and are intentionally not configurable.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class ConfigError(RuntimeError):
    pass


def _int(name: str, default: int, lo: int | None = None, hi: int | None = None) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        v = int(raw) if raw else default
    except ValueError as e:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from e
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ConfigError(f"{name}={v} outside [{lo}, {hi}]")
    return v


@dataclass(frozen=True)
class Settings:
    roll_no: str
    data_mode: str
    dataset_path: Path
    market_api_url: str
    market_api_token: str
    session_id: str
    poll_seconds: int
    bars_limit: int
    evidence_path: Path
    models_path: Path
    mlflow_tracking_uri: str
    port: int = 8000

    @property
    def replay(self) -> bool:
        return self.data_mode == "replay"

    def redacted(self) -> dict:
        return {
            "roll_no": self.roll_no, "data_mode": self.data_mode, "dataset_path": str(self.dataset_path),
            "market_api_url": self.market_api_url, "market_api_token": "***" if self.market_api_token else "",
            "session_id": self.session_id, "poll_seconds": self.poll_seconds, "bars_limit": self.bars_limit,
            "evidence_path": str(self.evidence_path), "models_path": str(self.models_path),
        }


def load_settings() -> Settings:
    mode = os.environ.get("DATA_MODE", "").strip().lower()
    if not mode:
        # DATA_MODE unset: an instructor .env with full connection details (URL, token, session)
        # means replay; anything less is offline. An explicit DATA_MODE always wins, so an
        # explicit offline never contacts the instructor API.
        creds = all(os.environ.get(k, "").strip() for k in ("MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID"))
        mode = "replay" if creds else "offline"
    if mode not in ("offline", "replay"):
        raise ConfigError(f"DATA_MODE must be 'offline' or 'replay', got {mode!r}")
    s = Settings(
        roll_no=os.environ.get("ROLL_NO", "").strip(),
        data_mode=mode,
        dataset_path=Path(os.environ.get("DATASET_PATH", "/data/nvda.csv")),
        market_api_url=os.environ.get("MARKET_API_URL", "").strip().rstrip("/"),
        market_api_token=os.environ.get("MARKET_API_TOKEN", "").strip(),
        session_id=os.environ.get("SESSION_ID", "").strip(),
        poll_seconds=_int("POLL_SECONDS", 5, lo=1),
        bars_limit=_int("BARS_LIMIT", 750, lo=1, hi=1500),
        evidence_path=Path(os.environ.get("EVIDENCE_PATH", "/evidence")),
        models_path=Path(os.environ.get("MODELS_PATH", "/models")),
        mlflow_tracking_uri=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:////mlruns/mlflow.db"),
    )
    if s.replay:
        missing = [k for k, v in (("ROLL_NO", s.roll_no), ("MARKET_API_URL", s.market_api_url),
                                  ("MARKET_API_TOKEN", s.market_api_token), ("SESSION_ID", s.session_id)) if not v]
        if missing:
            raise ConfigError(f"DATA_MODE=replay requires {', '.join(missing)}")
        if s.market_api_url.endswith("/v1"):
            raise ConfigError("MARKET_API_URL must be the base URL without /v1")
    return s
