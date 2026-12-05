"""File-based model registry with an explicit production pointer and rollback.

Layout under MODELS_PATH:
  versions/<version>/model.joblib     immutable serialised NVDAModel
  versions/<version>/manifest.json    provenance (hash, cutoff, data hash, mlflow run, metrics)
  production.json                     {"version", "sha256", "promoted_utc", "previous", "history":[...]}
Writes are atomic (temp file + os.replace) so a crash never leaves a half-written pointer.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from .model import NVDAModel, serialize, sha256_bytes


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _write_json(path: Path, obj: Any) -> None:
    _atomic_write(path, (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8"))


class Registry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.versions = self.root / "versions"
        self.pointer = self.root / "production.json"

    # ---------------- versions ----------------
    def next_version(self) -> str:
        nums = [int(m.group(1)) for p in self.versions.glob("nvda-v*") if (m := re.fullmatch(r"nvda-v(\d+)", p.name))]
        return f"nvda-v{max(nums, default=0) + 1}"

    def save(self, model: NVDAModel, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Persist a candidate as a new immutable version. Returns its manifest."""
        version = self.next_version()
        model.version = version
        model.created_utc = utcnow()
        blob = serialize(model)
        sha = sha256_bytes(blob)
        vdir = self.versions / version
        _atomic_write(vdir / "model.joblib", blob)
        manifest = {
            "version": version,
            "model_path": str((vdir / "model.joblib").as_posix()),
            "model_sha256": sha,
            "candidate": model.candidate,
            "spec": model.spec,
            "lambda": model.lam,
            "features": model.features,
            "trained_through": model.trained_through,
            "train_rows": model.train_rows,
            "data_sha256": model.data_sha256,
            "created_utc": model.created_utc,
            "metrics": model.metrics,
            **(extra or {}),
        }
        _write_json(vdir / "manifest.json", manifest)
        return manifest

    def manifest(self, version: str) -> dict[str, Any]:
        return json.loads((self.versions / version / "manifest.json").read_text(encoding="utf-8"))

    def update_manifest(self, version: str, **fields: Any) -> dict[str, Any]:
        m = self.manifest(version)
        m.update(fields)
        _write_json(self.versions / version / "manifest.json", m)
        return m

    def load(self, version: str) -> tuple[NVDAModel, str]:
        """Load a version and verify its hash against the manifest."""
        path = self.versions / version / "model.joblib"
        blob = path.read_bytes()
        sha = sha256_bytes(blob)
        expected = self.manifest(version)["model_sha256"]
        if sha != expected:
            raise RuntimeError(f"hash mismatch for {version}: {sha} != {expected}")
        model = joblib.load(path)
        return model, sha

    # ---------------- production pointer ----------------
    def production(self) -> dict[str, Any] | None:
        if not self.pointer.exists():
            return None
        return json.loads(self.pointer.read_text(encoding="utf-8"))

    def promote(self, version: str, reason: str, evidence: dict[str, Any] | None = None) -> dict[str, Any]:
        man = self.manifest(version)
        cur = self.production()
        history = (cur or {}).get("history", [])
        entry = {"version": version, "sha256": man["model_sha256"], "promoted_utc": utcnow(),
                 "reason": reason, "previous": cur["version"] if cur else None, "evidence": evidence or {}}
        pointer = {**entry, "history": history + [entry]}
        _write_json(self.pointer, pointer)
        self.update_manifest(version, stage="production", promoted_utc=entry["promoted_utc"])
        return pointer

    def rollback(self, reason: str) -> dict[str, Any] | None:
        """Point production back to the previous version (if any)."""
        cur = self.production()
        if not cur or not cur.get("previous"):
            return None
        return self.promote(cur["previous"], reason=f"rollback: {reason}")

    def load_production(self) -> tuple[NVDAModel, str, dict[str, Any]] | None:
        """Load the production model; if it is missing/corrupt, fall back through
        history to the most recent loadable version."""
        cur = self.production()
        if not cur:
            return None
        tried = [cur["version"]] + [h["version"] for h in reversed(cur.get("history", []))]
        seen = set()
        for v in tried:
            if v in seen:
                continue
            seen.add(v)
            try:
                model, sha = self.load(v)
                return model, sha, self.manifest(v)
            except Exception:  # noqa: BLE001 - try the next fallback
                continue
        return None
