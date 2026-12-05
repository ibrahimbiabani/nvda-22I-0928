"""Offline/initial training entry point (``make train``).

Trains on the validated dataset at DATASET_PATH (or ``--data``), runs model
selection + quality gate, registers and (if it passes) promotes the model, logs
the run to MLflow and writes ``<EVIDENCE_PATH>/model_manifest.json``.
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
from pathlib import Path

from .config import load_settings
from .data import file_sha256, load_csv_records, snapshot_sha256, validate_bars
from .lifecycle import train_and_maybe_promote
from .registry import Registry
from .tracing import Tracer

log = logging.getLogger("nvda.train")


def dvc_data_version(path: Path) -> str | None:
    """md5 of the dataset as recorded in dvc.lock (identifies the DVC snapshot)."""
    lock = Path("dvc.lock")
    if not lock.exists():
        return None
    try:
        import yaml

        doc = yaml.safe_load(lock.read_text(encoding="utf-8"))
        for stage in doc.get("stages", {}).values():
            for out in stage.get("outs", []):
                if Path(out["path"]).name == path.name:
                    return f"dvc-md5:{out['md5']}"
    except Exception:  # noqa: BLE001
        return None
    return None


def git_rev() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return None


def write_model_manifest(evidence: Path, registry: Registry) -> dict | None:
    prod = registry.production()
    if not prod:
        return None
    man = registry.manifest(prod["version"])
    gate = man.get("gate", {})
    out = {
        "model_version": man["version"],
        "model_path": man["model_path"],
        "model_sha256": man["model_sha256"],
        "trained_through": man["trained_through"],
        "train_rows": man["train_rows"],
        "dataset_sha256": man["data_sha256"],
        "data_version": man.get("data_version"),
        "mlflow_run_id": man.get("mlflow_run_id"),
        "candidate": man["candidate"],
        "lambda": man["lambda"],
        "validation_metrics": {
            "gate_holdout": {k: gate.get(k) for k in ("holdout_first", "holdout_last", "candidate", "baseline", "incumbent")},
            "selection": (man.get("metrics") or {}).get("selection_summary"),
        },
        "promotion": {k: prod.get(k) for k in ("promoted_utc", "reason", "previous")},
        "promotion_history": prod.get("history", []),
    }
    evidence.mkdir(parents=True, exist_ok=True)
    with open(evidence / "model_manifest.json", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(out, indent=2, default=str) + "\n")
    return out


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    s = load_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(s.dataset_path))
    ap.add_argument("--trigger", default="manual_initial_training")
    args = ap.parse_args()

    data = Path(args.data)
    records = load_csv_records(data)
    report = validate_bars(records)
    if report.issues:
        log.warning("validation issues (rows excluded): %s", report.summary()["issue_counts"])
    tracer = Tracer(s.evidence_path, s.roll_no, session_id=s.session_id or None, central=None)
    registry = Registry(s.models_path)
    result = train_and_maybe_promote(
        report.clean, registry,
        trigger={"type": args.trigger, "dataset": data.name, "file_sha256": file_sha256(data), "git_rev": git_rev()},
        data_sha256=snapshot_sha256(records),
        data_version=dvc_data_version(data),
        mlflow_uri=s.mlflow_tracking_uri,
        emit=lambda a, o, d: tracer.event(None, a, o, d, model_version=None),
    )
    manifest = write_model_manifest(s.evidence_path, registry)
    print(json.dumps({"outcome": result["outcome"], "version": result.get("version"),
                      "gate_passed": (result.get("gate") or {}).get("passed"),
                      "production": manifest and manifest["model_version"]}, indent=2))
    return 0 if result["outcome"] in ("promoted", "rejected") else 1


if __name__ == "__main__":
    raise SystemExit(main())
