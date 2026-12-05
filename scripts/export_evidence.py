"""Export lifecycle evidence (run inside the app container: `make export-evidence`).

Writes to $EVIDENCE_PATH/exports/:
  mlflow_runs.json        every MLflow run: params, metrics, tags, artifacts
  models/production.json  production pointer with promotion history
  models/<v>.manifest.json every registered version (promoted and rejected)
  model_manifest.json     copy of the serving-model manifest
Then on the host: docker compose cp app:/evidence/. ./evidence/runtime/
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path


def main() -> int:
    ev = Path(os.environ.get("EVIDENCE_PATH", "/evidence"))
    models = Path(os.environ.get("MODELS_PATH", "/models"))
    uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:////mlruns/mlflow.db")
    out = ev / "exports"
    (out / "models").mkdir(parents=True, exist_ok=True)

    runs = []
    try:
        import mlflow

        mlflow.set_tracking_uri(uri)
        client = mlflow.MlflowClient()
        exp = client.get_experiment_by_name("nvda-direction")
        if exp:
            for r in client.search_runs([exp.experiment_id], order_by=["attributes.start_time ASC"]):
                runs.append({"run_id": r.info.run_id, "run_name": r.info.run_name, "status": r.info.status,
                             "start_time": r.info.start_time, "params": r.data.params,
                             "metrics": r.data.metrics, "tags": {k: v for k, v in r.data.tags.items()
                                                                 if not k.startswith("mlflow.source")},
                             "artifacts": [a.path for a in client.list_artifacts(r.info.run_id)]})
    except Exception as e:  # noqa: BLE001
        runs = [{"error": f"{type(e).__name__}: {e}"}]
    (out / "mlflow_runs.json").write_text(json.dumps(runs, indent=2, default=str) + "\n", encoding="utf-8")

    if (models / "production.json").exists():
        shutil.copy(models / "production.json", out / "models" / "production.json")
    for m in sorted((models / "versions").glob("*/manifest.json")):
        shutil.copy(m, out / "models" / f"{m.parent.name}.manifest.json")
    print(json.dumps({"mlflow_runs": len(runs), "exports": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
