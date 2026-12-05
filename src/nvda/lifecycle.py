"""Training -> quality gate -> promote/reject, with MLflow lineage.

Used by both ``make train`` (initial/offline training) and the agent's automatic
retraining. Every step reports through ``emit(action, outcome, details)`` so the
agent can persist traces; the function never raises for an expected failure.
"""
from __future__ import annotations

import json
import logging
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import policy
from .features import rolling_baseline, training_frame
from .model import NVDAModel, fit_final, metrics, select_model
from .registry import Registry, utcnow

log = logging.getLogger(__name__)
Emit = Callable[[str, str, dict], None]


def _noop(action: str, outcome: str, details: dict) -> None:
    log.info("%s %s %s", action, outcome, details)


# --------------------------------------------------------------------------- #
# MLflow (best effort: tracking problems must not stop the service)
# --------------------------------------------------------------------------- #
def log_mlflow(uri: str, run_name: str, params: dict, metrics_: dict, tags: dict,
               artifacts: dict[str, bytes | str], attempts: int = 4) -> tuple[str | None, str | None]:
    """Retry with backoff: the MLflow UI server may be migrating the same SQLite DB
    at start-up (observed: 'duplicate column name' during concurrent migration)."""
    err = None
    for i in range(attempts):
        run_id, err = _log_mlflow_once(uri, run_name, params, metrics_, tags, artifacts)
        if run_id:
            return run_id, None
        time.sleep(2 ** i)
    return None, err


def _log_mlflow_once(uri: str, run_name: str, params: dict, metrics_: dict, tags: dict,
                     artifacts: dict[str, bytes | str]) -> tuple[str | None, str | None]:
    try:
        import mlflow

        mlflow.set_tracking_uri(uri)
        _ensure_experiment(mlflow, uri)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics_.items() if v is not None and np.isfinite(v)})
            mlflow.set_tags({k: str(v) for k, v in tags.items()})
            with tempfile.TemporaryDirectory() as td:
                for name, content in artifacts.items():
                    p = Path(td) / name
                    if isinstance(content, bytes):
                        p.write_bytes(content)
                    else:
                        p.write_text(content, encoding="utf-8")
                    mlflow.log_artifact(str(p))
            return run.info.run_id, None
    except Exception as e:  # noqa: BLE001
        log.warning("mlflow logging failed: %s", e)
        return None, f"{type(e).__name__}: {e}"


EXPERIMENT = "nvda-direction"


def artifact_root(uri: str) -> str | None:
    """For sqlite backends keep artifacts next to the DB (same persistent volume)."""
    if uri.startswith("sqlite:///"):
        db = Path(uri[len("sqlite:///"):])
        return (db.parent / "artifacts").resolve().as_uri()
    return None


def _ensure_experiment(mlflow, uri: str) -> None:
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=artifact_root(uri))
    mlflow.set_experiment(EXPERIMENT)


def set_mlflow_tag(uri: str, run_id: str | None, key: str, value: str) -> None:
    if not run_id:
        return
    try:
        import mlflow

        mlflow.set_tracking_uri(uri)
        mlflow.MlflowClient().set_tag(run_id, key, value)
    except Exception as e:  # noqa: BLE001
        log.warning("mlflow tag failed: %s", e)


# --------------------------------------------------------------------------- #
# Quality gate
# --------------------------------------------------------------------------- #
def gate_evaluate(clean: pd.DataFrame, spec: dict, lam: float, candidate: str,
                  incumbent: NVDAModel | None) -> dict[str, Any]:
    """Fit the candidate recipe on data whose labels all precede the gate hold-out,
    then score candidate, incumbent and causal baseline on the same recent rows."""
    tf = training_frame(clean)
    hold = tf.tail(policy.GATE_HOLDOUT_ROWS)
    first_hold = hold["date"].iloc[0]
    # rows dated <= first_hold give labels dated <= first_hold, i.e. strictly before hold labels
    eval_model = fit_final(clean[clean["date"] <= first_hold], spec, lam, candidate, None)
    y = hold["y"].to_numpy().astype(int)

    p_c = eval_model.predict_frame(clean)
    date_idx = pd.Series(clean.index, index=clean["date"])
    hold_idx = date_idx.loc[hold["date"]].to_numpy()
    p_cand = p_c.reindex(hold_idx).to_numpy()
    p_base = rolling_baseline(clean).reindex(hold_idx).to_numpy()
    out: dict[str, Any] = {
        "holdout_rows": int(len(hold)),
        "holdout_first": str(first_hold), "holdout_last": str(hold["date"].iloc[-1]),
        "candidate_fit_through": eval_model.trained_through,
        "baseline": metrics(y, p_base),
    }
    finite = bool(np.isfinite(p_cand).all() and (p_cand >= policy.GATE_PROB_RANGE[0]).all()
                  and (p_cand <= policy.GATE_PROB_RANGE[1]).all())
    out["candidate"] = metrics(y, np.nan_to_num(p_cand, nan=0.5)) if len(y) else {}
    checks = {
        "probabilities_valid": finite,
        "brier_vs_baseline": out["candidate"]["brier"] <= policy.GATE_MAX_BRIER_VS_BASELINE * out["baseline"]["brier"],
    }
    if incumbent is not None:
        p_i = incumbent.predict_frame(clean).reindex(hold_idx).to_numpy()
        out["incumbent"] = metrics(y, np.nan_to_num(p_i, nan=0.5))
        out["incumbent_version"] = incumbent.version
        checks["brier_vs_incumbent"] = (
            out["candidate"]["brier"] <= out["incumbent"]["brier"] + policy.GATE_MAX_BRIER_VS_INCUMBENT
        )
    out["checks"] = checks
    out["criteria"] = {
        "max_brier_vs_baseline_ratio": policy.GATE_MAX_BRIER_VS_BASELINE,
        "max_brier_vs_incumbent_margin": policy.GATE_MAX_BRIER_VS_INCUMBENT,
        "holdout_rows": policy.GATE_HOLDOUT_ROWS,
    }
    out["passed"] = all(checks.values())
    return out


# --------------------------------------------------------------------------- #
# Full lifecycle
# --------------------------------------------------------------------------- #
def train_and_maybe_promote(
    clean: pd.DataFrame,
    registry: Registry,
    *,
    trigger: dict[str, Any],
    data_sha256: str | None,
    data_version: str | None,
    mlflow_uri: str,
    emit: Emit = _noop,
    force_spec: tuple[str, dict, float] | None = None,
) -> dict[str, Any]:
    """Returns {"outcome": promoted|rejected|blocked|failed, ...}. ``force_spec``
    (name, spec, lam) skips selection; used by tests to force a bad candidate."""
    t0 = time.time()
    tf = training_frame(clean)
    label_cutoff = str(tf["label_date"].iloc[-1]) if len(tf) else None
    base_details = {"trigger": trigger, "data_sha256": data_sha256, "data_version": data_version,
                    "label_cutoff": label_cutoff, "labeled_rows": int(len(tf))}

    if len(tf) < policy.RETRAIN_MIN_LABELED_ROWS:
        emit("TRAIN", "BLOCKED", {**base_details, "reason": "insufficient safe labelled data",
                                  "required": policy.RETRAIN_MIN_LABELED_ROWS})
        return {"outcome": "blocked", **base_details}

    prod = registry.load_production()
    incumbent, inc_sha, inc_man = (prod if prod else (None, None, None))
    try:
        if force_spec:
            name, spec, lam = force_spec
            selection = {"selected": name, "selected_lambda": lam, "forced": True}
        else:
            selection = select_model(clean)
            name = selection["selected"]
            spec = selection["candidates"][name]["spec"]
            lam = selection["selected_lambda"]
        gate = gate_evaluate(clean, spec, lam, name, incumbent)
        final = fit_final(clean, spec, lam, name, data_sha256)
    except Exception as e:  # noqa: BLE001
        emit("TRAIN", "FAILED", {**base_details, "error": f"{type(e).__name__}: {e}"})
        return {"outcome": "failed", "error": str(e), **base_details}

    fallback = False
    if not gate["passed"] and incumbent is None:
        # No serving model exists: deploy the shrinkage-to-baseline fallback (lam=0),
        # which reproduces the causal baseline exactly and so cannot be worse than it.
        final.lam = 0.0
        fallback = True

    final.metrics = {"gate": gate, "selection_summary": _selection_summary(selection)}
    emit("TRAIN", "COMPLETED", {**base_details, "candidate": name, "lambda": lam,
                                "selection": _selection_summary(selection),
                                "train_seconds": round(time.time() - t0, 2)})
    emit("QUALITY_CHECK", "PASS" if gate["passed"] else "FAIL",
         {"gate": gate, "incumbent_version": incumbent.version if incumbent else None,
          "fallback_baseline": fallback})

    manifest = registry.save(final, extra={
        "trigger": trigger, "data_version": data_version, "gate": gate,
        "stage": "candidate", "fallback_baseline": fallback,
    })
    run_id, mlflow_error = log_mlflow(
        mlflow_uri, manifest["version"],
        params={"candidate": name, "lambda": final.lam, "spec": spec, "train_rows": final.train_rows,
                "trained_through": final.trained_through, "data_sha256": data_sha256,
                "data_version": data_version, "trigger": trigger.get("type", "unknown")},
        metrics_=_flat_metrics(gate, selection),
        tags={"model_version": manifest["version"], "model_sha256": manifest["model_sha256"],
              "gate_passed": gate["passed"], "stage": "candidate"},
        artifacts={"model.joblib": (registry.versions / manifest["version"] / "model.joblib").read_bytes(),
                   "manifest.json": json.dumps(manifest, indent=2, default=str),
                   "selection.json": json.dumps(selection, indent=2, default=str)},
    )
    registry.update_manifest(manifest["version"], mlflow_run_id=run_id, mlflow_error=mlflow_error)

    result = {**base_details, "version": manifest["version"], "model_sha256": manifest["model_sha256"],
              "gate": gate, "mlflow_run_id": run_id, "fallback_baseline": fallback}
    if gate["passed"] or fallback:
        reason = "quality gate passed" if gate["passed"] else "initial model: gate failed, baseline fallback"
        previous = (registry.production() or {}).get("version")
        pointer = registry.promote(manifest["version"], reason=reason, evidence={"trigger": trigger})
        if previous and previous != manifest["version"]:
            # exactly one MLflow run carries stage=production: the superseded model is archived
            try:
                prev_run = registry.manifest(previous).get("mlflow_run_id")
                registry.update_manifest(previous, stage="archived", superseded_by=manifest["version"])
                set_mlflow_tag(mlflow_uri, prev_run, "stage", "archived")
            except Exception as e:  # noqa: BLE001 - lineage tagging must never block a promotion
                log.warning("could not archive previous model %s: %s", previous, e)
        loaded = registry.load_production()
        serving_ok = bool(loaded and loaded[2]["version"] == manifest["version"])
        set_mlflow_tag(mlflow_uri, run_id, "stage", "production")
        emit("PROMOTE", "PROMOTED", {
            "old_version": incumbent.version if incumbent else None, "old_sha256": inc_sha,
            "new_version": manifest["version"], "new_sha256": manifest["model_sha256"],
            "reason": reason, "serving_verified": serving_ok, "mlflow_run_id": run_id,
            "promoted_utc": pointer["promoted_utc"]})
        return {**result, "outcome": "promoted", "serving_verified": serving_ok}

    registry.update_manifest(manifest["version"], stage="rejected", rejected_utc=utcnow())
    set_mlflow_tag(mlflow_uri, run_id, "stage", "rejected")
    emit("REJECT", "REJECTED", {"candidate_version": manifest["version"], "candidate_sha256": manifest["model_sha256"],
                                "serving_version": incumbent.version if incumbent else None,
                                "failed_checks": [k for k, v in gate["checks"].items() if not v],
                                "mlflow_run_id": run_id})
    return {**result, "outcome": "rejected", "serving_version": incumbent.version if incumbent else None}


def _selection_summary(selection: dict) -> dict:
    if selection.get("forced"):
        return {"selected": selection["selected"], "lambda": selection["selected_lambda"], "forced": True}
    return {
        "selected": selection["selected"], "lambda": selection["selected_lambda"],
        "walk_forward_brier": {k: round(v["wf_metrics"]["brier"], 5) for k, v in selection["candidates"].items()},
        "baseline_walk_forward_brier": round(selection["baseline_walk_forward"]["brier"], 5),
        "holdout": selection["holdout"],
    }


def _flat_metrics(gate: dict, selection: dict) -> dict[str, float]:
    m = {}
    for who in ("candidate", "baseline", "incumbent"):
        for k, v in (gate.get(who) or {}).items():
            if isinstance(v, (int, float)):
                m[f"gate_{who}_{k}"] = v
    if not selection.get("forced"):
        for who in ("model", "baseline"):
            for k, v in selection["holdout"][who].items():
                if isinstance(v, (int, float)):
                    m[f"holdout_{who}_{k}"] = v
        m["wf_baseline_brier"] = selection["baseline_walk_forward"]["brier"]
        for name, c in selection["candidates"].items():
            m[f"wf_{name}_brier"] = c["wf_metrics"]["brier"]
    return m
