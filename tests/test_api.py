"""Student-hosted endpoint contract (offline mode)."""
from fastapi.testclient import TestClient

from conftest import synth_bars
from nvda.agent import Agent
from nvda.api import create_app
from nvda.config import Settings


def make_agent(tmp_path, with_data=True):
    csv = tmp_path / "nvda.csv"
    if with_data:
        synth_bars(500).to_csv(csv, index=False)
    s = Settings(roll_no="22I-0928", data_mode="offline", dataset_path=csv, market_api_url="",
                 market_api_token="", session_id="", poll_seconds=5, bars_limit=750,
                 evidence_path=tmp_path / "ev", models_path=tmp_path / "models",
                 mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    return Agent(s)


def test_endpoints_before_and_after_model(tmp_path):
    a = make_agent(tmp_path)
    c = TestClient(create_app(a))
    assert c.get("/health").json() == {"status": "ok", "roll_no": "22I-0928"}
    r = c.get("/ready")
    assert r.status_code == 503 and r.json() == {"ready": False, "model_version": None}
    assert c.get("/prediction/latest").status_code == 404
    st = c.get("/agent/status").json()
    for k in ("roll_no", "last_event_id", "state", "last_action", "model_version", "drift_detected", "last_receipt_id"):
        assert k in st

    a._main()  # offline start-up: trains (no model yet) and stays offline
    r = c.get("/ready")
    assert r.status_code == 200 and r.json()["ready"] and r.json()["model_version"] == "nvda-v1"
    assert c.get("/agent/status").json()["state"] == "OFFLINE_READY"

    # offline inference on the latest dataset bar is visible but never submitted
    p = c.get("/prediction/latest").json()
    assert p["status"] == "PREDICTED" and 0 <= p["probability_up"] <= 1
    assert p["direction"] == ("UP" if p["probability_up"] > 0.5 else "DOWN")
    assert p["as_of"] == synth_bars(500)["date"].iloc[-1] and p["target_date"] is None
    assert p["trained_through"] <= p["as_of"] and len(p["model_sha256"]) == 64
    assert a.client is None
    assert "/prediction/latest" in c.get("/").json()["endpoints"]


def test_metrics_exposes_required_names(tmp_path):
    c = TestClient(create_app(make_agent(tmp_path, with_data=False)))
    body = c.get("/metrics").text
    for name in ("nvda_predictions_total", "nvda_data_validation_failures_total", "nvda_drift_detected",
                 "nvda_model_retrains_total", "nvda_prediction_latency_seconds", "nvda_submission_failures_total"):
        assert name in body
    assert 'nvda_predictions_total{status="PREDICTED"}' in body
    assert 'nvda_model_retrains_total{outcome="rejected"}' in body
