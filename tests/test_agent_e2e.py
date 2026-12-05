"""End-to-end: real agent <-> student mock of the instructor API over HTTP.

Covers prediction contract, one-decision-per-event idempotence (incl. restart),
malformed-data abstention, duplicate handling, drift -> automatic retrain, and
the required evidence files."""
import json
import socket
import threading
import time

import pytest
import uvicorn

from conftest import synth_bars
from mockmarket.server import MockMarket, create_app
from nvda.agent import Agent
from nvda.config import Settings
from nvda.data import records_from_frame

TOKEN = "test-token"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def world(tmp_path):
    df = synth_bars(900, seed=3)
    rows = records_from_frame(df)
    dev = tmp_path / "dev.csv"
    df.iloc[:700].to_csv(dev, index=False)  # development history ends at start_date
    mock = MockMarket(rows, start_date=rows[699]["date"], n_events=16, token=TOKEN, session_id="s-test",
                      scenario="faults,shift", shift_at=2, event_seconds=30, manual=True)
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(mock), host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)

    def settings():
        return Settings(roll_no="22I-0928", data_mode="replay", dataset_path=dev,
                        market_api_url=f"http://127.0.0.1:{port}", market_api_token=TOKEN, session_id="s-test",
                        poll_seconds=1, bars_limit=750, evidence_path=tmp_path / "evidence",
                        models_path=tmp_path / "models", mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    yield mock, settings, tmp_path
    server.should_exit = True


def boot(settings):
    a = Agent(settings())
    a._load_dev_history()
    a.ensure_model()
    return a


def drain_evidence(a, mock, timeout=10):
    t = threading.Thread(target=a._evidence_loop, daemon=True)
    t.start()
    end = time.time() + timeout
    while time.time() < end and a.store.outbox_pending_count():
        time.sleep(0.1)
    a.stop.set()


def test_full_replay_against_mock(world):
    mock, settings, tmp = world
    a = boot(settings)
    assert a.model is not None and a.ready()
    a.poll_once()                     # WAITING -> warm-up
    results = {}
    for _ in range(16):
        mock.advance()                # OPEN
        a.poll_once()
        a.poll_once()                 # repeated poll of the same event must not create a new decision
        s = mock.session()
        results[s["event_id"]] = a.store.get_decision("s-test", s["event_id"])
        mock.advance()                # CLOSED
        a.poll_once()
    mock.advance()                    # FINISHED
    a.poll_once()

    # exactly one accepted record per event, all accepted
    assert len(mock.predictions) == 16
    assert all(d["status"] == "ACCEPTED" and d["receipt"]["receipt_id"] for d in results.values())

    # contract of every submitted payload
    for d in results.values():
        p = d["payload"]
        assert p["roll_no"] == "22I-0928" and p["symbol"] == "NVDA" and p["schema_version"] == "1.0"
        if p["status"] == "PREDICTED":
            assert 0 <= p["probability_up"] <= 1
            assert p["direction"] == ("UP" if p["probability_up"] > 0.5 else "DOWN")
            assert p["trained_through"] <= p["as_of"]
            assert len(p["model_sha256"]) == 64 and len(p["data_sha256"]) == 64
        else:
            assert p["direction"] is None and p["probability_up"] is None
        assert isinstance(p["drift_detected"], bool)

    # event 3 has a null latest close -> INVALID_DATA abstention; event 4 (repaired) predicts
    assert results["evt-0003"]["payload"]["reason_code"] == "INVALID_DATA"
    assert results["evt-0004"]["payload"]["status"] == "PREDICTED"
    # event 5: conflicting duplicate of an earlier date is dropped, latest bar still valid
    assert results["evt-0005"]["payload"]["status"] == "PREDICTED"

    # drift from the volatility/volume shift triggered an automatic retrain
    events = [json.loads(l) for l in (tmp / "evidence" / "agent_events.jsonl").read_text().splitlines()]
    acts = [e["action"] for e in events]
    assert acts.count("DRIFT_CHECK") >= 16
    assert any(e["action"] == "DRIFT_CHECK" and e["outcome"] == "DETECTED" for e in events)
    assert "RETRAIN_REQUESTED" in acts
    # the retrain request references the exact DRIFT_CHECK evidence record and carries data version + label cutoff
    req = next(e for e in events if e["action"] == "RETRAIN_REQUESTED")
    drift_ids = {e["evidence_id"] for e in events if e["action"] == "DRIFT_CHECK" and e["outcome"] == "DETECTED"}
    assert req["details"]["trigger"]["evidence_id"] in drift_ids
    assert req["details"]["data_version"] and req["details"]["label_cutoff"] and req["details"]["data_sha256"]
    if a.retrain_thread:
        a.retrain_thread.join(timeout=60)
    acts = [json.loads(l)["action"] for l in (tmp / "evidence" / "agent_events.jsonl").read_text().splitlines()]
    assert "QUALITY_CHECK" in acts and ({"PROMOTE", "REJECT"} & set(acts))

    # required evidence files and fields
    pred_lines = [json.loads(l) for l in (tmp / "evidence" / "predictions.jsonl").read_text().splitlines()]
    assert {"timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload", "http_status",
            "receipt", "error"} <= set(pred_lines[0])
    assert "test-token" not in (tmp / "evidence" / "predictions.jsonl").read_text()

    # matured labels were settled
    assert len(a.store.matured("s-test")) >= 6

    # central evidence delivered with receipts
    drain_evidence(a, mock)
    assert "DRIFT_CHECK" in set(v["payload"]["action"] for v in mock.evidence.values())
    rec = [json.loads(l) for l in (tmp / "evidence" / "agent_receipts.jsonl").read_text().splitlines()]
    assert rec and {"payload", "http_status", "receipt", "timestamp_utc", "error"} <= set(rec[0])


def test_restart_does_not_change_accepted_decision(world):
    mock, settings, tmp = world
    a = boot(settings)
    a.poll_once()
    mock.advance()
    a.poll_once()
    eid = mock.session()["event_id"]
    first = a.store.get_decision("s-test", eid)
    assert first["status"] == "ACCEPTED"

    b = boot(settings)                # simulated restart, same evidence volume
    b.poll_once()
    second = b.store.get_decision("s-test", eid)
    assert second["payload"] == first["payload"] and second["receipt"] == first["receipt"]
    assert len(mock.predictions) == 1


def test_new_session_warms_up_despite_earlier_session_on_same_volume(world):
    """Regression: warm-up/cooldown state is per session. A rehearsal session stored on the same
    persistent volume must not make the graded session skip its warm-up (found in replay #2)."""
    mock, settings, tmp = world
    a = boot(settings)
    for k in ("warmup_done", "event_seq", "last_retrain_seq"):
        a.store.put(f"mock-old:{k}", True if k == "warmup_done" else 99)
    a.store.put("warmup_done", True)  # legacy global flag from the old layout is ignored too
    assert mock.session()["phase"] == "WAITING"
    a.poll_once()
    assert a.store.get("s-test:warmup_done") is True
    events = [json.loads(l) for l in (tmp / "evidence" / "agent_events.jsonl").read_text().splitlines()]
    assert any(e["action"] == "FETCH" and e["outcome"] == "WARMUP" for e in events)
    mock.advance()
    a.poll_once()
    assert a.store.get("s-test:event_seq") == 1           # cooldown counter starts fresh per session


def test_pending_payload_is_resent_identically_after_transient_failure(world):
    mock, settings, tmp = world
    a = boot(settings)
    a.poll_once()
    mock.advance()
    mock.scenario.add("flaky")
    mock.rng.seed(1)
    a.poll_once()
    mock.scenario.discard("flaky")
    a.poll_once()
    eid = mock.session()["event_id"]
    d = a.store.get_decision("s-test", eid)
    assert d["status"] == "ACCEPTED"
    sent = [json.loads(l) for l in (tmp / "evidence" / "predictions.jsonl").read_text().splitlines()]
    assert len({json.dumps(s["payload"], sort_keys=True) for s in sent if s["event_id"] == eid}) == 1


def test_conflicting_resubmission_is_rejected_by_contract(world):
    mock, settings, tmp = world
    a = boot(settings)
    a.poll_once()
    mock.advance()
    a.poll_once()
    eid = mock.session()["event_id"]
    p = dict(a.store.get_decision("s-test", eid)["payload"])
    status, body, _ = a.client.post_prediction(p)
    assert status == 200  # identical retry returns original receipt
    p["probability_up"] = 0.99 if p.get("probability_up") != 0.99 else 0.98
    p["direction"] = "UP"
    p["status"], p["reason_code"] = "PREDICTED", "OK"
    status, body, _ = a.client.post_prediction(p)
    assert status == 409


def test_replay_requires_credentials(monkeypatch):
    from nvda.config import ConfigError, load_settings
    monkeypatch.setenv("DATA_MODE", "replay")
    for k in ("MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ROLL_NO", "22I-0928")
    with pytest.raises(ConfigError):
        load_settings()


def test_mode_auto_detection(monkeypatch):
    """DATA_MODE unset: full instructor connection details imply replay; otherwise offline.
    An explicit DATA_MODE=offline always wins (never contacts the instructor API)."""
    from nvda.config import load_settings
    monkeypatch.delenv("DATA_MODE", raising=False)
    monkeypatch.setenv("ROLL_NO", "22I-0928")
    for k in ("MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID"):
        monkeypatch.delenv(k, raising=False)
    assert load_settings().data_mode == "offline"
    monkeypatch.setenv("MARKET_API_URL", "https://example.invalid")
    assert load_settings().data_mode == "offline"            # partial credentials stay offline
    monkeypatch.setenv("MARKET_API_TOKEN", "t")
    monkeypatch.setenv("SESSION_ID", "s")
    assert load_settings().data_mode == "replay"
    monkeypatch.setenv("DATA_MODE", "offline")
    assert load_settings().data_mode == "offline"


def test_offline_mode_never_builds_a_client(tmp_path, monkeypatch):
    from nvda.config import load_settings
    monkeypatch.setenv("DATA_MODE", "offline")
    monkeypatch.setenv("EVIDENCE_PATH", str(tmp_path / "e"))
    monkeypatch.setenv("MODELS_PATH", str(tmp_path / "m"))
    monkeypatch.setenv("MARKET_API_URL", "http://should-not-be-called")
    a = Agent(load_settings())
    assert a.client is None and a.tracer.central is None


def test_web_connect_switches_offline_service_to_replay(world, monkeypatch):
    """The browser connect form (POST /connect) turns a running offline service into a replay
    listener after an authenticated session check; access code required; token never traced."""
    from fastapi.testclient import TestClient
    from nvda.api import create_app
    import dataclasses

    mock, settings, tmp = world
    monkeypatch.setenv("ALLOW_PRIVATE_MARKET_URL", "1")
    offline = dataclasses.replace(settings(), data_mode="offline", market_api_url="", market_api_token="",
                                  session_id="")
    a = Agent(offline)
    a._main()                                    # offline start-up: model + offline forecast
    assert a.client is None and a.last_payload["session_id"] is None
    c = TestClient(create_app(a, access_code="letmein"))
    url = settings().market_api_url
    good = {"market_api_url": url, "market_api_token": TOKEN, "session_id": "s-test", "access_code": "letmein"}

    assert c.post("/connect", json={**good, "access_code": "nope"}).status_code == 403
    assert c.post("/connect", json={**good, "market_api_token": "wrong"}).status_code == 400
    assert c.post("/connect", json={**good, "session_id": "other"}).status_code == 400
    assert c.post("/connect", json={**good, "market_api_url": url + "/v1"}).status_code == 400
    assert not a.s.replay and a.client is None   # failed attempts change nothing

    r = c.post("/connect", json=good)
    assert r.status_code == 200 and r.json()["status"] == "CONNECTED"
    assert a.s.replay and a.s.session_id == "s-test" and a.tracer.central is not None
    assert c.get("/info").json()["mode"] == "replay"
    gen = a._gen
    again = c.post("/connect", json=good)                             # same connection again: idempotent
    assert again.status_code == 200 and a._gen == gen
    mock.advance()
    for _ in range(50):                                               # listener thread submits by itself
        if mock.predictions:
            break
        time.sleep(0.1)
    a.stop.set()
    assert mock.predictions
    assert TOKEN not in (tmp / "evidence" / "agent_events.jsonl").read_text()
    assert (tmp / "evidence" / "runtime_connection.json").exists()
    assert "text/html" in c.get("/", headers={"accept": "text/html"}).headers["content-type"]


def test_connect_guards(monkeypatch, tmp_path):
    from nvda.connect import AccessGuard, ConnectError, validate_connection
    monkeypatch.delenv("ALLOW_PRIVATE_MARKET_URL", raising=False)
    for bad in ("http://127.0.0.1:9000", "http://169.254.169.254", "http://10.0.0.5", "ftp://x.example"):
        with pytest.raises(ConnectError):
            validate_connection(bad, "t", "s")
    assert not AccessGuard("").check("anything")[0]                    # disabled without a code
    assert AccessGuard("", open_access=True).check(None)[0]            # open access: URL-only connect
    assert not AccessGuard("abc", open_access=True).check("x")[0]       # a configured code always wins
    assert validate_connection("https://example.com", "", "")[0] == "https://example.com"  # only URL needed
    g = AccessGuard("abc", max_failures=3)
    assert [g.check("x")[0] for _ in range(3)] == [False] * 3
    assert g.check("abc") == (False, "too many failed attempts; try again later")


def test_url_only_connect_discovers_session_and_can_be_replaced(world, monkeypatch):
    """Open-access deployment: the instructor gives only the base URL. The session ID comes from
    GET /v1/session; a token-protected server gets a clear 'needs a token' answer; a later connect
    replaces the current one (nobody can hold the slot) and the old listener retires."""
    from fastapi.testclient import TestClient
    from nvda.api import create_app
    from nvda.client import MarketClient
    import dataclasses

    mock, settings, tmp = world
    monkeypatch.setenv("ALLOW_PRIVATE_MARKET_URL", "1")
    a = Agent(dataclasses.replace(settings(), data_mode="offline", market_api_url="", market_api_token="", session_id=""))
    a._main()
    c = TestClient(create_app(a, access_code="", open_access=True))
    info = c.get("/info").json()
    assert info["connect_enabled"] and not info["access_code_required"]
    url = settings().market_api_url

    assert "Authorization" not in MarketClient(url, "").s.headers           # no token -> no header
    r = c.post("/connect", json={"market_api_url": url})                     # URL only, server wants a token
    assert r.status_code == 400 and "requires a bearer token" in r.json()["message"]
    assert not a.s.replay

    r = c.post("/connect", json={"market_api_url": url, "market_api_token": TOKEN})   # no session ID given
    assert r.status_code == 200 and r.json()["session_id"] == "s-test" and a.s.session_id == "s-test"
    first = a._gen
    r = c.post("/connect", json={"market_api_url": url + "/", "market_api_token": TOKEN, "session_id": "s-test"})
    assert r.status_code == 200 and a._gen == first                         # same target: idempotent
    a.s = dataclasses.replace(a.s, market_api_token="stale")                 # force a 'different' connection
    r = c.post("/connect", json={"market_api_url": url, "market_api_token": TOKEN})
    assert r.status_code == 200 and a._gen == first + 1                     # replaced, old listener retires
    mock.advance()
    for _ in range(50):
        if mock.predictions:
            break
        time.sleep(0.1)
    a.stop.set()
    assert mock.predictions
    assert TOKEN not in (tmp / "evidence" / "agent_events.jsonl").read_text()
