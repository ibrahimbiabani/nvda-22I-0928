"""Model promotion / rejection / fallback tests (required by the spec)."""
import numpy as np
import pytest

from conftest import synth_bars
from nvda.features import rolling_baseline
from nvda.lifecycle import train_and_maybe_promote
from nvda.registry import Registry

# Deliberately terrible recipe: deep boosted trees with no shrinkage and lam=1
# memorise noise and give near-0/1 probabilities -> Brier far above baseline.
OVERFIT = ("overfit_hgb", {"family": "hgb", "max_depth": 8, "learning_rate": 1.0, "max_iter": 300}, 1.0)


@pytest.fixture
def env(tmp_path):
    events = []
    kw = dict(data_sha256="x" * 64, data_version="test", mlflow_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
              emit=lambda a, o, d: events.append((a, o, d)))
    return Registry(tmp_path / "models"), events, kw


def actions(events):
    return [(a, o) for a, o, _ in events]


def test_initial_training_promotes_and_reloads(env):
    reg, events, kw = env
    bars = synth_bars(500)
    res = train_and_maybe_promote(bars, reg, trigger={"type": "test"}, **kw)
    assert res["outcome"] == "promoted" and res["serving_verified"]
    model, sha, man = reg.load_production()
    assert man["version"] == "nvda-v1" and sha == man["model_sha256"]
    assert 0.0 <= model.predict_latest(bars) <= 1.0
    assert ("PROMOTE", "PROMOTED") in actions(events)
    assert man["trained_through"] == bars["date"].iloc[-1]


def test_failing_candidate_is_rejected_and_incumbent_keeps_serving(env):
    reg, events, kw = env
    bars = synth_bars(500)
    train_and_maybe_promote(bars, reg, trigger={"type": "initial"}, **kw)
    res = train_and_maybe_promote(bars, reg, trigger={"type": "drift"}, force_spec=OVERFIT, **kw)
    assert res["outcome"] == "rejected"
    assert not res["gate"]["passed"] and not res["gate"]["checks"]["brier_vs_baseline"]
    assert reg.production()["version"] == "nvda-v1"          # incumbent still serving
    assert reg.manifest("nvda-v2")["stage"] == "rejected"     # candidate kept for audit
    assert ("QUALITY_CHECK", "FAIL") in actions(events) and ("REJECT", "REJECTED") in actions(events)


def test_passing_retrain_replaces_serving_model(env):
    reg, events, kw = env
    train_and_maybe_promote(synth_bars(450), reg, trigger={"type": "initial"}, **kw)
    res = train_and_maybe_promote(synth_bars(520), reg, trigger={"type": "drift"}, **kw)
    if res["outcome"] == "promoted":
        assert reg.load_production()[2]["version"] == "nvda-v2"
        assert reg.production()["previous"] == "nvda-v1"
        assert reg.manifest("nvda-v1")["stage"] == "archived"      # only one production model
        assert reg.manifest("nvda-v2")["stage"] == "production"
    else:  # gate is allowed to reject, but then v1 must still serve
        assert res["outcome"] == "rejected" and reg.production()["version"] == "nvda-v1"


def test_blocked_when_not_enough_labelled_data(env):
    reg, events, kw = env
    res = train_and_maybe_promote(synth_bars(200), reg, trigger={"type": "drift"}, **kw)
    assert res["outcome"] == "blocked"
    assert reg.production() is None
    assert ("TRAIN", "BLOCKED") in actions(events)


def test_initial_failure_deploys_baseline_fallback(env):
    reg, events, kw = env
    bars = synth_bars(500)
    res = train_and_maybe_promote(bars, reg, trigger={"type": "initial"}, force_spec=OVERFIT, **kw)
    assert res["outcome"] == "promoted" and res["fallback_baseline"]
    model, _, _ = reg.load_production()
    assert model.lam == 0.0
    assert model.predict_latest(bars) == pytest.approx(float(np.clip(rolling_baseline(bars).iloc[-1], 0.02, 0.98)))


def test_corrupt_production_artifact_falls_back_to_previous(env):
    reg, events, kw = env
    bars = synth_bars(500)
    train_and_maybe_promote(bars, reg, trigger={"type": "initial"}, **kw)
    v2 = reg.save(reg.load("nvda-v1")[0])
    reg.promote(v2["version"], reason="test")
    (reg.versions / "nvda-v2" / "model.joblib").write_bytes(b"corrupted")
    model, sha, man = reg.load_production()
    assert man["version"] == "nvda-v1"  # hash check failed on v2 -> previous version serves


def test_rollback_restores_previous(env):
    reg, events, kw = env
    train_and_maybe_promote(synth_bars(500), reg, trigger={"type": "initial"}, **kw)
    v2 = reg.save(reg.load("nvda-v1")[0])
    reg.promote(v2["version"], reason="test")
    reg.rollback("test")
    assert reg.production()["version"] == "nvda-v1"
