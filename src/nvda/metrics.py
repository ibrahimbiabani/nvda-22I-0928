"""Prometheus metrics (required names first, then student-chosen extras)."""
from prometheus_client import Counter, Gauge, Histogram, Info

PREDICTIONS = Counter("nvda_predictions_total", "Accepted prediction records", ["status"])
VALIDATION_FAILURES = Counter("nvda_data_validation_failures_total",
                              "Processed snapshots that contained at least one invalid bar")
DRIFT = Gauge("nvda_drift_detected", "1 if data or performance drift is currently detected")
RETRAINS = Counter("nvda_model_retrains_total", "Retraining outcomes", ["outcome"])
LATENCY = Histogram("nvda_prediction_latency_seconds", "Event processing duration (excluding polling)",
                    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 40, 60, 90))
SUBMISSION_FAILURES = Counter("nvda_submission_failures_total", "Failed prediction submission attempts")

# extras
for _s in ("PREDICTED", "ABSTAINED"):
    PREDICTIONS.labels(status=_s)
for _o in ("promoted", "rejected", "failed", "blocked"):
    RETRAINS.labels(outcome=_o)
EVENTS = Counter("nvda_events_processed_total", "OPEN events processed", ["result"])
INVALID_ROWS = Gauge("nvda_snapshot_invalid_rows", "Invalid bars in the latest snapshot")
DRIFT_STAT = Gauge("nvda_drift_statistic", "Max KS statistic across drift features (latest check)")
DRIFT_MIN_P = Gauge("nvda_drift_min_p_value", "Min KS p-value across drift features (latest check)")
PERF_DRIFT = Gauge("nvda_performance_drift_detected", "1 if matured-label Brier exceeds baseline + margin")
ROLLING_BRIER = Gauge("nvda_rolling_brier", "Brier on recent matured predictions", ["who"])
MATURED = Gauge("nvda_matured_predictions", "Predictions with a settled outcome")
LAST_PROB = Gauge("nvda_last_probability_up", "probability_up of the last decision (NaN if abstained)")
MODEL_INFO = Info("nvda_model", "Serving model identity")
MODEL_PROMOTED_TS = Gauge("nvda_model_promoted_timestamp_seconds", "Unix time of last promotion")
READY = Gauge("nvda_ready", "1 if a model is loaded and the agent is ready")
OUTBOX = Gauge("nvda_evidence_outbox_pending", "Central evidence records awaiting delivery")
EVIDENCE_FAILURES = Counter("nvda_evidence_failures_total", "Failed evidence delivery attempts")
LAST_EVENT_TS = Gauge("nvda_last_event_processed_timestamp_seconds", "Unix time the last event finished")
POLL_ERRORS = Counter("nvda_poll_errors_total", "Failed session/bars polls")
