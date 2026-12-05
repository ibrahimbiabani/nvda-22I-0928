"""Frozen decision criteria (drift, retraining, quality gate).

These constants are deliberately NOT read from the environment: the spec freezes
thresholds at submission and runtime settings must not override them during
replay. Rationale for each value is in DECISIONS.md.
"""

# --- Data drift (two-sample Kolmogorov-Smirnov, recent window vs reference) ---
DRIFT_FEATURES = ("abs_ret_1", "range_hl", "vol_z20")
DRIFT_RECENT_WINDOW = 20          # most recent valid sessions compared
DRIFT_MIN_RECENT = 15             # need at least this many recent rows to test
DRIFT_REFERENCE_SIZE = 250        # last N rows of the serving model's training data
DRIFT_ALPHA = 0.001               # per-feature p-value threshold (Bonferroni-ish, low false alarms)
DRIFT_MIN_FEATURES = 1            # features that must fire for a data-drift alert

# --- Performance drift on matured labels ---
PERF_WINDOW = 20                  # most recent matured predictions
PERF_MIN_MATURED = 15             # minimum matured labels before judging
PERF_BRIER_MARGIN = 0.03          # alert if model Brier > baseline Brier + margin

# --- Retraining ---
RETRAIN_COOLDOWN_EVENTS = 5       # an alert within N events of the last attempt is not "new"
RETRAIN_MIN_LABELED_ROWS = 300    # safe labelled rows required to train a candidate

# --- Quality gate (candidate must pass ALL) ---
GATE_HOLDOUT_ROWS = 60            # most recent labelled rows held out for the gate
GATE_MAX_BRIER_VS_BASELINE = 1.02 # candidate Brier <= 1.02 x causal baseline Brier
GATE_MAX_BRIER_VS_INCUMBENT = 0.005  # candidate Brier <= incumbent Brier + 0.005
GATE_PROB_RANGE = (0.0, 1.0)      # all hold-out probabilities finite and within range
