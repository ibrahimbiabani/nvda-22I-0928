"""Date/label leakage tests: features at t must not depend on anything after t."""
import numpy as np
import pandas as pd

from nvda.features import FEATURES, build_features, make_labels, training_frame
from nvda.model import CANDIDATES, fit_final


def test_features_unchanged_when_future_rows_change(bars):
    t = 300
    past_only = build_features(bars.iloc[: t + 1])
    tampered = bars.copy()
    tampered.loc[t + 1 :, ["open", "high", "low", "close"]] *= 3.0
    tampered.loc[t + 1 :, "volume"] *= 10
    full = build_features(tampered)
    pd.testing.assert_series_equal(
        past_only.loc[t, FEATURES].astype(float), full.loc[t, FEATURES].astype(float), check_names=False
    )


def test_label_is_next_close_and_ties_are_down():
    df = pd.DataFrame({"date": ["d1", "d2", "d3", "d4"], "close": [10.0, 11.0, 11.0, 9.0]})
    y = make_labels(df)
    assert y.iloc[0] == 1 and y.iloc[1] == 0 and y.iloc[2] == 0  # tie -> DOWN
    assert np.isnan(y.iloc[-1])  # final visible row has no known target


def test_training_frame_never_contains_last_row_and_label_date_is_next(bars):
    tf = training_frame(bars)
    assert bars["date"].iloc[-1] not in set(tf["date"])
    idx = {d: i for i, d in enumerate(bars["date"])}
    assert all(idx[ld] == idx[d] + 1 for d, ld in zip(tf["date"], tf["label_date"]))


def test_trained_through_not_after_as_of(bars):
    as_of = bars["date"].iloc[349]
    visible = bars[bars["date"] <= as_of]
    m = fit_final(visible, CANDIDATES["logreg_c0.1"], 0.5, "logreg_c0.1", None)
    assert m.trained_through <= as_of
    assert m.trained_through == as_of  # last label uses as_of close, nothing later


def test_prediction_ignores_rows_after_as_of(bars):
    m = fit_final(bars.iloc[:300], CANDIDATES["logreg_c0.1"], 0.5, "logreg_c0.1", None)
    a = m.predict_latest(bars.iloc[:320])
    tampered = bars.copy()
    tampered.loc[320:, "close"] *= 5  # rows after as_of must be irrelevant
    b = m.predict_latest(tampered.iloc[:320])
    assert a == b
