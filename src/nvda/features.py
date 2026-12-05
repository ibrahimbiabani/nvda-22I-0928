"""Past-only feature engineering and next-session labels.

Every feature for session t uses only bars dated <= t (rolling windows end at t,
no centring, no backward fill). The label for t uses close[t+1] and is therefore
NaN for the final visible row; it is never an input feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "ret_1",        # log return t-1 -> t
    "ret_2",
    "ret_5",
    "ret_10",
    "ret_20",
    "vol_5",        # rolling std of ret_1
    "vol_20",
    "range_hl",     # (high - low) / close
    "body_oc",      # log(close / open)
    "sma_gap_10",   # close / SMA10 - 1
    "sma_gap_20",
    "vol_z20",      # z-score of log1p(volume) vs prior 20 sessions
    "up_rate_20",   # fraction of UP transitions in last 20 sessions (known at t)
]

# Rows needed before the first complete feature vector (ret_20 needs 21 closes,
# vol_z20 needs 20 prior volumes).
MIN_HISTORY = 22


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a frame aligned with ``df`` (sorted, validated bars) containing
    ``date`` plus FEATURES. Early rows with incomplete windows contain NaN."""
    c = df["close"].astype(float)
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    lv = np.log1p(df["volume"].astype(float))
    logc = np.log(c)

    out = pd.DataFrame({"date": df["date"].values}, index=df.index)
    r1 = logc.diff()
    out["ret_1"] = r1
    for k in (2, 5, 10, 20):
        out[f"ret_{k}"] = logc - logc.shift(k)
    out["vol_5"] = r1.rolling(5).std()
    out["vol_20"] = r1.rolling(20).std()
    out["range_hl"] = (h - l) / c
    out["body_oc"] = np.log(c / o)
    out["sma_gap_10"] = c / c.rolling(10).mean() - 1
    out["sma_gap_20"] = c / c.rolling(20).mean() - 1
    prior_mean = lv.shift(1).rolling(20).mean()
    prior_std = lv.shift(1).rolling(20).std()
    out["vol_z20"] = (lv - prior_mean) / prior_std.replace(0, np.nan)
    up = (c > c.shift(1)).astype(float).where(c.shift(1).notna())
    out["up_rate_20"] = up.rolling(20).mean()
    return out


def make_labels(df: pd.DataFrame) -> pd.Series:
    """1 if next session's close is strictly higher, else 0 (ties -> 0).
    NaN for the last row (target not yet observable)."""
    c = df["close"].astype(float)
    nxt = c.shift(-1)
    y = (nxt > c).astype(float)
    return y.where(nxt.notna())


def training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Features + label + label_date, keeping only rows with a complete feature
    vector and a matured label. ``label_date`` is the date of the session whose
    close defines the label (t+1), used for the training-cutoff provenance."""
    feats = build_features(df)
    feats["y"] = make_labels(df)
    feats["label_date"] = df["date"].shift(-1).values
    return feats.dropna(subset=FEATURES + ["y"]).reset_index(drop=True)


def baseline_probability(df: pd.DataFrame, window: int = 60) -> float:
    """Instructor's causal baseline: historical UP fraction over up to ``window``
    most recent visible labelled transitions, clipped to [0.05, 0.95]."""
    c = df["close"].astype(float).to_numpy()
    if len(c) < 2:
        return 0.5
    ups = (c[1:] > c[:-1]).astype(float)[-window:]
    return float(np.clip(ups.mean(), 0.05, 0.95))


def rolling_baseline(df: pd.DataFrame, window: int = 60) -> pd.Series:
    """Baseline probability available at each row t (uses transitions up to t)."""
    c = df["close"].astype(float)
    up = (c > c.shift(1)).astype(float).where(c.shift(1).notna())
    return up.rolling(window, min_periods=1).mean().clip(0.05, 0.95).fillna(0.5)
