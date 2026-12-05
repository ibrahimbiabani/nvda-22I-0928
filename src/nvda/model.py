"""Model definition, chronological evaluation and the serving wrapper.

Design (justified in DECISIONS.md):
  * Raw learner: L2 logistic regression on standardised past-only features, or
    a small HistGradientBoosting model, chosen by walk-forward Brier score.
  * Served probability = (1 - lam) * baseline_now + lam * p_raw, where
    baseline_now is the causal UP fraction over the last 60 visible transitions
    (the instructor's scoring baseline). lam is tuned on walk-forward folds.
    lam = 0 reproduces the baseline exactly, so shrinkage can only move away
    from the baseline when out-of-sample evidence supports it.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, MIN_HISTORY, build_features, rolling_baseline, training_frame

LAMBDA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
P_CLIP = (0.02, 0.98)

CANDIDATES: dict[str, dict[str, Any]] = {
    "logreg_c0.01": {"family": "logreg", "C": 0.01},
    "logreg_c0.1": {"family": "logreg", "C": 0.1},
    "logreg_c1": {"family": "logreg", "C": 1.0},
    "hgb_small": {"family": "hgb", "max_depth": 2, "learning_rate": 0.05, "max_iter": 100},
}


def make_estimator(spec: dict[str, Any], seed: int = 42):
    if spec["family"] == "logreg":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=spec["C"], max_iter=1000)),
        ])
    if spec["family"] == "hgb":
        return HistGradientBoostingClassifier(
            max_depth=spec["max_depth"], learning_rate=spec["learning_rate"],
            max_iter=spec["max_iter"], l2_regularization=1.0, random_state=seed,
        )
    raise ValueError(f"unknown family {spec['family']}")


def blend(p_raw: np.ndarray, base: np.ndarray, lam: float) -> np.ndarray:
    return np.clip((1 - lam) * np.asarray(base) + lam * np.asarray(p_raw), *P_CLIP)


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    out = {
        "n": int(len(y)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "accuracy": float(accuracy_score(y, p > 0.5)),
        "up_rate": float(y.mean()) if len(y) else float("nan"),
    }
    if len(set(y)) == 2:
        out["balanced_accuracy"] = float(balanced_accuracy_score(y, p > 0.5))
        out["roc_auc"] = float(roc_auc_score(y, p))
    return out


# --------------------------------------------------------------------------- #
# Serving wrapper (this object is what gets serialised)
# --------------------------------------------------------------------------- #
@dataclass
class NVDAModel:
    estimator: Any
    lam: float
    candidate: str
    spec: dict[str, Any]
    features: list[str]
    trained_through: str          # latest date used in fitting, incl. label dates
    train_rows: int
    data_sha256: str | None
    reference: dict[str, list[float]] = field(default_factory=dict)  # drift reference
    version: str = ""
    created_utc: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)

    def predict_latest(self, clean: pd.DataFrame) -> float:
        """P(UP) for the final row of a validated, sorted snapshot."""
        if len(clean) < MIN_HISTORY:
            raise ValueError(f"need >= {MIN_HISTORY} valid rows, got {len(clean)}")
        feats = build_features(clean).iloc[[-1]]
        x = feats[self.features]
        if not np.isfinite(x.to_numpy(dtype=float)).all():
            raise ValueError("non-finite features for latest row")
        p_raw = self.estimator.predict_proba(x)[:, 1]
        base = rolling_baseline(clean).iloc[[-1]].to_numpy()
        p = float(blend(p_raw, base, self.lam)[0])
        if not (np.isfinite(p) and 0.0 <= p <= 1.0):
            raise ValueError(f"invalid probability {p}")
        return p

    def predict_frame(self, clean: pd.DataFrame) -> pd.Series:
        """Probabilities for every row with complete features (for evaluation)."""
        feats = build_features(clean)
        ok = feats[self.features].notna().all(axis=1)
        p_raw = self.estimator.predict_proba(feats.loc[ok, self.features])[:, 1]
        base = rolling_baseline(clean)[ok].to_numpy()
        return pd.Series(blend(p_raw, base, self.lam), index=feats.index[ok])


def serialize(model: NVDAModel) -> bytes:
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.getvalue()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# --------------------------------------------------------------------------- #
# Chronological evaluation
# --------------------------------------------------------------------------- #
def walk_forward_oof(tf: pd.DataFrame, spec: dict, n_folds: int = 5,
                     min_train: int = 250) -> tuple[np.ndarray, np.ndarray]:
    """Expanding-window walk-forward. Returns (oof_raw_probs, mask) where mask
    marks rows that were predicted out-of-sample. Each fold trains only on rows
    strictly before the fold; the last training row's label date equals the
    first test row's date, which is observable at that prediction time."""
    n = len(tf)
    oof = np.full(n, np.nan)
    if n < min_train + n_folds * 20:
        raise ValueError(f"not enough rows for walk-forward: {n}")
    edges = np.linspace(min_train, n, n_folds + 1).astype(int)
    X, y = tf[FEATURES].to_numpy(), tf["y"].to_numpy().astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        est = make_estimator(spec)
        est.fit(X[:a], y[:a])
        oof[a:b] = est.predict_proba(X[a:b])[:, 1]
    mask = ~np.isnan(oof)
    return oof, mask


def select_model(df: pd.DataFrame, holdout_frac: float = 0.15, n_folds: int = 5) -> dict[str, Any]:
    """Model selection on the development part, final check on a chronological
    hold-out that is never used for selection. Returns a report dict."""
    tf = training_frame(df)
    base_all = rolling_baseline(df)
    # align baseline to training rows by date
    base_by_date = dict(zip(df["date"], base_all))
    tf_base = tf["date"].map(base_by_date).to_numpy()

    n_hold = max(40, int(len(tf) * holdout_frac))
    dev, hold = tf.iloc[:-n_hold], tf.iloc[-n_hold:]
    dev_base, hold_base = tf_base[:-n_hold], tf_base[-n_hold:]

    results = {}
    for name, spec in CANDIDATES.items():
        oof, mask = walk_forward_oof(dev, spec, n_folds=n_folds)
        y_oof, b_oof = dev["y"].to_numpy()[mask], dev_base[mask]
        per_lam = {lam: metrics(y_oof, blend(oof[mask], b_oof, lam))["brier"] for lam in LAMBDA_GRID}
        best_lam = min(per_lam, key=lambda k: (per_lam[k], k))  # ties -> smaller lam
        results[name] = {
            "spec": spec, "lambda_brier": per_lam, "best_lambda": best_lam,
            "wf_metrics": metrics(y_oof, blend(oof[mask], b_oof, best_lam)),
            "wf_raw_metrics": metrics(y_oof, np.clip(oof[mask], *P_CLIP)),
        }
    # baseline on the same OOF rows (fold edges, hence masks, are identical across candidates)
    baseline_wf = metrics(dev["y"].to_numpy()[mask], dev_base[mask])

    best = min(results, key=lambda k: (results[k]["wf_metrics"]["brier"], k))
    spec, lam = results[best]["spec"], results[best]["best_lambda"]
    est = make_estimator(spec).fit(dev[FEATURES].to_numpy(), dev["y"].to_numpy().astype(int))
    p_hold = blend(est.predict_proba(hold[FEATURES].to_numpy())[:, 1], hold_base, lam)
    return {
        "candidates": results,
        "baseline_walk_forward": baseline_wf,
        "selected": best,
        "selected_lambda": lam,
        "holdout": {
            "first_date": str(hold["date"].iloc[0]), "last_date": str(hold["date"].iloc[-1]),
            "model": metrics(hold["y"], p_hold),
            "baseline": metrics(hold["y"], hold_base),
        },
        "n_train_rows": int(len(tf)),
    }


def fit_final(df: pd.DataFrame, spec: dict, lam: float, candidate: str,
              data_sha256: str | None) -> NVDAModel:
    """Fit on every labelled row of ``df``. trained_through is the last label
    date (the last visible session), which is <= as_of by construction."""
    tf = training_frame(df)
    est = make_estimator(spec).fit(tf[FEATURES].to_numpy(), tf["y"].to_numpy().astype(int))
    # fitted on numpy; wrap so predict_proba accepts a DataFrame with named columns
    feats_ref = build_features(df).dropna(subset=FEATURES).tail(250)
    reference = {c: feats_ref[c].astype(float).tolist() for c in ("ret_1", "range_hl", "vol_z20")}
    reference["abs_ret_1"] = feats_ref["ret_1"].abs().astype(float).tolist()
    return NVDAModel(
        estimator=_ArrayEstimator(est), lam=lam, candidate=candidate, spec=spec,
        features=list(FEATURES), trained_through=str(tf["label_date"].iloc[-1]),
        train_rows=int(len(tf)), data_sha256=data_sha256, reference=reference,
    )


class _ArrayEstimator:
    """Adapter: estimator was fitted on numpy arrays; accept DataFrames too."""

    def __init__(self, est):
        self.est = est

    def predict_proba(self, X):
        return self.est.predict_proba(np.asarray(X, dtype=float))
