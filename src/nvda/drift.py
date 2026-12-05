"""Data drift (distribution shift) and performance drift (systematic error on
matured labels). Malformed rows are removed by validation *before* drift is
computed, so data-quality failures are not mistaken for statistical drift."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from . import policy
from .features import build_features


def _current_values(clean: pd.DataFrame) -> dict[str, np.ndarray]:
    feats = build_features(clean).dropna(subset=["ret_1", "range_hl", "vol_z20"])
    recent = feats.tail(policy.DRIFT_RECENT_WINDOW)
    return {
        "abs_ret_1": recent["ret_1"].abs().to_numpy(dtype=float),
        "range_hl": recent["range_hl"].to_numpy(dtype=float),
        "vol_z20": recent["vol_z20"].to_numpy(dtype=float),
    }


def data_drift(clean: pd.DataFrame, reference: dict[str, list[float]]) -> dict[str, Any]:
    """Two-sample KS test per feature: recent window vs the serving model's
    training reference (last 250 training rows)."""
    cur = _current_values(clean)
    n = min(len(v) for v in cur.values()) if cur else 0
    out: dict[str, Any] = {
        "method": "ks_2samp", "window": policy.DRIFT_RECENT_WINDOW, "n_recent": int(n),
        "alpha": policy.DRIFT_ALPHA, "min_features": policy.DRIFT_MIN_FEATURES, "features": {},
    }
    if n < policy.DRIFT_MIN_RECENT or not reference:
        out.update(detected=False, sufficient=False, reason="insufficient recent rows or no reference")
        return out
    fired = 0
    for name in policy.DRIFT_FEATURES:
        ref = np.asarray(reference.get(name, []), dtype=float)
        ref = ref[np.isfinite(ref)]
        if len(ref) < 50:
            continue
        stat, p = ks_2samp(cur[name], ref)
        hit = bool(p < policy.DRIFT_ALPHA)
        fired += hit
        out["features"][name] = {"statistic": round(float(stat), 4), "p_value": float(p), "detected": hit,
                                 "recent_median": float(np.median(cur[name])), "ref_median": float(np.median(ref))}
    out["n_fired"] = fired
    out["statistic"] = max((f["statistic"] for f in out["features"].values()), default=0.0)
    out["detected"] = fired >= policy.DRIFT_MIN_FEATURES
    out["sufficient"] = True
    return out


def performance_drift(matured: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare model Brier with the causal baseline Brier on the most recent
    matured predictions (both computed on exactly the same events)."""
    recent = [m for m in matured if m.get("p_model") is not None][-policy.PERF_WINDOW:]
    out: dict[str, Any] = {"window": policy.PERF_WINDOW, "min_matured": policy.PERF_MIN_MATURED,
                           "margin": policy.PERF_BRIER_MARGIN, "n_matured": len(recent)}
    if len(recent) < policy.PERF_MIN_MATURED:
        out.update(detected=False, sufficient=False)
        return out
    y = np.array([m["y"] for m in recent], dtype=float)
    pm = np.array([m["p_model"] for m in recent], dtype=float)
    pb = np.array([m["p_baseline"] for m in recent], dtype=float)
    bm, bb = float(np.mean((pm - y) ** 2)), float(np.mean((pb - y) ** 2))
    out.update(model_brier=bm, baseline_brier=bb, accuracy=float(np.mean((pm > 0.5) == (y == 1))),
               detected=bm > bb + policy.PERF_BRIER_MARGIN, sufficient=True)
    return out
