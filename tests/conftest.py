import numpy as np
import pandas as pd
import pytest


def synth_bars(n=400, seed=0, start="2020-01-02", drift=0.0005, vol=0.02, vol_scale=1.0):
    """Deterministic synthetic OHLCV on business days (valid by construction)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n).strftime("%Y-%m-%d")
    r = rng.normal(drift, vol, n)
    close = 100 * np.exp(np.cumsum(r))
    open_ = close * np.exp(rng.normal(0, vol / 3, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    volume = (rng.lognormal(17, 0.3, n) * vol_scale).astype(int)
    return pd.DataFrame({
        "date": dates, "open": open_.round(4), "high": high.round(4), "low": low.round(4),
        "close": close.round(4), "volume": volume,
    })


@pytest.fixture
def bars():
    return synth_bars()
