"""Merge the authoritative API snapshot with earlier valid history.

The latest snapshot is authoritative for every date it covers (from its first to
its last date): a bar it marks malformed is NOT replaced by an older copy. Dates
before the snapshot window come from the development CSV / earlier snapshots so
retraining has enough labelled history."""
from __future__ import annotations

import pandas as pd


def merge_history(older_clean: pd.DataFrame | None, snapshot_clean: pd.DataFrame,
                  snapshot_first_date: str | None) -> pd.DataFrame:
    if older_clean is None or older_clean.empty or snapshot_first_date is None:
        return snapshot_clean.reset_index(drop=True)
    before = older_clean[older_clean["date"] < snapshot_first_date]
    out = pd.concat([before, snapshot_clean], ignore_index=True)
    return out.sort_values("date", kind="mergesort").drop_duplicates("date", keep="last").reset_index(drop=True)
