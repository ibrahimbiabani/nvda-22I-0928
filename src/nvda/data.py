"""Data ingestion, normalisation, validation and canonical hashing.

All rules here follow the data contract in the assignment spec (section 4 and the
shared integration contract). The validator never repairs or fabricates values: an
invalid row is reported and excluded, and the caller decides whether to abstain.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date as _date
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

REQUIRED_COLUMNS = ("date", "open", "high", "low", "close", "volume")
PRICE_COLUMNS = ("open", "high", "low", "close")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _coerce_number(value: str) -> Any:
    """Turn a CSV cell into int/float where possible, else keep it (so the
    validator can flag it). Empty cells become None."""
    if value is None:
        return None
    s = str(value).strip()
    if s == "":
        return None
    try:
        if s.lstrip("-").isdigit():
            return int(s)
        return float(s)
    except ValueError:
        return s


def load_csv_records(path: str | Path) -> list[dict[str, Any]]:
    """Load a development CSV into raw bar dicts with exactly the required keys.

    Extra columns (e.g. ``Name``) are ignored. Values are coerced to numbers but
    not otherwise cleaned, so validation sees what was in the file.
    """
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header = [h.strip().lower() for h in (reader.fieldnames or [])]
        missing = [c for c in REQUIRED_COLUMNS if c not in header]
        if missing:
            raise ValueError(f"{path}: missing required columns {missing}")
        records = []
        for raw in reader:
            row = {k.strip().lower(): v for k, v in raw.items() if k is not None}
            rec = {"date": (row.get("date") or "").strip() or None}
            for col in REQUIRED_COLUMNS[1:]:
                rec[col] = _coerce_number(row.get(col))
            records.append(rec)
    return records


# --------------------------------------------------------------------------- #
# Canonical snapshot hash (spec reference implementation)
# --------------------------------------------------------------------------- #
def _date_sort_key(bar: Any) -> str:
    if isinstance(bar, dict):
        d = bar.get("date")
        return d if isinstance(d, str) else ("" if d is None else str(d))
    return ""


def canonical_json(bars: list[dict[str, Any]]) -> str:
    """Canonical serialisation: bars sorted by date (stable), sorted keys,
    compact separators, UTF-8, no NaN. Raises ValueError if not serialisable."""
    ordered = sorted(bars, key=_date_sort_key)  # sorted() is stable
    return json.dumps(
        ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def snapshot_sha256(bars: list[dict[str, Any]]) -> str | None:
    """Lowercase SHA-256 of the canonical snapshot, or None if it cannot be
    serialised (allowed only for INVALID_DATA abstentions)."""
    try:
        payload = canonical_json(bars)
    except (ValueError, TypeError):
        return None
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
@dataclass
class Issue:
    index: int
    date: Any
    rule: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "date": self.date, "rule": self.rule, "detail": self.detail}


@dataclass
class ValidationReport:
    clean: pd.DataFrame
    issues: list[Issue] = field(default_factory=list)
    n_input: int = 0
    as_of: str | None = None

    @property
    def n_valid(self) -> int:
        return len(self.clean)

    @property
    def n_invalid_rows(self) -> int:
        return len({i.index for i in self.issues if i.index >= 0})

    @property
    def ok(self) -> bool:
        return not self.issues

    @property
    def invalid_dates(self) -> set[str]:
        return {i.date for i in self.issues if isinstance(i.date, str)}

    def latest_valid(self) -> bool:
        """True when the as_of bar itself is present and valid."""
        if self.as_of is None:
            return self.n_valid > 0
        return self.n_valid > 0 and self.clean["date"].iloc[-1] == self.as_of

    def summary(self) -> dict[str, Any]:
        rules: dict[str, int] = {}
        for i in self.issues:
            rules[i.rule] = rules.get(i.rule, 0) + 1
        return {
            "n_input": self.n_input,
            "n_valid": self.n_valid,
            "n_invalid_rows": self.n_invalid_rows,
            "issue_counts": rules,
            "latest_valid": self.latest_valid(),
            "first_issues": [i.to_dict() for i in self.issues[:10]],
        }


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _parse_iso_date(v: Any) -> _date | None:
    if not isinstance(v, str) or len(v) != 10:
        return None
    try:
        return _date.fromisoformat(v)
    except ValueError:
        return None


def _row_issues(i: int, bar: Any) -> list[Issue]:
    if not isinstance(bar, dict):
        return [Issue(i, None, "not_object")]
    d = bar.get("date")
    out: list[Issue] = []
    missing = [c for c in REQUIRED_COLUMNS if c not in bar]
    if missing:
        out.append(Issue(i, d, "missing_field", ",".join(missing)))
        return out
    if _parse_iso_date(d) is None:
        out.append(Issue(i, d, "bad_date", repr(d)))
    for col in PRICE_COLUMNS:
        v = bar[col]
        if not _is_number(v) or not math.isfinite(v):
            out.append(Issue(i, d, "non_finite_price", f"{col}={v!r}"))
        elif v <= 0:
            out.append(Issue(i, d, "non_positive_price", f"{col}={v!r}"))
    vol = bar["volume"]
    if not _is_number(vol) or not math.isfinite(vol):
        out.append(Issue(i, d, "bad_volume", f"volume={vol!r}"))
    elif vol < 0:
        out.append(Issue(i, d, "negative_volume", f"volume={vol!r}"))
    elif float(vol) != int(vol):
        out.append(Issue(i, d, "fractional_volume", f"volume={vol!r}"))
    if not any(x.rule in ("non_finite_price", "non_positive_price") for x in out):
        o, h, l, c = (bar[k] for k in PRICE_COLUMNS)
        if l > h:
            out.append(Issue(i, d, "low_gt_high", f"low={l} high={h}"))
        if not (l <= o <= h):
            out.append(Issue(i, d, "open_outside_range", f"open={o} low={l} high={h}"))
        if not (l <= c <= h):
            out.append(Issue(i, d, "close_outside_range", f"close={c} low={l} high={h}"))
    return out


def validate_bars(bars: Iterable[Any], as_of: str | None = None) -> ValidationReport:
    """Validate raw bars against the contract and return the clean subset.

    Rules (each failure is an Issue; the row is excluded, never repaired):
      * object with all required fields; ISO ``YYYY-MM-DD`` date
      * finite positive prices; ``low <= open, close <= high``
      * volume finite, non-negative, integer-valued
      * ``date <= as_of`` (no rows from the future)
      * duplicate dates: identical copies collapse to one (``duplicate_identical``
        is still reported); conflicting copies invalidate that date entirely
    Output is sorted ascending by date with integer volume.
    """
    bars = list(bars)
    issues: list[Issue] = []
    candidates: dict[str, list[tuple[int, dict]]] = {}
    as_of_d = _parse_iso_date(as_of) if as_of else None

    for i, bar in enumerate(bars):
        row_issues = _row_issues(i, bar)
        if not row_issues and as_of_d is not None and _parse_iso_date(bar["date"]) > as_of_d:
            row_issues.append(Issue(i, bar["date"], "future_date", f"as_of={as_of}"))
        if row_issues:
            issues.extend(row_issues)
            continue
        candidates.setdefault(bar["date"], []).append((i, bar))

    rows = []
    for d, group in candidates.items():
        if len(group) > 1:
            keyset = {tuple(float(b[c]) for c in REQUIRED_COLUMNS[1:]) for _, b in group}
            if len(keyset) == 1:
                issues.append(Issue(group[1][0], d, "duplicate_identical", f"{len(group)} copies"))
            else:
                for idx, _ in group:
                    issues.append(Issue(idx, d, "duplicate_conflict", f"{len(group)} copies"))
                continue
        b = group[0][1]
        rows.append(
            {
                "date": d,
                "open": float(b["open"]),
                "high": float(b["high"]),
                "low": float(b["low"]),
                "close": float(b["close"]),
                "volume": int(b["volume"]),
            }
        )

    # chronological order of the *input* is part of the contract; report but sort
    input_dates = [b.get("date") for b in bars if isinstance(b, dict) and isinstance(b.get("date"), str)]
    if input_dates != sorted(input_dates):
        issues.append(Issue(-1, None, "not_ascending", "input rows not in ascending date order"))

    clean = pd.DataFrame(rows, columns=list(REQUIRED_COLUMNS))
    clean = clean.sort_values("date", kind="mergesort").reset_index(drop=True)
    return ValidationReport(clean=clean, issues=issues, n_input=len(bars), as_of=as_of)


def records_from_frame(df: pd.DataFrame) -> list[dict[str, Any]]:
    """DataFrame -> list of bar dicts with JSON-native types."""
    out = []
    for r in df[list(REQUIRED_COLUMNS)].itertuples(index=False):
        out.append(
            {
                "date": str(r.date),
                "open": float(r.open),
                "high": float(r.high),
                "low": float(r.low),
                "close": float(r.close),
                "volume": int(r.volume),
            }
        )
    return out
