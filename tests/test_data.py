import hashlib
import json
import math

import pytest

from nvda.data import canonical_json, load_csv_records, snapshot_sha256, validate_bars


def bar(d, o=120.0, h=124.0, l=119.0, c=123.0, v=210_000_000):
    return {"date": d, "open": o, "high": h, "low": l, "close": c, "volume": v}


GOOD = [bar("2025-03-06"), bar("2025-03-07", 123, 126, 122, 125, 230_000_000), bar("2025-03-10", 125, 126, 120, 121, 250_000_000)]


def rules(report):
    return sorted({i.rule for i in report.issues})


def test_clean_snapshot_passes():
    r = validate_bars(GOOD, as_of="2025-03-10")
    assert r.ok and r.n_valid == 3 and r.latest_valid()
    assert list(r.clean["date"]) == ["2025-03-06", "2025-03-07", "2025-03-10"]


@pytest.mark.parametrize(
    "bad,rule",
    [
        (bar("2025-03-10", c=None), "non_finite_price"),
        (bar("2025-03-10", c=float("nan")), "non_finite_price"),
        (bar("2025-03-10", c="121"), "non_finite_price"),
        (bar("2025-03-10", o=-1.0), "non_positive_price"),
        (bar("2025-03-10", v=-5), "negative_volume"),
        (bar("2025-03-10", v=1.5), "fractional_volume"),
        (bar("2025-03-10", h=118.0), "low_gt_high"),
        (bar("2025-03-10", c=130.0), "close_outside_range"),
        (bar("2025-03-10", o=100.0), "open_outside_range"),
        (bar("2025/03/10"), "bad_date"),
        (bar("2025-02-30"), "bad_date"),
        ({"date": "2025-03-10", "open": 1.0}, "missing_field"),
        ("not a bar", "not_object"),
    ],
)
def test_malformed_rows_are_rejected_not_repaired(bad, rule):
    r = validate_bars(GOOD[:2] + [bad], as_of="2025-03-10")
    assert rule in rules(r)
    assert r.n_valid == 2  # bad row excluded, nothing fabricated
    assert not r.latest_valid()  # as_of bar unusable -> caller must abstain


def test_zero_volume_is_allowed():
    r = validate_bars([bar("2025-03-06", v=0)])
    assert r.ok


def test_integer_valued_float_volume_is_accepted():
    r = validate_bars([bar("2025-03-06", v=210000000.0)])
    assert r.ok and r.clean["volume"].dtype.kind == "i"


def test_future_rows_rejected():
    r = validate_bars(GOOD, as_of="2025-03-07")
    assert "future_date" in rules(r) and r.n_valid == 2


def test_identical_duplicates_collapse_conflicting_dropped():
    r = validate_bars(GOOD + [bar("2025-03-10", 125, 126, 120, 121, 250_000_000)], as_of="2025-03-10")
    assert "duplicate_identical" in rules(r) and r.n_valid == 3
    r2 = validate_bars(GOOD + [bar("2025-03-10", 125, 126, 120, 122, 250_000_000)], as_of="2025-03-10")
    assert "duplicate_conflict" in rules(r2)
    assert "2025-03-10" not in set(r2.clean["date"])


def test_unsorted_input_flagged_and_sorted():
    r = validate_bars([GOOD[2], GOOD[0], GOOD[1]])
    assert "not_ascending" in rules(r)
    assert list(r.clean["date"]) == sorted(r.clean["date"])


def test_canonical_hash_matches_spec_reference():
    shuffled = [GOOD[1], GOOD[0]]
    ref = json.dumps(sorted(shuffled, key=lambda b: b["date"]), sort_keys=True,
                     separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    assert canonical_json(shuffled) == ref
    assert snapshot_sha256(shuffled) == hashlib.sha256(ref.encode()).hexdigest()
    assert snapshot_sha256(shuffled) == snapshot_sha256(list(reversed(shuffled)))


def test_hash_none_when_not_serialisable():
    assert snapshot_sha256([bar("2025-03-06", c=math.nan)]) is None


def test_csv_loader_keeps_bad_values_for_validator(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("date,open,high,low,close,volume,Name\n2025-03-06,120,124,119,,210000000,NVDA\n", encoding="utf-8")
    recs = load_csv_records(p)
    assert recs == [{"date": "2025-03-06", "open": 120, "high": 124, "low": 119, "close": None, "volume": 210000000}]
    assert "non_finite_price" in rules(validate_bars(recs))


def test_csv_loader_requires_columns(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("date,open,close\n2025-03-06,1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_csv_records(p)
