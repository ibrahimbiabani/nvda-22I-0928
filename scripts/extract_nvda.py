"""Extract the NVDA-only development snapshot from the multi-ticker raw CSV.

Reproducible DVC stage (see dvc.yaml). Output has exactly the contract columns
``date,open,high,low,close,volume`` in ascending date order. Rows are copied
verbatim (no cleaning) so validation sees the original values; the optional
``snapshot.end_date`` param cuts the snapshot for versioning (v1 vs v2).

Usage: python scripts/extract_nvda.py RAW_CSV OUT_CSV [--end-date YYYY-MM-DD] [--manifest PATH]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nvda.data import REQUIRED_COLUMNS, file_sha256, load_csv_records, validate_bars  # noqa: E402

SYMBOL = "NVDA"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out")
    ap.add_argument("--end-date", default=None)
    ap.add_argument("--manifest", default=None)
    args = ap.parse_args()

    end = args.end_date if args.end_date not in (None, "", "null", "None") else None
    rows = []
    with open(args.raw, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        name_col = next((c for c in reader.fieldnames or [] if c.lower() in ("name", "ticker", "symbol")), None)
        for r in reader:
            if name_col and r[name_col].strip().upper() != SYMBOL:
                continue
            if end and r["date"] > end:
                continue
            rows.append({c: r[c] for c in REQUIRED_COLUMNS})
    rows.sort(key=lambda r: r["date"])
    if not rows:
        print("no NVDA rows found", file=sys.stderr)
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(REQUIRED_COLUMNS), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    report = validate_bars(load_csv_records(out))
    manifest = {
        "symbol": SYMBOL,
        "source": Path(args.raw).name,
        "source_sha256": file_sha256(args.raw),
        "output": out.as_posix(),
        "output_sha256": file_sha256(out),
        "end_date_param": end,
        "first_date": rows[0]["date"],
        "last_date": rows[-1]["date"],
        "n_rows": len(rows),
        "validation": report.summary(),
    }
    if args.manifest:
        Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
        # newline="\n": keep LF on Windows so the dvc.lock hash matches a fresh checkout
        with open(args.manifest, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("n_rows", "first_date", "last_date", "output_sha256")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
