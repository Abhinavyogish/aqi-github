#!/usr/bin/env python
"""Phase 2: verify what an OpenAQ archive file actually contains.

Answers the questions the plan asks before any bulk download: are these
concentrations or AQI, what are the units, what does a timestamp look like, how
is "missing" encoded, and how many rows should a day have.

Usage:
    python tools/openaq_inspect_file.py --location 100 --date 2023-01-01
    python tools/openaq_inspect_file.py path/to/local.csv.gz
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openaq_s3 import COLUMNS, MISSING_VALUE, decode_csv, fetch_key, month_prefix  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DISCOVERY = ROOT / "data" / "raw" / "openaq" / "_discovery"


def load(args) -> tuple[bytes, str]:
    if args.path:
        p = Path(args.path)
        return p.read_bytes(), str(p)
    d = date.fromisoformat(args.date)
    key = (
        month_prefix(args.location, d.year, d.month)
        + f"location-{args.location}-{d:%Y%m%d}.csv.gz"
    )
    raw = fetch_key(key)
    DISCOVERY.mkdir(parents=True, exist_ok=True)
    dest = DISCOVERY / Path(key).name
    dest.write_bytes(raw)
    return raw, key


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", help="local .csv.gz to inspect")
    ap.add_argument("--location", type=int, default=100)
    ap.add_argument("--date", default="2023-01-01")
    args = ap.parse_args()

    raw, source = load(args)
    rows = decode_csv(raw)

    print(f"source      : {source}")
    print(f"format      : gzipped CSV, {len(raw)} bytes compressed")
    print(f"columns     : {','.join(COLUMNS)}")
    print(f"data rows   : {len(rows)}")

    print("\n--- first 5 raw rows ---")
    for r in rows[:5]:
        print("  " + ",".join(r))

    params = Counter(r[6] for r in rows)
    units = Counter(r[7] for r in rows)
    sensors = Counter(r[1] for r in rows)
    dates = Counter(r[3][:10] for r in rows)
    times = sorted({r[3][11:16] for r in rows})
    values = [float(r[8]) for r in rows]
    missing = sum(1 for v in values if v == MISSING_VALUE)
    real = [v for v in values if v != MISSING_VALUE]

    print("\n--- answers ---")
    print(f"parameters  : {dict(params)}")
    print(f"units       : {dict(units)}  -> {'CONCENTRATIONS' if 'µg/m³' in units else 'CHECK'}")
    print(f"pm25 present: {'pm25' in params}")
    print(f"pm10 present: {'pm10' in params}")
    print(f"sensors     : {dict(sensors)}")
    print(f"timestamp   : {rows[0][3]!r}  (ISO 8601 with UTC offset)")
    print(f"distinct hh : {len(times)} -> {times[:4]} ... {times[-2:]}")
    print(f"dates in file: {dict(dates)}")
    print(f"missing code: {MISSING_VALUE} -> {missing}/{len(values)} rows")
    if real:
        print(f"value range : {min(real)} .. {max(real)} (excluding missing)")
    print(f"coords      : lat={rows[0][4]} lon={rows[0][5]}  (embedded in every row)")
    # Modal gap between consecutive timestamps of one parameter: robust to the
    # missing rows that make a plain row-count estimate drift.
    stamps = sorted(
        datetime.fromisoformat(r[3]) for r in rows if r[6] == rows[0][6]
    )
    gaps = Counter(
        round((b - a).total_seconds() / 60) for a, b in zip(stamps, stamps[1:])
    )
    cadence = gaps.most_common(1)[0][0] if gaps else 0
    per_param = max(params.values()) if params else 0
    expected = round(1440 / cadence) if cadence else 0
    print(f"cadence     : {cadence} min (modal gap; gaps seen: {dict(gaps.most_common(3))})")
    print(f"completeness: {per_param}/{expected} slots per parameter on this day")


if __name__ == "__main__":
    main()
