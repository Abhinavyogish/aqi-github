#!/usr/bin/env python
"""Phase 8: validate the downloaded archive and map PM2.5 coverage.

Checks, per the plan:
  - every station has a file for every day in the window, or the gaps are listed
  - every file parses
  - every file actually carries a pm25 sensor (catches a mid-archive format change)
  - per station-month, what fraction of hours have at least one valid PM2.5 reading

"Valid" means inside config.yaml's pm25_valid_range, which also excludes the -999.0
sentinel. Readings are 15-minute, so they are first collapsed into hour buckets --
an hour counts as covered if any reading in it is valid.

Usage:
    python tools/openaq_validate.py
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openaq_s3 import decode_csv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "openaq"
STATIONS = ROOT / "stations.csv"
OUT_CSV = ROOT / "reports" / "openaq_raw_coverage.csv"
FIG = ROOT / "reports" / "figures" / "openaq_raw_coverage.png"


def daterange(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def scan_station(args) -> dict:
    """Walk one station's files and record which hours have a valid PM2.5 reading."""
    station, start, end, lo, hi = args
    loc = station["location_id"]
    folder = RAW / str(loc)

    hours: dict[str, set[int]] = defaultdict(set)  # "YYYY-MM" -> {hour-of-month}
    missing_files: list[str] = []
    unparsable: list[str] = []
    no_pm25: list[str] = []

    for d in daterange(start, end):
        path = folder / f"location-{loc}-{d:%Y%m%d}.csv.gz"
        if not path.exists() or path.stat().st_size == 0:
            missing_files.append(d.isoformat())
            continue
        try:
            rows = decode_csv(path.read_bytes())
        except Exception:
            unparsable.append(d.isoformat())
            continue
        if not any(r[6] == "pm25" for r in rows):
            no_pm25.append(d.isoformat())
            continue
        for r in rows:
            if r[6] != "pm25":
                continue
            try:
                v = float(r[8])
            except ValueError:
                continue
            if not (lo <= v <= hi):
                continue  # also drops the -999.0 sentinel
            ts = datetime.fromisoformat(r[3])
            hours[f"{ts.year}-{ts.month:02d}"].add((ts.day - 1) * 24 + ts.hour)

    return {
        "station": station,
        "hours": {k: len(v) for k, v in hours.items()},
        "missing_files": missing_files,
        "unparsable": unparsable,
        "no_pm25": no_pm25,
    }


def months_between(start: date, end: date) -> list[str]:
    out, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append(f"{y}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def hours_in_month(label: str, start: date, end: date) -> int:
    y, m = map(int, label.split("-"))
    first = date(y, m, 1)
    nxt = date(y + 1, 1, 1) if m == 12 else date(y, m + 1, 1)
    lo, hi = max(first, start), min(nxt - timedelta(days=1), end)
    return max(0, (hi - lo).days + 1) * 24


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    start, end = cfg["study_start"], cfg["study_end"]
    if isinstance(start, str):
        start, end = date.fromisoformat(start), date.fromisoformat(end)
    lo, hi = cfg["cpcb"]["pm25_valid_range"]

    stations = list(csv.DictReader(STATIONS.open(encoding="utf-8")))
    months = months_between(start, end)
    print(f"stations: {len(stations)}  window: {start}..{end}  months: {len(months)}")

    tasks = [(s, start, end, lo, hi) for s in stations]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            tqdm(pool.map(scan_station, tasks), total=len(tasks), desc="validating", unit="stn")
        )

    results.sort(key=lambda r: (r["station"]["region"], r["station"]["city"]))

    grid = np.full((len(results), len(months)), np.nan)
    rows_out = []
    for i, res in enumerate(results):
        st = res["station"]
        for j, mlabel in enumerate(months):
            possible = hours_in_month(mlabel, start, end)
            got = res["hours"].get(mlabel, 0)
            pct = 100 * got / possible if possible else np.nan
            grid[i, j] = pct
            rows_out.append(
                {
                    "location_id": st["location_id"],
                    "station_name": st["station_name"],
                    "city": st["city"],
                    "region": st["region"],
                    "month": mlabel,
                    "hours_with_valid_pm25": got,
                    "hours_possible": possible,
                    "pct_coverage": round(pct, 1) if possible else "",
                }
            )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)

    # Problem report
    tot_missing = sum(len(r["missing_files"]) for r in results)
    tot_unparse = sum(len(r["unparsable"]) for r in results)
    tot_nopm25 = sum(len(r["no_pm25"]) for r in results)
    print(f"\nmissing day files : {tot_missing}")
    print(f"unparsable files  : {tot_unparse}")
    print(f"files w/o pm25    : {tot_nopm25}")
    for r in results:
        bad = len(r["missing_files"]) + len(r["unparsable"]) + len(r["no_pm25"])
        if bad:
            st = r["station"]
            print(
                f"  {st['city'][:14]:14s} {st['station_name'][:38]:38s} "
                f"missing={len(r['missing_files'])} unparsable={len(r['unparsable'])} "
                f"no_pm25={len(r['no_pm25'])}"
            )

    overall = np.nanmean(grid)
    print(f"\nmean hourly PM2.5 coverage across all station-months: {overall:.1f}%")

    draw_heatmap(grid, results, months, overall)
    print(f"wrote {OUT_CSV.relative_to(ROOT)}")
    print(f"wrote {FIG.relative_to(ROOT)}")


def draw_heatmap(grid, results, months, overall) -> None:
    fig, ax = plt.subplots(figsize=(max(9, len(months) * 0.6), max(6, len(results) * 0.34)))
    im = ax.imshow(grid, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100)
    ax.set_xticks(range(len(months)))
    ax.set_xticklabels(months, rotation=90, fontsize=8)
    ax.set_yticks(range(len(results)))
    ax.set_yticklabels(
        [f"{r['station']['city']} — {r['station']['station_name'].split(',')[0]}"[:38]
         for r in results],
        fontsize=7.5,
    )
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if not np.isnan(grid[i, j]) and grid[i, j] < 50:
                ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", fontsize=6)
    ax.set_title(
        f"Hourly PM2.5 coverage by station-month (mean {overall:.1f}%)\n"
        "share of hours with at least one valid reading",
        fontsize=11,
    )
    fig.colorbar(im, ax=ax, label="% of hours covered", shrink=0.7)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)


if __name__ == "__main__":
    main()
