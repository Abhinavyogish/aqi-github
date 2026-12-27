#!/usr/bin/env python
"""Phase 5: pick a well-spread set of UP stations and write stations.csv.

Rules from CC_CPCB_AUTOMATION_PLAN.md:
  - eligible = coverage at or above the threshold, and has coordinates
  - NCR is capped (--ncr-cap, default 6), each from a different NCR city, so the
    Delhi-adjacent cluster cannot dominate the training set
  - every other city with an eligible station gets at least one
  - a second station in a city only if it is >=5 km from the first, otherwise it
    adds no new information and leaks across cross-validation folds
  - stop at 25; if fewer than 15 qualify, relax the threshold and say so

Usage:
    python tools/select_stations.py
    python tools/select_stations.py --min-coverage 70 --max-stations 25
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "data" / "meta" / "up_station_inventory.csv"
OUT_CSV = ROOT / "stations.csv"
FIG = ROOT / "reports" / "figures" / "selected_stations.png"

NCR = "ncr"
MIN_SEPARATION_KM = 5.0
OUT_FIELDS = [
    "location_id", "station_name", "city", "region", "lat", "lon",
    "pm25_sensor_id", "pm10_sensor_id", "n_days_total", "pct_coverage",
]
REGION_COLOURS = {
    "ncr": "#d62728",
    "west": "#1f77b4",
    "central": "#2ca02c",
    "east": "#9467bd",
    "north": "#ff7f0e",
    "south": "#8c564b",
    "other": "#7f7f7f",
}


def haversine_km(a: dict, b: dict) -> float:
    lat1, lon1, lat2, lon2 = map(
        math.radians, (float(a["lat"]), float(a["lon"]), float(b["lat"]), float(b["lon"]))
    )
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def coverage(row: dict) -> float:
    return float(row["pct_coverage"] or 0)


def select(rows: list[dict], min_cov: float, max_stations: int, ncr_cap: int = 6) -> list[dict]:
    eligible = [r for r in rows if coverage(r) >= min_cov and r["lat"] and r["lon"]]

    by_city: dict[str, list[dict]] = {}
    for r in eligible:
        by_city.setdefault(r["city"], []).append(r)
    for city in by_city:
        by_city[city].sort(key=coverage, reverse=True)

    chosen: list[dict] = []

    # NCR first, capped: the NCR cities whose best station has the most data.
    ncr_cities = [c for c, rs in by_city.items() if rs[0]["region"] == NCR]
    ncr_cities.sort(key=lambda c: coverage(by_city[c][0]), reverse=True)
    for city in ncr_cities[:ncr_cap]:
        chosen.append(by_city[city][0])

    # One per non-NCR city.
    for city, rs in sorted(by_city.items(), key=lambda kv: -coverage(kv[1][0])):
        if rs[0]["region"] != NCR:
            chosen.append(rs[0])

    # At most one second station per city, and only if it is far enough from the
    # first to carry new information. A third in the same city would buy less than
    # a first station in a city that has none.
    extras: list[dict] = []
    for city, rs in by_city.items():
        if rs[0]["region"] == NCR:
            continue  # NCR stays capped
        first = next(r for r in chosen if r["city"] == city)
        for cand in rs[1:]:
            if haversine_km(cand, first) >= MIN_SEPARATION_KM:
                extras.append(cand)
                break
    extras.sort(key=coverage, reverse=True)

    for extra in extras:
        if len(chosen) >= max_stations:
            break
        chosen.append(extra)

    chosen.sort(key=lambda r: (r["region"], r["city"], -coverage(r)))
    return chosen[:max_stations]


def draw_map(chosen: list[dict], all_rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.scatter(
        [float(r["lon"]) for r in all_rows],
        [float(r["lat"]) for r in all_rows],
        s=18, c="#cccccc", label=f"not selected ({len(all_rows) - len(chosen)})", zorder=2,
    )
    seen = set()
    for r in chosen:
        reg = r["region"]
        ax.scatter(
            float(r["lon"]), float(r["lat"]),
            s=110, c=REGION_COLOURS.get(reg, "#333333"),
            edgecolors="black", linewidths=0.6, zorder=3,
            label=reg if reg not in seen else None,
        )
        seen.add(reg)
        ax.annotate(
            r["city"], (float(r["lon"]), float(r["lat"])),
            textcoords="offset points", xytext=(6, 4), fontsize=7.5,
        )
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title(
        f"Selected Uttar Pradesh stations (n={len(chosen)})\n"
        f"NCR capped at {sum(1 for r in chosen if r['region'] == NCR)}; red = NCR",
        fontsize=12,
    )
    ax.grid(alpha=0.25, linestyle=":")
    ax.set_aspect(1.1)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-coverage", type=float, default=80.0)
    ap.add_argument("--max-stations", type=int, default=25)
    ap.add_argument("--ncr-cap", type=int, default=6)
    args = ap.parse_args()

    rows = list(csv.DictReader(INVENTORY.open(encoding="utf-8")))
    threshold = args.min_coverage
    chosen = select(rows, threshold, args.max_stations, args.ncr_cap)

    if len(chosen) < 15:
        relaxed = 60.0
        print(
            f"only {len(chosen)} stations at >={threshold}% coverage "
            f"-- relaxing to >={relaxed}% as the plan allows"
        )
        threshold = relaxed
        chosen = select(rows, threshold, args.max_stations, args.ncr_cap)

    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=OUT_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(chosen)

    draw_map(chosen, rows)

    print(f"threshold   : >={threshold}% of the study window")
    print(f"selected    : {len(chosen)} stations in {len({r['city'] for r in chosen})} cities\n")
    print(f"{'region':9s}{'city':17s}{'station':44s}{'days':>6s}{'cov':>7s}")
    print("-" * 83)
    for r in chosen:
        print(
            f"{r['region']:9s}{r['city'][:16]:17s}{r['station_name'][:43]:44s}"
            f"{r['n_days_total']:>6s}{r['pct_coverage']:>6s}%"
        )
    by_region: dict[str, int] = {}
    for r in chosen:
        by_region[r["region"]] = by_region.get(r["region"], 0) + 1
    print(f"\nby region   : {dict(sorted(by_region.items()))}")
    print(f"wrote       : {OUT_CSV.relative_to(ROOT)}")
    print(f"map         : {FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
