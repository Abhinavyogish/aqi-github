#!/usr/bin/env python
"""Phases 3 + 4: build the Uttar Pradesh station inventory, with coordinates.

The OpenAQ v3 API supplies the station list (id, name, city, lat/lon, sensors);
the S3 archive supplies the ground truth on what data actually exists, by
counting day files per year. Coordinates come free with the API response, so
there is no fuzzy name matching to do.

Needs a free API key: register at openaq.org, then set OPENAQ_API_KEY.

Usage:
    python tools/openaq_locations.py
    python tools/openaq_locations.py --skip-coverage    # metadata only, fast
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import requests
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openaq_s3 import list_prefix  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data" / "meta"
API = "https://api.openaq.org/v3"

# Region tags from CC_CPCB_AUTOMATION_PLAN.md Phase 5.
REGIONS = {
    "ncr": [
        "noida", "greater noida", "ghaziabad", "loni", "hapur", "meerut",
        "baghpat", "baraut", "bulandshahr", "muzaffarnagar",
        "khora", "khurja", "modinagar", "shamli",
    ],
    "west": ["agra", "mathura", "firozabad", "fatehpur sikri", "aligarh", "vrindavan"],
    "central": ["lucknow", "kanpur", "unnao", "raebareli", "rae bareli"],
    "east": ["varanasi", "prayagraj", "allahabad", "gorakhpur"],
    "north": ["moradabad", "bareilly", "rampur", "gajraula"],
    "south": ["jhansi"],
}

# CPCB station names carry the operating board as a suffix, e.g.
# "FTI Kidwai Nagar, Kanpur - UPPCB". That identifies the state far more reliably
# than the bbox, which is a rectangle and so also catches Delhi, Haryana, Bihar and MP.
UP_BOARD = "UPPCB"
OTHER_STATE_BOARDS = {
    "DPCC", "HSPCB", "MPPCB", "BSPCB", "RSPCB", "UKPCB", "UEPPCB", "PPCB", "JSPCB",
}
# Low-cost / research sensors, not CPCB reference-grade CAAQMS monitors.
NON_REFERENCE_PROVIDERS = {
    "airgradient", "spartan network", "spartan", "airnow", "stateair newdelhi",
}
# Neighbouring-state places inside the bbox, checked before the UP city match.
NON_UP_PLACES = {
    "delhi", "gurugram", "gurgaon", "faridabad", "sonipat", "panipat", "karnal",
    "rohtak", "bahadurgarh", "yamuna nagar", "palwal", "ballabgarh", "chandigarh",
    "gwalior", "satna", "maihar", "katni", "sagar", "singrauli", "jabalpur",
    "patna", "sasaram", "siwan", "manguraha", "muzaffarpur",
    "dehradun", "rishikesh", "kashipur", "haridwar", "roorkee",
    "jaipur", "alwar", "bharatpur", "dholpur", "karauli",
}

BASE_FIELDS = [
    "location_id", "station_name", "city", "region", "lat", "lon",
    "provider", "board", "has_pm25", "has_pm10", "pm25_sensor_id", "pm10_sensor_id",
]
TAIL_FIELDS = ["n_days_total", "pct_coverage", "first_date", "last_date"]


def api_key() -> str:
    key = os.environ.get("OPENAQ_API_KEY")
    if not key:
        raise SystemExit(
            "OPENAQ_API_KEY is not set.\n"
            "Register free at https://openaq.org, then:  setx OPENAQ_API_KEY \"<key>\""
        )
    return key


def fetch_india_locations(key: str) -> list[dict]:
    """Page through every Indian location the API knows about."""
    session = requests.Session()
    session.headers.update({"X-API-Key": key})
    out: list[dict] = []
    page = 1
    with tqdm(desc="fetching locations", unit="page") as bar:
        while True:
            r = session.get(
                f"{API}/locations",
                params={"iso": "IN", "limit": 1000, "page": page},
                timeout=60,
            )
            if r.status_code == 429:
                time.sleep(15)
                continue
            r.raise_for_status()
            results = r.json().get("results", [])
            out += results
            bar.update(1)
            if len(results) < 1000:
                return out
            page += 1
            time.sleep(1)


# Locality values that name the state or country rather than the city.
JUNK_LOCALITIES = {"up", "uttar pradesh", "india", "n/a", "none", ""}


def city_of(loc: dict) -> str:
    city = (loc.get("locality") or "").strip()
    if city.lower() not in JUNK_LOCALITIES:
        return city
    # Fall back to the name: "Sector - 125, Noida, UP - UPPCB" -> "Noida".
    name = re.sub(r"\s*-\s*[A-Za-z]{3,8}\s*$", "", loc.get("name", ""))
    for part in reversed([p.strip() for p in name.split(",")]):
        if part and part.lower() not in JUNK_LOCALITIES:
            return part
    return city


def board_of(name: str) -> str:
    m = re.search(r"-\s*([A-Za-z]{3,8})\s*$", name)
    return m.group(1).upper() if m else ""


def is_uttar_pradesh(loc: dict, name: str, city: str) -> bool:
    """UPPCB-operated, or a reference station sitting in a known UP city."""
    board = board_of(name)
    if board == UP_BOARD:
        return True
    if board in OTHER_STATE_BOARDS:
        return False
    if (loc.get("provider") or {}).get("name", "").lower() in NON_REFERENCE_PROVIDERS:
        return False
    # Match the city against the plan's UP city lists, and against the full name,
    # since some records put the city only in the station name.
    haystack = f"{city} {name}".lower()
    # Checked first: "CRRI Mathura Road, New Delhi" would otherwise match UP's Mathura.
    if any(_mentions(haystack, place) for place in NON_UP_PLACES):
        return False
    return any(_mentions(haystack, known) for cities in REGIONS.values() for known in cities)


def _mentions(haystack: str, needle: str) -> bool:
    """Whole-word match. Plain substring would tag Prayagraj as Agra ("pr-agra-j")."""
    return re.search(f"(?<![a-z]){re.escape(needle)}(?![a-z])", haystack) is not None


def region_of(city: str) -> str:
    c = city.lower().strip()
    for region, cities in REGIONS.items():
        if any(_mentions(c, known) for known in cities):
            return region
    return "other"


def in_bbox(loc: dict, bbox: dict) -> bool:
    coords = loc.get("coordinates") or {}
    lat, lon = coords.get("latitude"), coords.get("longitude")
    if lat is None or lon is None:
        return False
    return (
        bbox["lat_min"] <= lat <= bbox["lat_max"]
        and bbox["lon_min"] <= lon <= bbox["lon_max"]
    )


def sensors_by_parameter(loc: dict) -> dict[str, int]:
    out = {}
    for s in loc.get("sensors") or []:
        pname = ((s.get("parameter") or {}).get("name") or "").lower()
        if pname and pname not in out:
            out[pname] = s.get("id")
    return out


def days_in_window(location_id: int, start: date, end: date) -> tuple[dict[int, int], list[str]]:
    """Day files present per year, counting only dates inside the study window."""
    per_year: dict[int, int] = {}
    kept: list[str] = []
    for year in range(start.year, end.year + 1):
        prefix = f"records/csv.gz/locationid={location_id}/year={year}/"
        dates = []
        for key in list_prefix(prefix, delimiter=None).keys:
            stamp = Path(key).name.replace(".csv.gz", "").rsplit("-", 1)[-1]
            if len(stamp) != 8:
                continue
            d = date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:8]))
            if start <= d <= end:
                dates.append(d.isoformat())
        per_year[year] = len(dates)
        kept += dates
    return per_year, sorted(kept)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-coverage", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    bbox = cfg["bbox"]
    start, end = cfg["study_start"], cfg["study_end"]
    if isinstance(start, str):
        start, end = date.fromisoformat(start), date.fromisoformat(end)
    print(f"study window            : {start} .. {end}")

    locations = fetch_india_locations(api_key())
    print(f"India locations from API : {len(locations)}")

    candidates = [loc for loc in locations if in_bbox(loc, bbox)]
    print(f"inside UP bbox           : {len(candidates)}")

    rows = []
    dropped_not_up = 0
    for loc in candidates:
        sensors = sensors_by_parameter(loc)
        if "pm25" not in sensors:
            continue
        city = city_of(loc)
        name = loc.get("name", "")
        if not is_uttar_pradesh(loc, name, city):
            dropped_not_up += 1
            continue
        coords = loc["coordinates"]
        rows.append(
            {
                "location_id": loc["id"],
                "station_name": loc.get("name", ""),
                "city": city,
                "region": region_of(city),
                "lat": coords["latitude"],
                "lon": coords["longitude"],
                "provider": (loc.get("provider") or {}).get("name", ""),
                "board": board_of(name),
                "has_pm25": True,
                "has_pm10": "pm10" in sensors,
                "pm25_sensor_id": sensors.get("pm25", ""),
                "pm10_sensor_id": sensors.get("pm10", ""),
                "n_days_total": "",
                "pct_coverage": "",
                "first_date": "",
                "last_date": "",
            }
        )
    print(f"dropped as not-UP        : {dropped_not_up}")
    print(f"UP stations with pm25    : {len(rows)}")

    years = list(range(start.year, end.year + 1))
    possible = (end - start).days + 1

    if not args.skip_coverage:
        def measure(row):
            per_year, dates = days_in_window(row["location_id"], start, end)
            for y in years:
                row[f"n_days_{y}"] = per_year.get(y, 0)
            row["n_days_total"] = len(dates)
            row["pct_coverage"] = round(100 * len(dates) / possible, 1)
            row["first_date"] = dates[0] if dates else ""
            row["last_date"] = dates[-1] if dates else ""

        with ThreadPoolExecutor(max_workers=12) as pool:
            list(
                tqdm(
                    pool.map(measure, rows),
                    total=len(rows),
                    desc="checking archive coverage",
                    unit="station",
                )
            )
    else:
        for row in rows:
            for y in years:
                row[f"n_days_{y}"] = ""

    fields = BASE_FIELDS + [f"n_days_{y}" for y in years] + TAIL_FIELDS
    rows.sort(key=lambda r: -(r["n_days_total"] or 0) if r["n_days_total"] != "" else 0)
    META.mkdir(parents=True, exist_ok=True)
    out = META / "up_station_inventory.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"\nwrote {out.relative_to(ROOT)}  ({len(rows)} stations)")
    by_region: dict[str, int] = {}
    for r in rows:
        by_region[r["region"]] = by_region.get(r["region"], 0) + 1
    print("by region:", dict(sorted(by_region.items())))
    unknown = sorted({r["city"] for r in rows if r["region"] == "other"})
    if unknown:
        print(f"\ncities tagged 'other' -- review these ({len(unknown)}):")
        for c in unknown:
            print(f"  {c}")


if __name__ == "__main__":
    main()
