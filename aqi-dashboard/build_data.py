#!/usr/bin/env python3
"""
build_data.py -- Phase 1 data preparation for the UP air-quality dashboard.

Reads everything from input/ and geo/ and writes compact, static assets into
dashboard/data/. The dashboard is a pure static site: it never computes
anything that is not already in these files, and these files contain only
measured values.

NOTHING IN HERE ESTIMATES, INTERPOLATES OR SIMULATES PM2.5. The only derived
quantities are plain aggregates of measured station values (count, mean, max)
over the stations that actually reported on a given day, and they are labelled
as such in the UI.

Inputs
  input/pm_daily.csv              daily station means (CPCB/UPPCB via OpenAQ)
  input/stations.csv              the 23 study stations
  input/up_station_inventory.csv  all 73 UP CAAQMS stations
  input/insat/*.h5                INSAT-3DS 3SIMG_L2G_AOD granules (MOSDAC)
  geo/geoBoundaries-IND-ADM1_simplified.geojson
  geo/geoBoundaries-IND-ADM2_simplified.geojson
      geoBoundaries gbOpen release, https://www.geoboundaries.org/
      (CC-BY 4.0). ADM1 = states, ADM2 = districts, whole of India; this
      script clips both to Uttar Pradesh. Re-download with fetch_geo.py.

Outputs (dashboard/data/)
  meta.json          period, date list, headline counts, AOD provenance
  stations.json      23 study stations + their full daily series
  inventory.json     all 73 UP stations (used for the coverage-gap test)
  daily.json         per-date aggregates of the 23 study stations
  up_districts.geojson   75 UP districts + station counts
  up_state.geojson       UP outline
  aod/<YYYY-MM-DD>.png   one INSAT-3DS raster per day with a granule,
                         clipped to UP; no PNG at all for a day with none
  aod_index.json     per-day granule, acquisition time and over-UP statistics
  aod.json           shared raster metadata: bounds, colour ramp, provenance

Run:  python build_data.py
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from collections import defaultdict
from datetime import date, timedelta

import h5py
import numpy as np
from PIL import Image
from shapely.geometry import Point, box, shape

ROOT = os.path.dirname(os.path.abspath(__file__))
IN = os.path.join(ROOT, "input")
GEO = os.path.join(ROOT, "geo")
OUT = os.path.join(ROOT, "dashboard", "data")
# INSAT granule folder: input/insat by default; set AQI_INSAT_DIR to the MOSDAC
# bulk-order folder (read-only) to render an AOD raster for every study day.
INSAT_DIR = os.environ.get("AQI_INSAT_DIR", os.path.join(IN, "insat"))
STUDY = ("2025-03-01", "2026-09-30")
# Model export written by aqi-intern/src/predict_grid.py (or the no-ERA5 export step).
EXPORT = os.environ.get("AQI_EXPORT_DIR", os.path.join(ROOT, "..", "aqi-intern", "data", "processed", "dashboard_export"))

# ---------------------------------------------------------------------------
# CPCB PM2.5 sub-index breakpoints (24-h average, ug/m3). National Air Quality
# Index, CPCB 2014. These are PM2.5 bands only -- the full AQI is the worst
# sub-index across eight pollutants, several of which a satellite cannot see,
# which is why this project reports PM2.5 categories and not an AQI number.
# ---------------------------------------------------------------------------
CATEGORIES = [
    {"name": "Good",         "lo": 0,   "hi": 30,   "color": "#009966"},
    {"name": "Satisfactory", "lo": 31,  "hi": 60,   "color": "#A3C853"},
    {"name": "Moderate",     "lo": 61,  "hi": 90,   "color": "#FFDE33"},
    {"name": "Poor",         "lo": 91,  "hi": 120,  "color": "#FF9933"},
    {"name": "Very Poor",    "lo": 121, "hi": 250,  "color": "#CC0033"},
    {"name": "Severe",       "lo": 251, "hi": None, "color": "#8B2F8F"},
]

# geoBoundaries carries the older district names for several UP districts.
# Map them to the names currently used by the Government of Uttar Pradesh,
# keeping the source name as an alias so the join back to geoBoundaries stays
# traceable.
DISTRICT_RENAMES = {
    "Allahabad": "Prayagraj",
    "Faizabad": "Ayodhya",
    "Jyotiba Phule Nagar": "Amroha",
    "Mahamaya Nagar": "Hathras",
    "Kanshiram Nagar": "Kasganj",
    "Sant Ravidas Nagar (Bhadohi)": "Bhadohi",
    "Samli": "Shamli",
    "Bara Banki": "Barabanki",
    "Mahrajganj": "Maharajganj",
    "Kheri": "Lakhimpur Kheri",
    "Shrawasti": "Shravasti",
}

AOD_FILL = -999.0
AOD_MAX = 1.0          # colour-ramp ceiling; values above are clamped
AOD_SUPERSAMPLE = 8    # render factor, so the clip to the UP outline is crisp
                       # while the AOD pixels stay at their native 0.1 deg
AOD_SUBDIR = "aod"     # dashboard/data/aod/<YYYY-MM-DD>.png, one per day

# 3SIMG_15NOV2025_0800_L2G_AOD_V01R00.h5 -> 15 Nov 2025, 08:00 UTC. The
# filename is only used to group the granules by day before they are opened;
# every value written out is re-read from the file's own attributes.
AOD_NAME_RE = re.compile(
    r"_(\d{2})([A-Z]{3})(\d{4})_(\d{2})(\d{2})_L2G_AOD", re.IGNORECASE)
MONTH3 = {m: i + 1 for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
     "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}

# The day the dashboard opens on, and the day aod.json describes.
DEFAULT_DATE = "2025-11-15"


def log(msg: str) -> None:
    print(msg, flush=True)


def _txt(v, default=""):
    """HDF5 attributes come back as bytes or as 0-d/1-element arrays of bytes."""
    if v is None:
        return default
    if isinstance(v, np.ndarray):
        v = v.reshape(-1)[0] if v.size else default
    if isinstance(v, (bytes, bytearray, np.bytes_)):
        return v.decode("utf-8", "replace").strip()
    return str(v).strip()


def fnum(s: str):
    s = (s or "").strip()
    if s == "":
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return None if v != v else v


def r1(v):
    return None if v is None else round(v, 1)


def category_index(pm):
    """Index into CATEGORIES, or None. Bands are on integers; a value of e.g.
    30.4 is still Good, 30.6 rounds to 31 and is Satisfactory."""
    if pm is None:
        return None
    v = round(pm)
    for i, c in enumerate(CATEGORIES):
        if c["hi"] is None or v <= c["hi"]:
            return i
    return len(CATEGORIES) - 1


# ---------------------------------------------------------------------------
# Ground stations
# ---------------------------------------------------------------------------

def read_stations():
    with open(os.path.join(IN, "stations.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        out.append({
            "id": int(r["location_id"]),
            "name": r["station_name"],
            "city": r["city"],
            "region": r["region"],
            "lat": float(r["lat"]),
            "lon": float(r["lon"]),
            "days": int(r["n_days_total"]),
            "coverage": float(r["pct_coverage"]),
        })
    out.sort(key=lambda s: (s["city"], s["name"]))
    return out


def read_inventory():
    with open(os.path.join(IN, "up_station_inventory.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        out.append({
            "id": int(r["location_id"]),
            "name": r["station_name"],
            "city": r["city"],
            "region": r["region"],
            "lat": float(r["lat"]),
            "lon": float(r["lon"]),
            "board": r.get("board", ""),
            "coverage": float(r["pct_coverage"]) if r.get("pct_coverage") else None,
        })
    return out


def read_daily():
    with open(os.path.join(IN, "pm_daily.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_station = defaultdict(dict)
    for r in rows:
        by_station[int(r["location_id"])][r["date"]] = {
            "pm25": fnum(r["pm25"]),
            "pm10": fnum(r["pm10"]),
            "t": fnum(r["temperature"]),
            "rh": fnum(r["relativehumidity"]),
            "h25": int(r["n_hours_pm25"]) if r["n_hours_pm25"] else None,
            "h10": int(r["n_hours_pm10"]) if r["n_hours_pm10"] else None,
        }
    return rows, by_station


def date_range(d0: str, d1: str):
    a = date.fromisoformat(d0)
    b = date.fromisoformat(d1)
    out = []
    while a <= b:
        out.append(a.isoformat())
        a += timedelta(days=1)
    return out


# ---------------------------------------------------------------------------
# Geography
# ---------------------------------------------------------------------------

def load_up_geometry():
    p1 = os.path.join(GEO, "geoBoundaries-IND-ADM1_simplified.geojson")
    p2 = os.path.join(GEO, "geoBoundaries-IND-ADM2_simplified.geojson")
    for p in (p1, p2):
        if not os.path.exists(p):
            sys.exit(
                "missing %s\nRun  python fetch_geo.py  once (needs network) to "
                "download the geoBoundaries files." % p
            )
    with open(p1, encoding="utf-8") as fh:
        adm1 = json.load(fh)
    with open(p2, encoding="utf-8") as fh:
        adm2 = json.load(fh)

    up_feat = next(f for f in adm1["features"]
                   if f["properties"]["shapeName"] == "Uttar Pradesh")
    up_geom = shape(up_feat["geometry"])
    if not up_geom.is_valid:
        up_geom = up_geom.buffer(0)

    districts = []
    for f in adm2["features"]:
        g = shape(f["geometry"])
        if not g.is_valid:
            g = g.buffer(0)
        if g.area <= 0:
            continue
        # A district belongs to UP if the majority of its area is inside the
        # UP state polygon. On this release the split is unambiguous: every
        # district is either >97% inside or <5% inside, nothing in between.
        if g.intersection(up_geom).area / g.area > 0.5:
            src = f["properties"]["shapeName"]
            districts.append({
                "src_name": src,
                "name": DISTRICT_RENAMES.get(src, src),
                "geom": g,
            })
    districts.sort(key=lambda d: d["name"])
    return up_feat, up_geom, districts


def assign_stations(districts, inventory):
    """Point-in-polygon: which UP districts contain at least one CAAQMS
    station, over the full 73-station inventory."""
    for d in districts:
        d["stations"] = []
    unplaced = []
    for st in inventory:
        p = Point(st["lon"], st["lat"])
        for d in districts:
            if d["geom"].contains(p):
                d["stations"].append(st)
                break
        else:
            unplaced.append(st)
    return unplaced


# ---------------------------------------------------------------------------
# INSAT-3DS AOD raster
# ---------------------------------------------------------------------------

# The ramp never goes fully transparent: a retrieved pixel of AOD 0.0 still
# gets alpha 0.30, so "thin haze" can never be confused with "no retrieval",
# which is the only fully transparent thing on the raster.
AOD_RAMP = [
    (0.00, (40, 54, 70), 0.30),
    (0.15, (62, 80, 98), 0.42),
    (0.35, (106, 128, 148), 0.58),
    (0.55, (160, 180, 196), 0.70),
    (0.75, (211, 223, 232), 0.78),
    (1.00, (255, 255, 255), 0.84),
]


def ramp_lookup(n=256):
    """Pre-compute the AOD colour ramp as an (n, 4) uint8 table. A neutral
    haze ramp (dark slate -> white) on purpose: it must not be mistaken for
    any of the categorical CPCB PM2.5 colours."""
    xs = np.array([s[0] for s in AOD_RAMP])
    cols = np.array([s[1] for s in AOD_RAMP], dtype=float)
    alphas = np.array([s[2] for s in AOD_RAMP])
    t = np.linspace(0, 1, n)
    rgba = np.zeros((n, 4), dtype=np.uint8)
    for ch in range(3):
        rgba[:, ch] = np.clip(np.interp(t, xs, cols[:, ch]), 0, 255).astype(np.uint8)
    rgba[:, 3] = np.clip(np.interp(t, xs, alphas) * 255, 0, 255).astype(np.uint8)
    return rgba


def scan_granules():
    """Group every .h5 in input/insat/ by acquisition day.

    -> {"2025-11-15": [("05:30", "3SIMG_15NOV2025_0530_..."), ...], ...}

    The study period has one INSAT-3DS day in this build and will have up to
    579 once the MOSDAC bulk download lands; days with no granule simply do
    not appear, and nothing downstream invents one for them."""
    d = INSAT_DIR
    if not os.path.isdir(d):
        sys.exit("missing %s -- the INSAT-3DS granules go here" % d)
    by_day = defaultdict(list)
    skipped = []
    for name in sorted(os.listdir(d)):
        if not name.lower().endswith(".h5"):
            continue
        m = AOD_NAME_RE.search(name)
        if not m or m.group(2).upper() not in MONTH3:
            skipped.append(name)
            continue
        dd, mon, yyyy, hh, mi = m.groups()
        iso = "%s-%02d-%s" % (yyyy, MONTH3[mon.upper()], dd)
        by_day[iso].append(("%s:%s" % (hh, mi), name))
    if skipped:
        log("  WARNING: %d file(s) in input/insat/ did not match the "
            "3SIMG_<DDMMMYYYY>_<HHMM>_L2G_AOD naming and were ignored: %s"
            % (len(skipped), ", ".join(skipped[:4]) + ("..." if len(skipped) > 4 else "")))
    for v in by_day.values():
        v.sort()
    return dict(by_day)


def aod_grid(up_geom, lat, lon):
    """Everything about the raster that is the same for every granule: the
    window over UP, the overlay bounds, and the two inside-UP masks.

    Computed once and reused for all days -- the INSAT-3DS L2G product is on a
    fixed 0.1 deg grid, so the bounds in aod_index.json are day-independent."""
    # latitude is DESCENDING (row 0 = north edge). Keep it that way: PNG row 0
    # is the top of the image, which is also north, so no flip is needed. The
    # bug this avoids is "sort the axis ascending, then paste the image" --
    # that would mirror the raster about the equator-ward axis.
    assert lat[0] > lat[-1], "expected descending latitude"
    assert lon[0] < lon[-1], "expected ascending longitude"

    minx, miny, maxx, maxy = up_geom.bounds
    pad = 0.2
    ri = np.where((lat >= miny - pad) & (lat <= maxy + pad))[0]
    ci = np.where((lon >= minx - pad) & (lon <= maxx + pad))[0]
    slat = lat[ri[0]:ri[-1] + 1]
    slon = lon[ci[0]:ci[-1] + 1]

    dlat = abs(float(slat[1] - slat[0]))
    dlon = abs(float(slon[1] - slon[0]))
    # Cell edges, not centres: an image overlay is placed by its outer edge.
    north = float(slat[0]) + dlat / 2
    south = float(slat[-1]) - dlat / 2
    west = float(slon[0]) - dlon / 2
    east = float(slon[-1]) + dlon / 2

    h, w = len(slat), len(slon)
    k = AOD_SUPERSAMPLE
    from shapely import contains_xy  # shapely >= 2.0, vectorised

    # native-resolution mask, for the over-UP statistics
    cx, cy = np.meshgrid(slon, slat)
    coarse_in = contains_xy(up_geom, cx.ravel(), cy.ravel()).reshape(cy.shape)

    # fine mask, so the clip to the state edge is smooth even though the AOD
    # pixels stay 0.1 deg blocky
    ys = north - (np.arange(h * k) + 0.5) * (dlat / k)
    xs = west + (np.arange(w * k) + 0.5) * (dlon / k)
    gx, gy = np.meshgrid(xs, ys)
    fine_in = contains_xy(up_geom, gx.ravel(), gy.ravel()).reshape(gx.shape)

    return {
        "rows": (int(ri[0]), int(ri[-1]) + 1),
        "cols": (int(ci[0]), int(ci[-1]) + 1),
        "slat": slat, "slon": slon, "w": w, "h": h,
        "grid_deg": round(dlat, 3),
        "bounds": {"north": north, "south": south, "west": west, "east": east},
        "image": {"width": w * k, "height": h * k, "native": [int(w), int(h)]},
        "coarse_in": coarse_in,
        "fine_in": fine_in,
        "table": ramp_lookup(),
    }


def read_granule(path, grid=None):
    """The AOD window over UP plus the file's own attributes. With no grid yet
    the whole lat/lon axis comes back so the caller can build one."""
    with h5py.File(path, "r") as fh:
        gattr = dict(fh.attrs)
        if grid is None:
            lat = fh["latitude"][:]
            lon = fh["longitude"][:]
            return None, lat, lon, gattr
        r0, r1 = grid["rows"]
        c0, c1 = grid["cols"]
        lat = fh["latitude"][r0:r1]
        lon = fh["longitude"][c0:c1]
        sub = fh["AOD"][0, r0:r1, c0:c1].astype(np.float32)
    # Every granule must sit on the same grid, or the single set of overlay
    # bounds in aod_index.json would be wrong for some days.
    if (lat.shape != grid["slat"].shape or lon.shape != grid["slon"].shape
            or abs(float(lat[0] - grid["slat"][0])) > 1e-6
            or abs(float(lon[0] - grid["slon"][0])) > 1e-6):
        sys.exit("%s is on a different grid from the first granule; the "
                 "shared overlay bounds would be wrong." % os.path.basename(path))
    return sub, lat, lon, gattr


def aod_stats(sub, grid):
    """Valid-retrieval statistics over the UP polygon only, at native 0.1 deg."""
    in_up = sub[(sub != AOD_FILL) & grid["coarse_in"]]
    total = int(grid["coarse_in"].sum())
    return {
        "valid_px": int(in_up.size),
        "total_px": total,
        "valid_pct": round(100 * float(in_up.size) / max(1, total), 1),
        "min": round(float(in_up.min()), 3) if in_up.size else None,
        "median": round(float(np.median(in_up)), 3) if in_up.size else None,
        "p95": round(float(np.percentile(in_up, 95)), 3) if in_up.size else None,
        "max": round(float(in_up.max()), 3) if in_up.size else None,
    }


def render_aod_png(sub, grid, path):
    k = AOD_SUPERSAMPLE
    big = np.repeat(np.repeat(sub, k, axis=0), k, axis=1)
    big_valid = np.repeat(np.repeat(sub != AOD_FILL, k, axis=0), k, axis=1)
    idx = (np.clip(big / AOD_MAX, 0, 1) * 255).astype(np.uint8)
    rgba = grid["table"][idx]
    rgba[..., 3] = np.where(big_valid & grid["fine_in"], rgba[..., 3], 0)
    Image.fromarray(rgba, mode="RGBA").save(path, optimize=True)


def build_aod(up_geom):
    """One PNG per day that has a granule, plus the index the dashboard reads.

    For each day the granule with the best valid-pixel coverage over the UP
    polygon is the one rendered -- the same test that picked 08:00 by hand for
    15 Nov 2025. Days with no granule get no PNG and no index entry: the
    dashboard draws nothing on them rather than carrying another day forward.
    """
    by_day = {k: v for k, v in scan_granules().items() if STUDY[0] <= k <= STUDY[1]}
    if not by_day:
        sys.exit("no INSAT-3DS granules found in %s" % INSAT_DIR)

    png_dir = os.path.join(OUT, AOD_SUBDIR)
    os.makedirs(png_dir, exist_ok=True)

    grid = None
    days = {}
    shared = {}
    loud = len(by_day) <= 31

    for n_done, iso in enumerate(sorted(by_day), 1):
        best = None            # (valid_px, time, name, sub, attrs)
        candidates = []
        for hhmm, name in by_day[iso]:
            path = os.path.join(INSAT_DIR, name)
            if grid is None:
                _, lat, lon, gattr = read_granule(path)
                grid = aod_grid(up_geom, lat, lon)
                shared = {
                    "product": "3SIMG_L2G_AOD",
                    "satellite": _txt(gattr.get("Satellite_Name"), "INSAT-3DS"),
                    "source": "ISRO MOSDAC",
                }
            sub, _, _, gattr = read_granule(path, grid)
            st = aod_stats(sub, grid)
            candidates.append([hhmm, st["valid_pct"]])
            if best is None or st["valid_px"] > best[0]:
                best = (st["valid_px"], hhmm, name, sub, gattr, st)

        _, hhmm, name, sub, gattr, st = best
        # The day in the file's own attributes wins over the day in its name.
        acq = _txt(gattr.get("Acquisition_Date"), "")
        m = re.match(r"^(\d{2})([A-Z]{3})(\d{4})$", acq.upper())
        if m and MONTH3.get(m.group(2)):
            attr_iso = "%s-%02d-%s" % (m.group(3), MONTH3[m.group(2)], m.group(1))
            if attr_iso != iso:
                log("  WARNING: %s is named %s but its Acquisition_Date is %s; "
                    "using %s" % (name, iso, attr_iso, attr_iso))
                iso = attr_iso

        gmt = _txt(gattr.get("Acquisition_Time_in_GMT"), "")
        time_utc = gmt[:2] + ":" + gmt[2:4] if re.fullmatch(r"\d{4}", gmt) else hhmm

        render_aod_png(sub, grid, os.path.join(png_dir, iso + ".png"))
        days[iso] = {
            "file": name,
            "png": iso + ".png",
            "time_utc": time_utc,
            "acq_start": _txt(gattr.get("Acquisition_Start_Time"), ""),
            "acq_end": _txt(gattr.get("Acquisition_End_Time"), ""),
            "n_granules": len(by_day[iso]),
            "candidates": candidates,
            "stats_over_up": st,
        }
        if loud:
            log("  %s  %s UTC  (best of %d)  %4.1f%% of UP  median %s  max %s"
                % (iso, days[iso]["time_utc"], len(candidates), st["valid_pct"],
                   st["median"], st["max"]))
        elif n_done % 25 == 0 or n_done == len(by_day):
            log("  %d / %d days rendered" % (n_done, len(by_day)))

    dates = sorted(days)
    index = {
        "note": "One INSAT-3DS granule per day, the one with the best valid-"
                "pixel coverage over Uttar Pradesh. Days absent from `days` "
                "have no granule and are drawn as nothing -- no raster is ever "
                "carried forward to a day it was not measured on.",
        "dir": "data/" + AOD_SUBDIR + "/",
        "grid_deg": grid["grid_deg"],
        "bounds": grid["bounds"],          # identical for every day
        "image": grid["image"],
        "fill_value": AOD_FILL,
        "scale_max": AOD_MAX,
        "n_days": len(dates),
        "first": dates[0],
        "last": dates[-1],
        "days": days,
        **shared,
    }
    with open(os.path.join(OUT, "aod_index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, separators=(",", ":"))

    # aod.json keeps its Phase 1 shape: the shared metadata the legend needs
    # (ramp, grid, fill value, product, bounds) plus the default day, so the
    # legend's ramp code is unchanged by the move to one raster per day.
    pick = DEFAULT_DATE if DEFAULT_DATE in days else max(
        days, key=lambda d: days[d]["stats_over_up"]["valid_px"])
    d0 = days[pick]
    meta = {
        "file": d0["file"],
        "product": shared["product"],
        "satellite": shared["satellite"],
        "acq_date": pick,
        "acq_time_utc": d0["time_utc"],
        "acq_start": d0["acq_start"],
        "acq_end": d0["acq_end"],
        "source": shared["source"],
        "grid_deg": grid["grid_deg"],
        "bounds": grid["bounds"],
        "image": grid["image"],
        "fill_value": AOD_FILL,
        "scale_max": AOD_MAX,
        "ramp": [{"t": s[0], "rgb": list(s[1]), "a": s[2]} for s in AOD_RAMP],
        "stats_over_up": d0["stats_over_up"],
        "index": "aod_index.json",
        "n_days": len(dates),
    }
    with open(os.path.join(OUT, "aod.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)

    # Drop anything left over from an earlier build: the single-day aod.png,
    # and PNGs for days whose granule is no longer in input/insat/.
    stale = os.path.join(OUT, "aod.png")
    if os.path.exists(stale):
        os.remove(stale)
        log("  removed the old single-day aod.png")
    keep = {v["png"] for v in days.values()}
    for f in os.listdir(png_dir):
        if f.endswith(".png") and f not in keep:
            os.remove(os.path.join(png_dir, f))

    return meta, index


# ---------------------------------------------------------------------------
# GeoJSON writing
# ---------------------------------------------------------------------------

def geom_mapping(g, tol=0.0015):
    """Simplify for transport. 0.0015 deg is ~165 m, well under one screen
    pixel at the zoom levels this map uses, and preserve_topology keeps the
    polygons closed and non-self-intersecting."""
    s = g.simplify(tol, preserve_topology=True)
    if s.is_empty:
        s = g
    from shapely.geometry import mapping
    return json.loads(json.dumps(mapping(s)))


def round_coords(obj, nd=4):
    if isinstance(obj, (int, float)):
        return round(obj, nd)
    if isinstance(obj, list):
        return [round_coords(x, nd) for x in obj]
    if isinstance(obj, tuple):
        return [round_coords(x, nd) for x in obj]
    if isinstance(obj, dict):
        return {k: round_coords(v, nd) for k, v in obj.items()}
    return obj


# ---------------------------------------------------------------------------

def copy_model_export():
    """dashboard/data/model.json: performance metrics and run type, copied from
    the modelling pipeline's export. Absent export -> {"available": false}."""
    src = os.path.join(EXPORT, "model_meta.json")
    meta = {"available": False}
    if os.path.exists(src):
        with open(src, encoding="utf-8") as fh:
            meta = json.load(fh)
        meta["available"] = True
        log("  model export: %s (%s)" % (src, meta.get("run_type", "?")))
    else:
        log("  no model export at %s" % src)
    with open(os.path.join(OUT, "model.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    return meta


MODEL_SUPERSAMPLE = 4   # 0.1 deg cells drawn as 4x4 px blocks so they stay square when scaled
MODEL_ALPHA = 200


def build_model_layer():
    """dashboard/data/model/<date>.png + model_index.json: the final model's daily
    PM2.5 estimate for every 0.1 deg grid cell, coloured by CPCB category.

    Read from the modelling pipeline's grid_predictions.parquet (PG-KAN-GP).
    Cells outside the modelled grid stay transparent. Absent file -> no layer."""
    src = os.path.join(EXPORT, "..", "grid_predictions.parquet")
    cells_src = os.path.join(EXPORT, "..", "grid_cells.parquet")
    idx_path = os.path.join(OUT, "model_index.json")
    if not (os.path.exists(src) and os.path.exists(cells_src)):
        log("  no grid predictions at %s -> model layer not built" % src)
        if os.path.exists(idx_path):
            os.remove(idx_path)
        return None
    import pandas as pd
    cells = pd.read_parquet(cells_src)[["cell_id", "lat", "lon"]]
    pred = pd.read_parquet(src, columns=["cell_id", "date", "pm25"])
    d = 0.1
    north_c, west_c = cells.lat.max(), cells.lon.min()
    cells["r"] = np.rint((north_c - cells.lat) / d).astype(int)
    cells["c"] = np.rint((cells.lon - west_c) / d).astype(int)
    h, w = int(cells.r.max()) + 1, int(cells.c.max()) + 1
    rc = cells.set_index("cell_id")[["r", "c"]]
    cats = json.load(open(os.path.join(OUT, "meta.json"), encoding="utf-8"))["categories"]
    edges = [c["hi"] for c in cats if c["hi"] is not None]          # 30, 60, 90, 120, 250
    rgb = np.array([[int(c["color"][i:i + 2], 16) for i in (1, 3, 5)] for c in cats], dtype=np.uint8)
    out_dir = os.path.join(OUT, "model")
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.endswith(".png"):
            os.remove(os.path.join(out_dir, f))
    k = MODEL_SUPERSAMPLE
    days, stats = [], {}
    for day, g in pred.groupby("date"):
        iso = pd.Timestamp(day).strftime("%Y-%m-%d")
        pos = rc.loc[g.cell_id.values]
        ci = np.digitize(g.pm25.values, edges, right=True)            # CPCB bands, inclusive upper edges
        img = np.zeros((h, w, 4), dtype=np.uint8)
        img[pos.r.values, pos.c.values, :3] = rgb[ci]
        img[pos.r.values, pos.c.values, 3] = MODEL_ALPHA
        img = np.repeat(np.repeat(img, k, axis=0), k, axis=1)
        Image.fromarray(img, mode="RGBA").save(os.path.join(out_dir, iso + ".png"), optimize=True)
        days.append(iso)
        stats[iso] = {"mean": round(float(g.pm25.mean()), 1), "max": round(float(g.pm25.max()), 1),
                      "pct_poor_or_worse": round(100 * float((g.pm25 > 90).mean()), 1)}
    index = {"dir": "data/model/", "grid_deg": d,
             "bounds": {"north": float(north_c + d / 2), "south": float(north_c - (h - 0.5) * d),
                        "west": float(west_c - d / 2), "east": float(west_c + (w - 0.5) * d)},
             "n_cells": int(len(cells)), "days": days, "stats": stats,
             "source": "aqi-intern/data/processed/grid_predictions.parquet (PG-KAN-GP)"}
    with open(idx_path, "w", encoding="utf-8") as fh:
        json.dump(index, fh, separators=(",", ":"))
    log("  model layer: %d days, %d cells, %dx%d grid" % (len(days), len(cells), w, h))
    return index


def main():
    os.makedirs(OUT, exist_ok=True)
    copy_model_export()
    build_model_layer()

    log("reading ground data ...")
    stations = read_stations()
    inventory = read_inventory()
    rows, by_station = read_daily()
    all_dates = sorted({r["date"] for r in rows})
    dates = date_range(all_dates[0], all_dates[-1])
    didx = {d: i for i, d in enumerate(dates)}
    log("  %d study stations, %d rows, %d calendar days (%s -> %s)"
        % (len(stations), len(rows), len(dates), dates[0], dates[-1]))

    # -- per-station series ------------------------------------------------
    n = len(dates)
    for st in stations:
        rec = by_station.get(st["id"], {})
        pm25 = [None] * n
        pm10 = [None] * n
        temp = [None] * n
        rh = [None] * n
        h25 = [None] * n
        h10 = [None] * n
        for d, v in rec.items():
            i = didx.get(d)
            if i is None:
                continue
            pm25[i] = r1(v["pm25"])
            pm10[i] = r1(v["pm10"])
            temp[i] = r1(v["t"])
            rh[i] = r1(v["rh"])
            h25[i] = v["h25"]
            h10[i] = v["h10"]
        st["series"] = {"pm25": pm25, "pm10": pm10, "t": temp, "rh": rh,
                        "h25": h25, "h10": h10}
        vals = [v for v in pm25 if v is not None]
        st["pm25_mean"] = r1(sum(vals) / len(vals)) if vals else None
        st["pm25_max"] = max(vals) if vals else None
        st["n_days"] = len(vals)

    # -- geography ---------------------------------------------------------
    log("clipping geoBoundaries to Uttar Pradesh ...")
    up_feat, up_geom, districts = load_up_geometry()
    unplaced = assign_stations(districts, inventory)
    if unplaced:
        log("  WARNING: %d inventory stations fell outside every UP district: %s"
            % (len(unplaced), [s["name"] for s in unplaced]))
    with_station = [d for d in districts if d["stations"]]
    without = [d for d in districts if not d["stations"]]

    study_ids = {s["id"] for s in stations}
    dfeatures = []
    for d in districts:
        n_st = len(d["stations"])
        n_study = sum(1 for s in d["stations"] if s["id"] in study_ids)
        props = {
            "name": d["name"],
            "src_name": d["src_name"],
            "renamed": d["name"] != d["src_name"],
            "n_stations": n_st,
            "n_study_stations": n_study,
            "has_station": n_st > 0,
            "station_names": [s["name"] for s in d["stations"]],
        }
        dfeatures.append({"type": "Feature", "properties": props,
                          "geometry": round_coords(geom_mapping(d["geom"]))})
    with open(os.path.join(OUT, "up_districts.geojson"), "w", encoding="utf-8") as fh:
        json.dump({"type": "FeatureCollection",
                   "source": "geoBoundaries gbOpen IND ADM2 (CC-BY 4.0), "
                             "clipped to Uttar Pradesh by build_data.py",
                   "features": dfeatures}, fh, separators=(",", ":"))

    # Neighbouring states, clipped to a window around UP. These are what make
    # the map read as a map when there is no tile basemap: without them UP
    # floats on an empty background.
    with open(os.path.join(GEO, "geoBoundaries-IND-ADM1_simplified.geojson"),
              encoding="utf-8") as fh:
        adm1 = json.load(fh)
    minx, miny, maxx, maxy = up_geom.bounds
    pad = 2.2
    window = box(minx - pad, miny - pad, maxx + pad, maxy + pad)
    ctx_features = []
    for f in adm1["features"]:
        nm = f["properties"]["shapeName"]
        if nm == "Uttar Pradesh":
            continue
        g = shape(f["geometry"])
        if not g.is_valid:
            g = g.buffer(0)
        if not g.intersects(window):
            continue
        clipped = g.intersection(window)
        if clipped.is_empty or clipped.area < 0.02:
            continue
        ctx_features.append({
            "type": "Feature",
            "properties": {"name": nm},
            "geometry": round_coords(geom_mapping(clipped, tol=0.01), 3),
        })
    with open(os.path.join(OUT, "up_context.geojson"), "w", encoding="utf-8") as fh:
        json.dump({"type": "FeatureCollection",
                   "source": "geoBoundaries gbOpen IND ADM1 (CC-BY 4.0), "
                             "neighbouring states clipped to a window around UP",
                   "features": ctx_features}, fh, separators=(",", ":"))
    log("  context states: %s" % ", ".join(f["properties"]["name"] for f in ctx_features))

    state_geom = round_coords(geom_mapping(up_geom, tol=0.0015))
    with open(os.path.join(OUT, "up_state.geojson"), "w", encoding="utf-8") as fh:
        json.dump({"type": "FeatureCollection",
                   "source": "geoBoundaries gbOpen IND ADM1 (CC-BY 4.0)",
                   "features": [{"type": "Feature",
                                 "properties": {"name": "Uttar Pradesh"},
                                 "geometry": state_geom}]},
                  fh, separators=(",", ":"))

    # Tag each study station with the district it falls in, for the tooltip.
    dist_of = {}
    for d in districts:
        for s in d["stations"]:
            dist_of[s["id"]] = d["name"]
    for st in stations:
        st["district"] = dist_of.get(st["id"], "")
    for st in inventory:
        st["district"] = dist_of.get(st["id"], "")
        st["in_study"] = st["id"] in study_ids

    # -- per-day aggregates of measured values ------------------------------
    daily = []
    for i, d in enumerate(dates):
        vals = []
        for j, st in enumerate(stations):
            v = st["series"]["pm25"][i]
            if v is not None:
                vals.append((v, j))
        if vals:
            mean = sum(v for v, _ in vals) / len(vals)
            worst_v, worst_j = max(vals)
            poor_plus = sum(1 for v, _ in vals if round(v) >= 91)
            daily.append({
                "n": len(vals),
                "mean": round(mean, 1),
                "poor": poor_plus,
                "wi": worst_j,
                "wv": round(worst_v, 1),
            })
        else:
            daily.append({"n": 0, "mean": None, "poor": 0, "wi": None, "wv": None})

    with open(os.path.join(OUT, "daily.json"), "w", encoding="utf-8") as fh:
        json.dump(daily, fh, separators=(",", ":"))

    slim = [{k: v for k, v in st.items() if k != "geom"} for st in stations]
    with open(os.path.join(OUT, "stations.json"), "w", encoding="utf-8") as fh:
        json.dump(slim, fh, separators=(",", ":"))
    with open(os.path.join(OUT, "inventory.json"), "w", encoding="utf-8") as fh:
        json.dump(inventory, fh, separators=(",", ":"))

    # -- satellite ---------------------------------------------------------
    log("rendering INSAT-3DS AOD rasters, one per day ...")
    aod_meta, aod_index = build_aod(up_geom)
    in_period = [d for d in aod_index["days"] if d in didx]
    log("  %d day%s with a granule, %s -> %s; %d of the %d study days (%.1f%%)"
        % (aod_index["n_days"], "" if aod_index["n_days"] == 1 else "s",
           aod_index["first"], aod_index["last"],
           len(in_period), len(dates), 100 * len(in_period) / len(dates)))
    outside = sorted(set(aod_index["days"]) - set(didx))
    if outside:
        log("  WARNING: %d granule day(s) fall outside the study period and "
            "will not be reachable from the slider: %s"
            % (len(outside), ", ".join(outside[:6]) + ("..." if len(outside) > 6 else "")))

    # -- meta --------------------------------------------------------------
    station_days = sum(1 for r in rows if (r["pm25"] or "").strip() != "")
    mean_cov = sum(s["coverage"] for s in stations) / len(stations)
    meta = {
        "project": "AI-Based Air Quality Estimation for Regions Without "
                   "Ground Monitoring Stations",
        "region": "Uttar Pradesh, India",
        "period": {"start": dates[0], "end": dates[-1], "days": len(dates)},
        "dates": dates,
        "default_date": DEFAULT_DATE,
        "categories": CATEGORIES,
        "network": {
            "study_stations": len(stations),
            "inventory_stations": len(inventory),
            "station_days": station_days,
            "mean_coverage_pct": round(mean_cov, 1),
        },
        "districts": {
            "total": len(districts),
            "with_station": len(with_station),
            "without_station": len(without),
            "without_list": [d["name"] for d in without],
            "with_list": [{"name": d["name"], "n": len(d["stations"])}
                          for d in with_station],
        },
        "aod": dict(
            {k: aod_meta[k] for k in
             ("product", "satellite", "source", "grid_deg", "bounds",
              "scale_max")},
            days_with_granule=aod_index["n_days"],
            days_in_period=len(in_period),
            first=aod_index["first"], last=aod_index["last"],
            default_day={k: aod_meta[k] for k in
                         ("file", "acq_date", "acq_time_utc", "stats_over_up")},
        ),
        "sources": {
            "ground": "CPCB/UPPCB CAAQMS via OpenAQ archive",
            "satellite": "ISRO MOSDAC, INSAT-3DS 3SIMG_L2G_AOD",
            "boundaries": "geoBoundaries gbOpen IND ADM1/ADM2 (CC-BY 4.0)",
        },
        "phase": "Phase 1: ground-station pipeline complete",
    }
    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, separators=(",", ":"))

    # The packed image files would now be older than the PNGs just written, and
    # the app prefers them, so drop them: it then reads the PNGs directly.
    for name in ("aod_images.json", "model_images.json"):
        packed = os.path.join(OUT, name)
        if os.path.exists(packed):
            os.remove(packed)

    # -- report ------------------------------------------------------------
    log("")
    log("=" * 68)
    log("COVERAGE GAP  (point-in-polygon, all %d UP CAAQMS stations)" % len(inventory))
    log("=" * 68)
    log("  UP districts (geoBoundaries ADM2)      : %d" % len(districts))
    log("  with at least one monitoring station   : %d" % len(with_station))
    log("  with NO monitoring station             : %d  (%.0f%%)"
        % (len(without), 100 * len(without) / len(districts)))
    log("")
    log("  districts WITH a station:")
    for d in with_station:
        log("    %-24s %d station%s" % (d["name"], len(d["stations"]),
                                        "" if len(d["stations"]) == 1 else "s"))
    log("")
    log("  districts with NO station (%d):" % len(without))
    names = [d["name"] for d in without]
    for i in range(0, len(names), 3):
        log("    " + "".join("%-26s" % x for x in names[i:i + 3]).rstrip())
    log("")
    log("=" * 68)
    log("written to %s" % OUT)
    for f in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, f)
        if os.path.isdir(p):
            files = [x for x in os.listdir(p) if not x.startswith(".")]
            kb = sum(os.path.getsize(os.path.join(p, x)) for x in files) / 1024
            log("  %-24s %8.1f KB  (%d file%s)"
                % (f + "/", kb, len(files), "" if len(files) == 1 else "s"))
        else:
            log("  %-24s %8.1f KB" % (f, os.path.getsize(p) / 1024))


if __name__ == "__main__":
    main()
