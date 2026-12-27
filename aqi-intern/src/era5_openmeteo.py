"""Phase 2 fallback: ERA5 hourly from the Open-Meteo archive API (models=era5), used because the
CDS queue was not starting jobs. Checked against a CDS file for 2025-03 (t2m and BLH correlation
1.000, t2m within 0.07 C).

Free-tier rate limits allow ~5,000 weighted calls per hour, so the fields are taken at:
  - each station's own coordinates (Open-Meteo returns the nearest ERA5 0.25 deg node), and
  - a 1 deg node grid over Uttar Pradesh, interpolated bilinearly to the 0.1 deg cells.
Writes the same outputs as src/era5_extract.py:
  data/interim/era5_station_daily.parquet, data/interim/era5_grid_daily.parquet, reports/era5_ranges.md
Raw hourly responses are cached in data/raw/era5_openmeteo/ (one JSON per location).
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from era5_extract import CFG, ROOT, agg

URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = ["temperature_2m", "dew_point_2m", "wind_speed_10m", "wind_direction_10m",
          "surface_pressure", "precipitation", "boundary_layer_height"]
CACHE = ROOT / "data/raw/era5_openmeteo"
LOG = ROOT / "logs/era5_openmeteo.log"
START = (pd.Timestamp(CFG["study_start"]) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
END = pd.Timestamp(CFG["study_end"]).strftime("%Y-%m-%d")
PER_REQ = 8          # locations per request
PAUSE = 50           # seconds between requests (keeps well under 600 weighted calls / minute)


def log(msg):
    line = f"{pd.Timestamp.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def fetch(points):
    """points: list of (key, lat, lon). Cached per key."""
    todo = [p for p in points if not (CACHE / f"{p[0]}.json").exists()]
    log(f"{len(points)} locations, {len(todo)} to download")
    for i in range(0, len(todo), PER_REQ):
        chunk = todo[i:i + PER_REQ]
        params = dict(latitude=",".join(f"{p[1]:.4f}" for p in chunk), longitude=",".join(f"{p[2]:.4f}" for p in chunk),
                      start_date=START, end_date=END, hourly=",".join(HOURLY), models="era5",
                      timezone="GMT", wind_speed_unit="ms")
        for attempt in range(1, 6):
            r = requests.get(URL, params=params, timeout=300)
            if r.status_code == 200:
                break
            log(f"  HTTP {r.status_code} attempt {attempt}: {r.text[:200]}")
            time.sleep(70 * attempt)
        else:
            raise RuntimeError("Open-Meteo request failed 5 times")
        js = r.json(); js = js if isinstance(js, list) else [js]
        for p, j in zip(chunk, js):
            (CACHE / f"{p[0]}.json").write_text(json.dumps(j["hourly"]), encoding="utf-8")
        log(f"  {min(i + PER_REQ, len(todo))}/{len(todo)} done")
        if i + PER_REQ < len(todo):
            time.sleep(PAUSE)


def to_cds(keys):
    """Stack cached JSON into a (time, p) Dataset in CDS units (K, Pa, m, m/s components)."""
    H = [json.loads((CACHE / f"{k}.json").read_text(encoding="utf-8")) for k in keys]
    t = pd.to_datetime(H[0]["time"])
    A = lambda v: np.array([h[v] for h in H], dtype="float64").T  # (time, p)
    ws, wd = A("wind_speed_10m"), np.deg2rad(A("wind_direction_10m"))
    return xr.Dataset({"t2m": (("time", "p"), A("temperature_2m") + 273.15), "d2m": (("time", "p"), A("dew_point_2m") + 273.15),
                       "u10": (("time", "p"), -ws * np.sin(wd)), "v10": (("time", "p"), -ws * np.cos(wd)),
                       "sp": (("time", "p"), A("surface_pressure") * 100), "tp": (("time", "p"), A("precipitation") / 1000),
                       "blh": (("time", "p"), A("boundary_layer_height"))}, coords={"time": t})


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    st = pd.read_csv(ROOT / "stations.csv")[["location_id", "lat", "lon"]]
    cells = pd.read_parquet(ROOT / "data/processed/grid_cells.parquet")[["cell_id", "lat", "lon"]]
    lats = np.arange(np.floor(cells.lat.min()), np.ceil(cells.lat.max()) + 0.01, 1.0)
    lons = np.arange(np.floor(cells.lon.min()), np.ceil(cells.lon.max()) + 0.01, 1.0)
    nodes = [(f"node_{la:.2f}_{lo:.2f}", la, lo) for la in lats for lo in lons]
    stp = [(f"st_{r.location_id}", r.lat, r.lon) for r in st.itertuples()]
    log(f"period {START} -> {END}; {len(stp)} stations + {len(nodes)} 1-deg nodes")
    fetch(stp + nodes)

    s = agg(st.location_id.values, to_cds([p[0] for p in stp])).rename(columns={"id": "location_id"})
    g3 = to_cds([p[0] for p in nodes])
    T = g3.sizes["time"]
    grid = xr.Dataset({v: (("time", "latitude", "longitude"), g3[v].values.reshape(T, len(lats), len(lons)))
                       for v in g3.data_vars}, coords={"time": g3.time, "latitude": lats, "longitude": lons})
    la, lo = xr.DataArray(cells.lat.values, dims="p"), xr.DataArray(cells.lon.values, dims="p")
    g = agg(cells.cell_id.values, grid.interp(latitude=la, longitude=lo, method="linear")).rename(columns={"id": "cell_id"})
    keep = lambda x: x[(x.date >= pd.Timestamp(CFG["study_start"])) & (x.date <= pd.Timestamp(CFG["study_end"]))]
    s, g = keep(s), keep(g)
    s.to_parquet(ROOT / "data/interim/era5_station_daily.parquet", index=False)
    g.astype({c: "float32" for c in g.columns if c not in ("cell_id", "date")}).to_parquet(
        ROOT / "data/interim/era5_grid_daily.parquet", index=False)
    rng = s.describe().T[["min", "50%", "max"]].round(2)
    (ROOT / "reports/era5_ranges.md").write_text(
        "# ERA5 station-day ranges (source: Open-Meteo archive, models=era5)\n\n" + rng.to_markdown(), encoding="utf-8")
    log(f"station-days {len(s)}, cell-days {len(g)}")


if __name__ == "__main__":
    main()
