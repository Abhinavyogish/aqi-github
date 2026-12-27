"""Phase 1: INSAT-3DS L2G AOD -> daily station and grid features.

Outputs
  data/processed/grid_cells.parquet
  data/interim/insat_station_daily.parquet
  data/interim/insat_grid_daily.parquet
  reports/insat_saturation.md, reports/figures/insat_aod_hist.png
  reports/insat_coverage_station.csv / .md
"""
import json, re, sys, time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from shapely.geometry import shape, Point
from shapely.prepared import prep

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "config.yaml"))
IC = CFG["insat"]
ARCH = (ROOT / IC["archive_dir"]).resolve()
GEO = ROOT.parent / "aqi-dashboard" / "geo"
PAT = re.compile(r"3SIMG_(\d{2}[A-Z]{3}\d{4})_(\d{4})_L2G_AOD_V01R00\.h5$")
VMIN, VMAX = IC["aod_valid_range"]
CAP, CAPTOL = IC["cap_value"], IC["cap_tol"]
RADII = IC["radius_km"]
rng = np.random.default_rng(CFG["seed"])


def hav(lat1, lon1, lat2, lon2):
    r = np.pi / 180
    a = np.sin((lat2 - lat1) * r / 2) ** 2 + np.cos(lat1 * r) * np.cos(lat2 * r) * np.sin((lon2 - lon1) * r / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def list_files():
    rows = []
    for f in sorted(ARCH.rglob("*.h5")):
        m = PAT.search(f.name)
        if not m:
            continue
        t_utc = pd.to_datetime(m.group(1) + m.group(2), format="%d%b%Y%H%M")
        t_ist = t_utc + pd.Timedelta(minutes=330)
        rows.append(dict(path=str(f), t_utc=t_utc, t_ist=t_ist))
    df = pd.DataFrame(rows)
    df["date"] = df.t_ist.dt.normalize()
    hm = df.t_ist.dt.strftime("%H:%M")
    w0, w1 = IC["daytime_window_ist"]
    n0 = len(df)
    df = df[(hm >= w0) & (hm <= w1)]
    s0, s1 = pd.Timestamp(CFG["study_start"]), pd.Timestamp(CFG["study_end"])
    n1 = len(df)
    df = df[(df.date >= s0) & (df.date <= s1)]
    print(f"files: {n0} total, dropped {n0-n1} outside IST window {w0}-{w1}, "
          f"dropped {n1-len(df)} outside study period -> {len(df)}")
    return df.reset_index(drop=True)


def read_aod(path, sl):
    with h5py.File(path, "r") as h:
        a = h["AOD"][0, sl[0], sl[1]].astype(np.float32)
    a[(a == -999) | (a < VMIN) | (a > VMAX) | ~np.isfinite(a)] = np.nan
    return a


def main():
    t0 = time.time()
    files = list_files()
    with h5py.File(files.path.iloc[0], "r") as h:
        lat = h["latitude"][:].astype(np.float64)
        lon = h["longitude"][:].astype(np.float64)
    bb, mg = CFG["bbox"], IC["crop_margin_deg"]
    iy = np.where((lat >= bb["lat_min"] - mg) & (lat <= bb["lat_max"] + mg))[0]
    ix = np.where((lon >= bb["lon_min"] - mg) & (lon <= bb["lon_max"] + mg))[0]
    sl = (slice(iy[0], iy[-1] + 1), slice(ix[0], ix[-1] + 1))
    clat, clon = lat[sl[0]], lon[sl[1]]
    LON, LAT = np.meshgrid(clon, clat)
    print(f"crop: {len(clat)} x {len(clon)} pixels, lat {clat.min():.2f}..{clat.max():.2f}, lon {clon.min():.2f}..{clon.max():.2f}")

    # ---------- saturation check on a random sample ----------
    samp = files.sample(min(IC["saturation_sample_files"], len(files)), random_state=CFG["seed"])
    ubb = (LAT >= bb["lat_min"]) & (LAT <= bb["lat_max"]) & (LON >= bb["lon_min"]) & (LON <= bb["lon_max"])
    vals = []
    for p in samp.path:
        a = read_aod(p, sl)[ubb]
        vals.append(a[np.isfinite(a)])
    v = np.concatenate(vals)
    at_cap = np.abs(v - CAP) <= CAPTOL
    gt_cap = v > CAP + CAPTOL
    hist, edges = np.histogram(v, bins=np.arange(0, 5.01, 0.02))
    top = pd.Series(np.round(v, 3)).value_counts().head(5)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (ROOT / "reports/figures").mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(edges[:-1], hist, width=0.02, align="edge", color="#4a6fa5")
    ax.set_xlim(0, max(1.5, float(v.max()) + 0.05)); ax.set_xlabel("AOD (550 nm, unitless)"); ax.set_ylabel("pixel count")
    ax.set_title(f"INSAT-3DS AOD over UP bbox, {len(samp)} random files")
    fig.tight_layout(); fig.savefig(ROOT / "reports/figures/insat_aod_hist.png", dpi=150); plt.close(fig)
    cap_flag = at_cap.mean() > 0.01 and gt_cap.mean() < 0.001
    sat = ["# INSAT AOD saturation check", "",
           f"- sample: {len(samp)} random files (seed {CFG['seed']}), UP bbox, valid pixels: {len(v):,}",
           f"- global max of valid AOD: {v.max():.4f}; 99th pct {np.percentile(v,99):.3f}; median {np.median(v):.3f}",
           f"- share of pixels at {CAP}±{CAPTOL}: {at_cap.mean()*100:.2f}%",
           f"- share of pixels above {CAP+CAPTOL}: {gt_cap.mean()*100:.3f}%",
           f"- most frequent values: " + ", ".join(f"{k}: {c}" for k, c in top.items()),
           f"- verdict: {'retrieval appears CAPPED near ' + str(CAP) + ' -> aod_at_cap_frac feature kept' if cap_flag else 'no hard cap at ' + str(CAP) + ' detected (aod_at_cap_frac still computed for transparency)'}"]
    (ROOT / "reports/insat_saturation.md").write_text("\n".join(sat), encoding="utf-8")
    print("\n".join(sat[2:]))

    # ---------- UP grid cells ----------
    adm1 = json.load(open(GEO / "geoBoundaries-IND-ADM1_simplified.geojson", encoding="utf-8"))
    up = [shape(f["geometry"]) for f in adm1["features"] if f["properties"]["shapeName"].lower().startswith("uttar pradesh")]
    assert len(up) == 1, "UP polygon not found"
    upp = prep(up[0])
    adm2 = json.load(open(GEO / "geoBoundaries-IND-ADM2_simplified.geojson", encoding="utf-8"))
    dists = [(f["properties"]["shapeName"], shape(f["geometry"])) for f in adm2["features"]]
    dists = [(n, g) for n, g in dists if g.intersects(up[0]) and g.intersection(up[0]).area > 0.5 * g.area]
    dprep = [(n, prep(g), g) for n, g in dists]

    def district_of(la, lo):
        p = Point(lo, la)
        for n, pg, _ in dprep:
            if pg.contains(p):
                return n
        best = min(dists, key=lambda t: t[1].distance(p))  # border fallback
        return best[0]

    cells = []
    for i, la in enumerate(clat):
        for j, lo in enumerate(clon):
            if upp.contains(Point(lo, la)):
                cells.append(dict(iy=i, ix=j, lat=round(la, 3), lon=round(lo, 3)))
    cells = pd.DataFrame(cells)
    cells["district"] = [district_of(a, b) for a, b in zip(cells.lat, cells.lon)]
    inv = pd.read_csv(ROOT / "data/meta/up_station_inventory.csv")
    inv["district"] = [district_of(a, b) for a, b in zip(inv.lat, inv.lon)]
    inv[["location_id", "station_name", "lat", "lon", "district"]].to_csv(ROOT / "data/meta/station_districts.csv", index=False)
    mon = set(inv.district)
    cells["district_has_station"] = cells.district.isin(mon)
    cells.insert(0, "cell_id", np.arange(len(cells)))
    (ROOT / "data/processed").mkdir(parents=True, exist_ok=True)
    cells.to_parquet(ROOT / "data/processed/grid_cells.parquet", index=False)
    print(f"grid cells in UP: {len(cells)}; districts: {cells.district.nunique()} "
          f"(with station: {cells.loc[cells.district_has_station,'district'].nunique()})")

    # ---------- station masks ----------
    st = pd.read_csv(ROOT / "stations.csv")
    masks = {}
    for r in st.itertuples():
        d = hav(r.lat, r.lon, LAT, LON)
        for R in RADII:
            masks[(r.location_id, R)] = d <= R
    ci, cj = cells.iy.values, cells.ix.values

    # ---------- per-day processing ----------
    def do_day(date, paths):
        ny, nx = LAT.shape
        ssum = np.zeros((ny, nx), np.float64); scnt = np.zeros((ny, nx), np.int16)
        srows = []
        acc = defaultdict(list); nret = defaultdict(int)
        for p in paths:
            try:
                a = read_aod(p, sl)
            except Exception as e:  # unreadable file
                print(f"WARN unreadable {Path(p).name}: {e}")
                continue
            ok = np.isfinite(a)
            ssum[ok] += a[ok]; scnt[ok] += 1
            for k, m in masks.items():
                vv = a[m & ok]
                if vv.size:
                    acc[k].append(vv); nret[k] += 1
        for r in st.location_id:
            row = dict(location_id=r, date=date)
            for R in RADII:
                if (r, R) in acc:
                    vv = np.concatenate(acc[(r, R)])
                    row.update({f"aod_mean_{R}": vv.mean(), f"aod_std_{R}": vv.std(), f"aod_npix_{R}": vv.size,
                                f"aod_nretr_{R}": nret[(r, R)],
                                f"aod_capfrac_{R}": float((np.abs(vv - CAP) <= CAPTOL).mean())})
                else:
                    row.update({f"aod_mean_{R}": np.nan, f"aod_std_{R}": np.nan, f"aod_npix_{R}": 0,
                                f"aod_nretr_{R}": 0, f"aod_capfrac_{R}": np.nan})
            srows.append(row)
        dm = np.where(scnt > 0, ssum / np.maximum(scnt, 1), np.nan)
        # 3x3 neighbourhood (8 neighbours, excluding centre) mean and count
        pad = np.pad(dm, 1, constant_values=np.nan)
        stack = np.stack([pad[1 + dy:1 + dy + ny, 1 + dx:1 + dx + nx]
                          for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)])
        ncnt = np.isfinite(stack).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            nmean = np.nansum(stack, 0) / np.where(ncnt > 0, ncnt, np.nan)
        g = pd.DataFrame(dict(cell_id=cells.cell_id.values, date=date,
                              aod=dm[ci, cj].astype(np.float32), aod_nretr=scnt[ci, cj].astype(np.int16),
                              aod_nb_mean=nmean[ci, cj].astype(np.float32), aod_nb_count=ncnt[ci, cj].astype(np.int8)))
        return pd.DataFrame(srows), g

    groups = list(files.groupby("date").path)
    print(f"processing {len(groups)} days ...", flush=True)
    res = Parallel(n_jobs=8, batch_size=4, verbose=0)(delayed(do_day)(d, list(p)) for d, p in groups)
    sdf = pd.concat([r[0] for r in res], ignore_index=True)
    gdf = pd.concat([r[1] for r in res], ignore_index=True)
    (ROOT / "data/interim").mkdir(parents=True, exist_ok=True)
    sdf.to_parquet(ROOT / "data/interim/insat_station_daily.parquet", index=False)
    gdf.to_parquet(ROOT / "data/interim/insat_grid_daily.parquet", index=False)
    print(f"station-daily rows: {len(sdf)}; grid-daily rows: {len(gdf)} "
          f"(cell-days with observed AOD: {gdf.aod.notna().mean()*100:.1f}%)")

    # ---------- coverage report (station-days in pm_daily) ----------
    pm = pd.read_csv(ROOT / "data/processed/pm_daily.csv", parse_dates=["date"])[["location_id", "region", "date"]]
    cov = pm.merge(sdf, on=["location_id", "date"], how="left")
    cov["month"] = cov.date.dt.strftime("%Y-%m")
    tab = cov.groupby("month")[[f"aod_mean_{R}" for R in RADII]].agg(lambda x: x.notna().mean() * 100).round(1)
    reg = cov.groupby("region")[[f"aod_mean_{R}" for R in RADII]].agg(lambda x: x.notna().mean() * 100).round(1)
    tab.to_csv(ROOT / "reports/insat_coverage_station.csv")
    md = ["# % of station-days with observed INSAT AOD", "", "## By month", "", tab.to_markdown(), "",
          "## By region", "", reg.to_markdown(), "",
          f"Overall: " + ", ".join(f"r={R} km: {cov[f'aod_mean_{R}'].notna().mean()*100:.1f}%" for R in RADII)]
    (ROOT / "reports/insat_coverage_station.md").write_text("\n".join(md), encoding="utf-8")
    print(md[-1]); print(f"done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
