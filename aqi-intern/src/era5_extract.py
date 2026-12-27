"""Phase 2: ERA5 hourly -> daily IST features at stations and grid cells (bilinear).

Outputs data/interim/era5_station_daily.parquet, data/interim/era5_grid_daily.parquet,
reports/era5_ranges.md, reports/figures/era5_blh_by_month.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "config.yaml"))
RAW = ROOT / "data/raw/era5"
VARS = {"blh": "blh", "t2m": "t2m", "d2m": "d2m", "u10": "u10", "v10": "v10", "sp": "sp", "tp": "tp"}


def open_month(ym):
    fs = sorted((RAW / ym).glob("*.nc"))
    if not fs:
        return None
    ds = xr.merge([xr.open_dataset(f) for f in fs], compat="override")
    if "valid_time" in ds.dims:
        ds = ds.rename({"valid_time": "time"})
    drop = [v for v in ds.data_vars if v not in VARS]
    return ds.drop_vars(drop + [c for c in ("number", "expver") if c in ds.coords], errors="ignore")


def daily(points, ds):
    """points: DataFrame id, lat, lon -> daily IST features."""
    la = xr.DataArray(points.lat.values, dims="p")
    lo = xr.DataArray(points.lon.values, dims="p")
    return agg(points.id.values, ds.interp(latitude=la, longitude=lo, method="linear"))


def agg(ids, h):
    """h: Dataset with dims (time, p) of hourly ERA5 fields in CDS units -> daily IST features."""
    t_ist = pd.to_datetime(h.time.values) + pd.Timedelta(minutes=330)
    df = {k: h[k].values for k in VARS if k in h}  # (time, p)
    T = df["t2m"] - 273.15; Td = df["d2m"] - 273.15
    rh = 100 * np.exp(17.625 * Td / (243.04 + Td)) / np.exp(17.625 * T / (243.04 + T))
    out = []
    dates = t_ist.normalize()
    hm = t_ist.strftime("%H:%M")
    w0, w1 = CFG["era5"]["sat_window_ist"]
    for d in np.unique(dates):
        m = dates == d
        if m.sum() < 24:
            continue  # incomplete IST day (edges of the loaded period)
        w = m & (hm >= w0) & (hm <= w1)
        u, v = df["u10"][m].mean(0), df["v10"][m].mean(0)
        wd = np.arctan2(-u, -v)
        out.append(pd.DataFrame({"id": ids, "date": d,
                                 "blh_day": df["blh"][w].mean(0), "blh_24h": df["blh"][m].mean(0),
                                 "t2m": T[m].mean(0), "rh": np.clip(rh[m], 0, 100).mean(0),
                                 "ws": np.sqrt(df["u10"][m] ** 2 + df["v10"][m] ** 2).mean(0),
                                 "wd_sin": np.sin(wd), "wd_cos": np.cos(wd),
                                 "sp": df["sp"][m].mean(0) / 100, "tp": df["tp"][m].sum(0) * 1000}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main():
    st = pd.read_csv(ROOT / "stations.csv").rename(columns={"location_id": "id"})[["id", "lat", "lon"]]
    cells = pd.read_parquet(ROOT / "data/processed/grid_cells.parquet").rename(columns={"cell_id": "id"})[["id", "lat", "lon"]]
    months = [str(p) for p in pd.period_range(CFG["era5"]["months_start"], CFG["era5"]["months_end"], freq="M")]
    S, G = [], []
    prev = None
    for ym in months:
        ds = open_month(ym)
        if ds is None:
            print(f"{ym}: missing"); prev = None; continue
        both = ds if prev is None else xr.concat([prev.isel(time=slice(-6, None)), ds], dim="time")
        s, g = daily(st, both), daily(cells, both)
        keep = lambda x: x[x.date.dt.strftime("%Y-%m") == ym] if len(x) else x
        S.append(keep(s)); G.append(keep(g)); prev = ds
        print(f"{ym}: station-days {len(S[-1])}, cell-days {len(G[-1])}")
    s = pd.concat(S).rename(columns={"id": "location_id"}); g = pd.concat(G).rename(columns={"id": "cell_id"})
    s.to_parquet(ROOT / "data/interim/era5_station_daily.parquet", index=False)
    g.astype({c: "float32" for c in g.columns if c not in ("cell_id", "date")}).to_parquet(
        ROOT / "data/interim/era5_grid_daily.parquet", index=False)
    rng = s.describe().T[["min", "50%", "max"]].round(2)
    (ROOT / "reports/era5_ranges.md").write_text("# ERA5 station-day ranges\n\n" + rng.to_markdown(), encoding="utf-8")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    mb = s.assign(m=s.date.dt.to_period("M").astype(str)).groupby("m").blh_day.mean()
    fig, ax = plt.subplots(figsize=(9, 4)); ax.plot(mb.index, mb.values, marker="o")
    ax.set_ylabel("BLH 10:30-15:00 IST (m)"); ax.tick_params(axis="x", rotation=60); fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/era5_blh_by_month.png", dpi=150)
    print(rng.to_string())


if __name__ == "__main__":
    main()
