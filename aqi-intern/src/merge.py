"""Phase 3: merge station and grid tables + diagnostics.

Station table: pm_daily (Bareilly trim) + INSAT station features + Stage-1 cell fill (+ ERA5 if present,
otherwise station-sensor temperature/RH -> no-ERA5 preliminary run).
Outputs data/processed/train_station.parquet, data/processed/predict_grid.parquet (only with ERA5),
reports/figures/diag_*.png, reports/results/station_aod_pm_corr.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "config.yaml"))
FIG = ROOT / "reports/figures"; RES = ROOT / "reports/results"
FIG.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
ERA_S = ROOT / "data/interim/era5_station_daily.parquet"
ERA_G = ROOT / "data/interim/era5_grid_daily.parquet"


def hav(lat1, lon1, lat2, lon2):
    r = np.pi / 180
    a = np.sin((lat2 - lat1) * r / 2) ** 2 + np.cos(lat1 * r) * np.cos(lat2 * r) * np.sin((lon2 - lon1) * r / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def season(m):
    return np.select([np.isin(m, [11, 12, 1, 2]), np.isin(m, [3, 4, 5]), np.isin(m, [6, 7, 8, 9])],
                     ["winter", "pre-monsoon", "monsoon"], "post-monsoon")


def main():
    pm = pd.read_csv(ROOT / "data/processed/pm_daily.csv", parse_dates=["date"])
    n0 = len(pm); print(f"pm_daily rows in: {n0}")
    for lid in CFG["cpcb"].get("drop_stations", []) or []:
        k = len(pm); pm = pm[pm.location_id != lid]; print(f"  drop station {lid}: -{k-len(pm)}")
    for lid, d in (CFG["cpcb"].get("trim_before") or {}).items():
        k = len(pm); pm = pm[~((pm.location_id == int(lid)) & (pm.date < pd.Timestamp(d)))]
        print(f"  trim station {lid} before {d}: -{k-len(pm)}")
    s0, s1 = pd.Timestamp(CFG["study_start"]), pd.Timestamp(CFG["study_end"])
    k = len(pm); pm = pm[(pm.date >= s0) & (pm.date <= s1)]; print(f"  outside study period: -{k-len(pm)}")

    st = pd.read_csv(ROOT / "stations.csv")
    cells = pd.read_parquet(ROOT / "data/processed/grid_cells.parquet")
    near = {}
    for r in st.itertuples():
        d = hav(r.lat, r.lon, cells.lat.values, cells.lon.values)
        near[r.location_id] = (int(cells.cell_id.values[d.argmin()]), float(d.min()))
    st["cell_id"] = st.location_id.map(lambda x: near[x][0]); st["cell_dist_km"] = st.location_id.map(lambda x: near[x][1])
    print(f"  station->nearest UP cell distance: max {st.cell_dist_km.max():.1f} km")

    ins = pd.read_parquet(ROOT / "data/interim/insat_station_daily.parquet")
    fill = pd.read_parquet(ROOT / "data/interim/aod_grid_filled.parquet")
    df = pm.merge(ins, on=["location_id", "date"], how="left")
    df = df.merge(st[["location_id", "cell_id", "station_name"]], on="location_id", how="left")
    df = df.merge(fill.rename(columns={"aod_filled": "aod_cellfill", "aod_obs_flag": "aod_cell_obs"}),
                  on=["cell_id", "date"], how="left")
    if ERA_S.exists():
        era = pd.read_parquet(ERA_S)
        df = df.merge(era, on=["location_id", "date"], how="left"); df["met_source"] = "era5"
        df = df.sort_values(["location_id", "date"])
        df["blh_day_lag1"] = df.groupby("location_id").blh_day.shift(1)
        df["tp_lag1"] = df.groupby("location_id").tp.shift(1)
    else:
        df["t2m"] = df.temperature; df["rh"] = df.relativehumidity.clip(0, 100); df["met_source"] = "station_sensor"
        print("  ERA5 station file missing -> NO-ERA5 PRELIMINARY RUN (t2m, rh from station sensors)")
    df["season"] = season(df.date.dt.month.values)
    df = df.sort_values(["location_id", "date"]).reset_index(drop=True)
    df.to_parquet(ROOT / "data/processed/train_station.parquet", index=False)
    print(f"train_station rows out: {len(df)} (stations {df.location_id.nunique()}); "
          f"t2m missing {df.t2m.isna().mean()*100:.1f}%, rh missing {df.rh.isna().mean()*100:.1f}%")
    for R in CFG["insat"]["radius_km"]:
        print(f"  observed AOD r={R} km: {df[f'aod_mean_{R}'].notna().mean()*100:.1f}% of rows")

    # ---------- grid table (needs ERA5) ----------
    if ERA_G.exists():
        days = pd.date_range(s0, s1)
        g = pd.MultiIndex.from_product([cells.cell_id, days], names=["cell_id", "date"]).to_frame(index=False)
        gi = pd.read_parquet(ROOT / "data/interim/insat_grid_daily.parquet", columns=["cell_id", "date", "aod_nretr"])
        g = g.merge(fill, on=["cell_id", "date"], how="left").merge(gi, on=["cell_id", "date"], how="left")
        g = g.merge(pd.read_parquet(ERA_G), on=["cell_id", "date"], how="left")
        g = g.sort_values(["cell_id", "date"])
        g["blh_day_lag1"] = g.groupby("cell_id").blh_day.shift(1); g["tp_lag1"] = g.groupby("cell_id").tp.shift(1)
        g.to_parquet(ROOT / "data/processed/predict_grid.parquet", index=False)
        print(f"predict_grid rows: {len(g)}")
    else:
        print("predict_grid NOT built (no ERA5)")

    # ---------- diagnostics ----------
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    R = 25; a = f"aod_mean_{R}"
    rows = []
    for lid, x in df.groupby("location_id"):
        x = x.dropna(subset=[a, "pm25"])
        rows.append(dict(location_id=lid, station=x.station_name.iloc[0] if len(x) else str(lid), city=st.set_index("location_id").city[lid],
                         region=st.set_index("location_id").region[lid], n=len(x),
                         pearson=x[a].corr(x.pm25) if len(x) > 9 else np.nan,
                         spearman=x[a].corr(x.pm25, method="spearman") if len(x) > 9 else np.nan))
    c = pd.DataFrame(rows).sort_values("pearson")
    c.to_csv(RES / "station_aod_pm_corr.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(c.city + " (" + c.location_id.astype(str) + ")", c.pearson, color=np.where(c.pearson > 0, "#2b8cbe", "#d7301f"))
    ax.axvline(0, color="k", lw=0.8); ax.set_xlabel(f"Pearson r, daily AOD ({R} km) vs PM2.5 (µg/m³) across days")
    ax.set_title("Per-station temporal correlation, observed AOD only"); fig.tight_layout()
    fig.savefig(FIG / "diag_station_aod_pm_corr.png", dpi=150); plt.close(fig)
    obs = df.dropna(subset=[a])
    seas = ["winter", "pre-monsoon", "monsoon", "post-monsoon"]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4), sharex=True, sharey=True)
    for ax, s in zip(axs, seas):
        x = obs[obs.season == s]
        ax.scatter(x[a], x.pm25, s=4, alpha=0.3)
        ax.set_title(f"{s} (n={len(x)}, r={x[a].corr(x.pm25):.2f})"); ax.set_xlabel(f"AOD {R} km (unitless)")
    axs[0].set_ylabel("PM2.5 (µg/m³)"); fig.tight_layout(); fig.savefig(FIG / "diag_pooled_scatter_season.png", dpi=150); plt.close(fig)
    cov = df.assign(m=df.date.dt.strftime("%Y-%m")).pivot_table(index="station_name", columns="m", values=a,
                                                                  aggfunc=lambda v: v.notna().mean() * 100)
    fig, ax = plt.subplots(figsize=(12, 7)); im = ax.imshow(cov.values, aspect="auto", cmap="viridis", vmin=0, vmax=100)
    ax.set_yticks(range(len(cov))); ax.set_yticklabels([s[:35] for s in cov.index], fontsize=7)
    ax.set_xticks(range(cov.shape[1])); ax.set_xticklabels(cov.columns, rotation=70, fontsize=7)
    fig.colorbar(im, label=f"% station-days with observed AOD ({R} km)"); fig.tight_layout()
    fig.savefig(FIG / "diag_aod_coverage_heatmap.png", dpi=150); plt.close(fig)
    pos = (c.pearson > 0).sum(); sig = (c.pearson > 0.2).sum()
    print(f"per-station AOD-PM corr (r={R} km): positive {pos}/{c.pearson.notna().sum()}, r>0.2: {sig}, "
          f"median r {c.pearson.median():.2f}, pooled r {obs[a].corr(obs.pm25):.2f}")


if __name__ == "__main__":
    main()
