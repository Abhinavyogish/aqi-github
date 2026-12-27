"""Phase 9: state-wide PM2.5 + sigma for every grid cell x day (needs ERA5 -> data/processed/predict_grid.parquet).

NOTE: written during the no-ERA5 preliminary run and NOT yet executed (no ERA5 grid table existed).
Steps: radius/gamma/hyper-parameters chosen as in CV (all stations) -> PG-KAN fit on all stations ->
honest station residuals by GroupKFold(4) -> pooled GP kernel -> daily kriging of residuals to all cells.
Outputs: data/processed/grid_predictions.parquet, reports/results/district_daily.csv,
         reports/results/high_risk_unmonitored.csv, reports/results/HIGH_RISK.md,
         reports/figures/final/map_*.png, data/processed/dashboard_export/*
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, str(Path(__file__).resolve().parent / "model"))
from common import CFG, SEED, RES, ROOT, make_features, feature_sets, fit_gamma, inner_splits, cat, CAT_NAMES, season
import stage2 as S2
from stage3_gp import matern15, neg_pooled_lml

OUT = ROOT / "data/processed/dashboard_export"; OUT.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "reports/figures/final"; FIG.mkdir(parents=True, exist_ok=True)
PM_MAX, SD_MAX = 500.0, 2.0  # uint8 quantisation ranges (µg/m³, log-scale sigma)


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="pgkan", choices=["pgkan", "lgbm"])
    M = ap.parse_args().model
    sfx = "" if M == "pgkan" else f"_{M}"  # non-final model: suffixed outputs, no dashboard export
    gpath = ROOT / "data/processed/predict_grid.parquet"
    if not gpath.exists():
        sys.exit("predict_grid.parquet missing (needs ERA5) -> Phase 9 skipped")
    df = pd.read_parquet(ROOT / "data/processed/train_station.parquet"); df = df[df.pm25.notna()].reset_index(drop=True)
    grid = pd.read_parquet(gpath); cells = pd.read_parquet(ROOT / "data/processed/grid_cells.parquet")
    print(f"stations rows {len(df)}, grid rows {len(grid)}")
    y = np.log1p(df.pm25.values); g = df.location_id.values
    R, _ = S2.choose_radius(df); gam = fit_gamma(df, R)
    cols = feature_sets(df)[S2.MODELS[M][1]]
    X = make_features(df, R, gam)[cols]
    oof = pd.read_parquet(RES / f"oof_{M}.parquet")
    p = json.loads(oof.groupby("fold").params.first().mode().iloc[0])
    _, fit = S2.MODELS[M][0]()
    f = fit(X, y, g, p, final=True) if M == "pgkan" else fit(X, y, g, p)
    print(f"model {M}, params {p}, radius {R} km, gamma {gam}")
    # honest station residuals (inner GroupKFold-4 with the chosen params)
    r = np.full(len(df), np.nan)
    for a, b in inner_splits(g):
        r[b] = y[b] - fit(X.iloc[a], y[a], g[a], p)(X.iloc[b])
    tf = Transformer.from_crs("EPSG:4326", f"EPSG:{CFG['gp']['utm_epsg']}", always_xy=True)
    st = pd.read_csv(ROOT / "stations.csv")
    sx, sy = tf.transform(st.lon.values, st.lat.values); SXY = dict(zip(st.location_id, np.c_[sx, sy] / 1000))
    cx, cy = tf.transform(cells.lon.values, cells.lat.values); CXY = np.c_[cx, cy] / 1000
    res = pd.DataFrame({"location_id": g, "date": df.date.values, "r": r})
    days = []
    for d, q in res.groupby("date"):
        if len(q) >= 3:
            P = np.array([SXY[i] for i in q.location_id]); days.append((np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)), q.r.values))
    v = res.r.var()
    best = min((minimize(neg_pooled_lml, np.log([v / 2, l0, v / 2]), args=(days,), method="L-BFGS-B",
                         bounds=[(np.log(1e-4), np.log(10)), (np.log(5), np.log(3000)), (np.log(1e-4), np.log(10))])
                for l0 in (50.0, 200.0, 800.0)), key=lambda o: o.fun)
    C, L, s2 = np.exp(best.x); print(f"GP: C {C:.3f} l {L:.0f} km white {s2:.3f}")
    # stage-2 on the grid
    grid = grid.merge(cells[["cell_id", "district", "district_has_station"]], on="cell_id", how="left")
    G = make_features(grid, None, gam)[cols]
    ok = G.notna().all(1) | True  # imputation inside f handles gaps
    grid["pred_log"] = f(G)
    cidx = pd.Series(np.arange(len(cells)), index=cells.cell_id)
    mu = np.zeros(len(grid)); sd = np.full(len(grid), np.sqrt(C + s2))
    rd = {d: q for d, q in res.groupby("date")}
    for d, idx in grid.groupby("date").groups.items():
        q = rd.get(d)
        if q is None or len(q) == 0:
            continue
        P = np.array([SXY[i] for i in q.location_id]); Q = CXY[cidx[grid.loc[idx, "cell_id"]].values]
        K = C * matern15(np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)), L) + (s2 + 1e-8) * np.eye(len(P))
        Ks = C * matern15(np.sqrt(((Q[:, None] - P[None]) ** 2).sum(-1)), L)
        cf = cho_factor(K, lower=True)
        mu[grid.index.get_indexer(idx)] = Ks @ cho_solve(cf, q.r.values)
        sd[grid.index.get_indexer(idx)] = np.sqrt(np.maximum(C + s2 - np.einsum("ij,ji->i", Ks, cho_solve(cf, Ks.T)), 1e-8))
    grid["pred_log"] += mu; grid["sigma_log"] = sd
    grid["pm25"] = np.expm1(grid.pred_log); grid["lo2"] = np.expm1(grid.pred_log - 2 * sd); grid["hi2"] = np.expm1(grid.pred_log + 2 * sd)
    grid["cat"] = cat(grid.pm25)
    grid[["cell_id", "date", "pm25", "sigma_log", "lo2", "hi2", "cat", "aod_obs_flag"]].to_parquet(
        ROOT / f"data/processed/grid_predictions{sfx}.parquet", index=False)
    # district aggregation
    dd = grid.groupby(["district", "date"]).agg(pm25=("pm25", "mean"), has_station=("district_has_station", "first")).reset_index()
    dd["cat"] = cat(dd.pm25); dd["category"] = [CAT_NAMES[i] for i in dd.cat]
    dd.to_csv(RES / f"district_daily{sfx}.csv", index=False)
    dd["season"] = season(pd.to_datetime(dd.date).dt.month.values)
    cnt = dd.pivot_table(index="district", columns="category", values="pm25", aggfunc="size", fill_value=0)
    win = dd[dd.season == "winter"].pivot_table(index="district", columns="category", values="pm25", aggfunc="size", fill_value=0)
    poor = dd[dd.cat >= 3].groupby("district").size().rename("days_poor_or_worse")
    wpoor = dd[(dd.cat >= 3) & (dd.season == "winter")].groupby("district").size().rename("winter_days_poor_or_worse")
    hs = dd.groupby("district").has_station.first()
    mod = dd[dd.cat >= 2].groupby("district").size().rename("days_moderate_or_worse")
    wmean = dd[dd.season == "winter"].groupby("district").pm25.mean().rename("winter_mean_pm25")
    hr = pd.concat([dd.groupby("district").pm25.mean().rename("mean_pm25"), wmean, mod, poor, wpoor], axis=1).fillna(0)
    # ranked by mean PM2.5: the model reproduces regional background but not urban hotspots (no emission /
    # land-use inputs), so absolute counts of Poor-or-worse days are strongly underestimated away from stations
    hr = hr[~hs.reindex(hr.index).astype(bool)].sort_values("mean_pm25", ascending=False)
    hr.to_csv(RES / f"high_risk_unmonitored{sfx}.csv")
    cnt.to_csv(RES / f"district_category_days{sfx}.csv"); win.to_csv(RES / f"district_category_days_winter{sfx}.csv")
    (RES / f"HIGH_RISK{sfx}.md").write_text(
        f"## Top-10 unmonitored districts by estimated mean PM2.5 (model {M}-GP)\n\n"
        "Caveat: estimates far from monitors reflect regional background; urban hotspots are not reproduced, "
        "so days Poor or worse are underestimated. Use the ranking, not the absolute day counts.\n\n"
        + hr.head(10).round(1).to_markdown(), encoding="utf-8")

    # maps
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    cmap = ListedColormap(["#009966", "#A3C853", "#FFDE33", "#FF9933", "#CC0033", "#8B2F8F"])
    norm = BoundaryNorm([0, 30, 60, 90, 120, 250, 1000], 6)
    gc = grid.merge(cells[["cell_id", "lat", "lon"]], on="cell_id")
    def day_map(d, fn, col="pm25", title=""):
        x = gc[gc.date == pd.Timestamp(d)]
        fig, ax = plt.subplots(figsize=(8, 6.5))
        if col == "pm25":
            sc = ax.scatter(x.lon, x.lat, c=x.pm25, cmap=cmap, norm=norm, s=9, marker="s"); fig.colorbar(sc, label="PM2.5 (µg/m³)")
        else:
            sc = ax.scatter(x.lon, x.lat, c=x.sigma_log, cmap="magma_r", s=9, marker="s"); fig.colorbar(sc, label="σ (log1p PM2.5)")
        ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)"); ax.set_title(title or f"{d}"); ax.set_aspect("equal")
        fig.tight_layout(); fig.savefig(FIG / fn.replace(".png", f"{sfx}.png"), dpi=300); plt.close(fig)
    dm = grid.groupby("date").pm25.mean()
    wd = dm[pd.to_datetime(dm.index).month.isin([12, 1])].idxmax(); md = dm[pd.to_datetime(dm.index).month.isin([7, 8])].idxmin()
    day_map(wd, "map_winter_day.png", title=f"Estimated PM2.5, winter day {pd.Timestamp(wd):%Y-%m-%d}")
    day_map(md, "map_monsoon_day.png", title=f"Estimated PM2.5, monsoon day {pd.Timestamp(md):%Y-%m-%d}")
    day_map(wd, "map_sigma.png", col="sigma", title=f"Uncertainty σ, {pd.Timestamp(wd):%Y-%m-%d}")
    import json as _j
    from shapely.geometry import shape
    adm2 = _j.load(open(ROOT.parent / "aqi-dashboard/geo/geoBoundaries-IND-ADM2_simplified.geojson", encoding="utf-8"))
    sm = dd.groupby(["district", "season"]).pm25.mean().unstack()
    fig, axs = plt.subplots(1, 4, figsize=(20, 5))
    for ax, s in zip(axs, ["winter", "pre-monsoon", "monsoon", "post-monsoon"]):
        for ft in adm2["features"]:
            n = ft["properties"]["shapeName"]
            if n in sm.index and s in sm:
                geom = shape(ft["geometry"]); polys = getattr(geom, "geoms", [geom])
                for pg in polys:
                    xx, yy = pg.exterior.xy; ax.fill(xx, yy, color=cmap(norm(sm.loc[n, s])), ec="white", lw=0.3)
        ax.set_title(f"{s} mean PM2.5"); ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout(); fig.savefig(FIG / f"map_district_seasonal{sfx}.png", dpi=300); plt.close(fig)
    if sfx:
        print(f"grid predictions {len(grid)}; top-3 high-risk unmonitored: {list(hr.index[:3])}"); return
    # dashboard export
    dd_dir = OUT / "days"; dd_dir.mkdir(exist_ok=True)
    for d, x in grid.groupby("date"):
        x = x.set_index("cell_id").reindex(cells.cell_id)
        q = lambda v, mx: np.clip(np.nan_to_num(v.values / mx * 255, nan=0), 0, 255).astype(np.uint8).tolist()
        (dd_dir / f"{pd.Timestamp(d):%Y-%m-%d}.json").write_text(_j.dumps({"pm": q(x.pm25, PM_MAX), "sd": q(x.sigma_log, SD_MAX)}, separators=(",", ":")))
    dd.drop(columns=["season"]).to_csv(OUT / "district_daily.csv", index=False)
    hr.to_csv(OUT / "high_risk_unmonitored.csv")
    (OUT / "grid_meta.json").write_text(_j.dumps({"cells": cells[["cell_id", "lat", "lon", "district", "district_has_station"]].to_dict("list"),
                                                 "grid_deg": 0.1, "pm_scale_max": PM_MAX, "sd_scale_max_log": SD_MAX,
                                                 "quantisation": "uint8 v -> v/255*max"}), encoding="utf-8")
    print(f"grid predictions {len(grid)}; top-3 high-risk unmonitored: {list(hr.index[:3])}")


if __name__ == "__main__":
    main()
