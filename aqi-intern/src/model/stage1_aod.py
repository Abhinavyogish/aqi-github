"""Phase 5 / Stage 1: LightGBM gap-filling of daily cell AOD. PM2.5 is never used.

Outputs data/interim/aod_grid_filled.parquet (cell_id, date, aod_filled, aod_obs_flag)
        reports/results/stage1_gapfill.md
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(open(ROOT / "config.yaml"))
SEED = CFG["seed"]
RES = ROOT / "reports/results"; RES.mkdir(parents=True, exist_ok=True)
PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_child_samples=50,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=SEED, verbose=-1, n_jobs=-1)
ROUNDS = 800


def nb_stats(A, k):
    """mean/count over a (2k+1)^2 window excluding the centre, per day. A: (D,Y,X) with NaN."""
    D, Y, X = A.shape
    P = np.pad(A, ((0, 0), (k, k), (k, k)), constant_values=np.nan)
    s = np.zeros_like(A, dtype=np.float64); c = np.zeros(A.shape, np.int16)
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            if dy == 0 and dx == 0:
                continue
            w = P[:, k + dy:k + dy + Y, k + dx:k + dx + X]
            ok = np.isfinite(w); s[ok] += w[ok]; c += ok
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / np.maximum(c, 1), np.nan), c


def shift_t(A, n):
    out = np.full_like(A, np.nan)
    if n > 0:
        out[n:] = A[:-n]
    else:
        out[:n] = A[-n:]
    return out


def build_features(A, cellmask, nslots, months, LAT, LON):
    nb3, c3 = nb_stats(A, 1); nb5, c5 = nb_stats(A, 2)
    full3 = np.where(np.isfinite(A), A, np.nan)
    # 3x3 incl. centre at d-1/d+1
    nb3i = np.where(np.isfinite(A), (np.nan_to_num(nb3) * c3 + np.nan_to_num(A)) / np.maximum(c3 + 1, 1),
                    nb3)
    W = np.stack([shift_t(A, n) for n in (-3, -2, -1, 1, 2, 3)])
    wc = np.isfinite(W).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        wm = np.nansum(W, 0) / np.where(wc > 0, wc, np.nan)
    Am = np.where(cellmask[None], A, np.nan)
    tot = np.nansum(Am, (1, 2)); cnt = np.isfinite(Am).sum((1, 2))
    own = np.isfinite(A)
    with np.errstate(invalid="ignore", divide="ignore"):
        st_mean = np.where(own, (tot[:, None, None] - np.nan_to_num(A)) / (cnt[:, None, None] - 1),
                           tot[:, None, None] / cnt[:, None, None])
    st_cnt = np.broadcast_to(cnt[:, None, None], A.shape) - own
    D = A.shape[0]
    F = dict(nb3_mean=nb3, nb3_cnt=c3, nb5_mean=nb5, nb5_cnt=c5,
             prev1=shift_t(A, 1), next1=shift_t(A, -1), prev_nb3=shift_t(nb3i, 1), next_nb3=shift_t(nb3i, -1),
             win7_mean=wm, win7_cnt=wc, state_mean=st_mean, state_cnt=st_cnt,
             day_nslots=np.broadcast_to(nslots[:, None, None], A.shape),
             month_sin=np.broadcast_to(np.sin(2 * np.pi * months / 12)[:, None, None], A.shape),
             month_cos=np.broadcast_to(np.cos(2 * np.pi * months / 12)[:, None, None], A.shape),
             lat=np.broadcast_to(LAT[None], A.shape), lon=np.broadcast_to(LON[None], A.shape))
    return F


def main():
    t0 = time.time()
    cells = pd.read_parquet(ROOT / "data/processed/grid_cells.parquet")
    g = pd.read_parquet(ROOT / "data/interim/insat_grid_daily.parquet", columns=["cell_id", "date", "aod", "aod_nretr"])
    days = pd.date_range(CFG["study_start"], CFG["study_end"])
    D, Y, X = len(days), cells.iy.max() + 1, cells.ix.max() + 1
    di = pd.Series(np.arange(D), index=days)
    A = np.full((D, Y, X), np.nan, np.float32)
    cm = cells.set_index("cell_id")
    gi = di.loc[g.date].values; yy = cm.loc[g.cell_id, "iy"].values; xx = cm.loc[g.cell_id, "ix"].values
    A[gi, yy, xx] = g.aod.values
    nslots = np.zeros(D); np.maximum.at(nslots, gi, g.aod_nretr.values)
    cellmask = np.zeros((Y, X), bool); cellmask[cells.iy, cells.ix] = True
    lat_axis = np.full(Y, np.nan); lat_axis[cells.iy] = cells.lat; lon_axis = np.full(X, np.nan); lon_axis[cells.ix] = cells.lon
    lat_axis = pd.Series(lat_axis).interpolate(limit_direction="both").values
    lon_axis = pd.Series(lon_axis).interpolate(limit_direction="both").values
    LON, LAT = np.meshgrid(lon_axis, lat_axis)
    months = days.month.values.astype(float)
    ci, cj = cells.iy.values, cells.ix.values
    nobs = int(np.isfinite(A[:, ci, cj]).sum())
    print(f"cells {len(cells)}, days {D}, cell-days {D*len(cells)}, observed {nobs} ({nobs/(D*len(cells))*100:.1f}%)")

    def table(F, Atarget):
        cols = {k: v[:, ci, cj].ravel() for k, v in F.items()}
        df = pd.DataFrame(cols)
        df["y"] = Atarget[:, ci, cj].ravel()
        df["d"] = np.repeat(np.arange(D), len(ci)); df["cell_id"] = np.tile(cells.cell_id.values, D)
        return df

    tile = (np.floor(cells.lat.values).astype(int) * 100 + np.floor(cells.lon.values).astype(int))

    def block_mask(Abase, frac, seed):
        """Mask a random `frac` of observed cell-days in (1-deg tile x day) blocks. Returns (masked copy, mask)."""
        ob = np.isfinite(Abase[:, ci, cj])
        bl = pd.DataFrame({"d": np.repeat(np.arange(D), len(ci)), "tile": np.tile(tile, D), "o": ob.ravel()})
        bc = bl[bl.o].groupby(["d", "tile"]).size().reset_index(name="n").sample(frac=1, random_state=seed)
        sel = bc[bc.n.cumsum() <= frac * ob.sum()]
        sel_set = pd.MultiIndex.from_frame(sel[["d", "tile"]])
        mk = pd.MultiIndex.from_arrays([bl.d, bl.tile]).isin(sel_set).reshape(D, len(ci)) & ob
        Am_ = Abase.copy(); t_ = Am_[:, ci, cj]; t_[mk] = np.nan; Am_[:, ci, cj] = t_
        return Am_, mk, len(sel)

    AUG = 0.30  # training-time simulated gaps so the model learns gap conditions (no PM2.5 involved)
    # ---------- evaluation: mask 10% of observed cell-days in (1-deg tile, day) blocks ----------
    Am, hold_mask, nsel = block_mask(A, CFG["stage1"]["mask_frac"], SEED)
    hm = hold_mask.ravel()
    Fm = build_features(Am, cellmask, nslots, months, LAT, LON)
    te = table(Fm, A)[hm]
    fcols = list(Fm.keys())
    Aa, _, _ = block_mask(Am, AUG, SEED + 1)
    tr = table(build_features(Aa, cellmask, nslots, months, LAT, LON), Am)
    tr = tr[np.isfinite(tr.y)]
    m = lgb.train(PARAMS, lgb.Dataset(tr[fcols], tr.y), ROUNDS)
    p = m.predict(te[fcols])
    r2 = 1 - ((te.y - p) ** 2).sum() / ((te.y - te.y.mean()) ** 2).sum()
    rmse = float(np.sqrt(((te.y - p) ** 2).mean())); mae = float(np.abs(te.y - p).mean())
    base = te.state_mean.fillna(tr.y.mean())
    r2b = 1 - ((te.y - base) ** 2).sum() / ((te.y - te.y.mean()) ** 2).sum()
    print(f"eval: train {len(tr)}, held-out {len(te)} cell-days in {nsel} tile-day blocks; "
          f"R2 {r2:.3f} RMSE {rmse:.3f} MAE {mae:.3f} (baseline state-mean R2 {r2b:.3f})")
    te = te.assign(month=days.month.values[te.d.values], p=p)
    bym = te.groupby("month").apply(lambda x: pd.Series({"n": len(x), "R2": 1 - ((x.y - x.p) ** 2).sum() / ((x.y - x.y.mean()) ** 2).sum(),
                                                       "RMSE": np.sqrt(((x.y - x.p) ** 2).mean())}), include_groups=False).round(3)

    # ---------- final model on all observed cell-days, predict missing ----------
    Aa, _, _ = block_mask(A, AUG, SEED + 2)
    trf = table(build_features(Aa, cellmask, nslots, months, LAT, LON), A)
    trf = trf[np.isfinite(trf.y)]
    F = build_features(A, cellmask, nslots, months, LAT, LON)
    T = table(F, A)
    mf = lgb.train(PARAMS, lgb.Dataset(trf[fcols], trf.y), ROUNDS)
    miss = ~np.isfinite(T.y)
    T["aod_filled"] = T.y.astype("float64")
    T.loc[miss, "aod_filled"] = np.clip(mf.predict(T.loc[miss, fcols]), 0, 5)
    T["aod_obs_flag"] = (~miss).astype(np.int8)
    T["date"] = days[T.d.values]
    out = T[["cell_id", "date", "aod_filled", "aod_obs_flag"]].astype({"aod_filled": "float32"})
    out.to_parquet(ROOT / "data/interim/aod_grid_filled.parquet", index=False)
    imp = pd.Series(mf.feature_importance("gain"), index=fcols).sort_values(ascending=False)
    md = ["# Stage 1: AOD gap-fill (LightGBM)", "",
          f"- script `src/model/stage1_aod.py`, seed {SEED}, {ROUNDS} rounds, params {PARAMS}",
          f"- inputs: same-day 3x3/5x5 neighbourhood mean & count (centre excluded), cell AOD d-1/d+1, 3x3 mean d-1/d+1, "
          f"±3-day window mean & count, UP-wide same-day mean & count (own cell excluded), day slot count, month sin/cos, cell lat/lon. "
          f"ERA5 not available in this run. PM2.5 never used.",
          f"- grid: {len(cells)} cells x {D} days = {D*len(cells):,} cell-days; observed {nobs:,} ({nobs/(D*len(cells))*100:.1f}%); "
          f"filled {int(miss.sum()):,} ({miss.mean()*100:.1f}%)",
          f"- evaluation: {len(te):,} observed cell-days ({len(te)/nobs*100:.1f}%) masked in {nsel} random (1° tile × day) blocks; "
          f"features recomputed with the mask applied; model trained on the remaining observed cell-days, with a further "
          f"{int(AUG*100)}% of training cell-days block-masked when computing their features (simulated gaps)",
          f"- **held-out R² = {r2:.3f}, RMSE = {rmse:.3f}, MAE = {mae:.3f}** (AOD units); baseline (UP same-day mean) R² = {r2b:.3f}",
          "", "## Held-out accuracy by month", "", bym.to_markdown(), "",
          "## Feature importance (gain, final model)", "", imp.round(0).to_frame("gain").to_markdown()]
    (RES / "stage1_gapfill.md").write_text("\n".join(md), encoding="utf-8")
    print(f"filled {int(miss.sum())} of {len(T)} cell-days; done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
