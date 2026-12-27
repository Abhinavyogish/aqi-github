"""Shared pieces: config, features (same function for station and grid tables), folds, metrics."""
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(open(ROOT / "config.yaml"))
SEED = CFG["seed"]
RES = ROOT / "reports/results"; RES.mkdir(parents=True, exist_ok=True)
BANDS = CFG["cpcb_bands"]
CAT_NAMES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
ERA_COLS = ["blh_day", "ws", "wd_sin", "wd_cos", "tp", "sp"]


def has_era5(df):
    return "blh_day" in df.columns and df["blh_day"].notna().any()


def f_rh(rh, gamma):
    rhc = np.minimum(np.asarray(rh, float), CFG["features"]["rh_cap"])
    return (1 - rhc / 100.0) ** (-gamma)


def make_features(df, radius=None, gamma=0.5):
    """Same feature construction for station rows (radius given) and grid rows (radius None)."""
    out = pd.DataFrame(index=df.index)
    if radius is not None:  # station table
        obs = df[f"aod_mean_{radius}"]
        out["aod"] = obs.fillna(df["aod_cellfill"])
        out["aod_obs_flag"] = obs.notna().astype(float)
        out["aod_nretr"] = df[f"aod_nretr_{radius}"].fillna(0).astype(float)
        out["aod_std"] = df[f"aod_std_{radius}"].where(obs.notna(), 0.0).fillna(0.0)
    else:  # grid table
        out["aod"] = df["aod_filled"]
        out["aod_obs_flag"] = df["aod_obs_flag"].astype(float)
        out["aod_nretr"] = df["aod_nretr"].fillna(0).astype(float)
        out["aod_std"] = 0.0
    fr = f_rh(df["rh"], gamma)
    out["f_rh"] = fr
    out["aod_dry"] = out["aod"] / fr
    out["log_aod_dry"] = np.log(out["aod_dry"] + 0.01)
    out["rh"] = df["rh"]; out["t2m"] = df["t2m"]
    if has_era5(df):
        out["aod_over_blh"] = out["aod"] / (df["blh_day"] / 1000.0)
        out["log_aod_dry_over_blh"] = np.log(out["aod_dry"] / (df["blh_day"] / 1000.0) + 0.01)
        for c in ERA_COLS + ["blh_day_lag1", "tp_lag1"]:
            out[c] = df[c]
    m = df["date"].dt.month
    out["month_sin"] = np.sin(2 * np.pi * m / 12); out["month_cos"] = np.cos(2 * np.pi * m / 12)
    out["dow"] = df["date"].dt.dayofweek.astype(float)
    return out


def feature_sets(df):
    raw = ["aod", "rh", "t2m", "month_sin", "month_cos", "dow"]
    phys = ["aod", "aod_obs_flag", "aod_nretr", "aod_std", "f_rh", "aod_dry", "log_aod_dry", "rh", "t2m",
            "month_sin", "month_cos", "dow"]
    if has_era5(df):
        raw = raw[:3] + ["blh_day", "ws", "wd_sin", "wd_cos", "tp", "sp"] + raw[3:]
        phys = phys + ["aod_over_blh", "log_aod_dry_over_blh"] + ERA_COLS + ["blh_day_lag1", "tp_lag1"]
    return {"raw": raw, "phys": phys}


def fit_gamma(tr, radius):
    """γ maximising corr(log aod_dry, log1p pm25) over training rows with observed AOD."""
    x = tr[tr[f"aod_mean_{radius}"].notna() & tr.rh.notna()]
    best, bc = CFG["features"]["gamma_default"], -np.inf
    for g in CFG["features"]["gamma_grid"]:
        v = np.log(x[f"aod_mean_{radius}"] / f_rh(x.rh, g) + 0.01)
        c = np.corrcoef(v, np.log1p(x.pm25))[0, 1]
        if np.isfinite(c) and c > bc:
            best, bc = g, c
    return best


def outer_folds(df, n=None):
    """Station -> fold, stratified by region (round-robin within shuffled regions)."""
    n = n or CFG["cv"]["outer_splits"]
    st = df.groupby("location_id").region.first().reset_index()
    rng = np.random.default_rng(SEED)
    st = st.sample(frac=1, random_state=SEED).sort_values("region", kind="stable")
    st["fold"] = np.arange(len(st)) % n
    return dict(zip(st.location_id, st.fold))


def inner_splits(groups, n=None):
    from sklearn.model_selection import GroupKFold
    n = n or CFG["cv"]["inner_splits"]
    return list(GroupKFold(n_splits=n).split(np.zeros(len(groups)), groups=groups))


def cat(x):
    return np.digitize(np.asarray(x), np.array(BANDS), right=True)  # 0..5: <=30, 31-60, 61-90, 91-120, 121-250, >250


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p); y, p = y[ok], p[ok]
    return dict(n=len(y), n_nonfinite_dropped=int((~ok).sum()), R2=1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                RMSE=float(np.sqrt(((y - p) ** 2).mean())), MAE=float(np.abs(y - p).mean()),
                bias=float((p - y).mean()), cat_acc=float((cat(y) == cat(p)).mean()))


def season(m):
    return np.select([np.isin(m, [11, 12, 1, 2]), np.isin(m, [3, 4, 5]), np.isin(m, [6, 7, 8, 9])],
                     ["winter", "pre-monsoon", "monsoon"], "post-monsoon")
