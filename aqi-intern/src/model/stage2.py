"""Phase 4 + 6: leave-station-out harness and Stage-2 models.

usage: python src/model/stage2.py --models linreg rf lgbm tabpfn kan_raw pgkan [--scheme outer|temporal]

Per outer fold (GroupKFold(6) by station, region-stratified):
  radius (10/25/50 km) chosen by inner GroupKFold(4) with a fixed LightGBM; γ fitted on training rows;
  imputer/scaler fitted on training rows; hyper-parameters chosen by inner GroupKFold(4) (≤6 combos).
Outputs reports/results/oof_<model>.parquet (or temporal_<model>.parquet), inner_oof_<model>.parquet,
        fold_choices.csv, runtime.csv
"""
import argparse, copy, json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CFG, SEED, RES, ROOT, make_features, feature_sets, fit_gamma, outer_folds, inner_splits,
                    metrics, season)

warnings.filterwarnings("ignore")
RADII = CFG["insat"]["radius_km"]
LOG = RES / "stage2_log.txt"


def log(msg):
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{pd.Timestamp.now():%H:%M:%S} {msg}\n")


# ---------------------------------------------------------------- preprocessing
class Prep:
    """median imputation + standardisation, fitted on training rows only."""
    def fit(self, X):
        self.med = X.median(); Z = X.fillna(self.med)
        self.mu = Z.mean(); self.sd = Z.std().replace(0, 1); return self

    def __call__(self, X):
        return ((X.fillna(self.med) - self.mu) / self.sd).values.astype(np.float32)


# ---------------------------------------------------------------- models
def m_linreg():
    from sklearn.linear_model import Ridge
    grid = [dict(alpha=a) for a in (0.1, 1, 10, 100)]
    def fit(X, y, g, p):
        pr = Prep().fit(X); m = Ridge(alpha=p["alpha"]).fit(pr(X), y)
        return lambda Z: m.predict(pr(Z))
    return grid, fit


def m_rf():
    from sklearn.ensemble import RandomForestRegressor
    grid = [dict(max_depth=d, min_samples_leaf=l, max_features=f) for d, l, f in
            [(10, 5, 0.5), (10, 20, 0.5), (None, 5, 0.5), (None, 20, 0.5), (None, 10, 0.33), (15, 10, 0.7)]]
    def fit(X, y, g, p):
        med = X.median()
        m = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=SEED, **p).fit(X.fillna(med), y)
        return lambda Z: m.predict(Z.fillna(med))
    return grid, fit


def m_lgbm():
    import lightgbm as lgb
    grid = [dict(num_leaves=nl, learning_rate=lr, min_child_samples=mc) for nl, lr, mc in
            [(15, 0.03, 20), (15, 0.1, 50), (31, 0.03, 50), (31, 0.1, 20), (63, 0.03, 50), (7, 0.05, 20)]]
    def fit(X, y, g, p):
        # early stopping on an inner group split (one held-out quarter of the training stations)
        tr, va = inner_splits(g)[0]
        base = dict(objective="regression", seed=SEED, verbose=-1, n_jobs=-1, feature_fraction=0.9,
                    bagging_fraction=0.8, bagging_freq=1, **p)
        m0 = lgb.train(base, lgb.Dataset(X.iloc[tr], y[tr]), 3000, valid_sets=[lgb.Dataset(X.iloc[va], y[va])],
                       callbacks=[lgb.early_stopping(100, verbose=False)])
        nbest = max(m0.best_iteration, 20)
        m = lgb.train(base, lgb.Dataset(X, y), nbest)
        f = lambda Z: m.predict(Z); f.model = m; f.n_estimators = nbest
        return f
    return grid, fit


def m_tabpfn():
    from tabpfn import TabPFNRegressor
    import torch
    MAXN = 10000
    def fit(X, y, g, p):
        idx = np.arange(len(X))
        if len(X) > MAXN:  # stratified subsample by station x month
            key = pd.Series(g).astype(str) + "_" + X["month_sin"].round(3).astype(str)
            idx = (pd.Series(idx).groupby(key.values).apply(lambda s: s.sample(frac=MAXN / len(X), random_state=SEED))
                   .values)
            log(f"    tabpfn: subsampled {len(X)} -> {len(idx)} rows (station x month stratified)")
        m = TabPFNRegressor(device="cuda" if torch.cuda.is_available() else "cpu", random_state=SEED,
                            ignore_pretraining_limits=True)
        m.fit(X.iloc[idx].values.astype(np.float32), y[idx])
        return lambda Z: m.predict(Z.values.astype(np.float32))
    return [dict()], fit


def m_kan():
    import torch
    import kan, sys as _sys
    MK = _sys.modules["kan.MultKAN"]
    from kan import KAN

    class _Quiet:  # silence pykan's per-step tqdm bar
        def __init__(self, it, *a, **k): self.it = it
        def __iter__(self): return iter(self.it)
        def set_description(self, *a, **k): pass
    MK.tqdm = _Quiet
    Path("model").mkdir(exist_ok=True)  # pykan's prune() logs to ./model/history.txt even with auto_save=False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    KC = CFG["kan"]
    grid = [dict(width=w, grid=gr, lamb=l) for w, gr, l in
            [(4, 5, 0.0), (8, 5, 0.0), (16, 5, 0.0), (8, 3, 0.0), (8, 10, 0.0), (8, 5, 1e-3)]]
    def fit(X, y, g, p, keep_model=False, final=False):
        pr = Prep().fit(X)
        clipx = lambda A: np.clip(pr(A), -4, 4)  # standardised inputs clipped to +-4 SD (KAN grid stability)
        Xt = torch.tensor(clipx(X), device=dev); yt = torch.tensor(y.reshape(-1, 1), dtype=torch.float32, device=dev)
        ymu, ysd = float(y.mean()), float(y.std())
        ytn = (yt - ymu) / ysd
        ds = dict(train_input=Xt, train_label=ytn, test_input=Xt[:2], test_label=ytn[:2])
        steps = KC["steps"] if final else KC["steps"] // 2
        for attempt, (opt, kw) in enumerate([("LBFGS", {}), ("Adam", {"lr": 0.01})]):
            torch.manual_seed(SEED); np.random.seed(SEED)
            model = KAN(width=[X.shape[1], p["width"], 1], grid=p["grid"], k=3, seed=SEED, device=dev, grid_range=[-4, 4],
                        auto_save=False)
            model.fit(ds, opt=opt, steps=steps if opt == "LBFGS" else steps * 3, lamb=p["lamb"],
                      update_grid=False, log=10**9, **kw)
            with torch.no_grad():
                ok = bool(torch.isfinite(model(Xt)).all())
            if ok:
                break
            log(f"    KAN {p} diverged with {opt} (non-finite train predictions); retrying" if attempt == 0
                else f"    KAN {p} diverged with Adam too")
        if not ok:
            raise RuntimeError(f"KAN {p} diverged with LBFGS and Adam")
        def f(Z):
            with torch.no_grad():
                out = model(torch.tensor(clipx(Z), device=dev)).cpu().numpy().ravel()
            return out * ysd + ymu
        f.optimizer = opt
        if keep_model:
            f.model, f.prep, f.ymu, f.ysd, f.ds, f.clipx = model, pr, ymu, ysd, ds, clipx
        return f
    return grid, fit


MODELS = {"linreg": (m_linreg, "phys"), "rf": (m_rf, "phys"), "lgbm": (m_lgbm, "phys"),
          "tabpfn": (m_tabpfn, "phys"), "kan_raw": (m_kan, "raw"), "pgkan": (m_kan, "phys")}


# ---------------------------------------------------------------- fold preparation (shared by all models)
def choose_radius(tr):
    import lightgbm as lgb
    groups = tr.location_id.values; y = np.log1p(tr.pm25.values)
    sc = {}
    for R in RADII:
        g = fit_gamma(tr, R)
        X = make_features(tr, R, g)[feature_sets(tr)["phys"]]
        err = []
        for a, b in inner_splits(groups):
            m = lgb.train(dict(objective="regression", learning_rate=0.05, num_leaves=15, min_child_samples=30,
                               seed=SEED, verbose=-1), lgb.Dataset(X.iloc[a], y[a]), 300)
            err.append(((m.predict(X.iloc[b]) - y[b]) ** 2).sum())
        sc[R] = np.sqrt(np.sum(err) / len(y))
    return min(sc, key=sc.get), sc


def fold_prep(df, scheme):
    """Returns list of (fold_id, train_idx, test_idx, radius, gamma)."""
    out = []
    if scheme == "outer":
        fm = outer_folds(df); f = df.location_id.map(fm).values
        splits = [(k, np.where(f != k)[0], np.where(f == k)[0]) for k in sorted(set(f))]
    else:
        cut = pd.Timestamp(CFG["cv"]["temporal_split_date"])
        splits = [(0, np.where(df.date < cut)[0], np.where(df.date >= cut)[0])]
    rows = []
    for k, a, b in splits:
        tr = df.iloc[a]
        R, sc = choose_radius(tr)
        g = fit_gamma(tr, R)
        out.append((k, a, b, R, g))
        rows.append(dict(scheme=scheme, fold=k, n_train=len(a), n_test=len(b),
                         test_stations=" ".join(map(str, sorted(df.iloc[b].location_id.unique()))) if scheme == "outer" else "all",
                         radius_km=R, gamma=g, **{f"inner_rmse_log_r{r}": round(v, 4) for r, v in sc.items()}))
    pd.DataFrame(rows).to_csv(RES / f"fold_choices_{scheme}.csv", index=False)
    return out


# ---------------------------------------------------------------- KAN symbolic (per fold, pgkan only)
LIB = ["x", "x^2", "exp", "log", "sqrt", "tanh", "sin"]


def kan_symbolic(f, Xte, cols):
    """prune -> auto_symbolic -> short refit of the affine parameters. If the refit diverges, the
    symbolic model is rebuilt and used without refit. Returns (predictions on Xte, formula, model)."""
    import torch
    dev_ = f.ds["train_input"].device

    def build():
        try:
            mp = f.model.prune()
        except Exception as e:
            log(f"    prune failed: {e}"); mp = f.model
        try:
            mp.auto_symbolic(lib=LIB, verbose=0)
        except TypeError:
            mp.auto_symbolic(lib=LIB)
        return mp

    def pred(M):
        with torch.no_grad():
            return M(torch.tensor(f.clipx(Xte), device=dev_)).detach().cpu().numpy().ravel() * f.ysd + f.ymu

    mp = build()
    try:
        mp.fit(f.ds, opt="LBFGS", steps=50, log=10**9, update_grid=False)
        ps = pred(mp)
        if not np.isfinite(ps).all():
            raise FloatingPointError("non-finite after symbolic refit")
    except Exception as e:
        log(f"    symbolic refit failed ({e}); using symbolic fit without refit")
        mp = build(); ps = pred(mp)
    try:
        import sympy
        ex = mp.symbolic_formula(var=[sympy.Symbol(c) for c in cols])[0][0]
        ex = ex.xreplace({n: sympy.Float(float(n), 4) for n in ex.atoms(sympy.Float)})  # round, no simplify (can hang)
        formula = str(ex)
    except Exception as e:
        formula = f"(symbolic_formula failed: {e})"
    return ps, formula, mp


# ---------------------------------------------------------------- main loop
def run(name, df, folds, scheme):
    mk, fset = MODELS[name]
    grid, fit = mk()
    cols = feature_sets(df)[fset]
    y_all = np.log1p(df.pm25.values)
    preds, inner_rows, rt = [], [], []
    for k, a, b, R, g in folds:
        t0 = time.time()
        F = make_features(df, R, g)[cols]
        Xtr, Xte, ytr = F.iloc[a], F.iloc[b], y_all[a]
        gtr = df.location_id.values[a]
        splits = inner_splits(gtr)
        # inner CV over the (small) grid -> keep inner OOF preds of every combo
        best, best_s, best_oof = grid[0], np.inf, None
        if len(grid) > 1 or name in ("pgkan", "lgbm"):
            for p in grid:
                oof = np.full(len(a), np.nan)
                for ia, ib in splits:
                    oof[ib] = fit(Xtr.iloc[ia], ytr[ia], gtr[ia], p)(Xtr.iloc[ib])
                s = np.sqrt(np.mean((oof - ytr) ** 2)) if np.isfinite(oof).all() else np.inf
                if s < best_s:
                    best, best_s, best_oof = p, s, oof
        kw = {"final": True} if name in ("pgkan", "kan_raw") else {}
        if name == "pgkan":
            kw["keep_model"] = True
        f = fit(Xtr, ytr, gtr, best, **kw)
        pl = f(Xte)
        if not np.isfinite(pl).all():
            raise RuntimeError(f"fold {k}: {int((~np.isfinite(pl)).sum())} non-finite test predictions")
        sig = float(np.sqrt(np.nanmean((best_oof - ytr) ** 2))) if best_oof is not None else np.nan
        res = pd.DataFrame({"location_id": df.location_id.values[b], "date": df.date.values[b],
                            "region": df.region.values[b], "fold": k, "y_obs": df.pm25.values[b],
                            "pred_log": pl, "pred": np.expm1(pl), "sigma_log": sig,
                            "radius_km": R, "gamma": g, "params": json.dumps(best)})
        extra = ""
        if name == "pgkan":
            try:
                ps, formula, _ = kan_symbolic(f, Xte, cols)
                res["pred_sym"] = np.expm1(ps)
                (RES / f"kan_formula_fold{k}_{scheme}.txt").write_text(formula, encoding="utf-8")
                extra = f" | symbolic R2 {metrics(res.y_obs, res.pred_sym)['R2']:.3f}"
            except Exception as e:
                log(f"    symbolic failed fold {k}: {type(e).__name__}: {e}")
        preds.append(res)
        if best_oof is not None:
            inner_rows.append(pd.DataFrame({"fold": k, "location_id": gtr, "date": df.date.values[a],
                                            "y_log": ytr, "pred_log": best_oof}))
        dt = time.time() - t0; rt.append(dt)
        mm = metrics(res.y_obs, res.pred)
        log(f"  [{name}/{scheme}] fold {k}: r={R}km gamma={g} best={best} test R2 {mm['R2']:.3f} "
            f"RMSE {mm['RMSE']:.1f} ({dt:.0f}s){extra}")
    P = pd.concat(preds, ignore_index=True)
    P["season"] = season(pd.to_datetime(P.date).dt.month.values)
    tag = "oof" if scheme == "outer" else "temporal"
    P.to_parquet(RES / f"{tag}_{name}.parquet", index=False)
    if inner_rows:
        pd.concat(inner_rows).to_parquet(RES / f"inner_{tag}_{name}.parquet", index=False)
    mm = metrics(P.y_obs, P.pred)
    with open(RES / "runtime.csv", "a") as fh:
        fh.write(f"{name},{scheme},{len(folds)},{np.sum(rt):.1f},{np.mean(rt):.1f}\n")
    log(f"== {name}/{scheme}: R2 {mm['R2']:.3f} RMSE {mm['RMSE']:.2f} MAE {mm['MAE']:.2f} bias {mm['bias']:.2f} "
        f"cat {mm['cat_acc']:.3f}  total {np.sum(rt)/60:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--scheme", default="outer", choices=["outer", "temporal"])
    a = ap.parse_args()
    df = pd.read_parquet(ROOT / "data/processed/train_station.parquet")
    n0 = len(df); df = df[df.pm25.notna()].reset_index(drop=True)
    log(f"### stage2 {a.scheme} models={a.models} rows {n0}->{len(df)} stations {df.location_id.nunique()} seed {SEED}")
    folds = fold_prep(df, a.scheme)
    for k, a_, b_, R, g in folds:
        log(f"  fold {k}: train {len(a_)} test {len(b_)} radius {R} km gamma {g}")
    for m in a.models:
        try:
            run(m, df, folds, a.scheme)
        except Exception as e:
            import traceback
            log(f"!! {m}/{a.scheme} FAILED: {type(e).__name__}: {e}")
            with open(RES / "stage2_errors.txt", "a") as fh:
                fh.write(traceback.format_exc() + "\n")


if __name__ == "__main__":
    main()
