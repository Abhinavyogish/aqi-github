"""Phase 7 / Stage 3: GP kriging of Stage-2 log residuals (pooled kernel hyper-parameters per outer fold).

Kernel: C * Matern(nu=1.5, l) + White(s2), on UTM-44N coordinates in km.
Training residuals are honest: inner-CV out-of-fold predictions on the training stations of each fold.
usage: python src/model/stage3_gp.py --models pgkan lgbm
Outputs reports/results/oof_<model>_gp.parquet, reports/results/gp_params.csv
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CFG, SEED, RES, ROOT, metrics


def matern15(D, l):
    a = np.sqrt(3) * D / l
    return (1 + a) * np.exp(-a)


def neg_pooled_lml(theta, days):
    C, l, s2 = np.exp(theta)
    tot = 0.0
    for D, r in days:
        K = C * matern15(D, l) + (s2 + 1e-8) * np.eye(len(r))
        try:
            cf = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e12
        tot += -0.5 * r @ cho_solve(cf, r) - np.log(np.diag(cf[0])).sum() - 0.5 * len(r) * np.log(2 * np.pi)
    return -tot


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", default=["pgkan", "lgbm"])
    ap.add_argument("--mean", default="zero", choices=["zero", "daily"],
                    help="zero: simple kriging of residuals; daily: subtract each day's mean training-station residual "
                         "(applied everywhere) and krige the deviations (ordinary-kriging style)")
    a = ap.parse_args()
    tag = "gp" if a.mean == "zero" else "gpok"
    st = pd.read_csv(ROOT / "stations.csv")
    tf = Transformer.from_crs("EPSG:4326", f"EPSG:{CFG['gp']['utm_epsg']}", always_xy=True)
    x, y = tf.transform(st.lon.values, st.lat.values)
    XY = dict(zip(st.location_id, np.c_[x, y] / 1000.0))
    prow = []
    for name in a.models:
        oof = pd.read_parquet(RES / f"oof_{name}.parquet")
        inn = pd.read_parquet(RES / f"inner_oof_{name}.parquet")
        inn["r"] = inn.y_log - inn.pred_log
        if a.mean == "daily":  # daily network-mean residual, from the training-fold stations only
            inn["b"] = inn.groupby(["fold", "date"]).r.transform("mean"); inn["r"] = inn.r - inn.b
        outs = []
        for k in sorted(oof.fold.unique()):
            tr = inn[inn.fold == k]; te = oof[oof.fold == k].copy()
            days = []
            for d, g in tr.groupby("date"):
                if len(g) < 3:
                    continue
                P = np.array([XY[i] for i in g.location_id])
                D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
                days.append((D, g.r.values))
            v = tr.r.var()
            best = None
            for l0 in (50.0, 200.0, 800.0):  # multi-start
                res = minimize(neg_pooled_lml, np.log([v * 0.5, l0, v * 0.5]), args=(days,), method="L-BFGS-B",
                               bounds=[(np.log(1e-4), np.log(10)), (np.log(5), np.log(3000)), (np.log(1e-4), np.log(10))])
                if best is None or res.fun < best.fun:
                    best = res
            C, l, s2 = np.exp(best.x)
            prow.append(dict(model=name, fold=k, C=C, length_km=l, white=s2, n_days=len(days),
                             resid_var=v, neg_lml=best.fun))
            bmap = tr.groupby("date").b.first() if a.mean == "daily" else None
            mu = np.zeros(len(te)); sd = np.full(len(te), np.sqrt(C + s2))
            trd = {d: g for d, g in tr.groupby("date")}
            te_idx = te.reset_index(drop=True)
            for d, g in te_idx.groupby("date"):
                t = trd.get(d)
                if t is None or len(t) == 0:
                    continue
                P = np.array([XY[i] for i in t.location_id]); Q = np.array([XY[i] for i in g.location_id])
                K = C * matern15(np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)), l) + s2 * np.eye(len(P))
                Ks = C * matern15(np.sqrt(((Q[:, None] - P[None]) ** 2).sum(-1)), l)
                cf = cho_factor(K + 1e-8 * np.eye(len(P)), lower=True)
                mu[g.index] = Ks @ cho_solve(cf, t.r.values) + (bmap[d] if bmap is not None else 0.0)
                var = C + s2 - np.einsum("ij,ji->i", Ks, cho_solve(cf, Ks.T))
                sd[g.index] = np.sqrt(np.maximum(var, 1e-8))
            te = te_idx.assign(gp_mu=mu, pred_log=te_idx.pred_log + mu, sigma_log=sd)
            te["pred"] = np.expm1(te.pred_log)
            outs.append(te)
            m0 = metrics(te.y_obs, np.expm1(te.pred_log - te.gp_mu)); m1 = metrics(te.y_obs, te.pred)
            print(f"[{name}_{tag}] fold {k}: C={C:.3f} l={l:.0f}km white={s2:.3f}  R2 {m0['R2']:.3f} -> {m1['R2']:.3f}")
        P = pd.concat(outs, ignore_index=True)
        for z in (1, 2):
            P[f"lo{z}"] = np.expm1(P.pred_log - z * P.sigma_log); P[f"hi{z}"] = np.expm1(P.pred_log + z * P.sigma_log)
        P.to_parquet(RES / f"oof_{name}_{tag}.parquet", index=False)
        m = metrics(P.y_obs, P.pred)
        print(f"== {name}_{tag}: R2 {m['R2']:.3f} RMSE {m['RMSE']:.2f} MAE {m['MAE']:.2f} bias {m['bias']:.2f} cat {m['cat_acc']:.3f}")
    pd.DataFrame(prow).to_csv(RES / f"{tag}_params.csv" if tag != "gp" else RES / "gp_params.csv", index=False)


if __name__ == "__main__":
    main()
