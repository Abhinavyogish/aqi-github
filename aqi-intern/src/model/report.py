"""Phase 8: RESULTS.md, explainability and final figures — built only from saved OOF prediction files.

usage: python src/model/report.py
"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CFG, SEED, RES, ROOT, metrics, make_features, feature_sets, fit_gamma, CAT_NAMES
import stage2 as S2

warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
FIG = ROOT / "reports/figures/final"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "font.size": 10})
LABEL = {"linreg": "Linear regression (Ridge)", "rf": "Random Forest", "lgbm": "LightGBM", "tabpfn": "TabPFN",
         "kan_raw": "Plain KAN (raw features)", "pgkan": "PG-KAN", "pgkan_gp": "PG-KAN-GP", "lgbm_gp": "LightGBM-GP",
         "pgkan_sym": "PG-KAN symbolic formula (only folds with finite symbolic output, see n)"}
ORDER = ["linreg", "rf", "lgbm", "tabpfn", "kan_raw", "pgkan", "pgkan_gp", "lgbm_gp"]
FINAL = "pgkan_gp"


def load(tag, name):
    f = RES / f"{tag}_{name}.parquet"
    return pd.read_parquet(f) if f.exists() else None


def fmt_row(name, m):
    return f"| {LABEL.get(name, name)} | {m['R2']:.3f} | {m['RMSE']:.2f} | {m['MAE']:.2f} | {m['bias']:+.2f} | {m['cat_acc']*100:.1f}% | {m['n']} |"


def main():
    t0 = time.time()
    df = pd.read_parquet(ROOT / "data/processed/train_station.parquet")
    era = S2.feature_sets(df)["phys"].__contains__("blh_day")
    oofs = {n: load("oof", n) for n in ORDER}
    P = oofs.get("pgkan")
    if P is not None and "pred_sym" in P:
        oofs["pgkan_sym"] = P.assign(pred=P.pred_sym)
    H = "| Model | R² | RMSE (µg/m³) | MAE (µg/m³) | Bias (µg/m³) | CPCB category acc. | n |\n|---|---|---|---|---|---|---|"
    main_rows, mt = [], {}
    for n in ORDER + ["pgkan_sym"]:
        o = oofs.get(n)
        if o is None:
            main_rows.append(f"| {LABEL[n]} | not run | | | | | |"); continue
        mt[n] = metrics(o.y_obs, o.pred); main_rows.append(fmt_row(n, mt[n]))
    pd.DataFrame(mt).T.to_csv(RES / "metrics_outer.csv")
    trows, tm = [], {}
    for n in ORDER:
        o = load("temporal", n)
        if o is None:
            trows.append(f"| {LABEL[n]} | not run | | | | | |"); continue
        tm[n] = metrics(o.y_obs, o.pred); trows.append(fmt_row(n, tm[n]))
    pd.DataFrame(tm).T.to_csv(RES / "metrics_temporal.csv")

    # breakdowns
    def brk(col):
        rows = []
        for n in ["lgbm", "pgkan", "pgkan_gp", "lgbm_gp"]:
            o = oofs.get(n)
            if o is None: continue
            o = o.assign(region2=np.where(o.region == "ncr", "NCR", "rest of UP"))
            for k, g in o.groupby(col):
                m = metrics(g.y_obs, g.pred); rows.append(dict(model=n, group=k, **m))
        return pd.DataFrame(rows)
    bs, br = brk("season"), brk("region2")
    bs.to_csv(RES / "breakdown_season.csv", index=False); br.to_csv(RES / "breakdown_region.csv", index=False)

    def piv(b):
        if b.empty: return "(none)"
        t = b.pivot_table(index="group", columns="model", values=["R2", "RMSE"]).round(3)
        t.columns = [f"{a} {LABEL.get(c, c)}" for a, c in t.columns]
        n = b.groupby("group").n.first(); t.insert(0, "n", n)
        return t.to_markdown()

    # calibration
    cal_rows = []
    for n in ["pgkan", "lgbm", "pgkan_gp", "lgbm_gp"]:
        o = oofs.get(n)
        if o is None or o.sigma_log.isna().all(): continue
        yl = np.log1p(o.y_obs); z = np.abs(yl - o.pred_log) / o.sigma_log
        cal_rows.append(dict(model=n, within_1sigma=(z <= 1).mean(), within_2sigma=(z <= 2).mean(),
                             median_sigma_log=o.sigma_log.median()))
    cal = pd.DataFrame(cal_rows); cal.to_csv(RES / "calibration.csv", index=False)

    # ---------------- final (all-station) fits for explainability ----------------
    y = np.log1p(df.pm25.values); g = df.location_id.values
    R, sc = S2.choose_radius(df); gam = fit_gamma(df, R)
    fs = feature_sets(df)
    X = make_features(df, R, gam)[fs["phys"]]
    mode_params = lambda n: json.loads(oofs[n].groupby("fold").params.first().mode().iloc[0])
    shap_ok = []
    try:
        import shap
        grid, fit = S2.m_lgbm(); fl = fit(X, y, g, mode_params("lgbm"))
        fl.model.save_model(str(ROOT / "models/lgbm_all_stations.txt")) if (ROOT / "models").mkdir(exist_ok=True) is None else None
        sv = shap.TreeExplainer(fl.model).shap_values(X)
        plt.figure(); shap.summary_plot(sv, X, show=False, plot_size=(8, 6))
        plt.title("SHAP: LightGBM (all stations, log PM2.5)"); plt.tight_layout()
        plt.savefig(FIG / "fig4a_shap_lgbm.png", bbox_inches="tight"); plt.close("all"); shap_ok.append("lgbm")
    except Exception as e:
        print("SHAP lgbm failed:", e)
    kan_txt = []
    try:
        import torch
        grid, fit = S2.m_kan(); pk = mode_params("pgkan")
        fk = fit(X, y, g, pk, keep_model=True, final=True)
        # KAN learned activation functions
        try:
            fk.model(fk.ds["train_input"]); fk.model.plot(beta=3, in_vars=fs["phys"], out_vars=["log PM2.5"])
            plt.savefig(ROOT / "reports/figures/kan_functions.png", bbox_inches="tight", dpi=200); plt.close("all")
        except Exception as e:
            print("kan plot failed:", e)
        # 1-D response curves (others at median), in µg/m³
        med = X.median()
        cols = fs["phys"]; nc = 4; nr = int(np.ceil(len(cols) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(4 * nc, 3 * nr)); axs = axs.ravel()
        for ax, c in zip(axs, cols):
            v = np.linspace(X[c].quantile(0.02), X[c].quantile(0.98), 60)
            Z = pd.DataFrame([med.values] * 60, columns=cols); Z[c] = v
            ax.plot(v, np.expm1(fk(Z)), color="#225ea8"); ax.set_xlabel(c); ax.set_ylabel("PM2.5 (µg/m³)")
        for ax in axs[len(cols):]: ax.axis("off")
        fig.suptitle("PG-KAN learned response curves (other inputs at median)"); fig.tight_layout()
        fig.savefig(FIG / "fig5_kan_functions.png"); plt.close(fig)
        # SHAP for pgkan (KernelExplainer, k-means background)
        try:
            import shap
            rng = np.random.default_rng(SEED)
            bg = shap.kmeans(X, 30)  # 30-cluster background keeps KernelExplainer tractable
            ex = X.iloc[rng.choice(len(X), 100, replace=False)]
            ke = shap.KernelExplainer(lambda A: fk(pd.DataFrame(A, columns=cols)), bg)
            svk = ke.shap_values(ex, nsamples=100, silent=True)
            plt.figure(); shap.summary_plot(svk, ex, show=False, plot_size=(8, 6))
            plt.title("SHAP: PG-KAN (KernelExplainer, 30-cluster background, 100 rows)"); plt.tight_layout()
            plt.savefig(FIG / "fig4b_shap_pgkan.png", bbox_inches="tight"); plt.close("all"); shap_ok.append("pgkan")
        except Exception as e:
            print("SHAP pgkan failed:", e)
        # symbolic formula on all-station fit
        ps, formula, _ = S2.kan_symbolic(fk, X, cols)
        r2_in_sym = metrics(df.pm25, np.expm1(ps))["R2"]; r2_in_spl = metrics(df.pm25, np.expm1(fk(X)))["R2"]
        vmap = "\n".join(f"  x_{i+1} = standardised {c}  (mean {fk.prep.mu[c]:.4g}, sd {fk.prep.sd[c]:.4g})" for i, c in enumerate(cols))
        heldout = ""
        if "pgkan_sym" in mt:  # compare on the same rows (folds where the symbolic output is finite)
            Q = oofs["pgkan"]; q = np.isfinite(Q.pred_sym)
            ms, mp_ = metrics(Q.y_obs[q], Q.pred_sym[q]), metrics(Q.y_obs[q], Q.pred[q])
            heldout = (f"Held-out (outer CV, per-fold symbolic fits, same {int(q.sum())} rows, folds "
                       f"{sorted(int(v) for v in Q.fold[q].unique())}): spline R² {mp_['R2']:.3f} vs symbolic R² "
                       f"{ms['R2']:.3f}; RMSE {mp_['RMSE']:.2f} vs {ms['RMSE']:.2f} µg/m³")
        kan_txt = [f"PG-KAN symbolic formula (all 23 stations, width {pk}, radius {R} km, gamma {gam}, seed {SEED})",
                   f"Output: z = standardised log1p(PM2.5); PM2.5 = expm1(z * {fk.ysd:.4f} + {fk.ymu:.4f})",
                   f"Library: {S2.LIB}", "", "formula:", formula, "", "variables:", vmap, "",
                   f"In-sample (all stations): spline R² {r2_in_spl:.3f}, symbolic R² {r2_in_sym:.3f}", heldout]
        (RES / "kan_formula.txt").write_text("\n".join(kan_txt), encoding="utf-8")
    except Exception as e:
        import traceback; traceback.print_exc(); print("KAN explain failed:", e)

    # ---------------- figures from OOF files ----------------
    F = oofs.get(FINAL) if oofs.get(FINAL) is not None else oofs.get("pgkan")
    fname = FINAL if oofs.get(FINAL) is not None else "pgkan"
    figs = []
    if F is not None:
        fig, ax = plt.subplots(figsize=(6, 6))
        hb = ax.hexbin(F.y_obs, F.pred, gridsize=60, bins="log", cmap="viridis", mincnt=1)
        lim = max(F.y_obs.quantile(0.995), F.pred.quantile(0.995)); ax.plot([0, lim], [0, lim], "r--", lw=1, label="1:1")
        ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_xlabel("Observed PM2.5 (µg/m³)"); ax.set_ylabel("Predicted PM2.5 (µg/m³)")
        m = metrics(F.y_obs, F.pred)
        ax.set_title(f"{LABEL[fname]}, held-out stations (GroupKFold-6)\nR² {m['R2']:.3f}, RMSE {m['RMSE']:.1f} µg/m³, n={m['n']}")
        fig.colorbar(hb, label="count (log)"); ax.legend(loc="upper left"); fig.tight_layout()
        fig.savefig(FIG / "fig1_pred_vs_obs.png"); plt.close(fig); figs.append("fig1_pred_vs_obs.png")
        # time series for 3 stations (one NCR, central, east): the station with most rows in each region
        st = pd.read_csv(ROOT / "stations.csv").set_index("location_id")
        picks = []
        for rg in ["ncr", "central", "east"]:
            c = F[F.region == rg].location_id.value_counts()
            if len(c): picks.append(c.index[0])
        fig, axs = plt.subplots(len(picks), 1, figsize=(12, 3.2 * len(picks)), sharex=True)
        for ax, lid in zip(np.atleast_1d(axs), picks):
            x = F[F.location_id == lid].sort_values("date"); d = pd.to_datetime(x.date)
            if "lo2" in x:
                ax.fill_between(d, x.lo2, x.hi2, color="#9ecae1", alpha=0.5, label="±2σ")
            ax.plot(d, x.y_obs, color="k", lw=0.8, label="observed")
            ax.plot(d, x.pred, color="#d7301f", lw=0.9, label="predicted (held out)")
            ax.set_ylabel("PM2.5 (µg/m³)"); ax.set_title(f"{st.station_name[lid]} ({st.region[lid]})", fontsize=9)
        np.atleast_1d(axs)[0].legend(loc="upper right", ncol=3, fontsize=8); fig.tight_layout()
        fig.savefig(FIG / "fig2_timeseries.png"); plt.close(fig); figs.append("fig2_timeseries.png")
    if not bs.empty:
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        for ax, b, ttl in [(axs[0], bs, "by season"), (axs[1], br, "by region")]:
            t = b.pivot_table(index="group", columns="model", values="RMSE")
            t = t[[c for c in ["lgbm", "lgbm_gp", "pgkan", "pgkan_gp"] if c in t]]
            t.rename(columns=LABEL).plot.bar(ax=ax, rot=0); ax.set_ylabel("RMSE (µg/m³)"); ax.set_xlabel(""); ax.set_title(f"Held-out error {ttl}")
        fig.tight_layout(); fig.savefig(FIG / "fig3_error_season_region.png"); plt.close(fig); figs.append("fig3_error_season_region.png")
    if mt:
        names = [n for n in ORDER + ["pgkan_sym"] if n in mt]
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
        axs[0].barh([LABEL[n] for n in names], [mt[n]["R2"] for n in names], color="#2b8cbe"); axs[0].set_xlabel("R² (held-out stations)")
        axs[1].barh([LABEL[n] for n in names], [mt[n]["RMSE"] for n in names], color="#e34a33"); axs[1].set_xlabel("RMSE (µg/m³)")
        axs[1].set_yticklabels([])
        fig.suptitle("Model comparison, GroupKFold-6 leave-station-out"); fig.tight_layout()
        fig.savefig(FIG / "fig6_model_comparison.png"); plt.close(fig); figs.append("fig6_model_comparison.png")
    if not cal.empty:
        zs = np.linspace(0.1, 3, 30); from scipy.stats import norm
        fig, ax = plt.subplots(figsize=(6, 5)); ax.plot(2 * norm.cdf(zs) - 1, 2 * norm.cdf(zs) - 1, "k--", label="ideal")
        for n in cal.model:
            o = oofs[n]; z = np.abs(np.log1p(o.y_obs) - o.pred_log) / o.sigma_log
            ax.plot(2 * norm.cdf(zs) - 1, [(z <= k).mean() for k in zs], label=LABEL[n])
        ax.set_xlabel("Nominal coverage of ±zσ interval"); ax.set_ylabel("Observed coverage (held-out)")
        ax.legend(); ax.set_title("Uncertainty calibration"); fig.tight_layout()
        fig.savefig(FIG / "fig7_calibration.png"); plt.close(fig); figs.append("fig7_calibration.png")
    figs += [f for f in ["fig4a_shap_lgbm.png", "fig4b_shap_pgkan.png", "fig5_kan_functions.png"] if (FIG / f).exists()]

    # ---------------- RESULTS.md ----------------
    fc = pd.read_csv(RES / "fold_choices_outer.csv")
    gpp = pd.read_csv(RES / "gp_params.csv") if (RES / "gp_params.csv").exists() else None
    s1 = (RES / "stage1_gapfill.md").read_text(encoding="utf-8").splitlines()
    rt = pd.read_csv(RES / "runtime.csv", header=None, names=["model", "scheme", "folds", "total_s", "per_fold_s"]) if (RES / "runtime.csv").exists() else None
    run_label = "full run with ERA5" if era else "**NO-ERA5 PRELIMINARY RUN** (station-sensor T and RH; no BLH/wind/precip; no grid prediction)"
    L = [f"# RESULTS: PG-KAN-GP PM2.5 estimation for Uttar Pradesh", "",
         f"- Run type: {run_label}",
         f"- Generated by `src/model/report.py` on {pd.Timestamp.now():%Y-%m-%d %H:%M}; seed {SEED}",
         f"- Validation: **GroupKFold(6) leave-station-out** (stations grouped by `location_id`, folds stratified by region), "
         f"inner GroupKFold(4) on training stations for all tuning (hyper-parameters, AOD radius, γ). Not full LOSO (runtime budget).",
         f"- Data: {df.location_id.nunique()} stations, {len(df)} station-days ({df.date.min():%Y-%m-%d} → {df.date.max():%Y-%m-%d}); "
         f"Bareilly (358467) trimmed before 2026-03-15.",
         f"- Target log1p(PM2.5); metrics on µg/m³ after expm1. CPCB bands: 0–30, 31–60, 61–90, 91–120, 121–250, >250.",
         f"- Features (PG set): {', '.join(fs['phys'])}. Raw set (kan_raw): {', '.join(fs['raw'])}. No coordinates, no PM lags.",
         "", "## 1. Main table (held-out stations, outer CV)", "", H, *main_rows, "",
         "TabPFN: not run. tabpfn 6.x needs an interactive browser login and licence acceptance (Prior Labs) to download weights, which isn't possible unattended.", "",
         "## 2. Temporal holdout (train 2025-03-01 → 2026-03-31, test 2026-04-01 → 2026-09-30, all stations)", "", H, *trows, "",
         "GP variants are not applicable to the temporal holdout (no training-station residuals exist on test days).", "",
         "## 3. Breakdown by season (held-out stations)", "", piv(bs), "", "## 4. Breakdown by region", "", piv(br), "",
         "## 5. Stage-1 AOD gap-fill", ""] + [l for l in s1[2:7]] + ["",
         "## 6. Uncertainty calibration (share of held-out observations inside ±1σ / ±2σ on the log scale)", "",
         cal.round(3).to_markdown(index=False) if not cal.empty else "(none)", "",
         "Ideal: 0.683 / 0.954. For PG-KAN and LightGBM without GP, σ is the homoscedastic inner-CV residual SD.", ""]
    if gpp is not None:
        L += ["GP kernel hyper-parameters (pooled per fold):", "", gpp.round(4).to_markdown(index=False), ""]
    L += ["## 7. KAN symbolic formula", "", "```", *(kan_txt or ["(not available)"]), "```", "",
          "Plain-English reading: see the interpretation section below.", "",
          "## 8. Fold choices", "", fc.to_markdown(index=False), ""]
    if rt is not None:
        L += ["## 9. Runtime (s)", "", rt.to_markdown(index=False), ""]
    L += ["## 10. Interpretation", "", "<!-- INTERPRETATION -->", "",
          "## 11. Mapping to the write-up placeholders", "", "<!-- MAPPING -->", "",
          "## Figures", ""] + [f"- `reports/figures/final/{f}`" for f in figs] + \
         ["- `reports/figures/kan_functions.png` (pykan activation plot)" if (ROOT / "reports/figures/kan_functions.png").exists() else "",
          "- diagnostics: `reports/figures/diag_station_aod_pm_corr.png`, `diag_pooled_scatter_season.png`, `diag_aod_coverage_heatmap.png`"]
    out = RES / "RESULTS.md"
    if out.exists():  # keep hand-written interpretation/mapping if present
        old = out.read_text(encoding="utf-8")
        for tag in ("INTERPRETATION", "MAPPING"):
            a, b = f"<!-- {tag} -->", f"<!-- /{tag} -->"
            if a in old and b in old:
                L = [l if l != a else old[old.index(a):old.index(b) + len(b)] for l in L]
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(main_rows)); print(f"figures: {len(figs)}; report done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
