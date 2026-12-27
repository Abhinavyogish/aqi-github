"""Write data/processed/dashboard_export/model_meta.json from reports/results/metrics_outer.csv
(the same numbers as RESULTS.md). Grid exports are written by src/predict_grid.py when ERA5 exists."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "reports/results"
OUT = ROOT / "data/processed/dashboard_export"; OUT.mkdir(parents=True, exist_ok=True)
LABEL = {"pgkan_gp": "PG-KAN-GP", "pgkan": "PG-KAN", "lgbm_gp": "LightGBM-GP", "lgbm": "LightGBM"}

m = pd.read_csv(RES / "metrics_outer.csv", index_col=0)
final = next(n for n in ["pgkan_gp", "pgkan", "lgbm_gp", "lgbm"] if n in m.index)
ts = pd.read_parquet(ROOT / "data/processed/train_station.parquet", columns=["met_source"])
era = (ts.met_source == "era5").any()
grid = (OUT / "grid_meta.json").exists()
meta = {
    "model": final, "model_label": LABEL[final],
    "run_type": "full" if era else "no_era5_preliminary",
    "run_label": "" if era else "preliminary (no ERA5)",
    "validation": f"GroupKFold(6) leave-station-out, {int(m.loc[final, 'n'])} station-days",
    "metrics": {k: float(m.loc[final, k]) for k in ["R2", "RMSE", "MAE", "bias", "cat_acc"]},
    "all_models": {i: {k: float(r[k]) for k in ["R2", "RMSE", "cat_acc"]} for i, r in m.iterrows()},
    "grid_available": grid,
    "note": ("Held-out stations only. Station markers are measured values; model values are estimates."
             + ("" if era else " Station-only run without ERA5 meteorology: no grid estimates.")),
    "source": "aqi-intern/reports/results/RESULTS.md",
}
(OUT / "model_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
print(f"model_meta.json: {final} R2 {meta['metrics']['R2']:.3f} RMSE {meta['metrics']['RMSE']:.2f} run {meta['run_type']}")
