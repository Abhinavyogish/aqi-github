"""Run the whole pipeline (Phases 1-9) from raw data.

usage: .venv\\Scripts\\python.exe run_all.py [--skip-download] [--skip-insat] [--skip-stage1] [--from STEP]
Steps: insat, era5_download, era5_extract, stage1, merge, stage2, stage2_temporal, gp, report, predict, export
Phases needing ERA5 (era5_extract, predict) are skipped automatically when ERA5 files are absent.
"""
import argparse, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
STEPS = [
    ("insat", ["src/insat_daily.py"]),
    ("era5_download", ["src/era5_download.py"]),
    ("era5_extract", ["src/era5_extract.py"]),
    ("stage1", ["src/model/stage1_aod.py"]),
    ("merge", ["src/merge.py"]),
    ("stage2", ["src/model/stage2.py", "--models", "linreg", "rf", "lgbm", "tabpfn", "kan_raw", "pgkan"]),
    ("stage2_temporal", ["src/model/stage2.py", "--scheme", "temporal", "--models", "linreg", "rf", "lgbm", "kan_raw", "pgkan"]),
    ("gp", ["src/model/stage3_gp.py", "--models", "pgkan", "lgbm"]),
    ("report", ["src/model/report.py"]),
    ("predict", ["src/predict_grid.py"]),
    ("export", ["src/export_dashboard.py"]),
]


def era5_present():
    d = ROOT / "data/raw/era5"
    return d.exists() and any(d.rglob("*.nc"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--skip-insat", action="store_true")
    ap.add_argument("--skip-stage1", action="store_true")
    ap.add_argument("--from", dest="start")
    a = ap.parse_args()
    names = [s for s, _ in STEPS]
    start = names.index(a.start) if a.start else 0
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for name, cmd in STEPS[start:]:
        if (name == "era5_download" and a.skip_download) or (name == "insat" and a.skip_insat) \
                or (name == "stage1" and a.skip_stage1):
            print(f"-- skip {name}"); continue
        if name in ("era5_extract", "predict") and not era5_present():
            print(f"-- skip {name} (no ERA5 files in data/raw/era5)"); continue
        t = time.time(); print(f"== {name}: {' '.join(cmd)}", flush=True)
        r = subprocess.run([PY, *cmd], cwd=ROOT, env=env)
        print(f"   {name} exit {r.returncode} in {(time.time()-t)/60:.1f} min", flush=True)
        if r.returncode != 0 and name not in ("era5_download", "predict"):
            sys.exit(f"step {name} failed")


if __name__ == "__main__":
    main()
