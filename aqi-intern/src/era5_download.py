"""Phase 2: download ERA5 single-level hourly fields, one file per month.

Credentials come from ~/.cdsapirc (never printed). Skips months already present.
Usage: python src/era5_download.py [--only YYYY-MM]
"""
import argparse, os, threading, sys, time, zipfile, shutil
from pathlib import Path
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "config.yaml"))
EC = CFG["era5"]
OUT = ROOT / "data/raw/era5"
LOG = ROOT / "logs/era5_download.log"


def log(msg):
    line = f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def month_done(ym):
    d = OUT / ym
    return d.exists() and any(d.glob("*.nc"))


def fetch(client, ym):
    y, m = ym.split("-")
    days = pd.Period(ym).days_in_month
    req = {"product_type": ["reanalysis"], "variable": EC["variables"], "year": [y], "month": [m],
           "day": [f"{d:02d}" for d in range(1, days + 1)], "time": [f"{h:02d}:00" for h in range(24)],
           "area": EC["area"], "data_format": "netcdf", "download_format": "unarchived"}
    tmp = OUT / f"{ym}.{os.getpid()}.{threading.get_ident()}.download"  # unique per process/thread
    client.retrieve(EC["dataset"], req, str(tmp))
    d = OUT / ym
    d.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(tmp):
        with zipfile.ZipFile(tmp) as z:
            z.extractall(d)
        tmp.unlink()
    else:
        shutil.move(tmp, d / f"era5_{ym}.nc")
    return sorted(p.name for p in d.glob("*.nc"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--workers", type=int, default=CFG["era5"].get("workers", 4))
    ap.add_argument("--exclude", nargs="*")
    a = ap.parse_args()
    if not (Path.home() / ".cdsapirc").exists():
        log("ERROR ~/.cdsapirc missing"); sys.exit(2)
    import cdsapi
    OUT.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client(quiet=True, progress=False)
    months = [str(p) for p in pd.period_range(EC["months_start"], EC["months_end"], freq="M")]
    if a.only:
        months = [a.only]
    months = [m for m in months if m not in set(a.exclude or [])]

    def one(ym):
        if month_done(ym):
            log(f"{ym} already present, skip"); return
        cl = cdsapi.Client(quiet=True, progress=False)  # one client per thread
        for attempt in (1, 2, 3):
            try:
                t = time.time(); log(f"{ym} request attempt {attempt}")
                files = fetch(cl, ym)
                log(f"{ym} OK in {(time.time()-t)/60:.1f} min -> {files}")
                return
            except Exception as e:
                log(f"{ym} FAILED attempt {attempt}: {type(e).__name__}: {str(e)[:300]}")
                time.sleep(30 * attempt)
        log(f"{ym} GAVE UP")

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max(1, a.workers)) as ex:  # CDS queues requests per user; parallel cuts wall time
        list(ex.map(one, months))
    log("done: " + ", ".join(f"{m}:{'ok' if month_done(m) else 'MISSING'}" for m in months))


if __name__ == "__main__":
    main()
