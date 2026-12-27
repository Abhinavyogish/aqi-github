"""Phase 0: audit the INSAT-3DS bulk archive (read-only)."""
import re, sys
from pathlib import Path
import pandas as pd
import h5py

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT.parent / "Oct26_192770"
OUT = ROOT / "reports"
PAT = re.compile(r"3SIMG_(\d{2}[A-Z]{3}\d{4})_(\d{4})_L2G_AOD_V01R00\.h5$")

rows = []
files = sorted(ARCH.rglob("*.h5"))
print(f"files found: {len(files)}")
for f in files:
    m = PAT.search(f.name)
    ok, err = True, ""
    try:
        with h5py.File(f, "r") as h:
            _ = h["AOD"].shape
    except Exception as e:  # noqa
        ok, err = False, str(e)[:120]
    rows.append(dict(file=f.name, size_mb=f.stat().st_size / 1e6,
                     date=pd.to_datetime(m.group(1), format="%d%b%Y").date() if m else None,
                     slot_utc=m.group(2) if m else None, opens=ok, error=err))
df = pd.DataFrame(rows)
df.to_csv(OUT / "insat_archive_audit.csv", index=False)

study = pd.date_range("2025-03-01", "2026-09-30").date
in_study = df[df.date.isin(study)]
per_day = in_study.groupby("date").size()
missing = [d for d in study if d not in per_day.index]
per_slot = df.groupby("slot_utc").size()
bad = df[~df.opens]
lines = ["# INSAT-3DS archive audit (Oct26_192770)", "",
         f"- total .h5 files: {len(df)}, total size: {df.size_mb.sum()/1e3:.2f} GB",
         f"- date range in archive: {df.date.min()} -> {df.date.max()}",
         f"- files inside study period (2025-03-01..2026-09-30): {len(in_study)}",
         f"- study days with >=1 file: {per_day.size} / {len(study)}",
         f"- fully missing study days: {len(missing)}",
         f"- files per day (study): min {per_day.min()}, median {per_day.median():.0f}, max {per_day.max()}",
         f"- files failing to open with h5py: {len(bad)}", "",
         "## Files per UTC slot", "", "| slot | n |", "|---|---|"]
lines += [f"| {s} | {n} |" for s, n in per_slot.items()]
lines += ["", "## Files per month (study)", "", "| month | files | days |", "|---|---|---|"]
mm = in_study.assign(month=pd.to_datetime(in_study.date).dt.strftime("%Y-%m")).groupby("month")
for k, g in mm:
    lines.append(f"| {k} | {len(g)} | {g.date.nunique()} |")
lines += ["", "## Fully missing days", ""]
lines += [", ".join(str(d) for d in missing) if missing else "none"]
if len(bad):
    lines += ["", "## Unreadable files", ""] + [f"- {r.file}: {r.error}" for r in bad.itertuples()]
(OUT / "insat_archive_audit.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines[:9]))
