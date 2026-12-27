#!/usr/bin/env python
"""Task 2: turn the raw OpenAQ day files into clean hourly and daily tables.

Source is the OpenAQ archive rather than the CPCB portal (see
reports/data_source_note.md), but the measurements are CPCB's own CAAQMS network,
hence the module name.

The raw files are 15-minute readings, so the order of operations matters:

    15-min rows -> validity filter -> hourly mean -> daily mean (>= min_hours_per_day)

Doing the daily mean straight off the 15-minute rows would let a day with readings
clustered in a few hours masquerade as a full day.

Outputs:
    data/interim/pm_hourly.csv.gz   one row per station-hour (IST)
    data/processed/pm_daily.csv     one row per station-day, only days that qualify
    reports/clean_summary.csv       per-station retention

Usage:
    python src/cpcb_clean.py
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from openaq_s3 import decode_csv  # noqa: E402

RAW = ROOT / "data" / "raw" / "openaq"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
SUMMARY = ROOT / "reports" / "clean_summary.csv"

KEEP = ["pm25", "pm10", "temperature", "relativehumidity"]
IST = "Asia/Kolkata"


def read_station_raw(location_id: int, start: date, end: date) -> pd.DataFrame:
    """Every 15-minute reading for one station, long format."""
    records = []
    for path in sorted((RAW / str(location_id)).glob("*.csv.gz")):
        stamp = path.stem.replace(".csv", "").rsplit("-", 1)[-1]
        if len(stamp) == 8:
            d = date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:8]))
            # A day file can spill a few rows into the next date, so allow a
            # one-day margin here and clip precisely after timezone conversion.
            if not (start <= d <= end):
                continue
        for r in decode_csv(path.read_bytes()):
            if r[6] in KEEP:
                records.append((r[3], r[6], r[8]))

    if not records:
        return pd.DataFrame(columns=["datetime", "parameter", "value"])

    df = pd.DataFrame(records, columns=["datetime", "parameter", "value"])
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, format="ISO8601")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna(subset=["value"])


def to_hourly(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Validity filter, then collapse 15-minute readings to hourly means (IST)."""
    lo, hi = cfg["cpcb"]["pm25_valid_range"]

    df = df.drop_duplicates(subset=["parameter", "datetime"], keep="last")
    wide = df.pivot_table(
        index="datetime", columns="parameter", values="value", aggfunc="mean"
    )
    for col in KEEP:
        if col not in wide:
            wide[col] = pd.NA

    # -999.0 sentinels fall outside the valid range, so this drops them too.
    wide["pm25"] = wide["pm25"].where(wide["pm25"].between(lo, hi))
    wide["pm10"] = wide["pm10"].where(wide["pm10"].between(lo, hi))

    # A relative humidity of exactly 0% is not physical. In this feed it arrives
    # paired with a temperature of exactly 0.0, which is how the met sensor encodes
    # a dropout -- so drop that pair rather than the genuine near-freezing readings.
    dropout = (wide["relativehumidity"] == 0) & (wide["temperature"] == 0)
    wide.loc[dropout, ["temperature", "relativehumidity"]] = pd.NA
    wide["relativehumidity"] = wide["relativehumidity"].where(
        wide["relativehumidity"].between(0, 100, inclusive="right")
    )

    wide = wide.tz_convert(IST)
    hourly = wide[KEEP].resample("1h").mean()

    if cfg["cpcb"]["drop_if_pm25_gt_pm10"]:
        # PM2.5 is a subset of PM10 by definition; if it reads higher, both are
        # suspect, so neither is kept for that hour.
        bad = hourly["pm25"] > hourly["pm10"]
        hourly.loc[bad, ["pm25", "pm10"]] = pd.NA

    return hourly.dropna(how="all")


def to_daily(hourly: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Daily means, keeping only days with enough valid hours."""
    min_hours = cfg["cpcb"]["min_hours_per_day"]
    g = hourly.groupby(hourly.index.date)
    daily = g.mean()
    daily["n_hours_pm25"] = g["pm25"].count()
    daily["n_hours_pm10"] = g["pm10"].count()
    daily.index.name = "date"

    if cfg["cpcb"]["drop_if_pm25_gt_pm10"]:
        # Re-check at daily level: the two means can come from different hour
        # subsets when PM10 is the sparser sensor, which can invert the ratio
        # even though no individual hour did.
        bad = daily["pm25"] > daily["pm10"]
        daily.loc[bad, ["pm25", "pm10"]] = pd.NA

    return daily[(daily["n_hours_pm25"] >= min_hours) & daily["pm25"].notna()]


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    start, end = cfg["study_start"], cfg["study_end"]
    if isinstance(start, str):
        start, end = date.fromisoformat(start), date.fromisoformat(end)
    min_frac = cfg["cpcb"]["min_station_valid_day_frac"]
    window_days = (end - start).days + 1

    stations = pd.read_csv(ROOT / "stations.csv")
    hourly_parts, daily_parts, summary = [], [], []

    for st in tqdm(stations.to_dict("records"), desc="cleaning", unit="stn"):
        raw = read_station_raw(st["location_id"], start, end)
        if raw.empty:
            continue
        hourly = to_hourly(raw, cfg)
        daily = to_daily(hourly, cfg)

        # Clip to the window now that everything is in IST.
        hourly = hourly[(hourly.index.date >= start) & (hourly.index.date <= end)]
        daily = daily[(daily.index >= start) & (daily.index <= end)]

        for frame, parts in ((hourly, hourly_parts), (daily, daily_parts)):
            frame = frame.reset_index()
            frame.insert(0, "location_id", st["location_id"])
            frame.insert(1, "city", st["city"])
            frame.insert(2, "region", st["region"])
            parts.append(frame)

        summary.append(
            {
                "location_id": st["location_id"],
                "station_name": st["station_name"],
                "city": st["city"],
                "region": st["region"],
                "raw_readings": len(raw),
                "hours_kept": int(hourly["pm25"].notna().sum()),
                "days_kept": len(daily),
                "day_frac": round(len(daily) / window_days, 3),
            }
        )

    summary_df = pd.DataFrame(summary)
    summary_df["passes_station_filter"] = summary_df["day_frac"] >= min_frac
    keep_ids = set(summary_df.loc[summary_df["passes_station_filter"], "location_id"])

    hourly_all = pd.concat(hourly_parts, ignore_index=True)
    daily_all = pd.concat(daily_parts, ignore_index=True)
    hourly_all = hourly_all[hourly_all["location_id"].isin(keep_ids)]
    daily_all = daily_all[daily_all["location_id"].isin(keep_ids)]

    INTERIM.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    hourly_all.to_csv(INTERIM / "pm_hourly.csv.gz", index=False, compression="gzip")
    daily_all.to_csv(PROCESSED / "pm_daily.csv", index=False)
    summary_df.to_csv(SUMMARY, index=False)

    dropped = summary_df.loc[~summary_df["passes_station_filter"]]
    print(f"\nwindow            : {start} .. {end}  ({window_days} days)")
    print(f"stations in        : {len(stations)}")
    print(f"stations kept      : {len(keep_ids)}  (need day_frac >= {min_frac})")
    if len(dropped):
        print("dropped stations   :")
        for _, r in dropped.iterrows():
            print(f"   {r['city']} — {r['station_name'][:40]} day_frac={r['day_frac']}")
    print(f"hourly rows        : {len(hourly_all):,}")
    print(f"daily rows         : {len(daily_all):,}")
    print(f"mean pm25 (daily)  : {daily_all['pm25'].mean():.1f} ug/m3")
    print(f"median day_frac    : {summary_df['day_frac'].median():.3f}")
    print(f"\nwrote {(INTERIM / 'pm_hourly.csv.gz').relative_to(ROOT)}")
    print(f"wrote {(PROCESSED / 'pm_daily.csv').relative_to(ROOT)}")
    print(f"wrote {SUMMARY.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
