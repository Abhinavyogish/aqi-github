"""Phase 0: ground-data sanity check (duplicates, Bareilly)."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
pm = pd.read_csv(ROOT / "data/processed/pm_daily.csv", parse_dates=["date"])
st = pd.read_csv(ROOT / "stations.csv")
print("rows", len(pm), "stations", pm.location_id.nunique())
dup = pm.duplicated(["location_id", "date"]).sum()
print("duplicate (location_id,date):", dup)

s = pm.groupby("location_id").agg(city=("city", "first"), n=("pm25", "size"),
                                   pm25_mean=("pm25", "mean"), pm25_median=("pm25", "median"),
                                   pm10_mean=("pm10", "mean"), ratio=("pm25", lambda x: 0))
s["ratio"] = (pm.pm25 / pm.pm10).groupby(pm.location_id).median()
s = s.merge(st[["location_id", "station_name"]], on="location_id")
s.sort_values("pm25_mean").to_csv(ROOT / "reports/station_pm_summary.csv", index=False)

b = st[st.station_name.str.contains("Bareilly", case=False)]
out = []
for lid in b.location_id:
    d = pm[pm.location_id == lid].sort_values("date").copy()
    d["month"] = d.date.dt.to_period("M")
    m = d.groupby("month").agg(pm25=("pm25", "mean"), pm10=("pm10", "mean"),
                               ratio=("pm25", "size"))
    m["ratio"] = (d.pm25 / d.pm10).groupby(d.month).median()
    # flat-lining: runs of identical daily values; low day-to-day variance
    flat = (d.pm25.round(2).diff() == 0).sum()
    d["roll_sd"] = d.pm25.rolling(7).std()
    # compare against same-day mean of other stations
    others = pm[pm.location_id != lid].groupby("date").pm25.mean()
    d = d.join(others.rename("others"), on="date")
    corr = d[["pm25", "others"]].corr().iloc[0, 1]
    m["others"] = d.groupby("month").others.mean()
    m["frac_of_others"] = m.pm25 / m.others
    m.to_csv(ROOT / f"reports/bareilly_{lid}_monthly.csv")
    out.append(dict(location_id=lid, n=len(d), mean=d.pm25.mean(), flat_days=int(flat),
                    min_roll_sd=d.roll_sd.min(), corr_with_others=corr,
                    frac_of_others_min=m.frac_of_others.min(), frac_of_others_max=m.frac_of_others.max(),
                    pm25_pm10_ratio_median=(d.pm25 / d.pm10).median(),
                    pm10_mean=d.pm10.mean()))
r = pd.DataFrame(out)
r.to_csv(ROOT / "reports/bareilly_check.csv", index=False)
print(r.T.to_string())
print("station means: min %.1f (next lowest %.1f), median %.1f" %
      (s.pm25_mean.min(), s.pm25_mean.nsmallest(2).iloc[-1], s.pm25_mean.median()))
