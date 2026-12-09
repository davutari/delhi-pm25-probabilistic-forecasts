"""Quick look: daily city-mean PM2.5 by year and season, and exceedance day counts."""
import sys
import pandas as pd
long = pd.read_parquet(sys.argv[1], columns=["time", "station_id", "pm25"])
long = long[long.time >= "2017-01-01"]
hourly_city = long.groupby("time")["pm25"].mean()
n_st = long.groupby("time")["pm25"].count()
daily = hourly_city.resample("D").mean()
daily_n = n_st.resample("D").mean()
df = pd.DataFrame({"pm25": daily, "n_stations": daily_n})
df["year"] = df.index.year
df["season"] = df.index.month.map(lambda m: "ON" if m in (10, 11) else ("DJF" if m in (12, 1, 2) else ("MAM" if m in (3, 4, 5) else "JJAS")))
g = df.groupby("year").agg(days=("pm25", "count"), mean=("pm25", "mean"), p95=("pm25", lambda s: s.quantile(0.95)),
                            days_gt_250=("pm25", lambda s: int((s > 250).sum())), days_121_250=("pm25", lambda s: int(((s > 120) & (s <= 250)).sum())),
                            mean_stations=("n_stations", "mean"))
print(g.round(1).to_string())
print(df.groupby("season")["pm25"].describe().round(1).to_string())
