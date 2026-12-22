"""The other hourly observations of the 37 stations that base_features uses, from OpenAQ
v3, 2026-08-01 to 2026-12-16 local time (Aug-Sep overlap the training compilation for a unit check).
OpenAQ name -> study column: pm10, no2, co, o3, so2, no; temperature -> at, relativehumidity -> rh,
wind_speed -> ws. nh3, sr and bp are not reported by OpenAQ for these stations and stay missing.
Output: data/raw/openaq_fresh/other_hourly.csv (station_id, var, time_local, value).
Usage: python -I src/sprint/fetch_openaq_more.py"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import requests  # noqa: E402

from fetch_openaq import API, MAP, OUT, get  # noqa: E402

VARS = {"pm10": "pm10", "no2": "no2", "co": "co", "o3": "o3", "so2": "so2", "no": "no", "temperature": "at",
        "relativehumidity": "rh", "wind_speed": "ws"}


def main():
    s = requests.Session()
    s.headers.update({"X-API-Key": (Path.home() / ".openaq_key").read_text().strip(),
                      "User-Agent": "research-client/1.0"})
    with open(OUT / "other_hourly.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("station_id", "var", "time_local", "value"))
        for sid, lid in MAP.items():
            for x in get(s, f"{API}/locations/{lid}/sensors")["results"]:
                var = VARS.get(x["parameter"]["name"])
                if var is None:
                    continue
                page, n = 1, 0
                while True:
                    res = get(s, f"{API}/sensors/{x['id']}/hours", datetime_from="2026-07-31T18:30:00Z",
                              datetime_to="2026-12-16T18:30:00Z", limit=1000, page=page)["results"]
                    for r in res:
                        w.writerow((sid, var, r["period"]["datetimeFrom"]["local"][:19], r["value"]))
                    n += len(res)
                    if len(res) < 1000:
                        break
                    page += 1
                print(sid, var, n, flush=True)


if __name__ == "__main__":
    main()
