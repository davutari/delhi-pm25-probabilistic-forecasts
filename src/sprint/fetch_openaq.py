"""Hourly PM2.5 of the 37 study stations from OpenAQ v3 (mirror of CPCB/CAAQMS).

Fetches 2026-08-01 to 2026-12-16 local time, so that August-September overlap the Kaggle CPCB compilation used
for training (consistency check) and October-December are the fresh period. One row per station and hour,
time = start of the hour in IST (OpenAQ period.datetimeFrom.local). Key read from ~/.openaq_key, never printed.
Output: data/raw/openaq_fresh/pm25_hourly.csv and locations.csv.

Usage: python -I src/sprint/fetch_openaq.py
"""
import csv
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw" / "openaq_fresh"
API = "https://api.openaq.org/v3"
# study station_id -> OpenAQ location id (active CPCB-provider records, matched by name and agency)
MAP = {103: 5627, 104: 5541, 105: 5610, 106: 5650, 107: 5404, 108: 5570, 113: 5630, 114: 6359, 115: 5622,
       117: 5613, 118: 5626, 119: 5586, 122: 6358, 124: 17, 125: 50, 301: 235, 1420: 8917, 1421: 6934,
       1422: 6931, 1423: 8235, 1424: 6957, 1425: 6929, 1426: 10485, 1427: 10488, 1428: 8239, 1429: 8365,
       1430: 10831, 1431: 6960, 1432: 8475, 1434: 8915, 1435: 6938, 1560: 8472, 1561: 10486, 1562: 10484,
       1563: 6356, 5024: 6932, 5395: 11607}


def get(s, url, **params):
    for attempt in range(6):
        r = s.get(url, params=params, timeout=90)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(10 * (attempt + 1))
            continue
        r.raise_for_status()
        time.sleep(1.1)
        return r.json()
    r.raise_for_status()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers.update({"X-API-Key": (Path.home() / ".openaq_key").read_text().strip(),
                      "User-Agent": "research-client/1.0"})
    locs, rows = [], []
    for sid, lid in MAP.items():
        sens = [x for x in get(s, f"{API}/locations/{lid}/sensors")["results"] if x["parameter"]["name"] == "pm25"]
        if not sens:
            print("no pm25 sensor", sid, lid, flush=True)
            continue
        sen = sens[0]["id"]
        locs.append((sid, lid, sen))
        page, n = 1, 0
        while True:
            j = get(s, f"{API}/sensors/{sen}/hours", datetime_from="2026-07-31T18:30:00Z",
                    datetime_to="2026-12-16T18:30:00Z", limit=1000, page=page)
            res = j["results"]
            for x in res:
                rows.append((sid, x["period"]["datetimeFrom"]["local"][:19], x["value"],
                             (x.get("coverage") or {}).get("observedCount")))
            n += len(res)
            if len(res) < 1000:
                break
            page += 1
        print(sid, lid, sen, n, flush=True)
    with open(OUT / "locations.csv", "w", newline="") as f:
        csv.writer(f).writerows([("station_id", "openaq_location", "openaq_sensor")] + locs)
    with open(OUT / "pm25_hourly.csv", "w", newline="") as f:
        csv.writer(f).writerows([("station_id", "time_local", "pm25", "observed_count")] + rows)


if __name__ == "__main__":
    main()
