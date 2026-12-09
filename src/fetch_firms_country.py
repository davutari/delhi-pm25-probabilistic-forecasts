"""Download NASA FIRMS yearly country files (MODIS or VIIRS) without aggregating them.

Usage: python -I fetch_firms_country.py <country> <raw_dir> [first_year last_year [instrument]]
Writes <raw_dir>/<instrument>_<year>_<country>.csv, the untouched downloads, as fetch_firms.py does for India.
instrument: modis (default, collection 6.1) or viirs-snpp (375 m, more small fires than MODIS).
Used for Pakistan, whose Punjab lies upwind of Delhi under north-westerly flow, and for the VIIRS files.
"""
import sys
import time
import urllib.request
from pathlib import Path

URL = "https://firms.modaps.eosdis.nasa.gov/data/country/{i}/{y}/{i}_{y}_{c}.csv"


def main(country, raw: Path, y0=2016, y1=2025, instrument="modis"):
    raw.mkdir(parents=True, exist_ok=True)
    for y in range(int(y0), int(y1) + 1):
        f = raw / f"{instrument}_{y}_{country}.csv"
        if f.exists() and f.stat().st_size > 1000:
            continue
        req = urllib.request.Request(URL.format(i=instrument, y=y, c=country), headers={"User-Agent": "firms-fetch/1.0 (academic study)"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                f.write_bytes(r.read())
            print("downloaded", f.name, f.stat().st_size, flush=True)
        except Exception as e:  # noqa: BLE001
            print("failed", y, str(e)[:120], flush=True)
        time.sleep(10)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), *sys.argv[3:6])
