"""CAMS global atmospheric composition forecasts of PM2.5 over Delhi.

One request per month: 00 UTC run of every day, lead times 0-96 h every 3 h, surface PM2.5, box 28.0-29.0 N,
76.5-77.75 E (the city and its ring), NetCDF. Files go to data/raw/cams/cams_pm25_YYYY_MM.zip (a NetCDF inside); existing files are
skipped, so the script can be restarted. Needs the ECMWF token in ~/.cdsapirc (the CDS url there
is replaced by the ADS one) and the accepted ADS terms and CAMS licence.

Usage: python -I src/sprint/fetch_cams.py 2017-10 2026-12 [workers]
"""
import calendar
import sys
from pathlib import Path

import cdsapi

OUT = Path(__file__).resolve().parents[2] / "data" / "raw" / "cams"
LEADS = [str(h) for h in range(0, 97, 3)]


def months(a, b):
    y, m = map(int, a.split("-"))
    y2, m2 = map(int, b.split("-"))
    while (y, m) <= (y2, m2):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def main(a, b, workers=4):
    """Several months are requested at once; the ADS queue, not the client, sets the pace."""
    from concurrent.futures import ThreadPoolExecutor
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [ym for ym in months(a, b) if not (OUT / f"cams_pm25_{ym[0]}_{ym[1]:02d}.zip").exists()]
    with ThreadPoolExecutor(int(workers)) as ex:
        for _ in ex.map(lambda ym: fetch_month(*ym), todo):
            pass


def fetch_month(y, m):
    # the ECMWF token in ~/.cdsapirc serves CDS and ADS alike; only the URL changes
    key = [ln.split(":", 1)[1].strip() for ln in open(Path.home() / ".cdsapirc") if ln.startswith("key")][0]
    c = cdsapi.Client(url="https://ads.atmosphere.copernicus.eu/api", key=key, quiet=True)
    if True:
        f = OUT / f"cams_pm25_{y}_{m:02d}.zip"
        if f.exists() and f.stat().st_size > 0:
            return
        last = calendar.monthrange(y, m)[1]
        req = {"variable": ["particulate_matter_2.5um"], "date": [f"{y}-{m:02d}-01/{y}-{m:02d}-{last:02d}"],
               "time": ["00:00"], "leadtime_hour": LEADS, "type": ["forecast"], "data_format": "netcdf_zip",
               "area": [29.0, 76.5, 28.0, 77.75]}
        tmp = f.with_suffix(".part")
        try:
            c.retrieve("cams-global-atmospheric-composition-forecasts", req, str(tmp))
        except Exception as e:  # one failed month must not stop the others; a rerun retries it
            print(f.name, "FAILED", repr(e)[:200], flush=True)
            return
        tmp.rename(f)
        print(f.name, f.stat().st_size, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
