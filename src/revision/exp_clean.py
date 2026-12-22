"""The frozen learners of the main run applied to issue-time-clean meteorology.

Learners, features, LightGBM and forest settings, seeds, training sets and theta are those of exp_main.py; refitted on
the identical training data the models reproduce results/main exactly (checked for h = 1, 2024: largest difference
0). Only the inputs of the operational test forecasts change. Settings of those inputs, for target days from
2024-03-15 to 2026-09-30 as in the main run (build_ifs_clean_leads.py describes the schemes):
  hw        meteorology of day D and earlier (ERA5 columns and hourly matrices) from hour-wise lead 0, days D+1..D+h
            from hour-wise leads 1..h                                         [primary operational setting]
  cons      the same with the conservative leads                              [pessimistic bound]
  hw_era5d  ERA5 for day D and earlier, hour-wise leads for D+1..D+h          [diagnostic: effect of day D]
  la_era5d  ERA5 for day D and earlier, look-ahead leads rebuilt from the same download, i.e. the operational
            setting used first                                               [diagnostic: data version]
Every setting is scored on the issue days of the operational sample (where its inputs exist). Each
setting writes results/revision/<setting>/raw_<learner>_h<h>.parquet with the pp rows of results/main unchanged
and the nwp rows replaced, and copies meta.json, so that analyze_main.py can run on the directory.

Usage: python -I src/revision/exp_clean.py [settings, default hw,cons,hw_era5d,la_era5d] [horizons, default 1,2,3]
"""
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import RESULTS, load_city, load_hourly_matrices, target_mask  # noqa: E402
from exp_main import NWP_START, TAUS, lgb_point, lgb_quantiles, qrf_quantiles  # noqa: E402
from experiment import (PARAMS, Theta, assemble, load_fires, load_nwp_fut, target_met,  # noqa: E402
                        transformed_target)

ROOT = SRC.parent
LEADS = ROOT / "data/interim_revision"
OUT = RESULTS / "revision"
SETTINGS = {"hw": ("hw", "clean"), "cons": ("cons", "clean"), "hw_era5d": ("hw", "era5"), "la_era5d": ("la", "era5")}
YEARS = (2024, 2025, 2026)
LEARNERS = ("log", "vbox", "qrf", "l2")


def load_fut(scheme):
    fut = {}
    for n in (0, 1, 2, 3):
        d = pd.read_parquet(LEADS / scheme / f"nwp_daily_lead{n}.parquet")
        d.index = pd.to_datetime(d.index)
        mats = {}
        for k in ("vc10", "vc100", "rh"):
            m = pd.read_parquet(LEADS / scheme / f"nwp_mats_lead{n}_{k}.parquet")
            m.index = pd.to_datetime(m.index)
            m.columns = [int(c) for c in m.columns]
            mats[k] = m
        fut[n] = (d, mats)
    return fut


def clean_inputs(city, mats, lead0):
    """ERA5 columns and hourly matrices of day D and earlier replaced by lead 0; observations untouched."""
    d0, m0 = lead0
    c = city.copy()
    for col in [x for x in c.columns if x.startswith("era_")]:
        c[col] = d0[col].reindex(c.index) if col in d0.columns else np.nan
    m = {k: v.reindex(c.index) for k, v in m0.items()}
    m.update({k: v for k, v in mats.items() if k not in m})
    return c, m


def run_horizon(args):
    h, settings, theta_d = args
    theta = Theta(**theta_d)
    city = load_city()
    mats = load_hourly_matrices()
    fires = load_fires(city.index)
    idx = city.index
    params = dict(PARAMS, n_jobs=2)
    y = city["pm25"].shift(-h)
    Xl_pp = assemble(city, mats, h, None, fires)[0]
    Xv_pp, _, _, e = assemble(city, mats, h, theta, fires)
    zl, _ = transformed_target(city, h, None, None, "level")
    zv, _ = transformed_target(city, h, theta, e, "level")
    tdate = idx + pd.Timedelta(days=h)
    # days of the submitted operational sample, so that every setting is scored on the same issue days
    fm = load_nwp_fut()
    Xm = assemble(city, mats, h, None, fires, fut=fm)[0]
    Vm, _ = target_met(city, mats, h, theta, fut=fm)
    okm = (tdate >= pd.Timestamp(NWP_START)) & Xm["f_logVha"].notna().to_numpy() & Vm.notna().to_numpy()
    tests, futs = {}, {}
    for s in settings:
        scheme, dayd = SETTINGS[s]
        if scheme not in futs:
            futs[scheme] = load_fut(scheme)
        fut = futs[scheme]
        cc, mc = clean_inputs(city, mats, fut[0]) if dayd == "clean" else (city, mats)
        fl = {n: fut[n] for n in (1, 2, 3)}
        Xl = assemble(cc, mc, h, None, fires, fut=fl)[0]
        Xv = assemble(cc, mc, h, theta, fires, fut=fl)[0]
        Vn, Gn = target_met(cc, mc, h, theta, fut=fl)
        ok = okm & Xl["f_logVha"].notna().to_numpy() & Vn.notna().to_numpy()
        print(f"h={h} {s}: {int(ok.sum())} of {int(okm.sum())} operational issue days available", flush=True)
        tests[s] = (Xl, Xv, Vn, Gn, ok)
    rows = {(s, k): [] for s in settings for k in LEARNERS}
    t0 = time.time()
    for Y in YEARS:
        tr = target_mask(idx, h, "2018-01-01", f"{Y - 1}-12-31") & y.notna().to_numpy()
        te = target_mask(idx, h, f"{Y}-01-01", f"{Y}-12-31") & y.notna().to_numpy()
        sets = [(s, te & tests[s][4]) for s in settings if (te & tests[s][4]).any()]
        okl = tr & zl.notna().to_numpy()
        okv = tr & zv.notna().to_numpy()
        ql = lgb_quantiles(Xl_pp[okl], zl[okl], [tests[s][0][sel] for s, sel in sets], params)
        qv = lgb_quantiles(Xv_pp[okv], zv[okv], [tests[s][1][sel] for s, sel in sets], params)
        qq = qrf_quantiles(Xl_pp[okl], zl[okl], [tests[s][0][sel] for s, sel in sets])
        pl2 = lgb_point(Xl_pp[tr], y[tr], [tests[s][0][sel] for s, sel in sets], params)
        for j, (s, sel) in enumerate(sets):
            base = pd.DataFrame({"issue": idx[sel], "target": tdate[sel], "year": Y, "mode": "nwp", "h": h,
                                 "y": y[sel].to_numpy()})
            for name, q in (("log", ql[j]), ("qrf", qq[j]), ("vbox", qv[j])):
                zq = np.sort(q, axis=1)  # target 'level': the reference added back is zero
                df = base.copy()
                if name == "vbox":
                    df["V"], df["G"] = tests[s][2][sel].to_numpy(), tests[s][3][sel].to_numpy()
                for k in range(len(TAUS)):
                    df[f"z{k}"] = zq[:, k]
                rows[(s, name)].append(df)
            df = base.copy()
            df["point"] = pl2[j]
            rows[(s, "l2")].append(df)
        print(f"h={h} Y={Y} " + " ".join(f"{s}:{int(sel.sum())}" for s, sel in sets) + f" {time.time() - t0:.0f} s",
              flush=True)
    return h, {k: pd.concat(v, ignore_index=True) for k, v in rows.items() if v}


def main(settings="hw,cons,hw_era5d,la_era5d", horizons="1,2,3"):
    settings = [s for s in settings.split(",") if s]
    hs = [int(v) for v in horizons.split(",") if v]
    meta = json.loads((RESULTS / "main" / "meta.json").read_text())
    for s in settings:
        (OUT / s).mkdir(parents=True, exist_ok=True)
        shutil.copy(RESULTS / "main" / "meta.json", OUT / s / "meta.json")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(3, len(hs))) as pool:
        for h, res in pool.map(run_horizon, [(h, settings, meta["theta"][str(h)]) for h in hs]):
            for (s, name), new in res.items():
                main_raw = pd.read_parquet(RESULTS / "main" / f"raw_{name}_h{h}.parquet")
                old = main_raw[main_raw["mode"] == "nwp"]
                out = pd.concat([main_raw[main_raw["mode"] == "pp"], new[main_raw.columns]], ignore_index=True)
                out.to_parquet(OUT / s / f"raw_{name}_h{h}.parquet", index=False)
                print(f"h={h} {s} {name}: nwp rows {len(new)} (main {len(old)})", flush=True)
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
