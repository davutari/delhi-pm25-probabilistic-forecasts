"""LightGBM-log with CAMS forecasts and with CAMS forecasts and footprints, supplementary section S2: validation
screen and, for the winner only, the confirmations. The protocol was fixed on 15 December 2026, before any result.

Same learner, rolling origin, calibration and scoring as src/exp_footprint.py (LightGBM-log, 19 quantile levels,
CQR + ACI with the step of the main run), all months scored. Variants:
  log         features of the main run
  log_cams    + log CAMS PM2.5 of the target day D+h (run of day D) and log CAMS of day D (leads 0-18 h)
  log_camsr   log_cams + persistence-corrected CAMS: log CAMS(D+h) + log obs(D) - log CAMS(D)
  log_cams_fp best CAMS arm + the footprint block of section S1 (October-February; missing otherwise)
Settings
  val      rolling origin 2020-2023, scored 2021-2023, perfect prognosis (ERA5), selection only.
  confirm  years 2023-2026 on the city table extended to 2026-12-15 (build_city_ext.py); mode 'pp' as in the
           main run and mode 'nwp' in the issue-time-clean setting: the meteorology of day D
           (era_* columns, VC and RH matrices) from the IFS day-0 forecast, days D+1..D+h from IFS leads 1-3
           (data/interim_sprint, fetch_ifs_clean.py). One run serves confirmation (b), targets 2024-03-15 to
           2026-09-30, and confirmation (a), targets 2026-10-01 to 2026-12-15; analyse_confirm.py scores them.
Usage: python -I src/sprint/exp_cams.py [setting] [variants]
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import INTERIM, RESULTS, load_city, load_hourly_matrices, target_mask  # noqa: E402
from exp_footprint import FP_COLS, analyse, fp_block  # noqa: E402
from exp_main import NWP_START, TAUS, lgb_quantiles  # noqa: E402
from experiment import PARAMS, assemble, load_fires, transformed_target  # noqa: E402

SETTINGS = {"val": dict(years=(2020, 2021, 2022, 2023), scored=(2021, 2022, 2023), modes=("pp",)),
            "confirm": dict(years=(2023, 2024, 2025, 2026), scored=(2024, 2025, 2026), modes=("pp", "nwp"))}
SPRINT = INTERIM.parent / "interim_sprint"


def load_city_ext():
    c = pd.read_parquet(SPRINT / "daily_city_ext.parquet")
    c.index = pd.to_datetime(c.index)
    return c.reindex(pd.date_range("2017-01-01", "2026-12-15", freq="D"))


def load_fut_sprint():
    """IFS leads 0-3 of fetch_ifs_clean.py: lead -> (daily table, hourly matrices), indexed by valid date."""
    fut = {}
    for n in (0, 1, 2, 3):
        d = pd.read_parquet(SPRINT / f"nwp_daily_lead{n}.parquet")
        d.index = pd.to_datetime(d.index)
        mats = {}
        for k in ("vc10", "vc100", "rh"):
            m = pd.read_parquet(SPRINT / f"nwp_mats_lead{n}_{k}.parquet")
            m.index = pd.to_datetime(m.index)
            m.columns = [int(c) for c in m.columns]
            mats[k] = m
        fut[n] = (d, mats)
    return fut


def clean_inputs(city, mats, fut):
    """Day-D meteorology replaced by the IFS day-0 forecast; observations untouched."""
    d0, m0 = fut[0]
    c = city.copy()
    for col in [x for x in c.columns if x.startswith("era_")]:
        c[col] = d0[col].reindex(c.index) if col in d0.columns else np.nan
    m = {k: v.reindex(c.index) for k, v in m0.items()}
    m.update({k: v for k, v in mats.items() if k not in m})
    return c, m
VARIANTS = ("log", "log_cams", "log_camsr", "log_cams_fp", "log_camsr_fp")


def cams_block(city, h, corrected):
    c = pd.read_parquet(INTERIM / "cams_daily.parquet").reindex(city.index)
    b = pd.DataFrame({"cams_log": np.log(c[f"cams_h{h}"]), "cams0_log": np.log(c["cams_h0"])}, index=city.index)
    if corrected:
        b["cams_pc"] = b["cams_log"] + np.log(city["pm25"]) - b["cams0_log"]
    return b


def fp_clean(index, h):
    """Issue-time-clean footprints of the target day D+h (footprint_clean.py), aligned with the issue day D."""
    f = pd.read_parquet(SPRINT / f"footprint_clean_h{h}.parquet")[FP_COLS]
    f = f.reindex(index + pd.Timedelta(days=h))
    f.index = index
    return f


def run(args):
    variant, h, setting = args
    S = SETTINGS[setting]
    city = load_city_ext() if setting == "confirm" else load_city()
    mats = load_hourly_matrices()
    fires = load_fires(city.index)
    idx = city.index
    params = dict(PARAMS, n_jobs=2)
    y = city["pm25"].shift(-h)
    X = {"pp": assemble(city, mats, h, None, fires)[0]}
    if "nwp" in S["modes"]:
        fut = load_fut_sprint()
        cc, mc = clean_inputs(city, mats, fut)
        X["nwp"] = assemble(cc, mc, h, None, fires, fut={n: fut[n] for n in (1, 2, 3)})[0]
    if variant != "log":
        cb = cams_block(city, h, corrected="camsr" in variant)
        X = {m: pd.concat([x, cb], axis=1) for m, x in X.items()}
        if variant.endswith("_fp"):
            X = {m: pd.concat([x, fp_block(idx, h, m, "", FP_COLS) if m == "pp" else fp_clean(idx, h)], axis=1)
                 for m, x in X.items()}
    z, ref = transformed_target(city, h, None, None, "level")
    tdate = idx + pd.Timedelta(days=h)
    rows, t0 = [], time.time()
    for Y in S["years"]:
        tr = target_mask(idx, h, "2018-01-01", f"{Y - 1}-12-31") & y.notna().to_numpy() & z.notna().to_numpy()
        te = target_mask(idx, h, f"{Y}-01-01", f"{Y}-12-31") & y.notna().to_numpy()
        sets = [("pp", te)]
        if "nwp" in X:
            ok = (tdate >= pd.Timestamp(NWP_START)) & X["nwp"]["f_logVha"].notna().to_numpy()
            if (te & ok).any():
                sets.append(("nwp", te & ok))
        q = lgb_quantiles(X["pp"][tr], z[tr], [X[m][s] for m, s in sets], params)
        for (mode, s), qq in zip(sets, q):
            df = pd.DataFrame({"issue": idx[s], "target": tdate[s], "year": Y, "mode": mode, "h": h,
                               "y": y[s].to_numpy()})
            zq = np.sort(qq + ref[s].to_numpy()[:, None], axis=1)
            for k in range(len(TAUS)):
                df[f"z{k}"] = zq[:, k]
            rows.append(df)
    print(f"{variant} h={h} {setting} {time.time() - t0:.0f} s", flush=True)
    return variant, h, pd.concat(rows, ignore_index=True)


def main(setting="val", variants="log,log_cams,log_camsr"):
    S = SETTINGS[setting]
    out_dir = RESULTS / "sprint" / f"cams_{setting}"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    run_now = [v for v in variants.split(",") if v]
    results = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for variant, h, df in pool.map(run, [(v, h, setting) for v in run_now for h in (1, 2, 3)]):
            df.to_parquet(out_dir / f"raw_{variant}_h{h}.parquet", index=False)
            results[(variant, h)] = df
    for v in VARIANTS:
        for h in (1, 2, 3):
            f = out_dir / f"raw_{v}_h{h}.parquet"
            if (v, h) not in results and f.exists():
                results[(v, h)] = pd.read_parquet(f)
    if setting == "confirm":  # scored by analyse_confirm.py on the two windows
        print("raw forecasts written to", out_dir)
        return
    etas = json.loads((RESULTS / "main" / "etas.json").read_text())
    res, tests = analyse(results, etas, S)
    res.to_csv(out_dir / "metrics.csv", index=False)
    tests.to_csv(out_dir / "tests.csv", index=False)
    (out_dir / "meta.json").write_text(json.dumps({"setting": setting, "variants_run": run_now,
                                                    "seconds": round(time.time() - t0)}, indent=2))
    with pd.option_context("display.width", 220, "display.max_rows", 200, "display.precision", 4):
        t = tests[(tests["calibration"] == "cqr_aci")]
        print(t[["variant", "h", "mode", "season", "n", "rel_change", "dm_p", "dbs_250", "dm_bs_250_p"]]
              .to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
