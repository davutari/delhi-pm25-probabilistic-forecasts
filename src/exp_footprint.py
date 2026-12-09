"""Validation screening of the back-trajectory footprint features (rules fixed before each run).

LightGBM-log quantile learner as in exp_main (19 levels, PARAMS, seeds 0 and 1), perfect-prognosis meteorology,
rolling origin: one model per horizon and year Y in 2020-2023, trained on target days from 2018 to the end of Y-1.
  log      features of the main run: assemble(city, mats, h, None, fires)
  log_fp   the same plus the footprint block of the target day D+h (src/footprint.py, MODIS fires)
  log_fpv  the same block with VIIRS S-NPP fires (footprint_viirs_*)
  log_fps  log_fp plus the six log-signature areas of the path
Calibration as in the main analysis: static CQR offsets from the previous year's forecasts and ACI with the step of
the main run (results/main/etas.json), so 2020 serves only as calibration source for 2021. Scored on target days in
October-February of 2021-2023; paired CRPS and Brier differences with the HLN-corrected Diebold-Mariano test.

Usage: python -I src/exp_footprint.py [setting] [variants]
  setting 'val' (default) or 'test' (years 2023-2026, pp and nwp); variants comma-separated, default log,log_fp;
  forecasts of variants not run now are read from earlier runs in the same output folder.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import calibrate, clim_prob, crps_from_quantiles, dm_test, evaluate, exceed_prob  # noqa: E402
from common import INTERIM, RESULTS, THRESHOLDS, load_city, load_hourly_matrices, target_mask  # noqa: E402
from exp_main import NWP_START, TAUS, lgb_quantiles  # noqa: E402
from experiment import PARAMS, assemble, load_fires, load_nwp_fut, transformed_target  # noqa: E402

WINTER = (10, 11, 12, 1, 2)
FP_COLS = ["fp_fire", "fp_anth", "fp_rain24", "fp_rain72", "fp_d24", "fp_d48", "fp_d72", "fp_brg_sin",
           "fp_brg_cos", "fp_brg_R"]
SIG_COLS = ["fp_sig_xy", "fp_sig_xf", "fp_sig_yf", "fp_sig_xa", "fp_sig_ya", "fp_sig_fa"]
VARIANTS = {"log": None, "log_fp": ("", FP_COLS), "log_fpv": ("viirs_", FP_COLS), "log_fps": ("", FP_COLS + SIG_COLS)}
SETTINGS = {"val": dict(years=(2020, 2021, 2022, 2023), scored=(2021, 2022, 2023), modes=("pp",)),
            "test": dict(years=(2023, 2024, 2025, 2026), scored=(2024, 2025, 2026), modes=("pp", "nwp"))}


def fp_block(index, h, mode, tag="", cols=FP_COLS):
    """Footprint features of the target day D+h, aligned with the issue day D."""
    f = pd.read_parquet(INTERIM / f"footprint_{tag}{mode}_h{h}.parquet")[cols]
    f = f.reindex(index + pd.Timedelta(days=h))
    f.index = index
    return f


def run(args):
    variant, h, setting = args
    S = SETTINGS[setting]
    city = load_city()
    mats = load_hourly_matrices()
    fires = load_fires(city.index)
    idx = city.index
    params = dict(PARAMS, n_jobs=2)
    y = city["pm25"].shift(-h)
    X = {"pp": assemble(city, mats, h, None, fires)[0]}
    if "nwp" in S["modes"]:
        X["nwp"] = assemble(city, mats, h, None, fires, fut=load_nwp_fut())[0]
    if VARIANTS[variant] is not None:
        tag, cols = VARIANTS[variant]
        X = {m: pd.concat([x, fp_block(idx, h, m, tag, cols)], axis=1) for m, x in X.items()}
    z, ref = transformed_target(city, h, None, None, "level")
    tdate = idx + pd.Timedelta(days=h)
    rows = []
    t0 = time.time()
    for Y in S["years"]:
        tr = target_mask(idx, h, "2018-01-01", f"{Y - 1}-12-31") & y.notna().to_numpy() & z.notna().to_numpy()
        te = target_mask(idx, h, f"{Y}-01-01", f"{Y}-12-31") & y.notna().to_numpy()
        sets = [("pp", te)]
        if "nwp" in X:
            ok = (tdate >= pd.Timestamp(NWP_START)) & X["nwp"]["f_logVha"].notna().to_numpy()
            # same sample for every variant: the footprint must exist in nwp mode
            ok &= fp_block(idx, h, "nwp")["fp_d24"].notna().to_numpy()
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


def analyse(results, etas, S):
    allobs = load_city()["pm25"]
    allobs = allobs[allobs.index >= pd.Timestamp("2018-01-01")].dropna()
    first = min(S["scored"])
    train = allobs[allobs.index < pd.Timestamp(f"{first}-01-01")]
    out, store = [], {}
    for (variant, h), raw in sorted(results.items()):
        for mode in S["modes"]:
            rm = raw[raw["mode"] == mode]
            if mode == "nwp":  # first nwp year calibrated with the previous pp year, as in the main analysis
                rm = pd.concat([raw[(raw["mode"] == "pp") & (raw["year"] == first - 1)], rm])

            def source(Y, mode=mode):
                prev = raw[(raw["year"] == Y - 1) & (raw["mode"] == mode)]
                if mode == "nwp" and len(prev) < 100:
                    prev = raw[(raw["year"] == Y - 1) & (raw["mode"] == "pp")]
                return prev
            for vc, e_ in (("cqr_aci", etas.get(f"log_h{h}", 0.0)), ("cqr", 0.0)):
                cal = calibrate(rm, "log", None, TAUS, e_, source)
                cal = cal[cal["year"].isin(S["scored"])]
                if mode == "nwp":
                    cal = cal[cal["target"] >= pd.Timestamp(NWP_START)]
                for season, months in (("winter", WINTER), ("all", tuple(range(1, 13)))):
                    c = cal[cal["target"].dt.month.isin(months)].sort_values("issue").reset_index(drop=True)
                    store[(variant, h, mode, vc, season)] = c
                    tdoy = c["target"].dt.dayofyear.to_numpy()
                    clim_ref = {int(t): clim_prob(train.to_numpy(), train.index.dayofyear.to_numpy(), tdoy, t)
                                for t in THRESHOLDS}
                    r = evaluate(c, TAUS, clim_ref, allobs.reindex(c["issue"]).to_numpy())[0]
                    r.update({"variant": variant, "h": h, "mode": mode, "calibration": vc, "season": season})
                    out.append(r)
    tests = []
    for variant in sorted({v for v, _ in results} - {"log"}):
        for h in (1, 2, 3):
            for mode in S["modes"]:
                for vc in ("cqr_aci", "cqr"):
                    for season in ("winter", "all"):
                        a, b = store.get((variant, h, mode, vc, season)), store.get(("log", h, mode, vc, season))
                        if a is None or b is None:
                            continue
                        m = a.merge(b, on=["issue", "target", "y"], suffixes=("_a", "_b")).sort_values("issue")
                        yv = m["y"].to_numpy()
                        qa = m[[f"q{k}_a" for k in range(len(TAUS))]].to_numpy()
                        qb = m[[f"q{k}_b" for k in range(len(TAUS))]].to_numpy()
                        ca, cb = crps_from_quantiles(yv, qa, TAUS), crps_from_quantiles(yv, qb, TAUS)
                        rec = {"variant": variant, "h": h, "mode": mode, "calibration": vc, "season": season,
                               "n": len(yv), "crps_fp": ca.mean(), "crps_log": cb.mean(),
                               "rel_change": ca.mean() / cb.mean() - 1}
                        rec["dcrps"], rec["dm_stat"], rec["dm_p"] = dm_test(ca, cb, h)
                        for t in THRESHOLDS:
                            o = yv > t
                            la, lb = (exceed_prob(qa, TAUS, t) - o) ** 2, (exceed_prob(qb, TAUS, t) - o) ** 2
                            rec[f"dbs_{int(t)}"], _, rec[f"dm_bs_{int(t)}_p"] = dm_test(la, lb, h)
                        tests.append(rec)
    return pd.DataFrame(out), pd.DataFrame(tests)


def main(setting="val", variants="log,log_fp"):
    S = SETTINGS[setting]
    out_dir = RESULTS / f"footprint_{setting}"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    run_now = [v for v in variants.split(",") if v]
    jobs = [(v, h, setting) for v in run_now for h in (1, 2, 3)]
    results = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for variant, h, df in pool.map(run, jobs):
            df.to_parquet(out_dir / f"raw_{variant}_h{h}.parquet", index=False)
            results[(variant, h)] = df
    for v in VARIANTS:  # forecasts of earlier runs
        for h in (1, 2, 3):
            f = out_dir / f"raw_{v}_h{h}.parquet"
            if (v, h) not in results and f.exists():
                results[(v, h)] = pd.read_parquet(f)
    etas = json.loads((RESULTS / "main" / "etas.json").read_text())
    res, tests = analyse(results, etas, S)
    res.to_csv(out_dir / "metrics.csv", index=False)
    tests.to_csv(out_dir / "tests.csv", index=False)
    meta = {"setting": setting, **{k: list(v) for k, v in S.items()}, "variants_run": run_now,
            "variants": dict(VARIANTS), "seconds": round(time.time() - t0)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    cols = ["variant", "h", "mode", "season", "n", "crps", "mae", "picp90", "bss_250", "bss_120", "csi_250"]
    with pd.option_context("display.width", 220, "display.max_rows", 200, "display.precision", 4):
        sel = res[res["calibration"] == "cqr_aci"][cols]
        print(sel.sort_values(["mode", "season", "h", "variant"]).to_string(index=False))
        print(tests.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
