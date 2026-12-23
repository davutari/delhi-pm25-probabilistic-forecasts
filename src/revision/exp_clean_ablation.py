"""The ablation of exp_ablation.py with issue-time-clean forecast meteorology.

Variants, seed, theta, training sets, LightGBM settings, calibration and the paired tests are those of
exp_ablation.py; only the inputs of the forecast-driven test set change, as in exp_clean.py. The forecast-driven
sample is that of the first ablation (results/ablation), restricted to issue days whose clean inputs exist. The
models of 2024-2026 are refitted; their ERA5-driven (pp) predictions must reproduce results/ablation, and the script
reports the largest difference. The pp rows written are those of results/ablation, so the ERA5 columns of the
ablation table cannot change; the nwp rows are new. The step eta comes from results/revision/<setting>/etas.json
(chosen on the validation years, as in the main analysis).

Usage: python -I src/revision/exp_clean_ablation.py [setting, default hw] [variants, default all]
Writes results/revision/<setting>/ablation/{raw_<variant>_h<h>.parquet, metrics.csv, tests.csv, meta.json}
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "revision"))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import exp_ablation as A  # noqa: E402
from common import RESULTS, load_city, load_hourly_matrices, target_mask  # noqa: E402
from exp_clean import SETTINGS, clean_inputs, load_fut  # noqa: E402
from exp_main import TAUS, load_thetas  # noqa: E402
from experiment import PARAMS, Theta, assemble, load_fires, target_met, transformed_target  # noqa: E402

YEARS = (2024, 2025, 2026)


def run(args):
    variant, h, theta_h, setting = args
    learner, theta_d, use_fire = A.variant_setup(variant, theta_h)
    theta = Theta(**theta_d) if theta_d is not None else None
    city = load_city()
    mats = load_hourly_matrices()
    fires = load_fires(city.index) if use_fire else None
    scheme, dayd = SETTINGS[setting]
    fut = load_fut(scheme)
    cc, mc = clean_inputs(city, mats, fut[0]) if dayd == "clean" else (city, mats)
    fl = {n: fut[n] for n in (1, 2, 3)}
    idx = city.index
    params = dict(PARAMS, n_jobs=2)
    y = city["pm25"].shift(-h)
    X_pp, _, _, e = assemble(city, mats, h, theta, fires)
    X_nwp = assemble(cc, mc, h, theta, fires, fut=fl)[0]
    if learner == "log":
        z, ref = transformed_target(city, h, None, None, "level")
        theta = None
    else:
        z, ref = transformed_target(city, h, theta, e, "level")
    tdate = idx + pd.Timedelta(days=h)
    if theta is not None:
        Vn, Gn = target_met(cc, mc, h, theta, fut=fl)
    vok = target_met(cc, mc, h, theta or Theta(**A.THETA0), fut=fl)[0].notna().to_numpy()
    old = pd.read_parquet(RESULTS / "ablation" / f"raw_{variant}_h{h}.parquet")
    old_issue = pd.DatetimeIndex(old.loc[old["mode"] == "nwp", "issue"])
    nwp_ok = idx.isin(old_issue) & X_nwp["f_logVha"].notna().to_numpy() & vok
    rows, maxdiff = [], 0.0
    t0 = time.time()
    for Y in YEARS:
        tr = target_mask(idx, h, "2018-01-01", f"{Y - 1}-12-31") & y.notna().to_numpy() & z.notna().to_numpy()
        te = target_mask(idx, h, f"{Y}-01-01", f"{Y}-12-31") & y.notna().to_numpy()
        ten = te & nwp_ok
        sets = [("pp", te, X_pp), ("nwp", ten, X_nwp)]
        q = [np.zeros((s.sum(), len(TAUS))) for _, s, _ in sets]
        for k, tau in enumerate(TAUS):
            m = lgb.LGBMRegressor(objective="quantile", alpha=float(tau), random_state=A.SEED, **params)
            m.fit(X_pp[tr], z[tr])
            for o, (_, s, X) in zip(q, sets):
                o[:, k] = m.predict(X[s])
        for (mode, s, _), qq in zip(sets, q):
            zq = np.sort(qq + ref[s].to_numpy()[:, None], axis=1)
            if mode == "pp":
                ref_rows = old[(old["mode"] == "pp") & (old["year"] == Y)].sort_values("issue")
                assert len(ref_rows) == s.sum(), (variant, h, Y, len(ref_rows), int(s.sum()))
                maxdiff = max(maxdiff, float(np.nanmax(np.abs(
                    ref_rows[[f"z{k}" for k in range(len(TAUS))]].to_numpy() - zq))))
                continue
            df = pd.DataFrame({"issue": idx[s], "target": tdate[s], "year": Y, "mode": mode, "h": h,
                               "y": y[s].to_numpy()})
            if theta is not None:
                df["V"] = Vn[s].to_numpy()
                df["G"] = Gn[s].to_numpy()
            for k in range(len(TAUS)):
                df[f"z{k}"] = zq[:, k]
            rows.append(df)
    new = pd.concat(rows, ignore_index=True)
    raw = pd.concat([old[old["mode"] == "pp"], new[old.columns]], ignore_index=True)
    print(f"{variant} h={h}: nwp rows {len(new)} (first run {len(old_issue)}), refit check on pp, largest "
          f"difference {maxdiff:.2e}, {time.time() - t0:.0f} s", flush=True)
    return variant, h, learner, theta_d, raw


def main(setting="hw", variants=""):
    vs = tuple(v for v in variants.split(",") if v) or A.VARIANTS
    out = RESULTS / "revision" / setting / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    thetas = load_thetas("level", True, "")
    t0 = time.time()
    jobs = [(v, h, thetas[h], setting) for v in vs for h in (1, 2, 3)]
    results = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for variant, h, learner, theta_d, df in pool.map(run, jobs):
            df.to_parquet(out / f"raw_{variant}_h{h}.parquet", index=False)
            results[(variant, h)] = (learner, theta_d, df)
    eta_file = RESULTS / "revision" / setting / "etas.json"
    etas = json.loads((eta_file if eta_file.exists() else RESULTS / "main" / "etas.json").read_text())
    res, tests = A.analyse(results, etas)
    res.to_csv(out / "metrics.csv", index=False)
    tests.to_csv(out / "tests.csv", index=False)
    (out / "meta.json").write_text(json.dumps({"variants": vs, "years": YEARS, "seed": A.SEED, "setting": setting,
                                               "thetas": {str(k): v for k, v in thetas.items()},
                                               "etas_from": str(eta_file.relative_to(RESULTS.parent))
                                               if eta_file.exists() else "results/main/etas.json",
                                               "seconds": round(time.time() - t0)}, indent=2))
    cols = ["variant", "h", "mode", "calibration", "crps", "picp90", "bss_250", "csi_250", "csi_120"]
    with pd.option_context("display.width", 220, "display.max_rows", 300, "display.precision", 3):
        print(res[(res["calibration"] == "cqr_aci") & (res["mode"] == "nwp")][cols].to_string(index=False))
        print(tests[tests["mode"] == "nwp"].to_string(index=False))
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
