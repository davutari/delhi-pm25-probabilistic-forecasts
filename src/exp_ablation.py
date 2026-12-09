"""Ablations of VentBox-CQR on the test years, trained as in exp_main but with one seed.

Variants (VentBox learner with the tuned per-horizon theta unless stated)
  full        tuned theta, fire features: reference for the other variants (same seed)
  theta0      default theta (alpha 0.5, p 0.25, kappa 0.05, C_b 5) for every horizon: value of the CMA-ES search
  alpha0      alpha = 0: no ventilation scaling of the target; ventilation enters only as a feature
  arith       p = -1: arithmetic-mean ventilation instead of the tuned power mean
  kappa0      kappa = 0: no hygroscopic growth factor
  cb0         C_b = 0: no background term
  nofire      tuned theta without the fire features
  log         log learner, same seed: reference for log_nofire and log_elag
  log_nofire  log learner without the fire features
  log_elag    log learner with the VentBox features, i.e. the lags of the emission index under the tuned theta:
              compared with full it isolates the target transform from the extra features
Years 2023 (calibration source for 2024) to 2026; both meteorology modes. The calibration uses CQR offsets of the
previous year and the ACI step chosen for the learner in the main run (results/main/etas.json).

Usage: python -I src/exp_ablation.py [variants comma-separated]
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import calibrate, crps_from_quantiles, dm_test, evaluate, clim_prob, exceed_prob  # noqa: E402
from common import RESULTS, THRESHOLDS, load_city, load_hourly_matrices, target_mask  # noqa: E402
from exp_main import NWP_START, TAUS, load_thetas  # noqa: E402
from experiment import PARAMS, Theta, assemble, load_fires, load_nwp_fut, target_met, transformed_target  # noqa: E402

YEARS = (2023, 2024, 2025, 2026)
SEED = 0
THETA0 = dict(alpha=0.5, p=0.25, kappa=0.05, cb=5.0)  # starting point of the CMA-ES search
VARIANTS = ("full", "theta0", "alpha0", "arith", "kappa0", "cb0", "nofire", "log", "log_nofire", "log_elag")
PAIRS = (("theta0", "full"), ("alpha0", "full"), ("arith", "full"), ("kappa0", "full"), ("cb0", "full"),
         ("nofire", "full"), ("log_nofire", "log"), ("log_elag", "log"), ("full", "log_elag"), ("full", "log"))
OUT = RESULTS / "ablation"


def variant_setup(variant, theta_h):
    """Return (learner, theta dict or None, use_fire); learner 'log' with a theta uses the VentBox features but
    the log target."""
    t = dict(theta_h)
    if variant == "log_elag":
        return "log", t, True
    if variant == "full":
        return "vbox", t, True
    if variant == "theta0":
        return "vbox", dict(THETA0), True
    if variant == "alpha0":
        return "vbox", dict(t, alpha=0.0), True
    if variant == "arith":
        return "vbox", dict(t, p=-1.0), True
    if variant == "kappa0":
        return "vbox", dict(t, kappa=0.0), True
    if variant == "cb0":
        return "vbox", dict(t, cb=0.0), True
    if variant == "nofire":
        return "vbox", t, False
    if variant == "log":
        return "log", None, True
    if variant == "log_nofire":
        return "log", None, False
    raise ValueError(variant)


def run(args):
    variant, h, theta_h = args
    learner, theta_d, use_fire = variant_setup(variant, theta_h)
    theta = Theta(**theta_d) if theta_d is not None else None
    city = load_city()
    mats = load_hourly_matrices()
    fires = load_fires(city.index) if use_fire else None
    fut = load_nwp_fut()
    idx = city.index
    params = dict(PARAMS, n_jobs=2)
    y = city["pm25"].shift(-h)
    X_pp, _, _, e = assemble(city, mats, h, theta, fires)
    X_nwp = assemble(city, mats, h, theta, fires, fut=fut)[0]
    if learner == "log":
        z, ref = transformed_target(city, h, None, None, "level")
        theta = None  # log target: no V, G needed for the back-transform
    else:
        z, ref = transformed_target(city, h, theta, e, "level")
    tdate = idx + pd.Timedelta(days=h)
    if theta is not None:
        Vp, Gp = target_met(city, mats, h, theta)
        Vn, Gn = target_met(city, mats, h, theta, fut=fut)
    # same NWP sample for every variant: availability of the forecast ventilation
    vok = target_met(city, mats, h, theta or Theta(**THETA0), fut=fut)[0].notna().to_numpy()
    nwp_ok = (tdate >= pd.Timestamp(NWP_START)) & X_nwp["f_logVha"].notna().to_numpy() & vok
    rows = []
    t0 = time.time()
    for Y in YEARS:
        tr = target_mask(idx, h, "2018-01-01", f"{Y - 1}-12-31") & y.notna().to_numpy() & z.notna().to_numpy()
        te = target_mask(idx, h, f"{Y}-01-01", f"{Y}-12-31") & y.notna().to_numpy()
        ten = te & nwp_ok
        sets = [("pp", te, X_pp)] + ([("nwp", ten, X_nwp)] if ten.any() else [])
        q = [np.zeros((s.sum(), len(TAUS))) for _, s, _ in sets]
        for k, tau in enumerate(TAUS):
            m = lgb.LGBMRegressor(objective="quantile", alpha=float(tau), random_state=SEED, **params)
            m.fit(X_pp[tr], z[tr])
            for o, (_, s, X) in zip(q, sets):
                o[:, k] = m.predict(X[s])
        for (mode, s, _), qq in zip(sets, q):
            df = pd.DataFrame({"issue": idx[s], "target": tdate[s], "year": Y, "mode": mode, "h": h,
                               "y": y[s].to_numpy()})
            zq = np.sort(qq + ref[s].to_numpy()[:, None], axis=1)
            if theta is not None:
                df["V"] = (Vp if mode == "pp" else Vn)[s].to_numpy()
                df["G"] = (Gp if mode == "pp" else Gn)[s].to_numpy()
            for k in range(len(TAUS)):
                df[f"z{k}"] = zq[:, k]
            rows.append(df)
    print(f"{variant} h={h} {time.time() - t0:.0f} s", flush=True)
    return variant, h, learner, theta_d, pd.concat(rows, ignore_index=True)


def analyse(results, etas):
    allobs = load_city()["pm25"]
    allobs = allobs[allobs.index >= pd.Timestamp("2018-01-01")].dropna()
    out, cal_store = [], {}
    for (variant, h), (learner, theta_d, raw) in sorted(results.items()):
        eta = etas.get(f"{learner}_h{h}", 0.0)
        for mode in ("pp", "nwp"):
            rm = raw[raw["mode"] == mode]
            if mode == "nwp":
                rm = pd.concat([raw[(raw["mode"] == "pp") & (raw["year"] == 2023)], rm])

            def source(Y, mode=mode):
                prev = raw[(raw["year"] == Y - 1) & (raw["mode"] == mode)]
                if mode == "nwp" and len(prev) < 100:
                    prev = raw[(raw["year"] == Y - 1) & (raw["mode"] == "pp")]
                return prev
            for variant_cal, e_ in (("cqr_aci", eta), ("cqr", 0.0)):
                cal = calibrate(rm, learner, theta_d, TAUS, e_, source)
                cal = cal[cal["year"] >= 2024]
                if mode == "nwp":
                    cal = cal[cal["target"] >= pd.Timestamp(NWP_START)]
                cal = cal.sort_values("issue").reset_index(drop=True)
                cal_store[(variant, h, mode, variant_cal)] = cal
                train = allobs[allobs.index < pd.Timestamp("2024-01-01")]
                tdoy = cal["target"].dt.dayofyear.to_numpy()
                clim_ref = {int(c): clim_prob(train.to_numpy(), train.index.dayofyear.to_numpy(), tdoy, c)
                            for c in THRESHOLDS}
                r, _, _, _ = evaluate(cal, TAUS, clim_ref, allobs.reindex(cal["issue"]).to_numpy())
                r.update({"variant": variant, "h": h, "mode": mode, "calibration": variant_cal, "eta": e_})
                out.append(r)
    res = pd.DataFrame(out)
    # paired CRPS and Brier differences (negative favours the variant) for the pairs in PAIRS, same seed
    tests = []
    for (variant, refname) in PAIRS:
        for h in (1, 2, 3):
            for mode in ("pp", "nwp"):
                tests += paired(cal_store, variant, refname, h, mode)
    return res, pd.DataFrame(tests)


def paired(cal_store, variant, refname, h, mode, vc="cqr_aci"):
    cal, R = cal_store.get((variant, h, mode, vc)), cal_store.get((refname, h, mode, vc))
    if cal is None or R is None:
        return []
    m = cal.merge(R, on=["issue", "target", "y"], suffixes=("_a", "_b")).sort_values("issue")
    yv = m["y"].to_numpy()
    qa = m[[f"q{k}_a" for k in range(len(TAUS))]].to_numpy()
    qb = m[[f"q{k}_b" for k in range(len(TAUS))]].to_numpy()
    ca, cb = crps_from_quantiles(yv, qa, TAUS), crps_from_quantiles(yv, qb, TAUS)
    rec = {"variant": variant, "ref": refname, "h": h, "mode": mode, "n": len(yv),
           "crps_variant": float(ca.mean()), "crps_ref": float(cb.mean())}
    rec["dcrps"], rec["dm_crps_stat"], rec["dm_crps_p"] = dm_test(ca, cb, h)
    for c in THRESHOLDS:
        o = yv > c
        la, lb = (exceed_prob(qa, TAUS, c) - o) ** 2, (exceed_prob(qb, TAUS, c) - o) ** 2
        rec[f"dbs_{int(c)}"], _, rec[f"dm_bs_{int(c)}_p"] = dm_test(la, lb, h)
    return [rec]


def main(variants=""):
    vs = tuple(v for v in variants.split(",") if v) or VARIANTS
    OUT.mkdir(parents=True, exist_ok=True)
    thetas = load_thetas("level", True, "")
    t0 = time.time()
    jobs = [(v, h, thetas[h]) for v in vs for h in (1, 2, 3)]
    results = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for variant, h, learner, theta_d, df in pool.map(run, jobs):
            df.to_parquet(OUT / f"raw_{variant}_h{h}.parquet", index=False)
            results[(variant, h)] = (learner, theta_d, df)
    etas = json.loads((RESULTS / "main" / "etas.json").read_text())
    res, tests = analyse(results, etas)
    res.to_csv(OUT / "metrics.csv", index=False)
    tests.to_csv(OUT / "tests.csv", index=False)
    (OUT / "meta.json").write_text(json.dumps({"variants": vs, "years": YEARS, "seed": SEED,
                                               "thetas": {str(k): v for k, v in thetas.items()},
                                               "seconds": round(time.time() - t0)}, indent=2))
    cols = ["variant", "h", "mode", "calibration", "mae", "crps", "picp90", "bss_250", "csi_250", "bss_120",
            "csi_120"]
    with pd.option_context("display.width", 220, "display.max_rows", 300, "display.precision", 3):
        print(res[res["calibration"] == "cqr_aci"][cols].sort_values(["mode", "h", "crps"]).to_string(index=False))
        print(tests.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
