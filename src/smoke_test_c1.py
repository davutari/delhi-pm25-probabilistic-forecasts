"""One-shot test of the screen winner C1 (online quantile combination of the five stored learners), protocol in
supplementary section S2: test period 2024-01 to 2026-09, ERA5 (pp) and IFS (nwp) meteorology, against the stored calibrated
LightGBM-log of the main run (results/main/cal_log_h<h>_<mode>_cqr_aci.parquet) with HLN-corrected DM tests.

The combination runs online from 2020 on: weights at an issue day use only outcomes known by then. In nwp mode the
sequence is the members' pp forecasts for targets before 2024-03-15 followed by their nwp forecasts, so the weights
carry over; calibration as in the main analysis (CQR from the previous year, the first nwp year from the previous pp
year, ACI with the LightGBM-log step). Setting: results/smoke/c1_tune.json ('chosen').
Usage: python -I src/smoke_test_c1.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import calibrate, crps_from_quantiles, dm_test, exceed_prob  # noqa: E402
from common import load_city, load_hourly_matrices  # noqa: E402
from experiment import assemble, load_fires, load_nwp_fut  # noqa: E402
from smoke_c1_tune import ewa_general  # noqa: E402
from smoke_lib import ETAS, KEYS, MEMBERS, OUT, QC, RESULTS, TAUS, members  # noqa: E402
from smoke_post import feats, frame  # noqa: E402

NWP_START = pd.Timestamp("2024-03-15")
TEST = (pd.Timestamp("2024-01-01"), pd.Timestamp("2026-09-30"))
WINTER = (10, 11, 12, 1, 2)
YEARS_ALL = tuple(range(2020, 2027))


def sequence(h, mode):
    keys, zs = members(h, MEMBERS, YEARS_ALL, "pp")
    if mode == "pp":
        return keys, zs
    kn, zn = members(h, MEMBERS, YEARS_ALL, "nwp")
    early = (keys["target"] < NWP_START).to_numpy()
    late = (kn["target"] >= NWP_START).to_numpy()
    k = pd.concat([keys[early], kn[late]], ignore_index=True)
    z = {m: np.vstack([zs[m][early], zn[m][late]]) for m in MEMBERS}
    return k, z


def regimes_mode(h, keys, n):
    """Ventilation regime of each forecast from the target-day log ventilation known at issue: ERA5 for pp rows,
    the IFS forecast for nwp rows (cuts at 2018-2019 ERA5 quantiles, as in the screen)."""
    if n == 1:
        return None
    city, Xpp = feats(h)
    ref = Xpp["f_logVge"].loc["2018-01-01":"2019-12-31"].dropna()
    cuts = np.quantile(ref, np.arange(1, n) / n)
    lv = Xpp["f_logVge"].reindex(keys["issue"]).to_numpy()
    nwp = (keys["mode"] == "nwp").to_numpy()
    if nwp.any():
        Xn = assemble(city, load_hourly_matrices(), h, None, load_fires(city.index), fut=load_nwp_fut())[0]
        lv[nwp] = Xn["f_logVge"].reindex(keys["issue"][nwp]).to_numpy()
    return np.searchsorted(cuts, np.nan_to_num(lv, nan=float(np.median(ref))))


def calibrate_mode(raw, h, mode):
    eta = ETAS[f"log_h{h}"]

    def source(Y):
        prev = raw[(raw["year"] == Y - 1) & (raw["mode"] == mode)]
        if mode == "nwp" and len(prev) < 100:
            prev = raw[(raw["year"] == Y - 1) & (raw["mode"] == "pp")]
        return prev
    rm = raw if mode == "pp" else raw[(raw["mode"] == "nwp") | (raw["year"] == 2023)]
    return calibrate(rm.sort_values("issue").reset_index(drop=True), "log", None, TAUS, eta, source)


def metrics(m, h, suffix_a="_c", suffix_b="_b"):
    y = m["y"].to_numpy()
    qa, qb = m[[f"{c}{suffix_a}" for c in QC]].to_numpy(), m[[f"{c}{suffix_b}" for c in QC]].to_numpy()
    ca, cb = crps_from_quantiles(y, qa, TAUS), crps_from_quantiles(y, qb, TAUS)
    rec = {"n": len(y), "crps_c": ca.mean(), "crps_b": cb.mean(), "rel_crps": ca.mean() / cb.mean() - 1,
           "dm_p_crps": dm_test(ca, cb, h)[2],
           "mae_c": np.abs(y - qa[:, 9]).mean(), "mae_b": np.abs(y - qb[:, 9]).mean(),
           "picp90_c": ((y >= qa[:, 0]) & (y <= qa[:, -1])).mean(),
           "picp90_b": ((y >= qb[:, 0]) & (y <= qb[:, -1])).mean()}
    for t in (120, 250):
        o = y > t
        la, lb = (exceed_prob(qa, TAUS, float(t)) - o) ** 2, (exceed_prob(qb, TAUS, float(t)) - o) ** 2
        rec[f"bs{t}_c"], rec[f"bs{t}_b"] = la.mean(), lb.mean()
        rec[f"rel_bs{t}"] = la.mean() / lb.mean() - 1
        rec[f"dm_p_bs{t}"] = dm_test(la, lb, h)[2]
    return rec


def main():
    tune = json.loads((OUT / "c1_tune.json").read_text())
    fixed = {"eta": 0.60, "rho": 0.99, "regimes": 2, "bw": 0.0, **{f"use_{m}": True for m in MEMBERS[1:]}}
    p = tune["best"] if tune["chosen"] == "tuned" else fixed
    names = ("log",) + tuple(m for m in MEMBERS[1:] if p[f"use_{m}"])
    print("setting:", tune["chosen"], p, names, flush=True)
    rows = []
    for h in (1, 2, 3):
        for mode in ("pp", "nwp"):
            keys, zs = sequence(h, mode)
            keys = keys.copy()
            keys["mode"] = np.where(keys["target"] >= NWP_START, mode, "pp") if mode == "nwp" else "pp"
            z = ewa_general(keys, zs, names, regimes_mode(h, keys, p["regimes"]), p["eta"], p["rho"], p["bw"])
            raw = frame(keys, z)
            raw.to_parquet(OUT / f"test_raw_c1_h{h}_{mode}.parquet", index=False)
            cal = calibrate_mode(raw, h, mode)
            start = TEST[0] if mode == "pp" else NWP_START
            cal = cal[(cal["target"] >= start) & (cal["target"] <= TEST[1]) & (cal["mode"] == mode)]
            base = pd.read_parquet(RESULTS / "main" / f"cal_log_h{h}_{mode}_cqr_aci.parquet")
            base = base[(base["target"] >= start) & (base["target"] <= TEST[1])]
            m = cal.merge(base[["issue", "target", "y"] + QC], on=["issue", "target", "y"], suffixes=("_c", "_b"))
            m = m.sort_values("issue").reset_index(drop=True)
            m[["issue", "target", "y"] + [f"{c}_c" for c in QC]].to_parquet(
                OUT / f"test_cal_c1_h{h}_{mode}.parquet", index=False)
            for season, months in (("all", tuple(range(1, 13))), ("winter", WINTER)):
                s = m[m["target"].dt.month.isin(months)]
                rec = metrics(s, h)
                rec.update({"h": h, "mode": mode, "season": season})
                rows.append(rec)
                print(f"h={h} {mode} {season}: n {rec['n']} CRPS {rec['crps_c']:.2f} vs {rec['crps_b']:.2f} "
                      f"({100 * rec['rel_crps']:+.2f}%, p {rec['dm_p_crps']:.3f}) BS250 {100 * rec['rel_bs250']:+.1f}% "
                      f"(p {rec['dm_p_bs250']:.3f}) BS120 {100 * rec['rel_bs120']:+.1f}% PICP90 {rec['picp90_c']:.3f}"
                      f"/{rec['picp90_b']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "test_c1.csv", index=False)


if __name__ == "__main__":
    main()
