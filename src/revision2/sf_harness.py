"""Harness of the scripts sf_*.py, run before any new number.

A  Warnings of table S1(b): the chain (LightGBM-log, CQR+ACI, IFS setting hw, P(C > c) >= p*) and persistence (the
   issue-day mean exceeds c) recomputed from the stored calibrated forecasts on the IFS test days with an issue-day
   observation, against results/revision/hw/warn_scores.csv (mode nwp, period all). Required: lead 3, c = 250, chain
   12 hits and 4 false alarms, persistence 15 hits and 25 false alarms.
B  Run event of table S5 and section 3.2: three days above 250 ug m-3 after each issue day with IFS forecasts. From the
   stored daily joint probabilities (episodes/daily_log_cqr_aci.parquet): 14 events in 912 issue days, independence
   0.21 and Gaussian copula 0.46 of the observed frequency, with the calendar-month intervals of extra_checks.joint
   (issue months). Then the copula draws are re-run from the calibrated forecasts with the seeds of exp_episodes.py
   and compared day by day with the stored probabilities.
Writes results/revision2/details/parts/harness.json; exits with status 1 if a required value is not reproduced.

Usage: python -I -X utf8 src/revision2/sf_harness.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sf_lib  # noqa: F401,E402  (threads and priority first)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import sf_episodes as SE  # noqa: E402
from sf_lib import HW, TAUS, THR, allobs, exceed_prob, hmf, month_ci, pstar, qmat, test_days, write_part  # noqa: E402


def part_a(ao, fails):
    ws = pd.read_csv(HW / "warn_scores.csv")
    ws = ws[(ws["mode"] == "nwp") & (ws["period"] == "all")]
    rows = []
    for h in (1, 2, 3):
        c_, pers = test_days("log", h, ao)
        y, q = c_["y"].to_numpy(), qmat(c_)
        for c in THR:
            o = y > c
            w = {"chain": exceed_prob(q, TAUS, c) >= pstar("log", h, c), "persistence": pers > c}
            for k, wk in w.items():
                H, M, F = hmf(o, wk)
                st = ws[(ws["h"] == h) & (ws["threshold"] == c) & (ws["warning"] == k)].iloc[0]
                lo, hi = month_ci(lambda i: (lambda HH, MM, FF: HH / (HH + MM + FF) if HH + MM + FF else np.nan)(
                    *hmf(o[i], wk[i])), c_["target"])
                ok = (H, M, F, len(y)) == (int(st["hits"]), int(st["misses"]), int(st["false_alarms"]), int(st["n"]))
                ok_ci = abs(lo - st["csi_lo"]) < 1e-12 and abs(hi - st["csi_hi"]) < 1e-12
                rows.append({"h": h, "c": c, "warning": k, "n": len(y), "hits": H, "misses": M, "false_alarms": F,
                             "stored": [int(st["hits"]), int(st["misses"]), int(st["false_alarms"]), int(st["n"])],
                             "csi_ci": [lo, hi], "stored_csi_ci": [st["csi_lo"], st["csi_hi"]],
                             "counts_match": ok, "ci_match": ok_ci})
                if not (ok and ok_ci):
                    fails.append(f"A h{h} c{c} {k}")
    req = {r["warning"]: (r["hits"], r["false_alarms"]) for r in rows if r["h"] == 3 and r["c"] == 250}
    required = {"chain": (12, 4), "persistence": (15, 25)}
    for k, v in required.items():
        if req[k] != v:
            fails.append(f"A required lead-3 severe {k}: {req[k]} instead of {v}")
    return {"rows": rows, "lead3_severe": {k: {"hits": v[0], "false_alarms": v[1], "required": list(required[k])}
                                            for k, v in req.items()}}


def part_b(fails):
    d = pd.read_parquet(HW / "episodes" / "daily_log_cqr_aci.parquet")
    d = d[d["mode"] == "nwp"].sort_values("issue").reset_index(drop=True)
    o = d["o_all3_250.0"].to_numpy(float)
    pi, pg = d["p_ind_all3_250.0"].to_numpy(), d["p_gauss_all3_250.0"].to_numpy()
    tg = pd.Series(pd.DatetimeIndex(d["issue"]))
    ratio = {}
    for k, p in (("ind", pi), ("gauss", pg)):
        ci = month_ci(lambda i, p=p: p[i].mean() / o[i].mean() if o[i].sum() > 0 else np.nan, tg)
        ratio[k] = {"ratio": p.mean() / o.mean(), "ci": list(ci), "p3_pct": 100 * p.mean()}
    stored = {"n": len(d), "events": int(o.sum()), "obs_pct": 100 * o.mean(), "ratio": ratio}
    if (len(d), int(o.sum())) != (912, 14):
        fails.append(f"B events {int(o.sum())} in {len(d)} issue days instead of 14 in 912")
    if round(ratio["ind"]["ratio"], 2) != 0.21 or round(ratio["gauss"]["ratio"], 2) != 0.46:
        fails.append("B ratios do not round to 0.21 and 0.46")
    # re-run of the copula draws from the calibrated forecasts, same seeds
    J = SE.load("log", "nwp")
    assert len(J["issue"]) == len(d) and np.all(pd.DatetimeIndex(J["issue"]) == pd.DatetimeIndex(d["issue"]))
    sim = SE.simulate(J)
    diffs = {}
    for cop in ("ind", "gauss", "gauss_s", "emp"):
        for thr in (120.0, 250.0):
            diffs[f"{cop}_{int(thr)}"] = float(np.max(np.abs(sim[(cop, thr)] - d[f"p_{cop}_all3_{thr}"].to_numpy())))
    yo = (J["y"] > 250).all(axis=1)
    rerun = {"max_abs_diff_daily_prob": diffs, "events_from_cal": int(yo.sum()),
             "obs_matches_stored": bool(np.all(yo == (o > 0)))}
    if max(diffs.values()) > 1e-12 or not rerun["obs_matches_stored"]:
        fails.append("B re-run of the copula draws differs from the stored daily probabilities")
    return {"stored_daily": stored, "rerun": rerun}


def main():
    fails = []
    ao = allobs()
    a = part_a(ao, fails)
    b = part_b(fails)
    write_part("harness", {"A_warnings": a, "B_run_event": b, "failures": fails, "passed": not fails},
               "sf_harness.py")
    print("lead-3 severe:", a["lead3_severe"])
    print("run event:", b["stored_daily"]["events"], "in", b["stored_daily"]["n"],
          {k: round(v["ratio"], 4) for k, v in b["stored_daily"]["ratio"].items()},
          {k: [round(x, 3) for x in v["ci"]] for k, v in b["stored_daily"]["ratio"].items()})
    print("re-run max diffs:", b["rerun"]["max_abs_diff_daily_prob"])
    print("FAILURES:" if fails else "harness passed", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
