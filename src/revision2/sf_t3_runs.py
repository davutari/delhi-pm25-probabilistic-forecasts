"""Details of the run event and its joint probabilities.

1  How src/exp_episodes.py forms the independence probabilities (quoted code lines): from the same draws as the copula
   or as products of the marginals.
2  Monte Carlo error of P3 (all three days above 250 ug m-3): the stored probabilities are shares of M = 1000 draws per
   issue day, drawn independently for each day; the exact daily probabilities (product of the marginals; trivariate
   normal orthant for the Gaussian copula, sf_episodes.py) give the standard error of the mean,
   sqrt(sum_i p_i (1 - p_i) / M) / n, and the realised error of the stored mean. LightGBM-log, IFS and ERA5.
3  The time stamps of the first output files of exp_episodes.py (results/episodes).
4  Exploratory: observed frequency and the ratio of the mean forecast probability to it, under independence and under
   the Gaussian copula (exact), for runs of two days above 250 (D+1 and D+2; D+2 and D+3; either pair), three days
   above 250 and three days above 120; calendar-month intervals over issue months (as extra_checks.joint).
Writes results/revision2/details/parts/t3_runs.json
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sf_lib  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import sf_episodes as SE  # noqa: E402
from sf_lib import HW, P, month_ci, write_part  # noqa: E402

CODE = P / "src" / "exp_episodes.py"
CODE_LINES = (10, 11, 12, 13, 14, 35, 39, 173, 174, 175, 176, 177, 178, 179, 180)


def lines(path, nums):
    txt = path.read_text(encoding="utf-8").splitlines()
    return {int(n): txt[n - 1] for n in nums}


def ratio_ci(p, o, issue):
    return list(month_ci(lambda i: p[i].mean() / o[i].mean() if o[i].sum() > 0 else np.nan, issue))


def mc_part(mode):
    J = SE.load("log", mode)
    t = np.isin(J["year"], SE.TEST)  # the pp table also holds the validation years 2021-2023 (copula pool only)
    d = pd.read_parquet(HW / "episodes" / "daily_log_cqr_aci.parquet")
    d = d[d["mode"] == mode].sort_values("issue").reset_index(drop=True)
    assert np.all(pd.DatetimeIndex(d["issue"]) == pd.DatetimeIndex(J["issue"][t]))
    o = (J["y"][t] > 250).all(axis=1)
    n, obs = len(o), o.mean()
    out = {"n": n, "events": int(o.sum()), "obs_pct": 100 * obs}
    P = SE.marginal_exceed(J, 250.0)
    for c in ("ind", "gauss"):
        pe = SE.exact_event(J, P, (0, 1, 2), c)[t]
        pm = d[f"p_{c}_all3_250.0"].to_numpy()
        se = np.sqrt(np.sum(pe * (1 - pe) / SE.M)) / n
        out[c] = {"stored_mc_p3_pct": 100 * pm.mean(), "exact_p3_pct": 100 * pe.mean(),
                  "mc_minus_exact_pct": 100 * (pm.mean() - pe.mean()), "mc_se_p3_pct": 100 * se,
                  "mc_se_ratio": se / obs, "stored_ratio": pm.mean() / obs, "exact_ratio": pe.mean() / obs,
                  "max_abs_daily_diff": float(np.max(np.abs(pm - pe)))}
    for c in ("gauss_s", "emp"):  # plug-in standard error from the stored shares
        pm = d[f"p_{c}_all3_250.0"].to_numpy()
        se = np.sqrt(np.sum(pm * (1 - pm) / SE.M)) / n
        out[c] = {"stored_mc_p3_pct": 100 * pm.mean(), "mc_se_p3_pct": 100 * se, "mc_se_ratio": se / obs,
                  "stored_ratio": pm.mean() / obs}
    return out


def events_part(mode):
    J = SE.load("log", mode)
    t = np.isin(J["year"], SE.TEST)
    issue = pd.Series(pd.DatetimeIndex(J["issue"][t]))
    res = {}
    for thr, evs in ((250.0, {"two_days_D1_D2": (0, 1), "two_days_D2_D3": (1, 2), "three_days": (0, 1, 2)}),
                     (120.0, {"three_days": (0, 1, 2)})):
        P = SE.marginal_exceed(J, thr)
        ex = (J["y"][t] > thr)
        probs, obs = {}, {}
        for name, days in evs.items():
            obs[name] = ex[:, list(days)].all(axis=1)
            probs[name] = {c: SE.exact_event(J, P, days, c)[t] for c in ("ind", "gauss")}
        if thr == 250.0:  # either pair of consecutive days: P(A or B) = P(A) + P(B) - P(A and B)
            obs["two_days_either_pair"] = obs["two_days_D1_D2"] | obs["two_days_D2_D3"]
            probs["two_days_either_pair"] = {c: probs["two_days_D1_D2"][c] + probs["two_days_D2_D3"][c]
                                             - probs["three_days"][c] for c in ("ind", "gauss")}
        for name in obs:
            o = obs[name].astype(float)
            ev_days = pd.DatetimeIndex(J["issue"][t])[o > 0]
            runs = int(1 + np.sum(np.diff(ev_days.values).astype("timedelta64[D]").astype(int) > 1)) if len(ev_days) else 0
            r = {"events": int(o.sum()), "issue_day_runs": runs, "obs_pct": 100 * o.mean(),
                 "winter_obs_pct": 100 * o[np.isin(pd.DatetimeIndex(J["issue"][t]).month, sf_lib.WINTER)].mean()}
            for c in ("ind", "gauss"):
                p = probs[name][c]
                r[c] = {"p_pct": 100 * p.mean(), "ratio": p.mean() / o.mean(), "ratio_ci": ratio_ci(p, o, issue)}
            res[f"{int(thr)}_{name}"] = r
            print(mode, thr, name, r["events"], {c: round(r[c]["ratio"], 3) for c in ("ind", "gauss")}, flush=True)
    return res


def split_part():
    """Exploratory: the three-day severe run with and without the issue days of the November 2024 record
    (12-17 November 2024) and by winter, IFS, exact probabilities."""
    J = SE.load("log", "nwp")
    t = np.isin(J["year"], SE.TEST)  # test years only, as events_part
    iss = pd.DatetimeIndex(J["issue"][t])
    o = (J["y"][t] > 250).all(axis=1).astype(float)
    P = SE.marginal_exceed(J, 250.0)
    pr = {c: SE.exact_event(J, P, (0, 1, 2), c)[t] for c in ("ind", "gauss")}
    rec = (iss >= "2024-11-12") & (iss <= "2024-11-17")
    subsets = {"all": np.ones(len(o), bool), "without_record_12_17_nov_2024": ~rec, "record_only": rec,
               "winter_2024_25": (iss >= "2024-10-01") & (iss < "2025-03-01"),
               "winter_2025_26": (iss >= "2025-10-01") & (iss < "2026-03-01")}
    out = {}
    for k, s in subsets.items():
        r = {"issue_days": int(s.sum()), "events": int(o[s].sum()), "expected_ind": float(pr["ind"][s].sum()),
             "expected_gauss": float(pr["gauss"][s].sum())}
        if o[s].sum() > 0:
            r.update(ratio_ind=float(pr["ind"][s].mean() / o[s].mean()), ratio_gauss=float(pr["gauss"][s].mean() / o[s].mean()))
        out[k] = r
        print("split", k, r, flush=True)
    return out


def main():
    first_run = sorted((P / "results" / "episodes").glob("*_log_cqr_aci.*"))
    stamps = {f.name: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(f.stat().st_mtime)) for f in first_run}
    header = (P / "results" / "episodes" / "metrics_log_cqr_aci.csv").read_text().splitlines()[0].split(",")
    out = {"code_lines_exp_episodes": lines(CODE, CODE_LINES),
           "first_run_files_local_time": stamps,
           "first_run_event_columns": [c for c in header if c.startswith(("p_all3", "p_ge2", "p_any"))],
           "mc": {m: mc_part(m) for m in ("nwp", "pp")},
           "events": {m: events_part(m) for m in ("nwp", "pp")},
           "split_three_day_250_ifs": split_part(),
           "label": "item 4 exploratory; the two-day events and the 120 run were not reported before"}
    write_part("t3_runs", out, "sf_t3_runs.py")
    for m in ("nwp", "pp"):
        print(m, {k: (round(v["stored_mc_p3_pct"], 4), round(v.get("exact_p3_pct", np.nan), 4),
                      round(v["mc_se_p3_pct"], 4)) for k, v in out["mc"][m].items() if isinstance(v, dict)})


if __name__ == "__main__":
    main()
