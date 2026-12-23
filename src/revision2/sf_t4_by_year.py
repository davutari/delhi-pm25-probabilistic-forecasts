"""Calibration of the chain by test year and lead, IFS meteorology (descriptive).

Chain: LightGBM-log, CQR+ACI (results/revision/hw/cal_log_h<h>_nwp_cqr_aci.parquet), all target days of the IFS test
period 15 March 2024 to 30 September 2026 with an observation (the sample of table 1 and figure S-calibration,
fig_calibration.py); 'year' is the calendar year of the target day, which is also the unit of the calibration.
For each year 2024, 2025, 2026 and lead h = 1, 2, 3:
  coverage of the central 80 % interval [q0.10, q0.90] and the central 90 % interval [q0.05, q0.95];
  on target days of October to February: mean forecast probability of PM2.5 above 250 and above 120 ug m-3
  (analyze_main.exceed_prob) against the observed frequency, and the difference observed minus forecast;
  intervals: 95 % calendar-month bootstrap (resample.py, 2000 resamples, seed 0) within the year.
Offsets: the static CQR offsets of each year come from the scores of the previous year (analyze_main.main: the IFS
forecasts of Y-1 if there are at least 100, otherwise the ERA5-driven ones); they are recomputed here from the stored
raw quantiles (raw_log_h<h>.parquet) together with the ACI path (step etas.json), and the recomputed calibrated
quantiles are compared with the stored ones. No model is fitted.
Writes results/revision2/details/parts/t4_by_year.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sf_lib  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import EPS, aci_track, cqr_offsets  # noqa: E402
from sf_lib import END, HW, NWP_START, TAUS, WINTER, cal, exceed_prob, in_period, month_ci, write_part  # noqa: E402

T = list(np.round(TAUS, 3))
I05, I10, I50, I90, I95 = 0, T.index(0.1), T.index(0.5), T.index(0.9), len(T) - 1
ETAS = json.loads((HW / "etas.json").read_text())
SHOW = (0.05, 0.1, 0.5, 0.9, 0.95)


def offsets(h):
    """Static offsets and ACI paths of each nwp year, as analyze_main.main builds them for LightGBM-log."""
    r = pd.read_parquet(HW / f"raw_log_h{h}.parquet")
    zc = [f"z{k}" for k in range(len(T))]
    eta = ETAS[f"log_h{h}"]

    def source(Y):
        prev = r[(r["year"] == Y - 1) & (r["mode"] == "nwp")]
        if len(prev) < 100:
            return r[(r["year"] == Y - 1) & (r["mode"] == "pp")], "ERA5-driven (pp)"
        return prev, "IFS (nwp)"

    stored = cal("log", h, "nwp")
    out, recon = {}, []
    for Y in (2024, 2025, 2026):
        df = r[(r["mode"] == "nwp") & (r["year"] == Y)]
        prev, src = source(Y)
        sp = np.log(np.maximum(prev["y"].to_numpy()[:, None], EPS)) - prev[zc].to_numpy()
        d0 = cqr_offsets(sp, TAUS)
        z = df[zc].to_numpy()
        s = np.log(np.maximum(df["y"].to_numpy()[:, None], EPS)) - z
        used = aci_track(df, s, d0, eta, TAUS)
        q = np.sort(np.exp(np.sort(z + used, axis=1)), axis=1)
        rec = df[["issue", "target"]].copy()
        rec[[f"q{k}" for k in range(len(T))]] = q
        recon.append(rec)
        win = np.isin(pd.DatetimeIndex(df["target"]).month, WINTER)
        out[str(Y)] = {
            "offset_source": f"{src} forecasts of {Y - 1}", "n_source": int(len(prev)),
            "source_targets": [str(prev["target"].min().date()), str(prev["target"].max().date())],
            "eta": eta,
            "static_offset_log": {str(t): float(d0[T.index(t)]) for t in SHOW},
            "static_factor": {str(t): float(np.exp(d0[T.index(t)])) for t in SHOW},
            "aci_mean_offset_log": {str(t): float(used[:, T.index(t)].mean()) for t in SHOW},
            "aci_mean_offset_log_oct_feb": ({str(t): float(used[win, T.index(t)].mean()) for t in SHOW}
                                            if win.any() else None),
            "aci_last_offset_log": {str(t): float(used[-1, T.index(t)]) for t in SHOW}}
    rec = pd.concat(recon).set_index(["issue", "target"])
    st = stored.set_index(["issue", "target"]).loc[rec.index]
    qc = [f"q{k}" for k in range(len(T))]
    diff = np.abs(rec[qc].to_numpy() - st[qc].to_numpy()) / np.maximum(st[qc].to_numpy(), 1e-9)
    return out, float(diff.max())


def main():
    res = {"label": "descriptive; not a new test"}
    for h in (1, 2, 3):
        c = cal("log", h, "nwp")
        c = c[in_period(c["target"], NWP_START, END, None)].sort_values("issue").reset_index(drop=True)
        y = c["y"].to_numpy()
        q = c[[f"q{k}" for k in range(len(T))]].to_numpy()
        p250, p120 = exceed_prob(q, TAUS, 250.0), exceed_prob(q, TAUS, 120.0)
        off, maxdiff = offsets(h)
        lead = {"n_all": int(len(c)), "recomputed_vs_stored_max_rel_diff": maxdiff}
        for Y in ("all", 2024, 2025, 2026):
            s = np.ones(len(c), bool) if Y == "all" else (c["year"] == Y).to_numpy()
            tg = c["target"][s].reset_index(drop=True)
            ys, qs = y[s], q[s]
            in80 = (ys >= qs[:, I10]) & (ys <= qs[:, I90])
            in90 = (ys >= qs[:, I05]) & (ys <= qs[:, I95])
            r = {"n": int(s.sum()), "targets": [str(tg.min().date()), str(tg.max().date())],
                 "cov80": in80.mean(), "cov80_ci": list(month_ci(lambda i: in80[i].mean(), tg)),
                 "cov90": in90.mean(), "cov90_ci": list(month_ci(lambda i: in90[i].mean(), tg)),
                 "width80_mean": float(np.mean(qs[:, I90] - qs[:, I10])),
                 "width90_mean": float(np.mean(qs[:, I95] - qs[:, I05]))}
            w = s & np.isin(c["target"].dt.month.to_numpy(), WINTER)
            if w.any():
                tw = c["target"][w].reset_index(drop=True)
                win = {"n": int(w.sum())}
                for thr, pp in ((250, p250), (120, p120)):
                    o = (y[w] > thr).astype(float)
                    pw = pp[w]
                    win[f"p{thr}_mean"] = pw.mean()
                    win[f"obs{thr}"] = o.mean()
                    win[f"events{thr}"] = int(o.sum())
                    win[f"obs_minus_p{thr}"] = o.mean() - pw.mean()
                    win[f"obs_minus_p{thr}_ci"] = list(month_ci(lambda i: o[i].mean() - pw[i].mean(), tw))
                    win[f"ratio_obs_to_p{thr}"] = o.mean() / pw.mean() if pw.mean() > 0 else None
                r["oct_feb"] = win
            if Y != "all":
                r["offsets"] = off[str(Y)]
            lead[str(Y)] = r
            ow = r.get("oct_feb", {})
            print(f"h{h} {Y}: n {r['n']} cov80 {r['cov80']:.3f} cov90 {r['cov90']:.3f}",
                  (f"| ONDJF n {ow['n']} P250 {ow['p250_mean']:.3f} obs {ow['obs250']:.3f} "
                   f"P120 {ow['p120_mean']:.3f} obs {ow['obs120']:.3f}") if ow else "", flush=True)
        res[f"h{h}"] = lead
        print(f"h{h} recomputed calibrated quantiles vs stored: max rel diff {maxdiff:.2e}", flush=True)
    write_part("t4_by_year", res, "sf_t4_by_year.py")


if __name__ == "__main__":
    main()
