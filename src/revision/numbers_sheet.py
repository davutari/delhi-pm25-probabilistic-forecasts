"""Sheet of the scores and contrasts of section 3, from a results directory (default the
issue-time-clean setting results/revision/hw) and its companion files. Writes <dir>/numbers_sheet.json and prints it.

Usage: python -I src/revision/numbers_sheet.py [results dir]
"""
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "revision"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import END, NWP_START, crps_from_quantiles, dm_test, exceed_prob, in_period  # noqa: E402
from common import RESULTS  # noqa: E402
from resample import month_bootstrap, month_ci  # noqa: E402

LEARNERS = ("log", "qrf", "vbox", "cnnbilstm", "tide", "l2")


def r(x, nd=3):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def main(d=None):
    d = Path(d) if d else RESULTS / "revision" / "hw"
    taus = np.round(np.array(json.loads((d / "meta.json").read_text())["taus"]), 3)
    S = {"dir": str(d)}
    m = pd.read_csv(d / "metrics.csv")
    # ---------------------------------------------------------------- scores per learner (Eq. 5 for every forecast)
    sc = {}
    for period in ("test_pp_full", "test_nwp", "test_pp_common", "test_nwp_ONDJF"):
        for n in LEARNERS + ("persistence",):
            for h in (1, 2, 3):
                v = "point" if n in ("l2", "persistence") else "cqr_aci"
                q = m[(m.learner == n) & (m.variant == v) & (m.period == period) & (m.h == h)]
                if q.empty:
                    continue
                q = q.iloc[0]
                crps = q.crps if v == "cqr_aci" else 19 / 20 * q.mae
                sc[f"{period}|{n}|{h}"] = {"n": int(q.n), "crps_eq5": r(crps), "mae": r(q.mae), "bss120": r(q.get("bss_120")),
                                           "bss250": r(q.get("bss_250")), "c80": r(q.get("picp80")),
                                           "c90": r(q.get("picp90"))}
    S["scores"] = sc
    # calibration layers of the chain under forecast meteorology
    cal = {}
    for h in (1, 2, 3):
        rows = {v: m[(m.learner == "log") & (m.variant == v) & (m.period == "test_nwp") & (m.h == h)].iloc[0]
                for v in ("raw", "cqr", "cqr_aci")}
        cal[h] = {v: {"crps": r(x.crps), "c80": r(x.picp80), "c90": r(x.picp90), "bss250": r(x.bss_250)}
                  for v, x in rows.items()}
        g = rows["raw"].crps - rows["cqr_aci"].crps
        cal[h]["gain_pct"] = r(100 * g / rows["raw"].crps, 2)
        cal[h]["share_offsets"] = r((rows["raw"].crps - rows["cqr"].crps) / g, 3) if g else None
    S["calibration_layers_nwp"] = cal
    # ---------------------------------------------------------------- references, warnings, contrasts
    ref = pd.read_csv(d / "references.csv")
    S["references"] = ref[ref.forecast.isin(["log", "dressed persistence", "climatology", "persistence"])].round(3) \
        .to_dict("records")
    w = pd.read_csv(d / "warn_scores.csv")
    S["warnings"] = w.round(3).to_dict("records")
    c = pd.read_csv(d / "contrasts.csv")
    S["contrasts"] = c.round(3).to_dict("records")
    # ---------------------------------------------------------------- seasonal calibration, episodes, ventilation path
    for name in ("calibration_stats.json", "misc_checks.json", "diag_vpath_verr.json"):
        f = d / name
        if f.exists():
            S[name.split(".")[0]] = json.loads(f.read_text())
    for name in ("diag_vpath.csv", "exp_vcal.csv"):
        f = d / name
        if f.exists():
            S[name.split(".")[0]] = pd.read_csv(f).round(4).to_dict("records")
    ep = d / "episodes"
    if ep.exists():
        S["episodes_metrics"] = pd.read_csv(ep / "metrics_log_cqr_aci.csv").round(5).to_dict("records")
        S["episodes_tests"] = pd.read_csv(ep / "tests_log_cqr_aci.csv").round(5).to_dict("records")
        S["episodes_corr"] = json.loads((ep / "corr_log_cqr_aci.json").read_text())
    # ---------------------------------------------------------------- case episodes under forecast meteorology
    case = {}
    for h in (1, 2, 3):
        t = pd.read_parquet(d / f"cal_log_h{h}_nwp_cqr_aci.parquet")
        t = t[in_period(t["target"], NWP_START, END, None)]
        q = t[[f"q{k}" for k in range(len(taus))]].to_numpy()
        t = t.assign(med=q[:, list(taus).index(0.5)], q90=q[:, list(taus).index(0.9)], q95=q[:, -1],
                     p250=exceed_prob(q, taus, 250.0))
        for a, b, key in (("2024-11-13", "2024-11-19", "nov2024"), ("2024-12-16", "2024-12-23", "dec2024")):
            s = t[(t["target"] >= a) & (t["target"] <= b)]
            case[f"{key}_h{h}"] = {"n": int(len(s)), "y_min": r(s.y.min(), 0), "y_max": r(s.y.max(), 0),
                                   "med_min": r(s.med.min(), 0), "med_max": r(s.med.max(), 0),
                                   "above_q90": int((s.y > s.q90).sum()), "above_q95": int((s.y > s.q95).sum()),
                                   "p250_max": r(s.p250.max(), 2),
                                   "severe_days": int((s.y > 250).sum())}
    S["cases"] = case
    # ---------------------------------------------------------------- winter 0.95 quantile and mean P(C>250)
    win = {}
    for h in (1, 2, 3):
        t = pd.read_parquet(d / f"cal_log_h{h}_nwp_cqr_aci.parquet")
        t = t[in_period(t["target"], NWP_START, END, None)].sort_values("issue").reset_index(drop=True)
        q = t[[f"q{k}" for k in range(len(taus))]].to_numpy()
        y = t.y.to_numpy()
        wm = t.target.dt.month.isin((10, 11, 12, 1, 2)).to_numpy()
        p = exceed_prob(q, taus, 250.0)
        below95 = y <= q[:, -1]
        win[h] = {"q95_cover_win": r(below95[wm].mean()), "q95_cover_sum": r(below95[~wm].mean()),
                  "mean_p250_win": r(p[wm].mean()), "freq250_win": r((y[wm] > 250).mean()),
                  "ratio_p_freq_win": r(p[wm].mean() / (y[wm] > 250).mean())}
        o = (y > 250).astype(float)
        lo, hi = month_ci(lambda i: p[i][wm[i]].mean() - o[i][wm[i]].mean(), t["target"])
        win[h]["mean_p_minus_freq_win_ci"] = [r(lo), r(hi)]
    S["winter_quantiles_nwp"] = win
    # ---------------------------------------------------------------- clean C1 against the chain, forecast meteorology
    c1 = {}
    for h in (1, 2, 3):
        f = d / "smoke" / f"test_cal_c1_h{h}_nwp.parquet"
        if not f.exists():
            continue
        a = pd.read_parquet(f)
        b = pd.read_parquet(d / f"cal_log_h{h}_nwp_cqr_aci.parquet")
        b = b[in_period(b["target"], NWP_START, END, None)]
        m = b.merge(a, on="issue", suffixes=("", "_c1")).sort_values("issue").reset_index(drop=True)
        y = m["y"].to_numpy()
        cb = crps_from_quantiles(y, m[[f"q{k}" for k in range(len(taus))]].to_numpy(), taus)
        cc = crps_from_quantiles(y, m[[f"q{k}_c" for k in range(len(taus))]].to_numpy(), taus)
        dd = cc - cb
        rep = month_bootstrap(lambda i: 100 * dd[i].mean() / cb[i].mean(), m["target"])
        lo, hi = np.percentile(rep, [2.5, 97.5])
        c1[h] = {"n": int(len(y)), "dcrps_pct": r(100 * dd.mean() / cb.mean(), 2), "ci": [r(lo, 2), r(hi, 2)],
                 "mde_pct": r(2.8 * np.std(rep), 2), "dm_p": r(dm_test(cc, cb, h)[2])}
    S["c1_clean_nwp"] = c1
    (d / "numbers_sheet.json").write_text(json.dumps(S, indent=1, default=str))
    print(json.dumps({k: S[k] for k in ("calibration_layers_nwp", "cases", "winter_quantiles_nwp")}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:2])
