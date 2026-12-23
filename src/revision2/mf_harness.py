"""Harness, run before any new number: the code of revision2 must reproduce stored table values exactly.

H0  own implementations against the project's functions: CRPS (analyze_main.crps_from_quantiles), exceedance
    probability (analyze_main.exceed_prob), climatological probability (warn_scores.clim_for), warning level
    (analyze_main.choose_pstar), DM test (analyze_main.dm_test, dm_robust.dm_p), month bootstrap (resample.py).
H1  Table S1(b) (results/revision/hw/warn_scores.csv, mode nwp, period all): counts, POD, FAR, CSI with intervals,
    CSI differences and BSS with intervals, levels and runs, both thresholds and leads 1-3; in particular lead 3,
    c = 250: chain 12 hits and 4 false alarms, persistence 15 hits and 25 false alarms.
H2  Table S4(a) (contrasts.csv): every value and interval of every contrast at leads 1-3.
H3  Run event (joint_episodes.json, nwp_all and nwp_winter): P3 ratios, Brier and variogram changes with intervals.
H4  Online combination (numbers_sheet.json, c1_clean_nwp), to the stored rounding.
H5  Warning levels: p* of all five learners re-chosen on 2021-2023 with ERA5 equal warning_levels.json; the
    trade-off grid of the chain equals tradeoff.csv.
Writes results/revision2/contrasts/parts/harness.json and exits with status 1 if any check fails.

Usage: python -I -X utf8 src/revision2/mf_harness.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mf_core import (CHAIN, HW, LEARNERS, PSTAR_GRID, TAUS, THRESHOLDS, VAL_YEARS, cal, choose_level, clim_p,  # noqa: E402
                     crps_q, dm_p, exceed_p, hmf, in_test, low_priority, month_sets, obs_full, obs_ref, qmat,
                     runs_of, write_part, boot)
from mf_contrasts import c1_row, contrast_rows  # noqa: E402
from mf_warn import WNAMES, joint_inputs, joint_stats, warn_inputs, warn_stats  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TOL = 1e-9


class Checks:
    def __init__(self):
        self.items, self.failed = [], 0

    def num(self, group, name, mine, stored, tol=TOL):
        mine = None if mine is None else float(mine)
        stored = None if stored is None else float(stored)
        both_nan = (mine is None or not np.isfinite(mine)) and (stored is None or not np.isfinite(stored))
        ok = both_nan or (mine is not None and stored is not None and abs(mine - stored) <= tol)
        self._add(group, name, mine, stored, ok)

    def eq(self, group, name, mine, stored):
        self._add(group, name, mine, stored, mine == stored)

    def _add(self, group, name, mine, stored, ok):
        self.items.append({"group": group, "check": name, "mine": mine, "stored": stored, "ok": bool(ok)})
        if not ok:
            self.failed += 1
            print("FAIL", group, name, mine, stored, flush=True)


def h0_implementations(ck):
    import analyze_main as AM
    import dm_robust as DR
    import resample as RS
    import warn_scores as WS
    obs = obs_ref()
    for h in (1, 3):
        rows = cal(HW, CHAIN, h, "nwp")
        rows = rows[in_test(rows["target"])].sort_values("issue").reset_index(drop=True)
        y, q = rows["y"].to_numpy(), qmat(rows)
        ck.num("H0", f"CRPS max |diff| h{h}", np.max(np.abs(crps_q(y, q) - AM.crps_from_quantiles(y, q, TAUS))), 0.0,
               1e-12)
        for c in (30.0, 120.0, 250.0, 400.0, 600.0):
            ck.num("H0", f"P(C>{c:g}) max |diff| h{h}", np.max(np.abs(exceed_p(q, TAUS, c) - AM.exceed_prob(q, TAUS, c))),
                   0.0, 1e-12)
        for c in THRESHOLDS:
            ck.num("H0", f"climatology c={c:g} h{h}", np.max(np.abs(clim_p(rows["target"], obs, c) -
                                                                     WS.clim_for(rows["target"], obs, c))), 0.0, 0.0)
            p = exceed_p(q, TAUS, c)
            ck.eq("H0", f"choose_level c={c:g} h{h}", choose_level(y, p, c)[0], AM.choose_pstar(y, p, c))
        pp = cal(HW, CHAIN, h, "pp").set_index("issue").loc[rows["issue"]]
        d = crps_q(y, qmat(pp)) - crps_q(y, q)
        ck.num("H0", f"DM p lag h+6 vs analyze_main.dm_test h{h}", dm_p(d, h)[0], AM.dm_test(d + 0.0, 0.0 * d, h)[2],
               1e-12)
        ck.num("H0", f"DM p lag 30 vs dm_robust.dm_p h{h}", dm_p(d, h, 30)[0], DR.dm_p(d, h, 30), 1e-12)
        mine = boot(lambda i: d[i].mean(), month_sets(rows["target"]))
        theirs = RS.month_bootstrap(lambda i: d[i].mean(), rows["target"])
        ck.num("H0", f"month bootstrap replicates max |diff| h{h}", np.max(np.abs(mine - theirs)), 0.0, 0.0)


def h1_table_s1b(ck, obs):
    w = pd.read_csv(HW / "warn_scores.csv")
    w = w[(w["mode"] == "nwp") & (w["period"] == "all")]
    for h in (1, 2, 3):
        I = warn_inputs(h, obs)
        sets = month_sets(I["target"])
        for c in THRESHOLDS:
            tag = int(c)
            S = warn_stats(I, c, sets)
            sub = w[(w["h"] == h) & (w["threshold"] == tag)].set_index("warning")
            g = f"H1 S1(b) h{h} c{tag}"
            ck.eq(g, "p* chain", I["pstar"][tag], float(sub["pstar_chain"].iloc[0]))
            ck.eq(g, "level climatology", I["pclim"][tag], float(sub["pstar_clim"].iloc[0]))
            ev = I["target"][I["y"] > c]
            ck.eq(g, "runs of event days", len(runs_of(ev)), int(sub["episodes"].iloc[0]))
            for k in WNAMES:
                r, s = sub.loc[k], S[k]
                for a, b in (("H", "hits"), ("M", "misses"), ("F", "false_alarms"), ("n", "n"), ("events", "events")):
                    ck.eq(g, f"{k} {a}", s[a], int(r[b]))
                for m in ("pod", "far", "csi"):
                    for j, suf in enumerate(("", "_lo", "_hi")):
                        ck.num(g, f"{k} {m}{suf}", s[m][j], r[m + suf])
                if k == "chain":
                    for j, suf in enumerate(("bss_clim", "bss_lo", "bss_hi")):
                        ck.num(g, f"chain {suf}", s["bss"][j], r[suf])
                else:
                    for j, suf in enumerate(("d_csi", "d_csi_lo", "d_csi_hi")):
                        ck.num(g, f"{k} {suf}", s["d_csi"][j], r[suf])
            if h == 3 and tag == 250:
                # the counts quoted in the letter
                ck.eq("H1 letter", "lead 3 severe chain hits", S["chain"]["H"], 12)
                ck.eq("H1 letter", "lead 3 severe chain false alarms", S["chain"]["F"], 4)
                ck.eq("H1 letter", "lead 3 severe persistence hits", S["persistence"]["H"], 15)
                ck.eq("H1 letter", "lead 3 severe persistence false alarms", S["persistence"]["F"], 25)


def h2_table_s4a(ck):
    c = pd.read_csv(HW / "contrasts.csv")
    out = {}
    for h in (1, 2, 3):
        R = contrast_rows(h)
        out[h] = R
        for _, r in R.iterrows():
            s = c[(c["h"] == h) & (c["contrast"] == r["contrast"])]
            g = f"H2 S4(a) h{h} {r['contrast']}"
            if s.empty:
                ck.eq(g, "row present in contrasts.csv", False, True)
                continue
            s = s.iloc[0]
            ck.eq(g, "n", int(r["n"]), int(s["n"]))
            for col in R.columns:
                if col in ("h", "contrast", "n"):
                    continue
                ck.num(g, col, r[col], s[col])
    # two intervals as printed in table S4(a): lead 1 ERA5 of the target day, CRPS [-8.6, -1.2];
    # lead 2 VentBox-CQR, CSI difference above 250 [0.02, 0.25]
    r1 = out[1].set_index("contrast").loc["meteorology: ERA5 of the target day"]
    ck.eq("H2 printed", "h1 ERA5 dCRPS interval [-8.6, -1.2]", [round(r1["dcrps_lo"], 1), round(r1["dcrps_hi"], 1)],
          [-8.6, -1.2])
    r2 = out[2].set_index("contrast").loc["learner: vbox"]
    ck.eq("H2 printed", "h2 VentBox-CQR dCSI250 interval [0.02, 0.25]",
          [round(r2["dcsi_250_lo"], 2), round(r2["dcsi_250_hi"], 2)], [0.02, 0.25])
    r3 = out[3].set_index("contrast").loc["meteorology: ERA5 of the target day"]
    ck.eq("H2 printed", "h3 ERA5 dCRPS interval [-16.8, -6.5]", [round(r3["dcrps_lo"], 1), round(r3["dcrps_hi"], 1)],
          [-16.8, -6.5])
    return out


def h3_joint(ck):
    J = json.loads((HW / "joint_episodes.json").read_text())
    s = joint_inputs("nwp")
    iss = pd.DatetimeIndex(s["issue"])
    for season, mask in (("all", np.ones(len(s), bool)), ("winter", iss.month.isin((10, 11, 12, 1, 2)))):
        x = s[mask].reset_index(drop=True)
        R = joint_stats(x, month_sets(x["issue"]))
        st = J[f"nwp_{season}"]
        g = f"H3 run event nwp_{season}"
        ck.eq(g, "n", R["n"], st["n"])
        ck.eq(g, "events", R["events"], st["events"])
        ck.eq(g, "episodes", len(runs_of(pd.DatetimeIndex(x["issue"])[x["o_all3_250.0"].to_numpy() > 0])),
              st["episodes"])
        for k in ("ratio_ind", "ratio_gauss", "brier_change", "vs_change"):
            ck.num(g, k, R[k][0], st[k])
            ck.num(g, k + " lo", R[k][1], st[k + "_ci"][0])
            ck.num(g, k + " hi", R[k][2], st[k + "_ci"][1])


def h4_c1(ck):
    S = json.loads((HW / "numbers_sheet.json").read_text())["c1_clean_nwp"]
    for h in (1, 2, 3):
        r, s = c1_row(h), S[str(h)]
        g = f"H4 online combination h{h}"
        ck.eq(g, "n", r["n"], s["n"])
        ck.eq(g, "dcrps_pct (2 dp)", round(r["dcrps_pct"], 2), s["dcrps_pct"])
        ck.eq(g, "interval (2 dp)", [round(r["lo"], 2), round(r["hi"], 2)], s["ci"])
        ck.eq(g, "mde (2 dp)", round(r["mde_pct"], 2), s["mde_pct"])
        ck.eq(g, "dm p (3 dp)", round(r["dm_p"], 3), s["dm_p"])


def h5_levels(ck, obs):
    L = json.loads((HW / "warning_levels.json").read_text())
    for n in LEARNERS:
        for h in (1, 2, 3):
            v = cal(HW, n, h, "pp")
            v = v[v["year"].isin(VAL_YEARS)]
            for c in THRESHOLDS:
                ck.eq("H5 p*", f"{n} h{h} c{int(c)}", choose_level(v["y"].to_numpy(), exceed_p(qmat(v), TAUS, c), c)[0],
                      float(L[f"{n}_h{h}"][str(int(c))]))
    to = pd.read_csv(HW / "tradeoff.csv")
    for h in (1, 2, 3):
        I = warn_inputs(h, obs)
        for c in THRESHOLDS:
            tag = int(c)
            o = I["y"] > c
            for lev in PSTAR_GRID:
                H, M, F = hmf(o, I["p"][tag] >= lev)
                r = to[(to["h"] == h) & (to["threshold"] == tag) & (np.abs(to["level"] - lev) < 1e-9)].iloc[0]
                ck.eq("H5 trade-off", f"h{h} c{tag} level {lev:.2f} H/M/F", [H, M, F],
                      [int(r["hits"]), int(r["misses"]), int(r["false_alarms"])])


def main():
    t0 = time.time()
    prio = low_priority()
    ck = Checks()
    obs = obs_ref()
    h0_implementations(ck)
    print("H0 done", round(time.time() - t0), "s", flush=True)
    h1_table_s1b(ck, obs)
    print("H1 done", round(time.time() - t0), "s", flush=True)
    h2_table_s4a(ck)
    print("H2 done", round(time.time() - t0), "s", flush=True)
    h3_joint(ck)
    h4_c1(ck)
    h5_levels(ck, obs)
    groups = sorted({i["group"].split(" ")[0] for i in ck.items})
    summary = {g: {"checks": sum(1 for i in ck.items if i["group"].split(" ")[0] == g),
                   "failed": sum(1 for i in ck.items if i["group"].split(" ")[0] == g and not i["ok"])}
               for g in groups}
    res = {"script": "src/revision2/mf_harness.py", "priority": prio, "tolerance": TOL, "n_checks": len(ck.items),
           "n_failed": ck.failed, "passed": ck.failed == 0, "summary": summary,
           "letter_counts": [i for i in ck.items if i["group"] == "H1 letter"],
           "printed_intervals": [i for i in ck.items if i["group"] == "H2 printed"],
           "failures": [i for i in ck.items if not i["ok"]], "seconds": round(time.time() - t0, 1),
           "checks": ck.items}
    f = write_part("harness", res)
    print(json.dumps({k: res[k] for k in ("n_checks", "n_failed", "passed", "summary", "letter_counts",
                                          "printed_intervals", "seconds")}, indent=1, default=str))
    print("written", f)
    return 0 if ck.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
