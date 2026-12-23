"""Warning levels, warning frequencies and the low winter severe-day probabilities.

1. Warning frequency of each warning of table S1(b) (days of table S1(b): IFS forecasts for targets 15 March 2024 to
   30 September 2026 with an observation on the issue day): warnings H + F, share of days warned (H + F)/n, frequency
   bias (H + F)/(H + M), with the levels p* of the chain per lead (warning_levels.json, chosen on 2021-2023 with ERA5)
   and the level of climatology; the chain over the grid of levels 0.05-0.85 for the curves of figure 7
   (POD, success ratio 1 - FAR, CSI, bias, share warned), written to rev39_tradeoff_grid.csv.
2. Winter severe-day probabilities by test winter (October-February, by target month; 2024-25 and 2025-26) and lead:
   mean forecast P(C > 250) against the observed frequency, their ratio and difference, the sum of the probabilities
   against the number of severe days; all 919 IFS test days per lead as in figure 6 and numbers_sheet.py; the
   difference with a calendar-month interval within each winter (5 blocks, coarse) and over both winters (10 blocks).
   The same forecasts with ERA5 of the target day (pp) on the same days, to separate the meteorology from the years.
3. Post hoc and descriptive: the level of the grid with the highest CSI under IFS on the test days (ties to the higher
   level, as for p*), its CSI and counts, beside p*; the CSI difference at these fixed levels with a month-cluster
   interval (optimistic, the level being chosen on the same days); the spread of the CSI-best level over the 2000
   month resamples; the CSI-best level under ERA5 on the same test days.
Writes results/revision2/contrasts/parts/rev39_levels.json and results/revision2/contrasts/rev39_tradeoff_grid.csv.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mf_core import (CHAIN, HW, OUT, PSTAR_GRID, TAUS, WINTER, boot, cal, choose_level, csi, exceed_p, hmf,  # noqa: E402
                     in_test, low_priority, month_sets, obs_ref, pct_ci, qmat, write_part)
from mf_warn import WNAMES, warn_inputs  # noqa: E402


def grid_rows(o, p, h, c, chosen):
    rows = []
    for lev in PSTAR_GRID:
        w = p >= lev
        H, M, F = hmf(o, w)
        rows.append({"h": h, "threshold": c, "level": float(lev), "chosen_pstar": bool(abs(lev - chosen) < 1e-9),
                     "hits": H, "misses": M, "false_alarms": F, "pod": H / (H + M) if H + M else np.nan,
                     "success_ratio": H / (H + F) if H + F else np.nan, "csi": H / (H + M + F) if H + M + F else np.nan,
                     "bias": (H + F) / (H + M) if H + M else np.nan, "share_warned": (H + F) / len(o)})
    return rows


def winter_label(t):
    t = pd.DatetimeIndex(t)
    return np.where(t.month >= 10, t.year, t.year - 1)


def main():
    t0 = time.time()
    prio = low_priority()
    obs = obs_ref()
    out = {"script": "src/revision2/mf_levels.py", "priority": prio,
           "inputs": ["results/revision/hw/cal_log_h<h>_<nwp|pp>_cqr_aci.parquet", "results/revision/hw/warning_levels.json",
                      "data/interim/daily_city.parquet (observations)"],
           "frequency": {}, "pstar": {}, "winter": {}, "csi_best": {}}
    grid = []
    for h in (1, 2, 3):
        I = warn_inputs(h, obs)
        y = I["y"]
        sets = month_sets(I["target"])
        pp = cal(HW, CHAIN, h, "pp").set_index("issue").loc[I["issue"]]
        assert np.allclose(pp["y"].to_numpy(), y)
        out["pstar"][h] = {"chain": I["pstar"], "climatology": I["pclim"]}
        for c in (120, 250):
            o = y > c
            W = I["warn"][c]
            fr = {"n": int(len(y)), "events": int(o.sum()), "base_rate": float(o.mean())}
            for k in WNAMES:
                H, M, F = hmf(o, W[k])
                fr[k] = {"H": H, "M": M, "F": F, "warnings": H + F, "share_warned": (H + F) / len(y),
                         "frequency_bias": (H + F) / (H + M)}
            out["frequency"][f"h{h}_c{c}"] = fr
            p = I["p"][c]
            grid += grid_rows(o, p, h, c, I["pstar"][c])
            # ---------------------------------------------------------------- post hoc CSI-best level
            best_lev, best_csi = choose_level(y, p, c)
            ps = I["pstar"][c]
            wb, wp = p >= best_lev, p >= ps
            lo, hi, nn = pct_ci(boot(lambda i: csi(o[i], wb[i]) - csi(o[i], wp[i]), sets))
            levs = boot(lambda i: choose_level(y[i], p[i], c)[0], sets)
            ppp = exceed_p(qmat(pp), TAUS, c)
            best_pp = choose_level(y, ppp, c)
            Hb, Mb, Fb = hmf(o, wb)
            Hp, Mp, Fp = hmf(o, wp)
            out["csi_best"][f"h{h}_c{c}"] = {
                "pstar": ps, "csi_at_pstar": csi(o, wp), "counts_at_pstar": [Hp, Mp, Fp],
                "csi_best_level_ifs": best_lev, "csi_at_best_ifs": best_csi, "counts_at_best": [Hb, Mb, Fb],
                "csi_gain_fixed_levels": best_csi - csi(o, wp), "csi_gain_ci_fixed_levels": [lo, hi],
                "csi_gain_ci_dropped": nn,
                "best_level_over_resamples": {"median": float(np.median(levs)),
                                              "p2.5": float(np.percentile(levs, 2.5)),
                                              "p97.5": float(np.percentile(levs, 97.5)),
                                              "share_below_pstar": float(np.mean(levs < ps - 1e-9)),
                                              "share_equal_pstar": float(np.mean(np.abs(levs - ps) < 1e-9)),
                                              "share_above_pstar": float(np.mean(levs > ps + 1e-9))},
                "csi_best_level_era5_same_days": best_pp[0], "csi_at_best_era5": best_pp[1],
                "csi_era5_at_pstar": csi(o, ppp >= ps)}
        # ---------------------------------------------------------------- winter probabilities, all 919 days
        t = cal(HW, CHAIN, h, "nwp")
        t = t[in_test(t["target"])].sort_values("issue").reset_index(drop=True)
        tp = cal(HW, CHAIN, h, "pp").set_index("issue").loc[t["issue"]]
        yy = t["y"].to_numpy()
        p_n, p_p = exceed_p(qmat(t), TAUS, 250.0), exceed_p(qmat(tp), TAUS, 250.0)
        ob = (yy > 250).astype(float)
        tg = pd.DatetimeIndex(t["target"])
        wm = tg.month.isin(WINTER)
        wl = winter_label(tg)
        sets_all = month_sets(t["target"])
        res = {}
        for name, sel in (("2024-25", wm & (wl == 2024)), ("2025-26", wm & (wl == 2025)), ("both", wm)):
            idx = np.flatnonzero(sel)
            sub_sets = month_sets(tg[idx])
            r = {"n": int(len(idx)), "severe_days": int(ob[idx].sum()), "freq": float(ob[idx].mean())}
            for tag, pr in (("ifs", p_n), ("era5", p_p)):
                d = pr[idx] - ob[idx]
                lo, hi, nn = pct_ci(boot(lambda i, d=d: d[i].mean(), sub_sets))
                r[tag] = {"mean_p": float(pr[idx].mean()), "sum_p": float(pr[idx].sum()),
                          "ratio_p_freq": float(pr[idx].mean() / ob[idx].mean()),
                          "diff_p_minus_freq": float(d.mean()), "diff_ci": [lo, hi], "blocks": len({(x.year, x.month)
                                                                                                    for x in tg[idx]})}
            res[name] = r
        # the pooled interval exactly as numbers_sheet.py computes it (winter mask inside every all-month resample)
        lo, hi, _ = pct_ci(boot(lambda i: p_n[i][wm[i]].mean() - ob[i][wm[i]].mean(), sets_all))
        res["both"]["ifs"]["diff_ci_numbers_sheet_way"] = [lo, hi]
        res["n_all_days"] = int(len(yy))
        out["winter"][h] = res
        print(f"h{h}: winter IFS mean p {res['both']['ifs']['mean_p']:.3f} vs freq {res['both']['freq']:.3f}; "
              f"24-25 {res['2024-25']['ifs']['mean_p']:.3f}/{res['2024-25']['freq']:.3f}, "
              f"25-26 {res['2025-26']['ifs']['mean_p']:.3f}/{res['2025-26']['freq']:.3f}; ERA5 "
              f"{res['both']['era5']['mean_p']:.3f}", flush=True)
        for c in (120, 250):
            b = out["csi_best"][f"h{h}_c{c}"]
            print(f"   c{c}: p* {b['pstar']} CSI {b['csi_at_pstar']:.3f} | best IFS {b['csi_best_level_ifs']} CSI "
                  f"{b['csi_at_best_ifs']:.3f} {b['counts_at_best']} | best ERA5 {b['csi_best_level_era5_same_days']} "
                  f"| gain {b['csi_gain_fixed_levels']:.3f} {np.round(b['csi_gain_ci_fixed_levels'], 3)}", flush=True)
    g = pd.DataFrame(grid)
    g.to_csv(OUT / "rev39_tradeoff_grid.csv", index=False)
    out["grid_csv"] = "results/revision2/contrasts/rev39_tradeoff_grid.csv"
    out["grid"] = g.round(4).to_dict("records")
    r = g[(g["h"] == 3) & (g["threshold"] == 250) & (np.abs(g["level"] - 0.2) < 1e-9)].iloc[0]
    out["check_level_0_2_h3_250"] = {"hits": int(r["hits"]), "false_alarms": int(r["false_alarms"]),
                                     "misses": int(r["misses"]), "csi": float(r["csi"])}
    out["seconds"] = round(time.time() - t0, 1)
    f = write_part("rev39_levels", out)
    print("written", f, out["seconds"], "s")


if __name__ == "__main__":
    main()
