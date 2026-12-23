"""Warning scores of table S1(b) and the run event of table S5 / section 3.2, rebuilt with mf_core.py.

warn_inputs(h)        days of table S1(b) at lead h (IFS, 15 March 2024 to 30 September 2026, observation on the issue
                      day), the chain's exceedance probabilities and warnings P >= p* (warning_levels.json), persistence
                      (issue-day mean > c) and climatology (probability of 2018-2023 within 15 days of the day of year
                      >= the level chosen on 2021-2023 with the CSI rule), as warn_scores.warn_scores builds them.
warn_stats(I, c, sets) point values and percentile intervals over the given index sets of POD, FAR and CSI of the three
                      warnings, the CSI differences chain minus reference, and the Brier skill score of the chain
                      against climatology; NaN replicates (zero denominators) are dropped and counted.
joint_inputs(mode)    issue days of the three-day run event, from episodes/daily_log_cqr_aci.parquet (exp_episodes.py).
joint_stats(s, sets)  P3/observed frequency of independence and of the Gaussian copula, change of the Brier score of
                      the event and of the variogram score, copula against independence, with intervals
                      (extra_checks.joint).
"""
import numpy as np
import pandas as pd

from mf_core import (CHAIN, HW, TAUS, THRESHOLDS, VAL_YEARS, boot, cal, choose_level, clim_p, csi, exceed_p, far,
                     hmf, obs_ref, pct_ci, pod, pstar, qmat, warn_rows)

WNAMES = ("chain", "persistence", "climatology")


def warn_inputs(h, obs=None):
    obs = obs_ref() if obs is None else obs
    rows = warn_rows(h, obs=obs)
    y, q, tg = rows["y"].to_numpy(), qmat(rows), rows["target"]
    val = cal(HW, CHAIN, h, "pp")
    val = val[val["year"].isin(VAL_YEARS)]
    I = {"h": h, "rows": rows, "y": y, "target": tg, "issue": rows["issue"], "pstar": pstar(CHAIN, h), "pclim": {},
         "p": {}, "pc": {}, "warn": {}}
    for c in THRESHOLDS:
        tag = int(c)
        I["pclim"][tag] = choose_level(val["y"].to_numpy(), clim_p(val["target"], obs, c), c)[0]
        p, pc = exceed_p(q, TAUS, c), clim_p(tg, obs, c)
        I["p"][tag], I["pc"][tag] = p, pc
        I["warn"][tag] = {"chain": p >= I["pstar"][tag], "persistence": rows["pers"].to_numpy() > c,
                          "climatology": pc >= I["pclim"][tag]}
    return I


def warn_stats(I, c, sets):
    tag = int(c)
    o = I["y"] > c
    W = I["warn"][tag]
    p, pc = I["p"][tag], I["pc"][tag]
    bs, bsc = (p - o) ** 2, (pc - o) ** 2
    out = {}
    for k in WNAMES:
        w = W[k]
        H, M, F = hmf(o, w)
        r = {"n": int(len(o)), "events": int(o.sum()), "H": H, "M": M, "F": F, "warnings": H + F,
             "share_warned": (H + F) / len(o)}
        for name, fn in (("pod", pod), ("far", far), ("csi", csi)):
            lo, hi, nn = pct_ci(boot(lambda i, w=w, fn=fn: fn(o[i], w[i]), sets))
            r[name] = [fn(o, w), lo, hi]
            r[f"{name}_dropped"] = nn
        if k == "chain":
            lo, hi, nn = pct_ci(boot(lambda i: 1 - bs[i].mean() / bsc[i].mean(), sets))
            r["bss"] = [1 - bs.mean() / bsc.mean(), lo, hi]
            r["bss_dropped"] = nn
        else:
            wc = W["chain"]
            lo, hi, nn = pct_ci(boot(lambda i, w=w: csi(o[i], wc[i]) - csi(o[i], w[i]), sets))
            r["d_csi"] = [csi(o, wc) - csi(o, w), lo, hi]
            r["d_csi_dropped"] = nn
        out[k] = r
    return out


def degenerate_counts(I, c, sets):
    """Resamples without an event day, without a warning, and without either, for each warning."""
    o = I["y"] > int(c)
    res = {"no_event": int(sum(1 for i in sets if not o[i].any()))}
    for k in WNAMES:
        w = I["warn"][int(c)][k]
        res[f"no_warning_{k}"] = int(sum(1 for i in sets if not w[i].any()))
        res[f"no_event_no_warning_{k}"] = int(sum(1 for i in sets if not (o[i].any() or w[i].any())))
    return res


def joint_inputs(mode="nwp"):
    t = pd.read_parquet(HW / "episodes" / "daily_log_cqr_aci.parquet")
    return t[t["mode"] == mode].sort_values("issue").reset_index(drop=True)


def joint_stats(s, sets):
    o = s["o_all3_250.0"].to_numpy(float)
    pi, pg = s["p_ind_all3_250.0"].to_numpy(), s["p_gauss_all3_250.0"].to_numpy()
    vi, vg = s["vs_ind"].to_numpy(), s["vs_gauss"].to_numpy()
    bi, bg = (pi - o) ** 2, (pg - o) ** 2
    out = {"n": int(len(o)), "events": int(o.sum()), "freq": float(o.mean()), "p_ind": float(pi.mean()),
           "p_gauss": float(pg.mean())}

    def ratio(a):
        return lambda i: a[i].mean() / o[i].mean() if o[i].sum() > 0 else np.nan
    for k, a in (("ind", pi), ("gauss", pg)):
        lo, hi, nn = pct_ci(boot(ratio(a), sets))
        out[f"ratio_{k}"] = [float(a.mean() / o.mean()), lo, hi]
        out[f"ratio_{k}_dropped"] = nn
    lo, hi, nn = pct_ci(boot(lambda i: bg[i].mean() / bi[i].mean() - 1, sets))
    out["brier_change"] = [float(bg.mean() / bi.mean() - 1), lo, hi]
    out["brier_change_dropped"] = nn
    lo, hi, nn = pct_ci(boot(lambda i: vg[i].mean() / vi[i].mean() - 1, sets))
    out["vs_change"] = [float(vg.mean() / vi.mean() - 1), lo, hi]
    out["vs_change_dropped"] = nn
    out["no_event_resamples"] = int(sum(1 for i in sets if o[i].sum() == 0))
    return out
