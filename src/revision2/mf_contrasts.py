"""Paired contrasts of table S4(a) and of the online combination (supplementary section S2), rebuilt with the code of
mf_core.py from the stored calibrated forecasts.

contrast_data(h)  common issue days of the chain under IFS (results/revision/hw, cal_log_h<h>_nwp_cqr_aci) and every
                  compared forecast: the chain with ERA5 of the target day (pp), the other learners under IFS and the
                  chain of each further setting directory (results/main, revision/cons, hw_era5d, la_era5d), as
                  warn_scores.contrasts merges them. Rows sorted by issue day.
contrast_rows(h)  for each compared forecast: change of the mean CRPS in % of the chain's with the month-cluster
                  interval, the MDE (2.8 resampled SD), the DM p (lag h + 6, HLN); changes of the Brier scores of
                  P(C > 120) and P(C > 250) in %, and CSI differences of the warnings, with intervals.
c1_data(h)        the online combination of the five learners under IFS (smoke/test_cal_c1_h<h>_nwp.parquet) merged
                  with the chain on the issue day, as numbers_sheet.py does.
"""
import json
from pathlib import Path

import numpy as np

from mf_core import (CHAIN, HW, LEARNERS, SETTINGS, TAUS, THRESHOLDS, boot, cal, crps_q, csi, dm_p, exceed_p,
                     in_test, month_sets, pct_ci, pstar, qmat)

import pandas as pd


def _taus(d):
    return np.array(json.loads((Path(d) / "meta.json").read_text())["taus"])


def contrast_data(h):
    base = cal(HW, CHAIN, h, "nwp")
    base = base[in_test(base["target"])]
    comps = {"meteorology: ERA5 of the target day": ("pp", HW, CHAIN)}
    for n in LEARNERS:
        if n != CHAIN and (HW / f"cal_{n}_h{h}_nwp_cqr_aci.parquet").exists():
            comps[f"learner: {n}"] = ("nwp", HW, n)
    for name, d in SETTINGS.items():
        comps[f"setting: {name}"] = ("nwp", d, CHAIN)
    m = base[["issue", "target", "y"]]
    tabs = {}
    for key, (mode, d, n) in comps.items():
        t = cal(d, n, h, mode)
        tabs[key] = t
        m = m.merge(t[["issue"]], on="issue")
    m = m.sort_values("issue").reset_index(drop=True)
    y = m["y"].to_numpy()
    cb = base.set_index("issue").loc[m["issue"]]
    fc = {"chain": (qmat(cb), TAUS, pstar(CHAIN, h))}
    for key, (mode, d, n) in comps.items():
        t = tabs[key].set_index("issue").loc[m["issue"]]
        assert np.allclose(t["y"].to_numpy(), y), key
        fc[key] = (qmat(t), _taus(d), pstar(n, h, d))
    fc["level: P >= 0.5"] = (qmat(cb), TAUS, {int(c): 0.5 for c in THRESHOLDS})
    return m, y, fc


def contrast_rows(h, sets=None):
    m, y, fc = contrast_data(h)
    tg = m["target"]
    sets = month_sets(tg) if sets is None else sets
    qc, tc, pst = fc["chain"]
    crps_c = crps_q(y, qc, tc)
    rows = []
    for key, (q, taus, ps) in fc.items():
        if key == "chain":
            continue
        r = {"h": h, "contrast": key, "n": len(y)}
        lvl = key.startswith("level")
        if not lvl:
            cr = crps_q(y, q, taus)
            d = cr - crps_c
            r["crps_chain"], r["crps_other"] = float(crps_c.mean()), float(cr.mean())
            r["dcrps_pct"] = 100 * d.mean() / crps_c.mean()
            rep = boot(lambda i: 100 * d[i].mean() / crps_c[i].mean(), sets)
            r["dcrps_lo"], r["dcrps_hi"], _ = pct_ci(rep, "direct")
            r["mde_crps_pct"] = 2.8 * np.std(rep)
            r["dm_p"] = dm_p(d, h)[0]
        for c in THRESHOLDS:
            tag, o = int(c), y > c
            pa, pb = exceed_p(q, taus, c), exceed_p(qc, tc, c)
            la, lb = (pa - o) ** 2, (pb - o) ** 2
            if not lvl:
                r[f"dbs_{tag}_pct"] = 100 * (la.mean() - lb.mean()) / lb.mean()
                r[f"dbs_{tag}_lo"], r[f"dbs_{tag}_hi"], _ = pct_ci(
                    boot(lambda i: 100 * (la[i].mean() - lb[i].mean()) / lb[i].mean(), sets))
            wa, wb = pa >= ps[tag], pb >= pst[tag]
            r[f"dcsi_{tag}"] = csi(o, wa) - csi(o, wb)
            r[f"dcsi_{tag}_lo"], r[f"dcsi_{tag}_hi"], _ = pct_ci(boot(lambda i: csi(o[i], wa[i]) - csi(o[i], wb[i]),
                                                                      sets))
        rows.append(r)
    return pd.DataFrame(rows)


def c1_data(h):
    a = pd.read_parquet(HW / "smoke" / f"test_cal_c1_h{h}_nwp.parquet")
    b = cal(HW, CHAIN, h, "nwp")
    b = b[in_test(b["target"])]
    m = b.merge(a, on="issue", suffixes=("", "_c1")).sort_values("issue").reset_index(drop=True)
    return m, qmat(m), qmat(m, "_c")


def c1_row(h):
    m, qb, qc1 = c1_data(h)
    y = m["y"].to_numpy()
    cb, cc = crps_q(y, qb), crps_q(y, qc1)
    dd = cc - cb
    rep = boot(lambda i: 100 * dd[i].mean() / cb[i].mean(), month_sets(m["target"]))
    lo, hi, _ = pct_ci(rep, "direct")
    return {"h": h, "n": len(y), "crps_chain": float(cb.mean()), "crps_c1": float(cc.mean()),
            "dcrps_pct": 100 * dd.mean() / cb.mean(), "lo": lo, "hi": hi, "mde_pct": 2.8 * np.std(rep),
            "dm_p": dm_p(dd, h)[0]}
