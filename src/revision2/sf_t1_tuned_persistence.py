"""Post hoc reference: persistence tuned like the chain.

Two references, each with one free parameter chosen on the validation years 2021-2023 by the rule of the chain's
warning level (analyze_main.choose_pstar: the value that maximises the CSI, ties to the value that warns less):
  tuned persistence    warn for D+h when the observed mean of day D exceeds c'; c' on the grid 50, 55, ..., 400 ug m-3,
                       separately for c = 120 and 250 and for each lead h. c' = c is the untuned persistence of the letter.
  dressed persistence  the reference of table 1 (references.reference_quantiles: the issue-day mean times exp of the
  at its own level     quantiles of the past log ratios at the same lead, target day of year within 30 days, ratios of
                       issue days from 2018 whose target precedes the first scored year); warn when its exceedance
                       probability (analyze_main.exceed_prob) reaches p, p on the grid 0.05, ..., 0.85 of the chain.
Validation sample: the target days of 2021-2023 of the chain's perfect-prognosis table with an observation on the issue
day; the dressed quantiles there come from reference_quantiles on these targets (ratios of 2018-2020), and a per-year
variant (ratios before each validation year) is reported as a sensitivity of the chosen p.
Test: the IFS test days with an issue-day observation (warn_scores.py), the stored dressed quantiles of
results/revision/hw/ref_quantiles_h<h>_test_nwp.parquet; counts, POD, FAR, CSI with calendar-month intervals and the
CSI of the chain minus that of each reference with its interval (resample.py, 2000 resamples, seed 0).
Writes results/revision2/details/parts/t1_tuned_persistence.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sf_lib  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from references import reference_quantiles  # noqa: E402
from sf_lib import (HW, TAUS, THR, VAL_YEARS, allobs, cal, choose_pstar, csi, dcsi_ci, exceed_prob, pstar,  # noqa: E402
                    qmat, test_days, warn_summary, write_part)

CGRID = np.arange(50, 401, 5).astype(float)


def choose_threshold(y, pers, c):
    """c' maximising the validation CSI of 'warn when the issue-day mean exceeds c''; ties to the higher c'."""
    best, table = None, []
    for cp in CGRID:
        v = csi(y > c, pers > cp)
        v = -1.0 if not np.isfinite(v) else v
        table.append((float(cp), float(v)))
        if best is None or v >= best[1]:
            best = (float(cp), v)
    ties = [cp for cp, v in table if abs(v - best[1]) < 1e-12]
    return best[0], best[1], ties


def csi_at(y, p, c, lev):
    return csi(y > c, p >= lev)


def main():
    ao = allobs()
    out = {"grid_threshold": [float(CGRID[0]), float(CGRID[-1]), 5.0], "label": "post hoc reference; "
           "parameters chosen on 2021-2023 only, test scored once"}
    for h in (1, 2, 3):
        # ---------------------------------------------------------------- validation years
        v = cal("log", h, "pp")
        v = v[v["year"].isin(VAL_YEARS)].sort_values("issue")
        pv = ao.reindex(v["issue"]).to_numpy()
        ok = np.isfinite(pv)
        v, pv = v[ok].reset_index(drop=True), pv[ok]
        yv = v["y"].to_numpy()
        pers_v, qd_v, _ = reference_quantiles(v["target"], h, ao, TAUS)
        assert np.allclose(pers_v, pv)
        qd_v = np.sort(qd_v, axis=1)
        # per-year variant of the dressed reference (ratios before each validation year)
        qd_vy = np.vstack([np.sort(reference_quantiles(v["target"][v["year"] == Y], h, ao, TAUS)[1], axis=1)
                           for Y in VAL_YEARS])
        order_vy = np.concatenate([np.flatnonzero(v["year"].to_numpy() == Y) for Y in VAL_YEARS])
        qd_vy_al = np.empty_like(qd_vy)
        qd_vy_al[order_vy] = qd_vy
        # ---------------------------------------------------------------- test, IFS days with an issue-day obs
        t, pers = test_days("log", h, ao)
        y, q, tg = t["y"].to_numpy(), qmat(t), t["target"]
        ref = pd.read_parquet(HW / f"ref_quantiles_h{h}_test_nwp.parquet").set_index("target").loc[tg]
        assert np.allclose(ref["y"].to_numpy(), y)
        qd = np.sort(ref[[f"dp{k}" for k in range(len(TAUS))]].to_numpy(), axis=1)
        for c in THR:
            key = f"h{h}_{c}"
            cp, cv, ties = choose_threshold(yv, pv, c)
            pdv = exceed_prob(qd_v, TAUS, c)
            lev = choose_pstar(yv, pdv, c)
            lev_y = choose_pstar(yv, exceed_prob(qd_vy_al, TAUS, c), c)
            qv = qmat(v)
            val = {"n": int(len(yv)), "events": int((yv > c).sum()),
                   "tuned_threshold": cp, "tuned_threshold_csi": cv, "threshold_ties": ties,
                   "plain_persistence_csi": csi(yv > c, pv > c),
                   "dressed_level": lev, "dressed_level_csi": csi_at(yv, pdv, c, lev),
                   "dressed_level_per_year_variant": lev_y,
                   "chain_level": pstar("log", h, c),
                   "chain_csi": csi(yv > c, exceed_prob(qv, TAUS, c) >= pstar("log", h, c))}
            o = y > c
            pc = exceed_prob(q, TAUS, c)
            pdt = exceed_prob(qd, TAUS, c)
            w = {"chain": pc >= pstar("log", h, c), "persistence": pers > c, "tuned_persistence": pers > cp,
                 "dressed_persistence_tuned": pdt >= lev}
            test = {k: warn_summary(o, wk, tg) for k, wk in w.items()}
            for k in ("persistence", "tuned_persistence", "dressed_persistence_tuned"):
                test[k].update(dcsi_ci(o, w["chain"], w[k], tg))  # chain minus reference
            if lev_y != lev:
                wy = pdt >= lev_y
                test["dressed_persistence_per_year_level"] = dict(warn_summary(o, wy, tg), level=lev_y,
                                                                  **dcsi_ci(o, w["chain"], wy, tg))
            out[key] = {"validation_2021_2023": val, "test_ifs": test}
            print(key, "c'", cp, "p", lev, "| test CSI chain %.3f pers %.3f tuned %.3f dressed %.3f" % tuple(
                test[k]["csi"] for k in ("chain", "persistence", "tuned_persistence", "dressed_persistence_tuned")),
                flush=True)
    write_part("t1_tuned_persistence", out, "sf_t1_tuned_persistence.py")


if __name__ == "__main__":
    main()
