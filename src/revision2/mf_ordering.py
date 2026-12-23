"""Ordering of the meteorology against the learners, on the IFS test days of table S4(a).

Days: the issue days, targets 15 March 2024 to 30 September 2026, on which the chain under IFS and every forecast of
table S4(a) exist (919 per lead; no issue-day observation needed), sorted by issue day. CRPS of every forecast by
equation (3) on its 19 calibrated quantiles (CQR + ACI).

(a) Descriptive. For each alternative of table S4(a) with a CRPS (meteorology, settings, learners, the box-model
    transform) and for the online combination of the five learners (the hybrid that passed the screen, supplementary
    section S2), the change of the mean CRPS against the chain in % of the chain's, 100 mean(d)/mean(CRPS_chain),
    d = CRPS_alt - CRPS_chain, with its 95 % calendar-month cluster interval (2000 resamples, seed 0); the largest
    gain compatible with the interval is minus its lower bound (negative: the alternative is worse even at the bound).
(b) Direct test of the ordering. d_t = CRPS_t(chain with ERA5 of the target day) - CRPS_t(best alternative under
    IFS), the best alternative being the learner-side forecast (VentBox-CQR, QRF, CNN-BiLSTM-Att, TiDE, online
    combination) with the lowest mean test CRPS at that lead: chosen on the test data, post hoc. Mean of d in ug m-3
    and in % of the alternative's mean CRPS, month-cluster intervals, Diebold-Mariano test with Bartlett variance at lag
    h + 6 and the HLN correction (dm_robust.py), with the automatic lag of Andrews, lag 30 and the month-bootstrap p as
    checks. The same contrast against the chain under IFS (the meteorology row of table S4(a)) and against every
    learner-side alternative. As a check, the same contrast against the best of all IFS-driven rows of table S4(a),
    the three meteorology settings included, two of which use ERA5 of the issue day, not available at issue.
Writes results/revision2/contrasts/parts/rev19_ordering.json.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from mf_contrasts import c1_data, contrast_data  # noqa: E402
from mf_core import (andrews_lags, boot, crps_q, dm_p, low_priority, month_sets, pct_ci, rnd,  # noqa: E402
                     write_part)

ERA5 = "meteorology: ERA5 of the target day"
C1 = "hybrid: online combination"
TABLE_S4_ROWS = (  # key, label, family
    (ERA5, "ERA5 of the target day", "meteorology"),
    ("setting: hw_era5d", "ERA5 of the issue day, IFS later", "meteorology setting"),
    ("setting: la_era5d", "ERA5 of the issue day, runs disseminated after issue", "meteorology setting"),
    ("setting: cons", "runs up to 18 UTC of the day before", "meteorology setting"),
    ("learner: vbox", "VentBox-CQR", "transform"),
    ("learner: qrf", "QRF", "learner"),
    ("learner: cnnbilstm", "CNN-BiLSTM-Att", "learner"),
    ("learner: tide", "TiDE", "learner"),
    (C1, "online combination of the five learners (supplementary section S2)", "hybrid"))
LEARNER_SIDE = ("learner: vbox", "learner: qrf", "learner: cnnbilstm", "learner: tide", C1)


def daily_crps(h):
    m, y, fc = contrast_data(h)
    cr = {k: crps_q(y, q, taus) for k, (q, taus, _) in fc.items() if not k.startswith("level")}
    mc, qb, qc1 = c1_data(h)
    pos = mc.set_index("issue").index.get_indexer(m["issue"])
    assert (pos >= 0).all() and len(mc) == len(m), "online combination days differ from the table S4(a) days"
    assert np.allclose(crps_q(mc["y"].to_numpy(), qb)[pos], cr["chain"])
    cr[C1] = crps_q(y, qc1[pos])
    return m, y, cr


def contrast(d, ref, sets, h):
    rep_abs = boot(lambda i: d[i].mean(), sets)
    rep_rel = boot(lambda i: 100 * d[i].mean() / ref[i].mean(), sets)
    lo_a, hi_a, _ = pct_ci(rep_abs, "direct")
    lo_r, hi_r, _ = pct_ci(rep_rel, "direct")
    L, r1 = andrews_lags(d)
    return {"mean_d": float(d.mean()), "mean_d_ci": [lo_a, hi_a], "rel_pct": float(100 * d.mean() / ref.mean()),
            "rel_pct_ci": [lo_r, hi_r], "mde_rel_pct": float(2.8 * np.std(rep_rel)),
            "dm_p_lag_h6": dm_p(d, h)[0], "dm_stat_lag_h6": dm_p(d, h)[1], "lag_auto": L, "lag1_autocorr": r1,
            "dm_p_lag_auto": dm_p(d, h, L)[0], "dm_p_lag30": dm_p(d, h, 30)[0],
            "p_month_bootstrap": float(min(1.0, 2 * min(np.mean(rep_abs <= 0), np.mean(rep_abs >= 0))))}


def main():
    t0 = time.time()
    prio = low_priority()
    out = {"script": "src/revision2/mf_ordering.py", "priority": prio,
           "inputs": ["results/revision/hw/cal_<learner>_h<h>_<nwp|pp>_cqr_aci.parquet",
                      "results/revision/{cons,hw_era5d,la_era5d}/cal_log_h<h>_nwp_cqr_aci.parquet",
                      "results/main/cal_log_h<h>_nwp_cqr_aci.parquet (common days only)",
                      "results/revision/hw/smoke/test_cal_c1_h<h>_nwp.parquet"],
           "a_compatible_gains": {}, "b_direct": {}}
    for h in (1, 2, 3):
        m, y, cr = daily_crps(h)
        sets = month_sets(m["target"])
        base = cr["chain"]
        rows = []
        for key, label, fam in TABLE_S4_ROWS:
            d = cr[key] - base
            rep = boot(lambda i: 100 * d[i].mean() / base[i].mean(), sets)
            lo, hi, _ = pct_ci(rep, "direct")
            rows.append({"key": key, "label": label, "family": fam, "n": int(len(y)),
                         "crps_chain": float(base.mean()), "crps_alt": float(cr[key].mean()),
                         "dcrps_pct": float(100 * d.mean() / base.mean()), "ci": [lo, hi],
                         "largest_compatible_gain_pct": -lo, "mde_pct": float(2.8 * np.std(rep)),
                         "dm_p": dm_p(d, h)[0]})
        fam_max = {}
        for fam in ("meteorology setting", "transform", "learner", "hybrid"):
            r = max((x for x in rows if x["family"] == fam), key=lambda x: x["largest_compatible_gain_pct"])
            fam_max[fam] = {"label": r["label"], "largest_compatible_gain_pct": r["largest_compatible_gain_pct"]}
        side = [x for x in rows if x["key"] in LEARNER_SIDE]
        r = max(side, key=lambda x: x["largest_compatible_gain_pct"])
        fam_max["all learner-side alternatives"] = {"label": r["label"],
                                                    "largest_compatible_gain_pct": r["largest_compatible_gain_pct"]}
        out["a_compatible_gains"][h] = {"n": int(len(y)), "rows": rows, "family_max": fam_max}
        # ---------------------------------------------------------------- (b)
        means = {k: float(cr[k].mean()) for k in LEARNER_SIDE}
        best = min(LEARNER_SIDE, key=means.get)
        era = cr[ERA5]
        b = {"n": int(len(y)), "crps_means": {k: float(v.mean()) for k, v in cr.items()},
             "best_alternative": best, "best_alternative_label": dict((k, lab) for k, lab, _ in TABLE_S4_ROWS)[best],
             "best_alternative_beats_chain": bool(means[best] < base.mean()),
             "vs_best": contrast(era - cr[best], cr[best], sets, h),
             "vs_chain_reference": contrast(era - base, base, sets, h),
             "vs_each_alternative": {k: contrast(era - cr[k], cr[k], sets, h) for k in LEARNER_SIDE}}
        b["max_p_over_alternatives_lag_h6"] = max(v["dm_p_lag_h6"] for v in b["vs_each_alternative"].values())
        ifs_rows = [k for k, _, _ in TABLE_S4_ROWS if k != ERA5]
        best_any = min(ifs_rows, key=lambda k: float(cr[k].mean()))
        b["best_any_ifs_row"] = best_any
        b["best_any_ifs_row_label"] = dict((k, lab) for k, lab, _ in TABLE_S4_ROWS)[best_any]
        b["best_any_ifs_row_available_at_issue"] = best_any not in ("setting: hw_era5d", "setting: la_era5d")
        b["vs_best_any_ifs_row"] = contrast(era - cr[best_any], cr[best_any], sets, h)
        out["b_direct"][h] = b
        print(f"h{h}: best alternative {best} CRPS {means[best]:.3f}; ERA5 chain {era.mean():.3f}; "
              f"d {b['vs_best']['mean_d']:.3f} {np.round(b['vs_best']['mean_d_ci'], 3)} "
              f"rel {b['vs_best']['rel_pct']:.2f}% {np.round(b['vs_best']['rel_pct_ci'], 2)} "
              f"p {b['vs_best']['dm_p_lag_h6']:.2g}", flush=True)
        for x in rows:
            print(f"   {x['label'][:40]:40s} {x['dcrps_pct']:7.2f} [{x['ci'][0]:6.2f}, {x['ci'][1]:6.2f}] "
                  f"gain<= {x['largest_compatible_gain_pct']:6.2f}  MDE {x['mde_pct']:.2f}", flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    f = write_part("rev19_ordering", out)
    print("written", f, out["seconds"], "s")


if __name__ == "__main__":
    main()
