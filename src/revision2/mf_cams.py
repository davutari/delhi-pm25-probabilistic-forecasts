"""The CAMS fusion hybrid of supplementary section S2 (last paragraph) in the ordering.

The hybrid log_camsr_fp (LightGBM-log with the CAMS global PM2.5 forecast, its ratio to the last observed day and the
footprints) and its reference LightGBM-log were run for the second look with the IFS runs of the day before the issue
(results/sprint/cams_confirm, raw log-space quantiles). Their calibrated forecasts are rebuilt in memory with the
project's own function, analyse_confirm.cal_table (CQR + ACI with the step of the main run, offsets from the previous
year): no model is fitted, and the harness below first reproduces results/sprint/confirm/scores.csv, window b.

Then, on the days shared with table S4(a) (chain under IFS at issue and chain with ERA5 of the target day):
  hybrid against LightGBM-log with the same runs (the hybrid's own effect) and against the chain (hybrid plus the
  older runs), change of the mean CRPS in %, calendar-month cluster interval (2000 resamples, seed 0), largest gain
  compatible with it, 2.8 SD of the replicates, Diebold-Mariano with HLN at lag h + 6; and the direct test of the
  ordering, chain with ERA5 of the target day minus the hybrid, as mf_ordering.contrast. Best learner-side alternative
  under IFS by test CRPS with the hybrid included (post hoc).
Writes results/revision2/contrasts/parts/rev19_cams.json.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mf_core import ROOT, SRC, boot, crps_q, dm_p, low_priority, month_sets, pct_ci, write_part  # noqa: E402
from mf_ordering import C1, ERA5, LEARNER_SIDE, contrast, daily_crps  # noqa: E402

sys.path.insert(0, str(SRC / "sprint"))
from analyse_confirm import K, boot_rel, cal_table  # noqa: E402
from analyze_main import crps_from_quantiles, dm_test  # noqa: E402
from exp_main import TAUS  # noqa: E402

SPR = ROOT / "results" / "sprint"
WIN_B = ("2024-03-15", "2026-09-30")
HYB = "hybrid: CAMS fusion (IFS runs of the day before)"


def cams_cal(h, etas):
    out = {}
    for v in ("log", "log_camsr_fp"):
        raw = pd.read_parquet(SPR / "cams_confirm" / f"raw_{v}_h{h}.parquet")
        c = cal_table(raw, h, "nwp", etas, 2024)
        out[v] = c[(c["target"] >= pd.Timestamp(WIN_B[0])) & (c["target"] <= pd.Timestamp(WIN_B[1]))]
    m = out["log_camsr_fp"].merge(out["log"], on=["issue", "target", "y"], suffixes=("_a", "_b")).dropna(subset=["y"])
    return m.sort_values("issue").reset_index(drop=True)


def main():
    t0 = time.time()
    prio = low_priority()
    etas = json.loads((ROOT / "results" / "main" / "etas.json").read_text())
    stored = pd.read_csv(SPR / "confirm" / "scores.csv")
    out = {"script": "src/revision2/mf_cams.py", "priority": prio,
           "inputs": ["results/sprint/cams_confirm/raw_{log,log_camsr_fp}_h<h>.parquet", "results/main/etas.json",
                      "results/sprint/confirm/scores.csv (harness)", "inputs of mf_ordering.py"],
           "harness": [], "by_lead": {}}
    worst = 0.0
    for h in (1, 2, 3):
        m = cams_cal(h, etas)
        y = m["y"].to_numpy()
        qa = m[[f"q{k}_a" for k in range(K)]].to_numpy()
        qb = m[[f"q{k}_b" for k in range(K)]].to_numpy()
        ca, cb = crps_from_quantiles(y, qa, TAUS), crps_from_quantiles(y, qb, TAUS)
        s = stored[(stored["window"] == "b") & (stored["h"] == h)].iloc[0]
        mine = {"n": len(y), "crps_winner": ca.mean(), "crps_log": cb.mean(), "rel_change": ca.mean() / cb.mean() - 1,
                "dm_p": dm_test(ca, cb, h)[2]}
        mine["boot_lo"], mine["boot_hi"] = boot_rel(ca, cb)
        dev = {k: abs(float(mine[k]) - float(s[k])) for k in mine}
        worst = max(worst, max(dev.values()))
        out["harness"].append({"h": h, "mine": mine, "stored": {k: float(s[k]) for k in mine}, "abs_dev": dev})
        # ------------------------------------------------------------ days shared with table S4(a)
        ms, ys, cr = daily_crps(h)
        pos = m.set_index("issue").index.get_indexer(ms["issue"])
        keep = pos >= 0
        sub = ms[keep].reset_index(drop=True)
        assert np.allclose(m["y"].to_numpy()[pos[keep]], ys[keep])
        ch = {k: v[keep] for k, v in cr.items()}
        ch[HYB] = crps_q(ys[keep], qa[pos[keep]])
        ch["LightGBM-log, IFS runs of the day before"] = crps_q(ys[keep], qb[pos[keep]])
        assert np.allclose(ch[HYB], ca[pos[keep]]) and np.allclose(ch["LightGBM-log, IFS runs of the day before"],
                                                                   cb[pos[keep]])
        sets = month_sets(sub["target"])
        base = ch["chain"]
        L = {"n_cams_window_b": int(len(y)), "n_shared_with_table_s4a": int(keep.sum()),
             "n_table_s4a": int(len(ys)), "crps_means": {k: float(v.mean()) for k, v in ch.items()}}
        for ref_key, tag in (("chain", "vs_chain"), ("LightGBM-log, IFS runs of the day before", "vs_log_same_runs")):
            ref = ch[ref_key]
            d = ch[HYB] - ref
            rep = boot(lambda i: 100 * d[i].mean() / ref[i].mean(), sets)
            lo, hi, _ = pct_ci(rep, "direct")
            L[tag] = {"dcrps_pct": float(100 * d.mean() / ref.mean()), "ci": [lo, hi],
                      "largest_compatible_gain_pct": -lo, "mde_pct": float(2.8 * np.std(rep)), "dm_p": dm_p(d, h)[0]}
        side = list(LEARNER_SIDE) + [HYB]
        best = min(side, key=lambda k: float(ch[k].mean()))
        L["best_learner_side_with_cams"] = best
        L["direct_vs_cams_hybrid"] = contrast(ch[ERA5] - ch[HYB], ch[HYB], sets, h)
        L["direct_vs_best_with_cams"] = contrast(ch[ERA5] - ch[best], ch[best], sets, h)
        L["direct_vs_online_combination_same_days"] = contrast(ch[ERA5] - ch[C1], ch[C1], sets, h)
        out["by_lead"][h] = L
        print(f"h{h}: harness max dev {max(dev.values()):.2e}; shared days {keep.sum()} of {len(ys)}; "
              f"hybrid vs chain {L['vs_chain']['dcrps_pct']:.2f}% {np.round(L['vs_chain']['ci'], 2)}, vs log same runs "
              f"{L['vs_log_same_runs']['dcrps_pct']:.2f}% {np.round(L['vs_log_same_runs']['ci'], 2)}; best {best}; "
              f"ERA5 - hybrid {L['direct_vs_cams_hybrid']['rel_pct']:.2f}% "
              f"{np.round(L['direct_vs_cams_hybrid']['rel_pct_ci'], 2)} p {L['direct_vs_cams_hybrid']['dm_p_lag_h6']:.2g}",
              flush=True)
    out["harness_max_abs_dev"] = worst
    out["harness_passed"] = bool(worst < 1e-9)
    out["seconds"] = round(time.time() - t0, 1)
    f = write_part("rev19_cams", out)
    print("written", f, out["seconds"], "s; harness", out["harness_passed"])


if __name__ == "__main__":
    main()
