"""Validity of the resampled intervals of the severe-day and run-event statistics.

Days: those of table S1(b) at each lead (IFS forecasts for targets 15 March 2024 to 30 September 2026 with an
observation on the issue day, 917, 916 and 916 days), and the 912 issue days of the three-day run event
(episodes/daily_log_cqr_aci.parquet, mode nwp). Severe: city mean above 250 ug m-3.

(a) Calendar-month blocks of the test set and how many of them hold a severe day, a very poor day, a warning, and a
    three-day run event (all three target days above 250; blocks are issue-day months, as its intervals use them).
(b) Resamples without an event or a warning: counted under each scheme for each statistic; scores with a
    zero denominator are NaN and dropped before the percentiles.
(c) Intervals of POD, FAR and CSI of the chain, persistence and climatology, of the CSI differences, of the Brier skill
    score of the chain (all c = 250) and of the run-event statistics (P3/observed of independence and of the copula,
    Brier and variogram change) under three resampling schemes, 2000 resamples, seed 0, percentile intervals:
      month       calendar-month cluster bootstrap of the letter (resample.py), reproduced;
      season      month blocks drawn within October-February and within March-September apart (WINTER of
                  analyze_main);
      episode     episodes and non-episode month blocks drawn apart (mf_core.episode_sets). An episode is a maximal
                  run of consecutive event days (severe days for the daily statistics, issue days of a three-day run
                  for the run event) widened by a buffer of 3 days on each side; windows that overlap or touch are
                  merged; the days outside every window form calendar-month blocks. Buffers of 0 and 7 days are given
                  as a sensitivity check.
Writes results/revision2/contrasts/parts/rev20_intervals.json.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mf_core import WINTER, episode_sets, low_priority, month_sets, obs_ref, season_sets, write_part  # noqa: E402
from mf_warn import WNAMES, degenerate_counts, joint_inputs, joint_stats, warn_inputs, warn_stats  # noqa: E402

BUFFERS = (3, 0, 7)  # primary first


def month_table(labels, flags):
    m = pd.DatetimeIndex(labels).to_period("M")
    df = pd.DataFrame({"m": m.astype(str), **flags})
    g = df.groupby("m", sort=False).sum()
    return g


def schemes_for(labels, events):
    out, info = {"month": (month_sets(labels), {})}, {}
    s, inf = season_sets(labels)
    out["season"] = (s, inf)
    for b in BUFFERS:
        s, inf = episode_sets(labels, events, b)
        out[f"episode_b{b}"] = (s, inf)
    return out


def flags_excl(v, null):
    lo, hi = v[1], v[2]
    return bool(lo > null or hi < null)


def main():
    t0 = time.time()
    prio = low_priority()
    obs = obs_ref()
    out = {"script": "src/revision2/mf_intervals.py", "priority": prio,
           "inputs": ["results/revision/hw/cal_log_h<h>_nwp_cqr_aci.parquet", "results/revision/hw/warning_levels.json",
                      "results/revision/hw/cal_log_h<h>_pp_cqr_aci.parquet (validation years, climatology level)",
                      "data/interim/daily_city.parquet (observations)",
                      "results/revision/hw/episodes/daily_log_cqr_aci.parquet"],
           "a_blocks": {}, "b_degenerate": {}, "c_severe": {}, "c_run_event": {}, "episode_definitions": {}}
    for h in (1, 2, 3):
        I = warn_inputs(h, obs)
        tg, y = I["target"], I["y"]
        sev, vp = y > 250, y > 120
        W = I["warn"]
        flags = {"days": np.ones(len(y), int), "severe": sev.astype(int), "very_poor": vp.astype(int),
                 "chain_warn_250": W[250]["chain"].astype(int), "pers_warn_250": W[250]["persistence"].astype(int),
                 "clim_warn_250": W[250]["climatology"].astype(int)}
        g = month_table(tg, flags)
        is_w = np.array([pd.Period(k).month in WINTER for k in g.index])
        out["a_blocks"][h] = {
            "n_days": int(len(y)), "months": int(len(g)), "winter_months": int(is_w.sum()),
            "months_with_severe": int((g["severe"] > 0).sum()), "months_with_very_poor": int((g["very_poor"] > 0).sum()),
            "months_with_chain_warning_250": int((g["chain_warn_250"] > 0).sum()),
            "months_with_persistence_warning_250": int((g["pers_warn_250"] > 0).sum()),
            "months_with_climatology_warning_250": int((g["clim_warn_250"] > 0).sum()),
            "months_with_severe_or_chain_warning": int(((g["severe"] + g["chain_warn_250"]) > 0).sum()),
            "severe_days_by_month": {k: int(v) for k, v in g["severe"].items() if v > 0},
            "chain_warnings_250_by_month": {k: int(v) for k, v in g["chain_warn_250"].items() if v > 0}}
        sch = schemes_for(tg, sev)
        res, deg, defs = {}, {}, {}
        for name, (sets, inf) in sch.items():
            S = warn_stats(I, 250, sets)
            res[name] = S
            deg[name] = degenerate_counts(I, 250, sets)
            if inf:
                defs[name] = inf
        out["c_severe"][h] = res
        out["b_degenerate"][h] = deg
        out["episode_definitions"][f"severe_h{h}"] = defs
        print(f"h{h} done {time.time() - t0:.0f} s; months {len(g)}, with severe {(g['severe'] > 0).sum()}; "
              f"episodes b3 {defs['episode_b3']['episodes']} of {defs['episode_b3']['runs']} runs", flush=True)
        for k in WNAMES:
            print("   ", k, {n: [round(res[n][k]["csi"][1], 3), round(res[n][k]["csi"][2], 3)] for n in res}, flush=True)
    # ------------------------------------------------------------------------------------------ run event
    s = joint_inputs("nwp")
    lab = s["issue"]
    ev = s["o_all3_250.0"].to_numpy() > 0
    gi = month_table(lab, {"days": np.ones(len(s), int), "run_event": ev.astype(int)})
    out["a_blocks"]["run_event"] = {
        "n_issue_days": int(len(s)), "issue_months": int(len(gi)),
        "months_with_run_event": int((gi["run_event"] > 0).sum()),
        "run_events_by_month": {k: int(v) for k, v in gi["run_event"].items() if v > 0},
        "note": "joint event of leads 1-3 per issue day; one count for all leads"}
    # target months of the event days of the runs, for comparison with the daily blocks
    tdays = sorted({d + pd.Timedelta(days=k) for d in pd.DatetimeIndex(lab[ev]) for k in (1, 2, 3)})
    out["a_blocks"]["run_event"]["target_months_of_run_days"] = sorted({str(pd.Period(d, "M")) for d in tdays})
    sch = schemes_for(lab, ev)
    rr, defs = {}, {}
    for name, (sets, inf) in sch.items():
        rr[name] = joint_stats(s, sets)
        if inf:
            defs[name] = inf
    out["c_run_event"] = rr
    out["episode_definitions"]["run_event"] = defs
    # ------------------------------------------------------------------------------------------ verdicts
    ver = {}
    for h in (1, 2, 3):
        for name in out["c_severe"][h]:
            S = out["c_severe"][h][name]
            ver.setdefault(f"h{h}", {})[name] = {
                "bss_chain_excludes_0": flags_excl(S["chain"]["bss"], 0.0),
                "dcsi_vs_persistence_excludes_0": flags_excl(S["persistence"]["d_csi"], 0.0),
                "dcsi_vs_climatology_excludes_0": flags_excl(S["climatology"]["d_csi"], 0.0)}
    for name, R in out["c_run_event"].items():
        ver.setdefault("run_event", {})[name] = {
            "ratio_gauss_excludes_1": flags_excl(R["ratio_gauss"], 1.0),
            "ratio_ind_excludes_1": flags_excl(R["ratio_ind"], 1.0),
            "brier_change_excludes_0": flags_excl(R["brier_change"], 0.0),
            "vs_change_excludes_0": flags_excl(R["vs_change"], 0.0)}
    out["verdicts"] = ver
    out["seconds"] = round(time.time() - t0, 1)
    f = write_part("rev20_intervals", out)
    for name, R in rr.items():
        print(name, {k: [round(x, 3) for x in R[k]] for k in ("ratio_ind", "ratio_gauss", "brier_change", "vs_change")},
              "no-event resamples", R["no_event_resamples"])
    print("written", f, out["seconds"], "s")


if __name__ == "__main__":
    main()
