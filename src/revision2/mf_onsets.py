"""Warnings of the first days of runs of severe (> 250 ug m-3) and very poor (> 120) days.

Days: those of table S1(b) at each lead (IFS forecasts for targets 15 March 2024 to 30 September 2026 with an
observation on the issue day). Warnings as in table S1(b): the chain P(C > c) >= p*_c,h (warning_levels.json),
persistence (issue-day mean > c), climatology (probability of 2018-2023 within 15 days of the day of year >= its level
chosen on 2021-2023).

Runs: maximal stretches of consecutive calendar days whose observed city mean exceeds c, on the observed series of the
test window; the onset is the first day of a run (the day before it observed and not above c). An onset counts at
lead h when its target day is scored at that lead. For each lead and threshold:
  onset hits of the three warnings, hit rate with exact (Clopper-Pearson) and Wilson 95 % intervals, and an exact
  McNemar test of the chain against each reference on the same onsets (descriptive);
  hits on the continuation days (event days that are not onsets);
  false alarms on the one and on the two days just before each onset (target days t0 - 1 and t0 - 2 that are scored
  and not above c), with their rate and intervals;
  optional: false alarms on the one and two days after each run ended; lead of the first warning of each onset (the
  longest lead with a warning for the onset day, from the forecasts issued 3, 2 and 1 days before).
Writes results/revision2/contrasts/parts/rev40_onsets.json.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mf_core import (END, NWP_START, binom_cis, low_priority, mcnemar_exact, obs_full, obs_ref, runs_of,  # noqa: E402
                     write_part)
from mf_warn import WNAMES, warn_inputs  # noqa: E402

ONE = pd.Timedelta(days=1)


GAP_OPEN = 7  # post hoc split: an onset opens an episode when at least 7 days at or below c precede it


def calendar_runs(obs, c):
    s = obs[(obs.index >= pd.Timestamp(NWP_START)) & (obs.index <= pd.Timestamp(END))]
    ev = s.index[(s > c).to_numpy()]
    runs = runs_of(ev)
    allev = obs.index[(obs > c).to_numpy()]
    out = []
    for a, b in runs:
        prev = obs.get(a - ONE, np.nan)
        before = allev[allev < a]
        gap = int((a - before[-1]).days - 1) if len(before) else None
        out.append({"first": a, "last": b, "days": int((b - a).days + 1),
                    "day_before": None if not np.isfinite(prev) else float(prev),
                    "is_onset": bool(np.isfinite(prev) and prev <= c),
                    "gap_days_before": gap, "opens_episode": bool(gap is None or gap >= GAP_OPEN)})
    return out


def main():
    t0 = time.time()
    prio = low_priority()
    of, oref = obs_full(), obs_ref()
    out = {"script": "src/revision2/mf_onsets.py", "priority": prio,
           "inputs": ["results/revision/hw/cal_log_h<h>_nwp_cqr_aci.parquet", "results/revision/hw/warning_levels.json",
                      "results/revision/hw/cal_log_h<h>_pp_cqr_aci.parquet (validation years, climatology level)",
                      "data/interim/daily_city.parquet (observations)"], "thresholds": {}}
    I = {h: warn_inputs(h, oref) for h in (1, 2, 3)}
    for c in (250, 120):
        runs = calendar_runs(of, c)
        onsets = [r["first"] for r in runs if r["is_onset"]]
        opening = {r["first"] for r in runs if r["is_onset"] and r["opens_episode"]}
        gaps = [r["gap_days_before"] for r in runs if r["is_onset"]]
        R = {"calendar_runs": len(runs), "calendar_onsets": len(onsets),
             "runs_not_starting_in_window": [r["first"].strftime("%Y-%m-%d") for r in runs if not r["is_onset"]],
             "run_list": [{"first": r["first"].strftime("%Y-%m-%d"), "days": r["days"],
                           "gap_days_before": r["gap_days_before"], "opens_episode": r["opens_episode"]}
                          for r in runs],
             "gap_rule_days": GAP_OPEN, "onsets_opening_episode": len(opening),
             "onsets_after_gap_1day": int(sum(1 for g in gaps if g == 1)),
             "onsets_after_gap_2to6days": int(sum(1 for g in gaps if g is not None and 2 <= g <= 6)),
             "by_lead": {}}
        first_warn = {k: {} for k in WNAMES}
        for h in (1, 2, 3):
            X = I[h]
            tg = pd.DatetimeIndex(X["target"])
            pos = pd.Series(np.arange(len(tg)), index=tg)
            y = X["y"]
            ev = y > c
            W = X["warn"][c]
            scored_runs = runs_of(tg[ev])
            on_s = [t for t in onsets if t in pos.index]
            on_i = pos.loc[on_s].to_numpy() if on_s else np.array([], int)
            is_on = np.zeros(len(y), bool)
            is_on[on_i] = True
            cont = ev & ~is_on
            L = {"n_days": int(len(y)), "events": int(ev.sum()), "runs_on_scored_days": len(scored_runs),
                 "onsets_scored": int(len(on_i)), "continuation_days": int(cont.sum()),
                 "onsets_not_scored": [t.strftime("%Y-%m-%d") for t in onsets if t not in pos.index],
                 "unscored_target_days": [[x.strftime("%Y-%m-%d"), z.strftime("%Y-%m-%d")] for x, z in runs_of(
                     pd.date_range(NWP_START, END, freq="D").difference(tg))],
                 "pstar_chain": X["pstar"][c], "level_climatology": X["pclim"][c]}
            for k in WNAMES:
                w = W[k]
                hits = int(w[on_i].sum())
                ci = binom_cis(hits, len(on_i))
                L[k] = {"onset_hits": hits, "onset_hit_rate": hits / len(on_i) if len(on_i) else None,
                        "onset_hit_rate_exact_ci": ci["exact"], "onset_hit_rate_wilson_ci": ci["wilson"],
                        "continuation_hits": int(w[cont].sum()),
                        "continuation_hit_rate": float(w[cont].mean()) if cont.any() else None,
                        "all_event_hits": int(w[ev].sum())}
                op = [t for t in on_s if t in opening]
                op_i = pos.loc[op].to_numpy() if op else np.array([], int)
                ci = binom_cis(int(w[op_i].sum()), len(op_i))
                L[k]["opening_onsets"] = int(len(op_i))
                L[k]["opening_onset_hits"] = int(w[op_i].sum())
                L[k]["opening_onset_hit_rate_exact_ci"] = ci["exact"]
                L[k]["reonset_hits"] = hits - int(w[op_i].sum())
                L[k]["reonsets"] = int(len(on_i) - len(op_i))
                for lag in (1, 2):
                    days = [t - lag * ONE for t in on_s]
                    ok = [d for d in days if d in pos.index and not ev[pos[d]]]
                    idx = pos.loc[ok].to_numpy() if ok else np.array([], int)
                    fa = int(w[idx].sum())
                    L[k][f"pre_onset_day{lag}_eligible"] = int(len(idx))
                    L[k][f"pre_onset_day{lag}_false_alarms"] = fa
                both = [d for t in on_s for d in (t - ONE, t - 2 * ONE) if d in pos.index and not ev[pos[d]]]
                idx = pos.loc[both].to_numpy() if both else np.array([], int)
                L[k]["pre_onset_eligible"] = int(len(idx))
                L[k]["pre_onset_false_alarms"] = int(w[idx].sum())
                ci = binom_cis(int(w[idx].sum()), len(idx))
                L[k]["pre_onset_fa_rate"] = float(w[idx].mean()) if len(idx) else None
                L[k]["pre_onset_fa_rate_exact_ci"] = ci["exact"]
                L[k]["pre_onset_fa_rate_wilson_ci"] = ci["wilson"]
                # after each run ended (optional)
                ends = [r["last"] for r in runs]
                for lag in (1, 2):
                    days = [e + lag * ONE for e in ends]
                    ok = [d for d in days if d in pos.index and not ev[pos[d]]]
                    idx2 = pos.loc[ok].to_numpy() if ok else np.array([], int)
                    L[k][f"post_run_day{lag}_eligible"] = int(len(idx2))
                    L[k][f"post_run_day{lag}_false_alarms"] = int(w[idx2].sum())
                L[k]["all_false_alarms"] = int((w & ~ev).sum())
                L[k]["warnings"] = int(w.sum())
                for t in on_s:
                    first_warn[k].setdefault(t, {})[h] = bool(w[pos[t]])
            L["mcnemar_chain_vs_persistence"] = mcnemar_exact(W["chain"][on_i], W["persistence"][on_i])
            L["mcnemar_chain_vs_climatology"] = mcnemar_exact(W["chain"][on_i], W["climatology"][on_i])
            R["by_lead"][h] = L
            print(f"c{c} h{h}: onsets {len(on_i)} of {len(onsets)}; hits chain {L['chain']['onset_hits']}, "
                  f"pers {L['persistence']['onset_hits']}, clim {L['climatology']['onset_hits']}; pre-onset FA chain "
                  f"{L['chain']['pre_onset_false_alarms']}/{L['chain']['pre_onset_eligible']}, pers "
                  f"{L['persistence']['pre_onset_false_alarms']}, clim {L['climatology']['pre_onset_false_alarms']}",
                  flush=True)
        fw = {}
        for k in WNAMES:
            dist = {"3": 0, "2": 0, "1": 0, "none": 0}
            per = []
            for t, d in sorted(first_warn[k].items()):
                leads = [h for h in (3, 2, 1) if d.get(h)]
                key = str(leads[0]) if leads else "none"
                dist[key] += 1
                per.append({"onset": t.strftime("%Y-%m-%d"), "warned_at_leads": sorted(leads),
                            "first_warning_lead": None if not leads else leads[0]})
            fw[k] = {"distribution": dist, "onsets": per}
        R["first_warning_lead"] = fw
        out["thresholds"][c] = R
    out["seconds"] = round(time.time() - t0, 1)
    f = write_part("rev40_onsets", out)
    print("written", f, out["seconds"], "s")


if __name__ == "__main__":
    main()
