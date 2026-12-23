"""The lead-3 severe-day counts and critical success indices of section 4 and table S1(b).

Days of table S1(b) at lead 3 (916 IFS forecasts for targets 15 March 2024 to 30 September 2026 with an observation on
the issue day); severe: above 250 ug m-3; chain P(C > 250) >= p* = 0.40; persistence: issue-day mean above 250.
Counts, CSI with the calendar-month cluster interval of the letter (2000 resamples, seed 0) and the paired CSI
difference chain minus persistence with its interval; leads 1 and 2 alongside.
Writes results/revision2/contrasts/parts/rev11_check.json.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mf_core import low_priority, month_sets, obs_ref, write_part  # noqa: E402
from mf_warn import warn_inputs, warn_stats  # noqa: E402


def main():
    t0 = time.time()
    prio = low_priority()
    obs = obs_ref()
    out = {"script": "src/revision2/mf_rev11.py", "priority": prio, "by_lead": {}}
    for h in (1, 2, 3):
        I = warn_inputs(h, obs)
        S = warn_stats(I, 250, month_sets(I["target"]))
        out["by_lead"][h] = {"n": S["chain"]["n"], "events": S["chain"]["events"], "pstar": I["pstar"][250],
                             **{k: {x: S[k][x] for x in ("H", "M", "F", "warnings", "share_warned", "csi")}
                                for k in ("chain", "persistence")},
                             "d_csi_chain_minus_persistence": S["persistence"]["d_csi"]}
    L3 = out["by_lead"][3]
    out["confirmations"] = {
        "chain_12_hits_4_false_alarms": L3["chain"]["H"] == 12 and L3["chain"]["F"] == 4,
        "persistence_15_hits_25_false_alarms": L3["persistence"]["H"] == 15 and L3["persistence"]["F"] == 25,
        "chain_csi_0.27": round(L3["chain"]["csi"][0], 2) == 0.27,
        "persistence_csi_0.23": round(L3["persistence"]["csi"][0], 2) == 0.23}
    out["seconds"] = round(time.time() - t0, 1)
    f = write_part("rev11_check", out)
    print(out["confirmations"], L3["chain"]["csi"], L3["persistence"]["csi"], L3["d_csi_chain_minus_persistence"])
    print("written", f)


if __name__ == "__main__":
    main()
