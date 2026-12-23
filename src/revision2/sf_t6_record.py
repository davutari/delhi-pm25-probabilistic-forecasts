"""Persistence and the chain in the record episode of November 2024.

For the target days 13-19 November 2024 and leads h = 1, 2, 3: the persistence warning above 250 ug m-3 (the
observed mean of the issue day D - h above 250), the observation, and, beside it, the chain's probability
P(C > 250) and warning (P >= p*, warning_levels.json); days warned and hits per lead.
Writes results/revision2/details/parts/t6_record.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sf_lib  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sf_lib import TAUS, allobs, exceed_prob, pstar, qmat, test_days, write_part  # noqa: E402

CASE = pd.date_range("2024-11-13", "2024-11-19", freq="D")


def main():
    ao = allobs()
    out = {"label": "descriptive",
           "case_window": [str(CASE[0].date()), str(CASE[-1].date())]}
    case = {}
    for h in (1, 2, 3):
        t, pers = test_days("log", h, ao)
        p250 = exceed_prob(qmat(t), TAUS, 250.0)
        ps = pstar("log", h, 250)
        tt = t.set_index("target")
        rows = {}
        for d in CASE:
            issue = d - pd.Timedelta(days=h)
            po = ao.get(issue, np.nan)
            ob = ao.get(d, np.nan)
            r = {"issue": str(issue.date()), "obs_issue": float(po), "obs_target": float(ob),
                 "persistence_warns": bool(po > 250), "severe": bool(ob > 250)}
            if d in tt.index:
                i = np.flatnonzero(t["target"].to_numpy() == np.datetime64(d))[0]
                r.update(chain_p250=float(p250[i]), chain_warns=bool(p250[i] >= ps))
            rows[str(d.date())] = r
        pw = [r["persistence_warns"] for r in rows.values()]
        sv = [r["severe"] for r in rows.values()]
        cw = [r.get("chain_warns", False) for r in rows.values()]
        case[f"h{h}"] = {"pstar": ps, "days": rows, "severe_days": int(sum(sv)),
                         "persistence_warned": int(sum(pw)), "persistence_hits": int(sum(a and b for a, b in zip(pw, sv))),
                         "chain_warned": int(sum(cw)), "chain_hits": int(sum(a and b for a, b in zip(cw, sv)))}
        print(f"h{h} case: severe {case[f'h{h}']['severe_days']}, persistence warned "
              f"{case[f'h{h}']['persistence_warned']} hits {case[f'h{h}']['persistence_hits']}, chain warned "
              f"{case[f'h{h}']['chain_warned']} hits {case[f'h{h}']['chain_hits']}", flush=True)
    out["case"] = case
    write_part("t6_record", out, "sf_t6_record.py")


if __name__ == "__main__":
    main()
