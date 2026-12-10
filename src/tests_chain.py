"""Paired tests with the calibrated early-warning chain as reference: LightGBM-log against every other learner.

analyze_main.py writes tests.csv with VentBox-CQR as the first model; this script repeats the same tests from the
saved calibrated forecasts with LightGBM-log first, so that a negative difference favours the chain. Differences of
the mean CRPS, of the absolute error of the median and of the Brier scores of P(>120) and P(>250), each with the
Diebold-Mariano test of analyze_main (Bartlett variance at lag h+6, Harvey-Leybourne-Newbold correction).

Usage: python -I src/tests_chain.py [main_dir]
Output: main_dir/tests_chain.csv
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import crps_from_quantiles, dm_test, exceed_prob, in_period, period_table  # noqa: E402
from common import RESULTS  # noqa: E402

CHAIN = "log"
OTHERS = ("vbox", "qrf", "cnnbilstm", "tide")
PERIODS = ("test_pp_full", "test_nwp", "val_2021_2023")
THRESHOLDS = (120, 250)


def load(main_dir, name, h, mode):
    f = main_dir / f"cal_{name}_h{h}_{mode}_cqr_aci.parquet"
    return pd.read_parquet(f) if f.exists() else None


def main(main_dir=None):
    main_dir = Path(main_dir) if main_dir else RESULTS / "main"
    taus = np.array(json.loads((main_dir / "meta.json").read_text())["taus"])
    i50 = list(np.round(taus, 3)).index(0.5)
    periods = period_table()
    rows = []
    for h in (1, 2, 3):
        for pname in PERIODS:
            mode, a, b, months = periods[pname]
            A = load(main_dir, CHAIN, h, mode)
            if A is None:
                continue
            for other in OTHERS:
                B = load(main_dir, other, h, mode)
                if B is None:
                    continue
                m = A.merge(B, on=["issue", "target", "y"], suffixes=("_a", "_b"))
                m = m[in_period(m["target"], a, b, months)].sort_values("issue")
                if len(m) < 50:
                    continue
                yv = m["y"].to_numpy()
                qa = m[[f"q{k}_a" for k in range(len(taus))]].to_numpy()
                qb = m[[f"q{k}_b" for k in range(len(taus))]].to_numpy()
                ca, cb = crps_from_quantiles(yv, qa, taus), crps_from_quantiles(yv, qb, taus)
                aa, ab = np.abs(qa[:, i50] - yv), np.abs(qb[:, i50] - yv)
                r = {"h": h, "mode": mode, "period": pname, "ref": CHAIN, "vs": other, "n": len(yv),
                     "crps_ref": float(ca.mean()), "crps_vs": float(cb.mean())}
                r["dcrps"], _, r["dm_crps_p"] = dm_test(ca, cb, h)
                r["dcrps_pct"] = 100.0 * r["dcrps"] / r["crps_vs"]
                r["dmae"], _, r["dm_mae_p"] = dm_test(aa, ab, h)
                for c in THRESHOLDS:
                    o = yv > c
                    la = (exceed_prob(qa, taus, c) - o) ** 2
                    lb = (exceed_prob(qb, taus, c) - o) ** 2
                    r[f"dbs_{c}"], _, r[f"dm_bs_{c}_p"] = dm_test(la, lb, h)
                rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(main_dir / "tests_chain.csv", index=False)
    show = out[out["period"] != "val_2021_2023"][["period", "h", "vs", "n", "dcrps_pct", "dm_crps_p"]]
    print(show.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
