"""Probabilistic reference forecasts, and CRPS skill with one estimator for every forecast.

On the target days of each test period of analyze_main.py (the days of the chain's calibrated table), three references:
  persistence          the observed daily mean of the issue day, a point forecast. Scored by Eq. (5) as a distribution
                       whose quantiles all sit at the point, which gives K/(K+1) = 0.95 times its absolute error
  dressed persistence  persistence times exp of the quantiles of the past log ratios ln(y(T)/y(D)) at the same lead,
                       over issue days D of 2018 to the year before the first scored year whose target T lies within
                       30 days of the scored target's day of year
  climatology          quantiles of the observed daily means of 2018 to the year before the first scored year within
                       15 days of the target's day of year (the window of the climatological probability)
Every learner (cqr_aci) and reference is scored with Eq. (5) on the 19 quantile levels, on the days that have an
observation on the issue day. Writes the CRPS, the MAE of the median, the skill of each forecast against each
reference, and for the chain 95 % intervals of its skill (calendar-month cluster bootstrap, resample.py).

Usage: python -I src/revision/references.py <results dir>
Writes <dir>/references.csv and <dir>/ref_quantiles_h<h>_<period>.parquet
"""
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "revision"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import crps_from_quantiles, in_period, period_table  # noqa: E402
from common import load_city  # noqa: E402
from resample import month_ci  # noqa: E402

LEARNERS = ("log", "qrf", "vbox", "cnnbilstm", "tide")
PERIODS = ("test_pp_full", "test_nwp", "test_pp_ONDJF", "test_nwp_ONDJF")


def circ(a, b):
    return np.abs(((a - b + 182) % 365) - 182)


def reference_quantiles(targets, h, allobs, taus):
    """Dressed persistence and climatology quantiles for the given target days (training before their first year)."""
    targets = pd.DatetimeIndex(targets)
    start = pd.Timestamp(f"{targets.year.min()}-01-01")
    tr = allobs[allobs.index < start]
    tr = tr[tr.index >= pd.Timestamp("2018-01-01")]
    pairs = pd.DataFrame({"y0": tr, "y1": tr.reindex(tr.index + pd.Timedelta(days=h)).to_numpy()}, index=tr.index)
    pairs = pairs.dropna()
    pairs = pairs[pairs.index + pd.Timedelta(days=h) < start]
    lr = np.log(np.maximum(pairs["y1"].to_numpy(), 1.0)) - np.log(np.maximum(pairs["y0"].to_numpy(), 1.0))
    tdoy_pairs = (pairs.index + pd.Timedelta(days=h)).dayofyear.to_numpy()
    cv, cdoy = tr.to_numpy(), tr.index.dayofyear.to_numpy()
    pers = allobs.reindex(targets - pd.Timedelta(days=h)).to_numpy()
    qd = np.full((len(targets), len(taus)), np.nan)
    qc = np.full((len(targets), len(taus)), np.nan)
    for i, t in enumerate(targets):
        d = t.dayofyear
        qd[i] = pers[i] * np.exp(np.quantile(lr[circ(tdoy_pairs, d) <= 30], taus))
        qc[i] = np.quantile(cv[circ(cdoy, d) <= 15], taus)
    return pers, qd, qc


def main(main_dir):
    main_dir = Path(main_dir)
    taus = np.array(json.loads((main_dir / "meta.json").read_text())["taus"])
    K = len(taus)
    allobs = load_city()["pm25"]
    allobs = allobs[allobs.index >= pd.Timestamp("2018-01-01")].dropna()
    periods = period_table()
    rows = []
    for h in (1, 2, 3):
        for pname in PERIODS:
            mode, a, b, months = periods[pname]
            chain = pd.read_parquet(main_dir / f"cal_log_h{h}_{mode}_cqr_aci.parquet")
            sel = chain[in_period(chain["target"], a, b, months)].sort_values("issue")
            tabs = {}
            for n in LEARNERS:
                f = main_dir / f"cal_{n}_h{h}_{mode}_cqr_aci.parquet"
                if f.exists():
                    t = pd.read_parquet(f).set_index("issue")
                    tabs[n] = t
                    sel = sel[sel["issue"].isin(t.index)]
            pers, qd, qc = reference_quantiles(sel["target"], h, allobs, taus)
            ok = np.isfinite(pers)
            sel, pers, qd, qc = sel[ok].reset_index(drop=True), pers[ok], qd[ok], qc[ok]
            y, tg = sel["y"].to_numpy(), sel["target"]
            pd.DataFrame(np.c_[qd, qc], columns=[f"dp{k}" for k in range(K)] + [f"cl{k}" for k in range(K)]
                         ).assign(issue=sel["issue"].to_numpy(), target=tg.to_numpy(), y=y
                                  ).to_parquet(main_dir / f"ref_quantiles_h{h}_{pname}.parquet", index=False)
            crps_ref = {"persistence": K / (K + 1) * np.abs(pers - y),
                        "dressed persistence": crps_from_quantiles(y, qd, taus),
                        "climatology": crps_from_quantiles(y, qc, taus)}
            mae_pers = np.abs(pers - y)
            fcs = {n: tabs[n].loc[sel["issue"], [f"q{k}" for k in range(K)]].to_numpy() for n in tabs}
            fcs.update({"dressed persistence": qd, "climatology": qc})
            for name, q in fcs.items():
                cr = crps_from_quantiles(y, q, taus)
                med = q[:, list(np.round(taus, 3)).index(0.5)]
                r = {"h": h, "period": pname, "mode": mode, "forecast": name, "n": len(y), "crps": cr.mean(),
                     "mae_median": np.mean(np.abs(med - y)),
                     "ss_mae_pers": 1 - np.mean(np.abs(med - y)) / mae_pers.mean()}
                for rn, rc in crps_ref.items():
                    r[f"ss_crps_{rn.replace(' ', '_')}"] = 1 - cr.mean() / rc.mean()
                if name == "log":
                    for rn, rc in crps_ref.items():
                        key = f"ss_crps_{rn.replace(' ', '_')}"
                        r[key + "_lo"], r[key + "_hi"] = month_ci(lambda i, rc=rc: 1 - cr[i].mean() / rc[i].mean(), tg)
                    r["ss_mae_pers_lo"], r["ss_mae_pers_hi"] = month_ci(
                        lambda i: 1 - np.mean(np.abs(med[i] - y[i])) / mae_pers[i].mean(), tg)
                rows.append(r)
            rows.append({"h": h, "period": pname, "mode": mode, "forecast": "persistence", "n": len(y),
                         "crps": crps_ref["persistence"].mean(), "mae_median": mae_pers.mean(), "ss_mae_pers": 0.0,
                         "ss_crps_persistence": 0.0,
                         "ss_crps_dressed_persistence": 1 - crps_ref["persistence"].mean()
                         / crps_ref["dressed persistence"].mean(),
                         "ss_crps_climatology": 1 - crps_ref["persistence"].mean() / crps_ref["climatology"].mean()})
        print("references h", h, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(main_dir / "references.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.precision", 3):
        print(out[out["period"].isin(["test_nwp", "test_pp_full"])].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
