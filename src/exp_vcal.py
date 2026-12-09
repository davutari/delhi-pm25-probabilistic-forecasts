"""Forecast-mode extension of VentBox-CQR: regression calibration of the forecast ventilation in the transform.

Motivation (diag_vpath.py, 2026-12-09): with IFS meteorology most of the loss of VentBox-CQR passes through the
forecast ventilation V_f in the inverse transform; ln V_f is biased low by about 0.15 against ERA5 and has an
error s.d. of 0.38-0.46. The classical errors-in-variables remedy replaces ln V_f by its conditional expectation
of the analysed value, E[ln V | ln V_f] = a + b ln V_f (regression calibration).

Procedure, fixed before it was run and estimated from meteorology alone, without any PM2.5 value:
  for each lead h and each IFS forecast issued on day D, a and b come from ordinary least squares of ln V(ERA5) on
  ln V_f over the pairs of the same lead whose target day T' lies in the 365 days up to D - 5 (ERA5 becomes
  available with a delay of about five days) and on or after the start of the archive; with fewer than 60 pairs
  the forecast is used unchanged. Only V of the transform is corrected; the humidity factor G and the features
  of every learner are left as they are. Calibration (CQR offsets of the previous year, ACI step of the main
  analysis) and scoring follow analyze_main.

Usage: python -I src/exp_vcal.py [main_dir]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import crps_from_quantiles, dm_test, exceed_prob  # noqa: E402
from common import RESULTS  # noqa: E402
from diag_vpath import calibrated  # noqa: E402

LATENCY, WINDOW, MIN_PAIRS = 5, 365, 60


def regression_calibrated_v(rv):
    """Return a copy of the raw VentBox rows whose IFS rows carry the regression-calibrated ventilation."""
    pp = rv[rv["mode"] == "pp"].set_index("target")["V"]
    nw = rv[rv["mode"] == "nwp"].sort_values("issue")
    pairs = pd.DataFrame({"target": nw["target"].to_numpy(), "lf": np.log(nw["V"].to_numpy()),
                          "la": np.log(pp.reindex(nw["target"]).to_numpy())}).dropna()
    newv, coefs = [], []
    for issue, lf in zip(nw["issue"], np.log(nw["V"].to_numpy())):
        hi = issue - pd.Timedelta(days=LATENCY)
        sel = pairs[(pairs["target"] <= hi) & (pairs["target"] > hi - pd.Timedelta(days=WINDOW))]
        if len(sel) < MIN_PAIRS:
            newv.append(np.exp(lf))
            coefs.append((np.nan, np.nan, len(sel)))
            continue
        b, a = np.polyfit(sel["lf"].to_numpy(), sel["la"].to_numpy(), 1)
        newv.append(np.exp(a + b * lf))
        coefs.append((a, b, len(sel)))
    out = rv.copy()
    out.loc[nw.index, "V"] = newv
    return out, pd.DataFrame(coefs, columns=["a", "b", "n_pairs"], index=nw.index)


def table_scores(cal, taus, days):
    c = cal.loc[days]
    y = c["y"].to_numpy()
    q = c[[f"q{k}" for k in range(len(taus))]].to_numpy()
    k10, k50, k90 = (int(np.argmin(np.abs(taus - t))) for t in (0.1, 0.5, 0.9))
    res = {"crps": crps_from_quantiles(y, q, taus), "ae": np.abs(q[:, k50] - y),
           "cov80": ((y >= q[:, k10]) & (y <= q[:, k90])).astype(float)}
    for thr in (120, 250):
        res[f"bs{thr}"] = (exceed_prob(q, taus, thr) - (y > thr)) ** 2
    return res


def main(main_dir=None):
    main_dir = Path(main_dir) if main_dir else RESULTS / "main"
    meta = json.loads((main_dir / "meta.json").read_text())
    etas = json.loads((main_dir / "etas.json").read_text())
    taus = np.array(meta["taus"])
    rows, coef_rows = [], []
    for h in (1, 2, 3):
        theta = meta["theta"][str(h)]
        rv = pd.read_parquet(main_dir / f"raw_vbox_h{h}.parquet")
        rl = pd.read_parquet(main_dir / f"raw_log_h{h}.parquet")
        rc, coefs = regression_calibrated_v(rv)
        ok = coefs.dropna()
        coef_rows.append({"h": h, "n_corrected": len(ok), "n_nwp": len(coefs), "a_median": float(ok["a"].median()),
                          "b_median": float(ok["b"].median()), "b_min": float(ok["b"].min()),
                          "b_max": float(ok["b"].max())})
        cv = calibrated(rv, "vbox", theta, taus, etas[f"vbox_h{h}"], meta["nwp_start"])
        cc = calibrated(rc, "vbox", theta, taus, etas[f"vbox_h{h}"], meta["nwp_start"])
        cl = calibrated(rl, "log", theta, taus, etas[f"log_h{h}"], meta["nwp_start"])
        days = cv["nwp"].index.intersection(cc["nwp"].index).intersection(cl["nwp"].index)
        s = {"vbox_nwp": table_scores(cv["nwp"], taus, days), "vbox_vcal": table_scores(cc["nwp"], taus, days),
             "log_nwp": table_scores(cl["nwp"], taus, days)}
        for name, sc in s.items():
            row = {"h": h, "version": name, "n": len(days)}
            row.update({k: float(np.mean(v)) for k, v in sc.items()})
            for ref in ("log_nwp", "vbox_nwp"):
                if name == ref:
                    continue
                d, _, p = dm_test(sc["crps"], s[ref]["crps"], h)
                row[f"dcrps_vs_{ref}_pct"] = 100 * d / float(np.mean(s[ref]["crps"]))
                row[f"p_vs_{ref}"] = p
            rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(main_dir / "exp_vcal.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(res.to_string(index=False))
        print(pd.DataFrame(coef_rows).to_string(index=False))
    json.dump(coef_rows, open(main_dir / "exp_vcal_coefs.json", "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
