"""Do the Diebold-Mariano p-values of the paired CRPS contrasts depend on the HAC lag?

For every contrast of contrasts.csv (other minus chain, forecast-driven test days common to all forecasts compared) the
daily CRPS differences d_t are rebuilt exactly as in warn_scores.contrasts and tested four ways:
  lag_h6   Bartlett (Newey-West) long-run variance with h + 6 lags and the Harvey et al (1997) correction, as in the letter;
  lag_auto the same with the automatic bandwidth of Andrews (1991) for the Bartlett kernel under an AR(1) approximation,
           S = 1.1447 (a n)^(1/3), a = 4 r^2 / ((1 - r)^2 (1 + r)^2), r the lag-1 autocorrelation of d_t, floor(S) lags;
  lag_30   a fixed 30-day lag, about the length of the longest winter episodes;
  month    two-sided percentile p-value of the mean difference under the calendar-month cluster bootstrap (resample.py),
           2 min(P*(mean <= 0), P*(mean >= 0)), 2000 resamples, seed 0.
Writes dm_robust.csv into the results directory and prints it.

Usage: python -I src/revision/dm_robust.py <results dir> [name=dir ...]   (same arguments as warn_scores.py)
"""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "revision"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import warn_scores as W  # noqa: E402
from analyze_main import END, NWP_START, crps_from_quantiles, dm_test, in_period  # noqa: E402
from resample import month_bootstrap  # noqa: E402


def dm_p(d, h, lags):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    dc = d - d.mean()
    gamma = [np.sum(dc[k:] * dc[:n - k]) / n for k in range(lags + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lags + 1)) * gamma[k] for k in range(1, lags + 1))
    stat = d.mean() / np.sqrt(var / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(2 * stats.t.sf(abs(stat), df=n - 1))


def andrews_lags(d):
    d = np.asarray(d, float) - np.mean(d)
    r = float(np.sum(d[1:] * d[:-1]) / np.sum(d * d))
    a = 4 * r ** 2 / ((1 - r) ** 2 * (1 + r) ** 2)
    return int(np.floor(1.1447 * (a * len(d)) ** (1 / 3))), r


def main(main_dir, *others):
    D = W.Dir(main_dir)
    oth = {a.split("=", 1)[0]: W.Dir(a.split("=", 1)[1]) for a in others}
    rows = []
    for h in (1, 2, 3):
        base = D.cal(W.CHAIN, h, "nwp")
        base = base[in_period(base["target"], NWP_START, END, None)]
        comps = {"meteorology: ERA5 of the target day": ("pp", D, W.CHAIN)}
        for n in W.LEARNERS:
            if n != W.CHAIN and D.cal(n, h, "nwp") is not None:
                comps[f"learner: {n}"] = ("nwp", D, n)
        for name, other in oth.items():
            comps[f"setting: {name}"] = ("nwp", other, W.CHAIN)
        m = base[["issue", "target", "y"]]
        tabs = {}
        for key, (mode, d, n) in comps.items():
            t = d.cal(n, h, mode)
            tabs[key] = t
            m = m.merge(t[["issue"]], on="issue")
        m = m.sort_values("issue").reset_index(drop=True)
        y, tg = m["y"].to_numpy(), m["target"]
        cb = base.set_index("issue").loc[m["issue"]]
        crps_c = crps_from_quantiles(y, W.qmat(cb, D.taus), D.taus)
        for key, (mode, d, n) in comps.items():
            t = tabs[key].set_index("issue").loc[m["issue"]]
            cr = crps_from_quantiles(y, W.qmat(t, d.taus), d.taus)
            diff = cr - crps_c
            p_ref = dm_test(cr, crps_c, h)[2]
            p_h6 = dm_p(diff, h, h + 6)
            assert abs(p_ref - p_h6) < 1e-9, (key, h, p_ref, p_h6)
            L, r1 = andrews_lags(diff)
            rep = month_bootstrap(lambda i: diff[i].mean(), tg)
            p_month = float(min(1.0, 2 * min(np.mean(rep <= 0), np.mean(rep >= 0))))
            rows.append(dict(h=h, contrast=key, n=len(y), dcrps_pct=100 * diff.mean() / crps_c.mean(),
                             r1=r1, lags_auto=L, p_lag_h6=p_h6, p_lag_auto=dm_p(diff, h, L),
                             p_lag_30=dm_p(diff, h, 30), p_month=p_month))
        print("h", h, "done on", len(y), "days", flush=True)
    out = pd.DataFrame(rows)
    sig = out[["p_lag_h6", "p_lag_auto", "p_lag_30", "p_month"]] < 0.05
    out["same_verdict"] = sig.nunique(axis=1) == 1
    out.to_csv(Path(main_dir) / "dm_robust.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.precision", 3):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
