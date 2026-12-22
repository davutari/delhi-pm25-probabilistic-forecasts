"""Joint probabilities of multi-day episodes from the calibrated daily forecasts.

For an issue day D the main run gives three calibrated marginal forecasts F_1, F_2, F_3 of PM2.5 on D+1..D+3
(LightGBM-log, CQR+ACI). A copula couples them into a forecast of the three-day sequence:
  ind      independence, the implicit assumption when daily probabilities are combined
  gauss    Gaussian copula with the correlation of the normal scores Phi^-1(F_h(y_h)) of all earlier forecasts
           (years before the forecast year; same meteorology mode when at least 100 earlier issue days exist,
           else the perfect-prognosis forecasts)
  gauss_s  the same with separate correlations for issue days in October-February and March-September
  emp      empirical copula of the observed three-day sequences of earlier years within 15 days of the issue
           day of year (Schaake-type reordering by historical ranks)
Samples: M draws per issue day through the inverse marginal CDF, piecewise linear between the 19 quantiles with
the exponential tails of analyze_main.exceed_prob, truncated at zero; common random numbers for ind, gauss and
gauss_s. Scores on 2024-2026: energy score and variogram score (p = 0.5) of the three-day vector, Brier scores of
joint events (all three days above c, at least two, at least one) for c = 120 and 250, and paired differences
against 'ind' with the HLN-corrected Diebold-Mariano test (lag 3).

Usage: python -I src/exp_episodes.py [learner] [calibration]    defaults: log cqr_aci
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from analyze_main import dm_test  # noqa: E402
from common import RESULTS, THRESHOLDS, load_city  # noqa: E402
from exp_main import TAUS  # noqa: E402

M = 1000
TEST = (2024, 2025, 2026)
WINTER = (10, 11, 12, 1, 2)
COPULAS = ("ind", "gauss", "gauss_s", "emp")
EVENTS = ("all3", "ge2", "any")
OUT = RESULTS / "episodes"
MAIN = RESULTS / "main"


def tails(q):
    f1 = (TAUS[1] - TAUS[0]) / np.maximum(q[:, 1] - q[:, 0], 1e-6)
    fK = (TAUS[-1] - TAUS[-2]) / np.maximum(q[:, -1] - q[:, -2], 1e-6)
    return f1, fK


def cdf(q, y):
    """F(y) row by row, the distribution of analyze_main.exceed_prob."""
    f1, fK = tails(q)
    F = np.empty(len(y))
    for i in range(len(y)):
        if y[i] < q[i, 0]:
            F[i] = TAUS[0] * np.exp((y[i] - q[i, 0]) * f1[i] / TAUS[0])
        elif y[i] > q[i, -1]:
            F[i] = 1 - (1 - TAUS[-1]) * np.exp(-(y[i] - q[i, -1]) * fK[i] / (1 - TAUS[-1]))
        else:
            F[i] = np.interp(y[i], q[i], TAUS)
    return np.clip(F, 1e-6, 1 - 1e-6)


def icdf(q, u):
    """Inverse of cdf for a matrix of levels u (n x m)."""
    f1, fK = tails(q)
    x = np.empty_like(u)
    for i in range(len(q)):
        x[i] = np.interp(u[i], TAUS, q[i])
    lo, hi = u < TAUS[0], u > TAUS[-1]
    x = np.where(lo, q[:, [0]] + (TAUS[0] / f1)[:, None] * np.log(np.maximum(u, 1e-12) / TAUS[0]), x)
    x = np.where(hi, q[:, [-1]] - ((1 - TAUS[-1]) / fK)[:, None] * np.log(np.maximum(1 - u, 1e-12) / (1 - TAUS[-1])), x)
    return np.maximum(x, 0.0)


def load_joint(learner, calib, mode):
    """Issue days with all three calibrated forecasts: y (n x 3), quantiles (n x 3 x K), issue dates, years."""
    parts = []
    for h in (1, 2, 3):
        d = pd.read_parquet(MAIN / f"cal_{learner}_h{h}_{mode}_{calib}.parquet")
        d = d.set_index("issue")[["year", "y"] + [f"q{k}" for k in range(len(TAUS))]]
        parts.append(d.add_suffix(f"_{h}"))
    j = pd.concat(parts, axis=1, join="inner").sort_index()
    y = np.stack([j[f"y_{h}"].to_numpy() for h in (1, 2, 3)], axis=1)
    q = np.stack([j[[f"q{k}_{h}" for k in range(len(TAUS))]].to_numpy() for h in (1, 2, 3)], axis=1)
    return j.index, j["year_1"].to_numpy(), y, np.sort(q, axis=2)


def normal_scores(q, y):
    return np.stack([stats.norm.ppf(cdf(q[:, h], y[:, h])) for h in range(3)], axis=1)


def corr(z):
    R = np.corrcoef(z, rowvar=False)
    w, V = np.linalg.eigh(R)  # guard against a non-positive-definite estimate
    R = (V * np.maximum(w, 1e-6)) @ V.T
    d = np.sqrt(np.diag(R))
    return R / d[:, None] / d[None, :]


def emp_levels(issue, obs, n, rng, half=15):
    """Pseudo-observations of observed three-day sequences of earlier years near the issue day of year."""
    out = np.empty((len(issue), n, 3))
    ov = obs.to_numpy()
    days = obs.index
    seq = np.stack([obs.shift(-k).to_numpy() for k in (1, 2, 3)], axis=1)
    ok_seq = np.isfinite(seq).all(axis=1)
    doy = days.dayofyear.to_numpy()
    for i, D in enumerate(issue):
        dd = np.abs(((doy - D.dayofyear + 182) % 365) - 182)
        sel = ok_seq & (dd <= half) & (days.year < D.year)
        S = seq[sel]
        r = (stats.rankdata(S, axis=0) - 0.5) / len(S)
        out[i] = r[rng.integers(0, len(S), n)]
    del ov
    return out


def scores(X, y, events):
    """Energy score, variogram score (p = 0.5) and joint-event probabilities from samples X (n x m x 3)."""
    es = np.linalg.norm(X - y[:, None, :], axis=2).mean(axis=1) - 0.5 * np.linalg.norm(
        X - np.roll(X, 1, axis=1), axis=2).mean(axis=1)
    vs = np.zeros(len(y))
    for a, b in ((0, 1), (0, 2), (1, 2)):
        vs += (np.abs(y[:, a] - y[:, b]) ** 0.5 - (np.abs(X[:, :, a] - X[:, :, b]) ** 0.5).mean(axis=1)) ** 2
    probs = {}
    for c in THRESHOLDS:
        k = (X > c).sum(axis=2)
        probs[(int(c), "all3")] = (k == 3).mean(axis=1)
        probs[(int(c), "ge2")] = (k >= 2).mean(axis=1)
        probs[(int(c), "any")] = (k >= 1).mean(axis=1)
    return es, vs, probs


def outcomes(y):
    o = {}
    for c in THRESHOLDS:
        k = (y > c).sum(axis=1)
        o[(int(c), "all3")], o[(int(c), "ge2")], o[(int(c), "any")] = k == 3, k >= 2, k >= 1
    return o


def main(learner="log", calib="cqr_aci"):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    obs = load_city()["pm25"]
    obs = obs[obs.index >= pd.Timestamp("2018-01-01")]
    rows, tests, rel, corrs, daily = [], [], [], {}, []
    for mode in ("pp", "nwp"):
        issue, year, y, q = load_joint(learner, calib, mode)
        z_all = normal_scores(q, y)
        if mode == "nwp":
            ipp, ypp_year, ypp, qpp = load_joint(learner, calib, "pp")
            z_pp, year_pp, issue_pp = normal_scores(qpp, ypp), ypp_year, ipp
        else:
            z_pp, year_pp, issue_pp = z_all, year, issue
        te = np.isin(year, TEST)
        res = {c: {} for c in COPULAS}
        for Y in TEST:
            s = year == Y
            if not s.any():
                continue
            same = year < Y
            if same.sum() >= 100:
                zz, ii = z_all[same], issue[same]
            else:
                zz, ii = z_pp[year_pp < Y], issue_pp[year_pp < Y]
            win = np.isin(ii.month, WINTER)
            R = corr(zz)
            Rw, Rs = corr(zz[win]), corr(zz[~win])
            corrs[f"{mode}_{Y}"] = {"all": R.round(3).tolist(), "winter": Rw.round(3).tolist(),
                                   "summer": Rs.round(3).tolist(), "n": int(len(zz))}
            rng = np.random.default_rng(Y)
            G = rng.standard_normal((s.sum(), M, 3))
            iw = np.isin(issue[s].month, WINTER)
            levels = {"ind": stats.norm.cdf(G),
                      "gauss": stats.norm.cdf(G @ np.linalg.cholesky(R).T),
                      "gauss_s": stats.norm.cdf(np.where(iw[:, None, None], G @ np.linalg.cholesky(Rw).T,
                                                         G @ np.linalg.cholesky(Rs).T)),
                      "emp": emp_levels(issue[s], obs, M, rng)}
            for c in COPULAS:
                U = levels[c]
                X = np.stack([icdf(q[s, h], U[:, :, h]) for h in range(3)], axis=2)
                es, vs, pr = scores(X, y[s], EVENTS)
                res[c].setdefault("es", []).append(es)
                res[c].setdefault("vs", []).append(vs)
                for k, v in pr.items():
                    res[c].setdefault(k, []).append(v)
            print(f"{mode} {Y}: n={s.sum()}, R12 {R[0, 1]:.2f} R13 {R[0, 2]:.2f} R23 {R[1, 2]:.2f}, "
                  f"{time.time() - t0:.0f} s", flush=True)
        for c in COPULAS:
            res[c] = {k: np.concatenate(v) for k, v in res[c].items()}
        yt, it = y[te], issue[te]
        o = outcomes(yt)
        # daily joint probabilities of the test issue days, for episode counts and resampled intervals
        daily.append(pd.DataFrame({"mode": mode, "issue": it,
                                   **{f"o_all3_{thr}": o[(thr, "all3")].astype(int) for thr in THRESHOLDS},
                                   **{f"p_{c}_all3_{thr}": res[c][(thr, "all3")] for c in COPULAS
                                      for thr in THRESHOLDS},
                                   **{f"vs_{c}": res[c]["vs"] for c in COPULAS},
                                   **{f"es_{c}": res[c]["es"] for c in COPULAS}}))
        for season, mask in (("all", np.ones(len(yt), bool)), ("winter", np.isin(it.month, WINTER))):
            for c in COPULAS:
                r = {"mode": mode, "season": season, "copula": c, "n": int(mask.sum()),
                     "es": res[c]["es"][mask].mean(), "vs": res[c]["vs"][mask].mean()}
                for (thr, ev), ob in o.items():
                    p = res[c][(thr, ev)][mask]
                    r[f"bs_{ev}_{thr}"] = np.mean((p - ob[mask]) ** 2)
                    r[f"p_{ev}_{thr}"] = p.mean()
                    r[f"o_{ev}_{thr}"] = ob[mask].mean()
                rows.append(r)
                if c == "ind":
                    continue
                t = {"mode": mode, "season": season, "copula": c, "n": int(mask.sum())}
                for k in ("es", "vs"):
                    t[f"d{k}"], _, t[f"p_{k}"] = dm_test(res[c][k][mask], res["ind"][k][mask], 3)
                    t[f"rel_{k}"] = res[c][k][mask].mean() / res["ind"][k][mask].mean() - 1
                for (thr, ev), ob in o.items():
                    la = (res[c][(thr, ev)][mask] - ob[mask]) ** 2
                    lb = (res["ind"][(thr, ev)][mask] - ob[mask]) ** 2
                    t[f"dbs_{ev}_{thr}"], _, t[f"p_bs_{ev}_{thr}"] = dm_test(la, lb, 3)
                    t[f"bss_vs_ind_{ev}_{thr}"] = 1 - la.mean() / lb.mean() if lb.mean() > 0 else np.nan
                tests.append(t)
        # reliability of the sustained-episode probability in winter (bins of the forecast probability)
        wm = np.isin(it.month, WINTER)
        for c in ("ind", "gauss_s"):
            for thr in (120, 250):
                p, ob = res[c][(thr, "all3")][wm], o[(thr, "all3")][wm]
                bins = np.array([0, 0.05, 0.2, 0.4, 0.6, 0.8, 1.0001])
                b = np.digitize(p, bins) - 1
                for k in range(len(bins) - 1):
                    sel = b == k
                    if sel.any():
                        rel.append({"mode": mode, "copula": c, "thr": thr, "bin": f"{bins[k]:.2f}-{min(bins[k + 1], 1):.2f}",
                                    "n": int(sel.sum()), "p_mean": p[sel].mean(), "o_freq": ob[sel].mean()})
    res_df, tests_df, rel_df = pd.DataFrame(rows), pd.DataFrame(tests), pd.DataFrame(rel)
    res_df.to_csv(OUT / f"metrics_{learner}_{calib}.csv", index=False)
    tests_df.to_csv(OUT / f"tests_{learner}_{calib}.csv", index=False)
    rel_df.to_csv(OUT / f"reliability_{learner}_{calib}.csv", index=False)
    pd.concat(daily, ignore_index=True).to_parquet(OUT / f"daily_{learner}_{calib}.parquet", index=False)
    (OUT / f"corr_{learner}_{calib}.json").write_text(json.dumps(corrs, indent=1))
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.precision", 4):
        print(res_df[["mode", "season", "copula", "n", "es", "vs", "bs_all3_250", "p_all3_250", "o_all3_250",
                      "bs_ge2_250", "bs_any_250", "bs_all3_120", "p_all3_120", "o_all3_120"]].to_string(index=False))
        print(tests_df[["mode", "season", "copula", "rel_es", "p_es", "rel_vs", "p_vs", "bss_vs_ind_all3_250",
                        "p_bs_all3_250", "bss_vs_ind_ge2_250", "bss_vs_ind_any_250", "bss_vs_ind_all3_120",
                        "p_bs_all3_120"]].to_string(index=False))
        print(rel_df.to_string(index=False))
    print(f"done {time.time() - t0:.0f} s")


if __name__ == "__main__":
    # optional third argument: a results directory laid out like results/main (e.g. results/revision/hw); the
    # outputs then go to <dir>/episodes instead of results/episodes
    if len(sys.argv) > 3:
        MAIN = Path(sys.argv[3])
        OUT = MAIN / "episodes"
        OUT.mkdir(parents=True, exist_ok=True)
    main(*sys.argv[1:3])
