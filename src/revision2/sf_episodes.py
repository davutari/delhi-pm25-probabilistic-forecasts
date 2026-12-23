"""Joint three-day forecasts for the scripts sf_*.py: the machinery of src/exp_episodes.py applied to the stored
calibrated forecasts of results/revision/hw, plus exact probabilities of joint exceedance events.

simulate()  re-runs the copula draws of exp_episodes.main for one learner and meteorology with the same seeds
            (default_rng(Y), M = 1000 draws per issue day, common random numbers for ind, gauss and gauss_s, the empirical
            copula drawn after them from the same generator), so that its daily probabilities can be compared with the
            stored episodes/daily_<learner>_cqr_aci.parquet.
exact_*()   probabilities without Monte Carlo error: under independence the product of the marginal exceedance
            probabilities, under the Gaussian copula the bivariate or trivariate normal orthant probability
            P(Z_h > Phi^-1(F_h(c)) for the days of the event), with the correlation matrix of the normal scores of the
            earlier years that exp_episodes.py uses.
"""
import sf_lib  # noqa: F401  (threads and priority first)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.special import ndtr, ndtri, owens_t  # noqa: E402

import exp_episodes as EE  # noqa: E402
from sf_lib import HW, load_city  # noqa: E402

EE.MAIN = HW  # read the issue-time-clean calibrated forecasts of the letter
TEST = (2024, 2025, 2026)
M = EE.M


def load(learner="log", mode="nwp"):
    issue, year, y, q = EE.load_joint(learner, "cqr_aci", mode)
    J = {"issue": issue, "year": year, "y": y, "q": q, "z_all": EE.normal_scores(q, y)}
    if mode == "nwp":
        ipp, ypp_year, ypp, qpp = EE.load_joint(learner, "cqr_aci", "pp")
        J.update(z_pp=EE.normal_scores(qpp, ypp), year_pp=ypp_year, issue_pp=ipp)
    else:
        J.update(z_pp=J["z_all"], year_pp=year, issue_pp=issue)
    return J


def pool(J, Y):
    """Normal scores of the earlier years from which exp_episodes.py estimates the copula of year Y."""
    same = J["year"] < Y
    if same.sum() >= 100:
        return J["z_all"][same], J["issue"][same], "same meteorology"
    sel = J["year_pp"] < Y
    return J["z_pp"][sel], J["issue_pp"][sel], "ERA5 (perfect prognosis)"


def obs_series():
    obs = load_city()["pm25"]
    return obs[obs.index >= pd.Timestamp("2018-01-01")]


def simulate(J, thresholds=(120.0, 250.0)):
    """Daily probabilities that all three days exceed c for ind, gauss, gauss_s and emp, as exp_episodes.main."""
    obs = obs_series()
    out = {}
    for Y in TEST:
        s = J["year"] == Y
        if not s.any():
            continue
        zz, ii, _ = pool(J, Y)
        win = np.isin(ii.month, EE.WINTER)
        R = EE.corr(zz)
        Rw, Rs = EE.corr(zz[win]), EE.corr(zz[~win])
        rng = np.random.default_rng(Y)
        G = rng.standard_normal((s.sum(), M, 3))
        iw = np.isin(J["issue"][s].month, EE.WINTER)
        levels = {"ind": stats.norm.cdf(G),
                  "gauss": stats.norm.cdf(G @ np.linalg.cholesky(R).T),
                  "gauss_s": stats.norm.cdf(np.where(iw[:, None, None], G @ np.linalg.cholesky(Rw).T,
                                                     G @ np.linalg.cholesky(Rs).T)),
                  "emp": EE.emp_levels(J["issue"][s], obs, M, rng)}
        for c, U in levels.items():
            X = np.stack([EE.icdf(J["q"][s, h], U[:, :, h]) for h in range(3)], axis=2)
            for thr in thresholds:
                out.setdefault((c, thr), []).append(((X > thr).sum(axis=2) == 3).mean(axis=1))
    return {k: np.concatenate(v) for k, v in out.items()}


def marginal_exceed(J, c, scale=None):
    """n x 3 marginal probabilities P(X_h > c) of analyze_main.exceed_prob (no clipping). scale (n x 3) multiplies
    the forecast quantiles, X' = scale X; with linear interpolation and the matched exponential tails this scales the
    whole distribution, so P(X' > c) = P(X > c / scale)."""
    from analyze_main import exceed_prob
    q = J["q"]
    P = np.empty((len(q), 3))
    for h in range(3):
        if scale is None:
            P[:, h] = exceed_prob(q[:, h], EE.TAUS, c)
            continue
        for a in np.unique(scale[:, h]):
            s = scale[:, h] == a
            P[s, h] = exceed_prob(q[s, h], EE.TAUS, c / a)
    return P


def year_corr(J):
    """Correlation matrix of the Gaussian copula for every test year."""
    return {Y: EE.corr(pool(J, Y)[0]) for Y in TEST if (J["year"] == Y).any()}


def bvn_cdf(h, k, rho):
    """Bivariate standard normal distribution function P(X <= h, Y <= k) with correlation rho, through Owen's T
    function (Owen 1956), vectorised; exact to rounding (checked against scipy to 2e-16)."""
    h, k, rho = np.broadcast_arrays(np.asarray(h, float), np.asarray(k, float), np.asarray(rho, float))
    h = np.where(np.abs(h) < 1e-10, 1e-10, h)
    k = np.where(np.abs(k) < 1e-10, 1e-10, k)
    s = np.sqrt(1 - rho ** 2)
    ah, ak = (k / h - rho) / s, (h / k - rho) / s
    beta = np.where(h * k > 0, 0.0, 0.5)
    return 0.5 * ndtr(h) + 0.5 * ndtr(k) - owens_t(h, ah) - owens_t(k, ak) - beta


_XG, _WG = np.polynomial.legendre.leggauss(400)


def tvn_upper(z, R):
    """P(Z_1 > z_1, Z_2 > z_2, Z_3 > z_3) for rows z (n x 3) and correlation R: Gauss-Legendre integral over
    u = Phi(x) of the bivariate orthant of the two other variables given the first, the variable with the largest
    threshold taken first (relative error below 1e-4 against scipy's multivariate normal, abseps 1e-10)."""
    z = np.atleast_2d(np.asarray(z, float))
    out = np.empty(len(z))
    first = np.argmax(z, axis=1)
    for f in range(3):
        s = first == f
        if not s.any():
            continue
        o = [f] + [j for j in range(3) if j != f]
        Rp = R[np.ix_(o, o)]
        a, b, c = z[s][:, o[0]], z[s][:, o[1]], z[s][:, o[2]]
        r12, r13, r23 = Rp[0, 1], Rp[0, 2], Rp[1, 2]
        s2, s3 = np.sqrt(1 - r12 ** 2), np.sqrt(1 - r13 ** 2)
        rp = (r23 - r12 * r13) / (s2 * s3)
        lo = ndtr(a)
        u = lo[:, None] + (1 - lo[:, None]) * (_XG[None, :] + 1) / 2
        w = (1 - lo[:, None]) / 2 * _WG[None, :]
        x = ndtri(np.clip(u, 1e-16, 1 - 1e-16))
        g = bvn_cdf(-(b[:, None] - r12 * x) / s2, -(c[:, None] - r13 * x) / s3, rp)
        out[s] = (w * g).sum(axis=1)
    return np.clip(out, 0.0, 1.0)


def orthant(P, R, days):
    """Gaussian-copula probability that every day in `days` (indices 0..2) exceeds its threshold, given the marginal
    exceedance probabilities P (n x 3) and the correlation R: P(Z_d > z_d for all d), z = Phi^-1(1 - P)."""
    d = list(days)
    if len(d) == 1:
        return P[:, d[0]].copy()
    z = ndtri(np.clip(1 - P[:, d], 1e-300, 1 - 1e-16))
    if len(d) == 2:
        r = R[d[0], d[1]]
        return np.clip(bvn_cdf(-z[:, 0], -z[:, 1], r), 0.0, 1.0)
    return tvn_upper(z, R[np.ix_(d, d)])


def exact_event(J, P, days, copula):
    """Daily probability of the joint event over `days` under 'ind' or 'gauss' (the per-year correlation)."""
    if copula == "ind":
        return np.prod(P[:, list(days)], axis=1)
    out = np.full(len(P), np.nan)
    for Y, R in year_corr(J).items():
        s = J["year"] == Y
        out[s] = orthant(P[s], R, days)
    return out
