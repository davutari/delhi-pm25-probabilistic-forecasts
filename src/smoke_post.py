"""Candidates of the hybrid screen that post-process stored forecasts (supplementary section S2, table S7); no LightGBM refit.

All work in log-PM2.5 space on the stored out-of-sample raw quantiles of the main run (ERA5 meteorology, 2020-2023)
and are then calibrated like LightGBM-log (CQR from the candidate's previous year plus ACI), except C3, which
replaces the calibration layer. Settings fixed before the run:
  C1 combination   (a) equal Vincentization of log and qrf; (b) exponentially weighted aggregation per quantile level
                   over log, qrf, vbox, cnnbilstm, tide with the gradient trick (linearised pinball loss),
                   forgetting 0.99, learning rate sqrt(8 ln M / 100) / 0.6 = 0.60; (c) (b) with separate weights below
                   and above the 2018-2019 median of the target-day log ventilation
  C2 QRA-Vent      linear quantile regression (HiGHS) of log y on the members' log quantiles at the same level, trained
                   on the members' forecasts of 2020..Y-1; (a) no penalty; (b) plus centred target-day log ventilation
                   and its products with the members, L1 penalty 0.005; scored on 2022-2023
  C3 conformal PID (a) ACI plus a proportional term and a tan-saturated integrator, small-signal slope equal to the ACI
                   step at t = 365 and saturation at 20 net misses, argument clipped at 1.4 rad; (b) ACI on the
                   residual of a linear quantile scorecaster (target-day log ventilation, humidity factor, last known
                   median score) fitted on the previous year; (c) (b) with a kernel (S-map order 0, theta 2) weighted
                   quantile of the previous year's scores in that state space
  C4 Heffernan-Tawn on days with y_D above the training 0.9 quantile, Laplace margins (empirical with GPD above the
                   0.95 quantile), a and b by Gaussian working likelihood, empirical residuals; quantiles above the
                   median (a) replaced by or (b) averaged in log space with the conditional quantiles
  C5 AnEn-Gate     25 analogs within +-45 days of year, state = target-day log ventilation, humidity factor, log1p
                   precipitation, 3-day fires, log PM of D, its 3-day mean, log ventilation of D (standardised on
                   2018-2019); outcomes scaled by (V_analog / V_target)^0.3; linear pool with the LightGBM-log CDF,
                   (a) weight 0.25, (b) weight 0.5 exp(-d / d_med)
  C6 GPD tail      GPD above the stored 0.8 quantile, log scale linear in target-day log ventilation and humidity
                   factor, shape shared in (-0.5, 0.5), fitted on exceedances of 2020..Y-1; levels 0.85-0.95 replaced;
                   scored on 2022-2023
Usage: python -I src/smoke_post.py c1,c2,c3,c4,c5,c6
"""
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import optimize, stats  # noqa: E402
from sklearn.linear_model import QuantileRegressor  # noqa: E402

from analyze_main import cqr_offsets  # noqa: E402
from common import load_city, load_hourly_matrices  # noqa: E402
from experiment import assemble, load_fires  # noqa: E402
from smoke_lib import ETAS, K, KEYS, MEMBERS, QC, TAUS, ZC, members, record, stored  # noqa: E402

warnings.filterwarnings("ignore")
_X = {}


def feats(h):
    if h not in _X:
        city = load_city()
        X = assemble(city, load_hourly_matrices(), h, None, load_fires(city.index))[0]
        _X[h] = (city, X)
    return _X[h]


def frame(keys, Z):
    df = keys.copy()
    Z = np.sort(Z, axis=1)
    for k in range(K):
        df[f"z{k}"] = Z[:, k]
    return df


def known_order(df):
    """Issue order and, for each forecast, the forecasts whose outcome is known at its issue (target <= issue)."""
    issue, target = df["issue"].to_numpy(), df["target"].to_numpy()
    order = np.argsort(issue, kind="stable")
    by_target = np.argsort(target, kind="stable")
    return issue, target, order, by_target


# ----------------------------------------------------------------------------- C1
def ewa(keys, zs, names, regime=None, eta=0.60, rho=0.99):
    Z = np.stack([zs[n] for n in names], axis=0)  # M x n x K
    M = len(names)
    ly = np.log(keys["y"].to_numpy())
    issue, target, order, by_target = known_order(keys)
    nreg = 1 if regime is None else 2
    reg = np.zeros(len(keys), dtype=int) if regime is None else regime
    R = np.zeros((nreg, M, K))
    out = np.zeros((len(keys), K))
    used_w = np.zeros((len(keys), M, K))
    done = np.zeros(len(keys), dtype=bool)
    ptr = 0
    for i in order:
        while ptr < len(by_target) and target[by_target[ptr]] <= issue[i]:
            j = by_target[ptr]
            if done[j]:
                w = used_w[j]
                xhat = (w * Z[:, j, :]).sum(axis=0)
                g = (ly[j] < xhat).astype(float) - TAUS
                r = g[None, :] * (xhat[None, :] - Z[:, j, :])
                R[reg[j]] = rho * R[reg[j]] + r
            ptr += 1
        a = eta * R[reg[i]]
        w = np.exp(a - a.max(axis=0, keepdims=True))
        w = w / w.sum(axis=0, keepdims=True)
        used_w[i] = w
        out[i] = (w * Z[:, i, :]).sum(axis=0)
        done[i] = True
    return out, used_w


def c1():
    arms = {"a": {}, "b": {}, "c": {}}
    wsum = {}
    for h in (1, 2, 3):
        keys, zs = members(h, ("log", "qrf"))
        arms["a"][h] = frame(keys, 0.5 * (zs["log"] + zs["qrf"]))
        keys, zs = members(h, MEMBERS)
        zb, wb = ewa(keys, zs, MEMBERS)
        arms["b"][h] = frame(keys, zb)
        city, X = feats(h)
        lv = X["f_logVge"].reindex(keys["issue"]).to_numpy()
        med = X["f_logVge"].loc["2018-01-01":"2019-12-31"].median()
        zc, wc = ewa(keys, zs, MEMBERS, regime=(lv > med).astype(int))
        arms["c"][h] = frame(keys, zc)
        sel = keys["year"].isin((2021, 2022, 2023)).to_numpy()
        wsum[h] = dict(zip(MEMBERS, wb[sel].mean(axis=(0, 2)).round(3)))
    print("mean EWA weights 2021-2023 (b):", wsum, flush=True)
    for arm, raws in arms.items():
        record("c1", arm, raws, "stored", note="combination")


# ----------------------------------------------------------------------------- C2
def c2():
    arms = {"a": {}, "b": {}}
    for h in (1, 2, 3):
        keys, zs = members(h, MEMBERS)
        city, X = feats(h)
        lv = X["f_logVge"].reindex(keys["issue"]).to_numpy()
        ly = np.log(keys["y"].to_numpy())
        yr = keys["year"].to_numpy()
        for arm in arms:
            Zout = np.full((len(keys), K), np.nan)
            for Y in (2021, 2022, 2023):
                tr, te = (yr < Y) & np.isfinite(lv), yr == Y
                lvc = lv - np.nanmean(lv[tr])
                for k in range(K):
                    F = np.column_stack([zs[n][:, k] for n in MEMBERS])
                    if arm == "b":
                        F = np.column_stack([F, lvc] + [zs[n][:, k] * lvc for n in MEMBERS])
                    Fte = np.where(np.isfinite(F[te]), F[te], np.nanmean(F[tr], axis=0))
                    qr = QuantileRegressor(quantile=float(TAUS[k]), alpha=0.0 if arm == "a" else 0.005,
                                           solver="highs").fit(F[tr], ly[tr])
                    Zout[te, k] = qr.predict(Fte)
            ok = yr >= 2021
            arms[arm][h] = frame(keys[ok].reset_index(drop=True), Zout[ok])
    for arm, raws in arms.items():
        record("c2", arm, raws, "stored", years=(2022, 2023), note="QRA, scored 2022-2023")


# ----------------------------------------------------------------------------- C3
def last_median_score(df):
    """Score at the median level of the latest forecast whose target is the issue day (known at issue)."""
    s9 = np.log(df["y"].to_numpy()) - df["z9"].to_numpy()
    m = pd.Series(s9, index=df["target"].to_numpy())
    m = m[~m.index.duplicated()]
    return m.reindex(df["issue"].to_numpy()).fillna(0.0).to_numpy()


def pid_calibrate(raw, h, arm):
    eta = ETAS[f"log_h{h}"]
    city, X = feats(h)
    raw = raw.sort_values("issue").reset_index(drop=True)
    lv = X["f_logVge"].reindex(raw["issue"]).to_numpy()
    hu = X["f_rhg"].reindex(raw["issue"]).to_numpy()
    raw["lv"], raw["hu"] = np.nan_to_num(lv, nan=np.nanmedian(lv)), np.nan_to_num(hu, nan=np.nanmedian(hu))
    out = []
    t365 = 365.0
    csat = 20.0 * np.log(t365) / (t365 * np.pi / 2)
    ki = eta * t365 * csat / np.log(t365)
    for Y in (2021, 2022, 2023):
        prev, df = raw[raw["year"] == Y - 1].reset_index(drop=True), raw[raw["year"] == Y].reset_index(drop=True)
        zp, z = prev[ZC].to_numpy(), df[ZC].to_numpy()
        sp = np.log(prev["y"].to_numpy())[:, None] - zp
        s = np.log(df["y"].to_numpy())[:, None] - z
        shat_p, shat = np.zeros_like(sp), np.zeros_like(s)
        if arm in ("b", "c"):
            Fp = np.column_stack([prev["lv"], prev["hu"], last_median_score(prev)])
            F = np.column_stack([df["lv"], df["hu"], last_median_score(df)])
            if arm == "b":
                for k in range(K):
                    qr = QuantileRegressor(quantile=float(TAUS[k]), alpha=0.0, solver="highs").fit(Fp, sp[:, k])
                    shat_p[:, k], shat[:, k] = qr.predict(Fp), qr.predict(F)
            else:
                mu, sd = Fp.mean(axis=0), Fp.std(axis=0) + 1e-9
                A, B = (Fp - mu) / sd, (F - mu) / sd
                for tgt, Fq in ((shat_p, A), (shat, B)):
                    d = np.sqrt(((Fq[:, None, :] - A[None, :, :]) ** 2).sum(axis=2))
                    w = np.exp(-2.0 * d / d.mean(axis=1, keepdims=True))
                    for k in range(K):
                        o = np.argsort(sp[:, k])
                        cw = np.cumsum(w[:, o], axis=1)
                        cw = cw / cw[:, -1:]
                        idx = np.argmax(cw >= TAUS[k], axis=1)
                        tgt[:, k] = sp[o, k][idx]
        d0 = cqr_offsets(sp - shat_p, TAUS)
        r = s - shat  # tracked scores
        issue, target, order, by_target = known_order(df)
        used = np.zeros_like(s)
        done = np.zeros(len(df), dtype=bool)
        G = np.zeros(K)
        glast = np.zeros(K)
        t = 0
        d = d0.copy()
        ptr = 0
        for i in order:
            while ptr < len(by_target) and target[by_target[ptr]] <= issue[i]:
                j = by_target[ptr]
                if done[j]:
                    g = (r[j] > used[j]).astype(float) - (1 - TAUS)
                    G += g
                    glast = g
                    t += 1
                    if arm == "a":
                        x = np.clip(G * np.log(t + 1) / ((t + 1) * csat), -1.4, 1.4)
                        d = d0 + eta * glast + ki * np.tan(x)
                    else:
                        d = d + eta * g
                ptr += 1
            used[i] = d
            done[i] = True
        zcal = np.sort(z + shat + used, axis=1)
        res = df[KEYS].copy()
        qc = np.exp(zcal)
        for k in range(K):
            res[f"q{k}"] = qc[:, k]
        out.append(res)
    return pd.concat(out, ignore_index=True)


def c3():
    raws = {h: stored("log", h) for h in (1, 2, 3)}
    for arm in ("a", "b", "c"):
        cal = {h: pid_calibrate(raws[h], h, arm) for h in (1, 2, 3)}
        record("c3", arm, None, "stored", note="conformal PID", calibrated=cal)


# ----------------------------------------------------------------------------- C4
class Margin:
    """Empirical CDF with a GPD above the 0.95 quantile (fitted by MLE), for Laplace transforms."""

    def __init__(self, x):
        self.x = np.sort(x[np.isfinite(x)])
        self.u = np.quantile(self.x, 0.95)
        e = self.x[self.x > self.u] - self.u
        xi, _, sc = stats.genpareto.fit(e, floc=0.0)
        xi = float(np.clip(xi, -0.4, 0.4))
        self.xi, self.sc = (xi if abs(xi) > 1e-3 else 1e-3), float(sc)

    def cdf(self, v):
        v = np.asarray(v, dtype=float)
        n = len(self.x)
        F = np.searchsorted(self.x, v, side="right") / (n + 1)
        hi = v > self.u
        tail = 1 - 0.05 * np.clip(1 + self.xi * (v[hi] - self.u) / self.sc, 1e-12, None) ** (-1 / self.xi)
        F[hi] = tail
        return np.clip(F, 1e-6, 1 - 1e-6)

    def ppf(self, F):
        F = np.asarray(F, dtype=float)
        v = np.quantile(self.x, np.clip(F, 0, 1))
        hi = F > 0.95
        p = (1 - F[hi]) / 0.05
        v[hi] = self.u + self.sc / self.xi * (p ** (-self.xi) - 1)
        return v


def to_lap(F):
    return np.where(F < 0.5, np.log(2 * F), -np.log(2 * (1 - F)))


def from_lap(x):
    return np.where(x < 0, 0.5 * np.exp(x), 1 - 0.5 * np.exp(-x))


def ht_fit(xl, yl):
    def nll(p):
        a, b, mu, ls = p
        if not (-1 < a < 1 and b < 1):
            return 1e10
        m = a * xl + mu * xl ** b
        s = np.exp(ls) * xl ** b
        return np.sum(np.log(s) + 0.5 * ((yl - m) / s) ** 2)
    best = optimize.minimize(nll, x0=[0.5, 0.2, 0.0, 0.0], method="Nelder-Mead",
                             options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
    a, b = best.x[:2]
    zres = (yl - a * xl) / xl ** b
    return a, b, zres


def c4():
    arms = {"a": {}, "b": {}}
    city = load_city()
    pm = city["pm25"]
    for h in (1, 2, 3):
        d = stored("log", h)
        Z = d[ZC].to_numpy().copy()
        Zb = Z.copy()
        yD = pm.reindex(d["issue"]).to_numpy()
        nday = 0
        for Y in (2020, 2021, 2022, 2023):
            hist = pm.loc["2018-01-01":f"{Y - 1}-12-31"].dropna()
            mg = Margin(hist.to_numpy())
            pairs = pd.DataFrame({"x": pm, "y": pm.shift(-h)}).loc["2018-01-01":f"{Y - 1}-12-31"]
            pairs = pairs[(pairs.index + pd.Timedelta(days=h)) <= pd.Timestamp(f"{Y - 1}-12-31")].dropna()
            xl, yl = to_lap(mg.cdf(pairs["x"].to_numpy())), to_lap(mg.cdf(pairs["y"].to_numpy()))
            u = to_lap(np.array([0.9]))[0]
            m = xl > u
            a, b, zres = ht_fit(xl[m], yl[m])
            rows = np.where((d["year"].to_numpy() == Y) & np.isfinite(yD))[0]
            xt = to_lap(mg.cdf(yD[rows]))
            hit = rows[xt > u]
            nday += len(hit)
            for i in hit:
                x = to_lap(mg.cdf(np.array([yD[i]])))[0]
                ylq = a * x + x ** b * np.quantile(zres, TAUS[10:])
                zq = np.log(np.clip(mg.ppf(from_lap(ylq)), 1.0, None))
                Z[i, 10:] = zq
                Zb[i, 10:] = 0.5 * (Zb[i, 10:] + zq)
        print(f"C4 h={h}: HT days in 2020-2023 {nday}", flush=True)
        arms["a"][h] = frame(d[KEYS], Z)
        arms["b"][h] = frame(d[KEYS], Zb)
    for arm, raws in arms.items():
        record("c4", arm, raws, "stored", note="Heffernan-Tawn")


# ----------------------------------------------------------------------------- C5
STATE = ["f_logVge", "f_rhg", "f_era_precip", "logfires_sum3", "pm25_l0", "pm25_ma3", "logVge_l0"]


def lgb_cdf_grid(zrow, grid):
    lo = zrow[0] - (zrow[1] - zrow[0]) * TAUS[0] / (TAUS[1] - TAUS[0])
    hi = zrow[-1] + (zrow[-1] - zrow[-2]) * (1 - TAUS[-1]) / (TAUS[-1] - TAUS[-2])
    return np.interp(grid, np.r_[lo, zrow, hi], np.r_[0.0, TAUS, 1.0])


def c5(k=25, beta=0.3, win=45):
    arms = {"a": {}, "b": {}}
    for h in (1, 2, 3):
        city, X = feats(h)
        S = X[STATE].copy()
        S["f_era_precip"] = np.log1p(S["f_era_precip"])
        S["pm25_l0"], S["pm25_ma3"] = np.log(S["pm25_l0"]), np.log(S["pm25_ma3"])
        ref = S.loc["2018-01-01":"2019-12-31"]
        S = (S - ref.mean()) / ref.std()
        ly = np.log(city["pm25"].shift(-h))
        lv = X["f_logVge"]
        tdoy = (city.index + pd.Timedelta(days=h)).dayofyear.to_numpy()
        arch_ok = (S.notna().all(axis=1) & ly.notna()).to_numpy() & (city.index >= pd.Timestamp("2018-01-01"))
        d = stored("log", h)
        Zl = d[ZC].to_numpy()
        pos = city.index.get_indexer(d["issue"])
        Za, Zg, dbar = Zl.copy(), Zl.copy(), np.full(len(d), np.nan)
        cand_sets = []
        for r, p in enumerate(pos):
            if not np.isfinite(S.iloc[p]).all():
                cand_sets.append(None)
                continue
            known = arch_ok & (np.arange(len(city)) + h <= p)
            dd = np.abs(tdoy - tdoy[p])
            known &= np.minimum(dd, 365 - dd) <= win
            idx = np.where(known)[0]
            if len(idx) < k:
                cand_sets.append(None)
                continue
            dist = np.sqrt(((S.iloc[idx].to_numpy() - S.iloc[p].to_numpy()) ** 2).sum(axis=1))
            o = np.argsort(dist)[:k]
            vals = ly.iloc[idx[o]].to_numpy() + beta * (lv.iloc[idx[o]].to_numpy() - lv.iloc[p])
            dbar[r] = dist[o].mean()
            cand_sets.append(np.sort(vals))
        yrs = d["year"].to_numpy()
        for r in range(len(d)):
            vals = cand_sets[r]
            if vals is None:
                continue
            Y = yrs[r]
            prevd = dbar[(yrs < Y) & np.isfinite(dbar)] if Y > 2020 else dbar[(yrs == 2020) & np.isfinite(dbar)]
            wg = 0.5 * np.exp(-dbar[r] / np.median(prevd))
            grid = np.linspace(min(Zl[r, 0], vals[0]) - 1.0, max(Zl[r, -1], vals[-1]) + 1.0, 600)
            Fl = lgb_cdf_grid(Zl[r], grid)
            Fa = np.interp(grid, np.r_[vals[0] - 0.05, vals, vals[-1] + 0.05],
                           np.r_[0.0, (np.arange(1, k + 1) - 0.5) / k, 1.0])
            for w, Zt in ((0.25, Za), (wg, Zg)):
                Fm = (1 - w) * Fl + w * Fa
                Zt[r] = np.interp(TAUS, Fm, grid)
        arms["a"][h] = frame(d[KEYS], Za)
        arms["b"][h] = frame(d[KEYS], Zg)
    for arm, raws in arms.items():
        record("c5", arm, raws, "stored", note="AnEn-Gate")


# ----------------------------------------------------------------------------- C6
def c6(k0=15):
    raws = {}
    for h in (1, 2, 3):
        city, X = feats(h)
        d = stored("log", h)
        lv = X["f_logVge"].reindex(d["issue"]).to_numpy()
        hu = X["f_rhg"].reindex(d["issue"]).to_numpy()
        e = np.log(d["y"].to_numpy()) - d[f"z{k0}"].to_numpy()
        yr = d["year"].to_numpy()
        Z = d[ZC].to_numpy().copy()
        for Y in (2021, 2022, 2023):
            tr = (yr < Y) & (e > 0) & np.isfinite(lv) & np.isfinite(hu)
            mu = np.array([np.nanmean(lv[yr < Y]), np.nanmean(hu[yr < Y])])
            sd = np.array([np.nanstd(lv[yr < Y]), np.nanstd(hu[yr < Y])])
            C = np.column_stack([np.ones(tr.sum()), (lv[tr] - mu[0]) / sd[0], (hu[tr] - mu[1]) / sd[1]])
            ex = e[tr]

            def nll(p):
                b, xi = p[:3], p[3]
                s = np.exp(C @ b)
                if abs(xi) < 1e-6:
                    return np.sum(np.log(s) + ex / s)
                t = 1 + xi * ex / s
                if np.any(t <= 0):
                    return 1e10
                return np.sum(np.log(s) + (1 + 1 / xi) * np.log(t))
            fit = optimize.minimize(nll, x0=[np.log(ex.mean()), 0, 0, 0.05], method="L-BFGS-B",
                                    bounds=[(None, None)] * 3 + [(-0.5, 0.5)])
            b, xi = fit.x[:3], fit.x[3]
            te = yr == Y
            Ct = np.column_stack([np.ones(te.sum()), np.nan_to_num((lv[te] - mu[0]) / sd[0]),
                                  np.nan_to_num((hu[te] - mu[1]) / sd[1])])
            s = np.exp(Ct @ b)
            for k in range(k0 + 1, K):
                p = (TAUS[k] - TAUS[k0]) / (1 - TAUS[k0])
                Z[te, k] = Z[te, k0] + (s / xi * ((1 - p) ** (-xi) - 1) if abs(xi) > 1e-6 else -s * np.log(1 - p))
            print(f"C6 h={h} Y={Y}: n_exc {tr.sum()} xi {xi:.3f} beta {np.round(b, 3).tolist()}", flush=True)
        ok = yr >= 2021
        raws[h] = frame(d.loc[ok, KEYS].reset_index(drop=True), Z[ok])
    record("c6", "a", raws, "stored", years=(2022, 2023), note="GPD tail, scored 2022-2023")


def main(which="c1,c2,c3,c4,c5,c6"):
    for c in which.split(","):
        t0 = time.time()
        globals()[c]()
        print(f"{c} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:2])
