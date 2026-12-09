"""New-learner candidates of the hybrid screen (supplementary section S2, table S7), seed 0, same predictors and rolling origin
as LightGBM-log (target years 2020-2023, ERA5 meteorology). Settings fixed before the run:
  c15 ThreshCDF   one LightGBM binary model on rows stacked over 24 thresholds (15-700 ug/m3, log-spaced, 120 and 250
                  included), log threshold as a feature with a +1 monotone constraint, rows weighted by the threshold
                  spacing in ug/m3 (discretised CRPS); CDF inverted at the 19 levels in log space
  c16 chain       12 thresholds (30-600 ug/m3, 120 and 250 included); P(y > c1) on all rows and
                  P(y > c_k | y > c_k-1) on the rows above c_k-1 (log loss); survival as the product
  c17 loc-scale   location: LightGBM L2 on log PM with all predictors; scale: LightGBM L2 on log |out-of-fold residual|
                  (3 time blocks) with the meteorological and calendar predictors only; Student-t with 5 d.o.f.
  c18 engression  MLP 9-64-64-1 trained with the energy score on the out-of-fold LightGBM-log median (leave one year
                  out), target-day log ventilation, log1p precipitation and 3-day fires with noise of 0.25 standard
                  deviations added before the network, season, log PM of D and two standard-normal noise inputs;
                  monotonicity not imposed; 500 draws per forecast
  c19 PoolLeaf    mechanism check: median model (tau 0.5) on station rows (37 stations, own PM lags) and city rows,
                  station as a categorical feature; leaf values re-estimated on city rows tree by tree as the
                  learning rate times the median of the city residuals in the leaf (>= 3 rows, else 0); check = mean
                  pinball loss of the city median against base0, continue if <= -2 % at h = 2 and 3
  c20 LeadHier    mechanism check: LightGBM-log quantiles of the log mean of D+1..D+3 and of D+2..D+3 (predictors of
                  h = 3), calibrated like the daily forecasts; check = CRPS of the path mean against the bottom-up
                  path mean of the calibrated base0 daily forecasts joined by a Gaussian copula fitted on the
                  PITs of the previous year's raw base0 forecasts (2000 draws), continue if <= -2 % for both means
Usage: python -I src/smoke_learners.py c15,c16,...
"""
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from analyze_main import crps_from_quantiles  # noqa: E402
from common import INTERIM, load_city, load_hourly_matrices, target_mask  # noqa: E402
from experiment import PARAMS, assemble, load_fires  # noqa: E402
from smoke_lib import K, KEYS, OUT, QC, SCORED, TAUS, YEARS, ZC, calib, fit_lgb_quantiles, record  # noqa: E402

warnings.filterwarnings("ignore")
P2 = dict(PARAMS, n_jobs=2)


def setup(h):
    city = load_city()
    mats = load_hourly_matrices()
    fires = load_fires(city.index)
    X = assemble(city, mats, h, None, fires)[0]
    y = city["pm25"].shift(-h)
    return city, X, y


def masks(idx, h, y, Y):
    tr = target_mask(idx, h, "2018-01-01", f"{Y - 1}-12-31") & y.notna().to_numpy()
    te = target_mask(idx, h, f"{Y}-01-01", f"{Y}-12-31") & y.notna().to_numpy()
    return tr, te


def out_frame(idx, h, y, te, Y, Z):
    df = pd.DataFrame({"issue": idx[te], "target": (idx + pd.Timedelta(days=h))[te], "year": Y, "mode": "pp",
                       "h": h, "y": y[te].to_numpy()})
    Z = np.sort(Z, axis=1)
    for k in range(K):
        df[f"z{k}"] = Z[:, k]
    return df


def invert_cdf(F, lnc, lo, hi):
    """Quantiles at TAUS from CDF values F (n x J) at log thresholds lnc, with F = 0 at lo and 1 at hi."""
    F = np.maximum.accumulate(np.clip(F, 0, 1), axis=1)
    grid = np.r_[lo, lnc, hi]
    Z = np.empty((len(F), K))
    for i in range(len(F)):
        Fi = np.r_[0.0, F[i], 1.0] + np.arange(len(grid)) * 1e-9
        Z[i] = np.interp(TAUS, Fi, grid)
    return Z


# ----------------------------------------------------------------------------- C15
def thresholds(lo, hi, n):
    c = np.exp(np.linspace(np.log(lo), np.log(hi), n))
    for v in (120.0, 250.0):
        c[np.argmin(np.abs(c - v))] = v
    return np.sort(c)


def c15(h):
    city, X, y = setup(h)
    idx = city.index
    c = thresholds(15.0, 700.0, 24)
    lnc = np.log(c)
    wj = np.gradient(c)
    wj = wj / wj.mean()
    mono = [0] * X.shape[1] + [1]
    rows = []
    for Y in YEARS:
        tr, te = masks(idx, h, y, Y)
        Xtr, ytr = X[tr].to_numpy(), y[tr].to_numpy()
        n, J = len(Xtr), len(c)
        A = np.column_stack([np.repeat(Xtr, J, axis=0), np.tile(lnc, n)])
        lab = (np.repeat(ytr, J) <= np.tile(c, n)).astype(int)
        m = lgb.LGBMClassifier(objective="binary", random_state=0, monotone_constraints=mono, **P2)
        m.fit(A, lab, sample_weight=np.tile(wj, n))
        Xte = X[te].to_numpy()
        B = np.column_stack([np.repeat(Xte, J, axis=0), np.tile(lnc, len(Xte))])
        F = m.predict_proba(B)[:, 1].reshape(len(Xte), J)
        rows.append(out_frame(idx, h, y, te, Y, invert_cdf(F, lnc, np.log(5.0), np.log(1000.0))))
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------- C16
def c16(h):
    city, X, y = setup(h)
    idx = city.index
    c = thresholds(30.0, 600.0, 12)
    rows = []
    for Y in YEARS:
        tr, te = masks(idx, h, y, Y)
        Xtr, ytr, Xte = X[tr], y[tr].to_numpy(), X[te]
        S = np.ones(len(Xte))
        F = np.zeros((len(Xte), len(c)))
        for j, cj in enumerate(c):
            sub = np.ones(len(ytr), dtype=bool) if j == 0 else ytr > c[j - 1]
            lab = (ytr[sub] > cj).astype(int)
            if sub.sum() < 30 or lab.min() == lab.max():
                p = np.full(len(Xte), (lab.sum() + 0.5) / (len(lab) + 1.0))
            else:
                m = lgb.LGBMClassifier(objective="binary", random_state=0, **P2).fit(Xtr[sub], lab)
                p = m.predict_proba(Xte)[:, 1]
            S = S * p
            F[:, j] = 1 - S
        rows.append(out_frame(idx, h, y, te, Y, invert_cdf(F, np.log(c), np.log(5.0), np.log(1000.0))))
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------- C17
def mixing_cols(X):
    pre = ("f_logV", "logV", "f_rhg", "rhg_", "f_era_", "era_", "f_precip", "f_doy")
    return [c for c in X.columns if c.startswith(pre)]


def c17(h, nu=5.0):
    city, X, y = setup(h)
    idx = city.index
    z = np.log(y)
    cols = mixing_cols(X)
    rng = np.random.default_rng(0)
    elog = float(np.mean(np.log(np.abs(stats.t.rvs(nu, size=1_000_000, random_state=rng)))))
    tq = stats.t.ppf(TAUS, nu)
    rows = []
    for Y in YEARS:
        tr, te = masks(idx, h, y, Y)
        itr = np.where(tr)[0]
        mu_oof = np.full(len(idx), np.nan)
        for blk in np.array_split(itr, 3):
            fit = np.setdiff1d(itr, blk)
            m = lgb.LGBMRegressor(objective="regression", random_state=0, **P2).fit(X.iloc[fit], z.iloc[fit])
            mu_oof[blk] = m.predict(X.iloc[blk])
        mloc = lgb.LGBMRegressor(objective="regression", random_state=0, **P2).fit(X[tr], z[tr])
        r = np.log(np.abs(z.to_numpy()[tr] - mu_oof[tr]) + 1e-3)
        msc = lgb.LGBMRegressor(objective="regression", random_state=0, **P2).fit(X.loc[tr, cols], r)
        mu = mloc.predict(X[te])
        sig = np.exp(msc.predict(X.loc[te, cols]) - elog)
        rows.append(out_frame(idx, h, y, te, Y, mu[:, None] + sig[:, None] * tq[None, :]))
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------- C18
def median_model(Xtr, ztr):
    return lgb.LGBMRegressor(objective="quantile", alpha=0.5, random_state=0, **P2).fit(Xtr, ztr)


def c18(h, s_noise=0.25, draws=500, epochs=400):
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(0)
    city, X, y = setup(h)
    idx = city.index
    z = np.log(y)
    tyear = (idx + pd.Timedelta(days=h)).year
    drv = pd.DataFrame({"lv": X["f_logVge"], "pr": np.log1p(X["f_era_precip"]), "fi": X["logfires_sum3"]})
    oth = pd.DataFrame({"s": X["f_doy_sin"], "c": X["f_doy_cos"], "lp": np.log(X["pm25_l0"])})
    rows = []
    for Y in YEARS:
        tr, te = masks(idx, h, y, Y)
        tr = tr & drv.notna().all(axis=1).to_numpy() & oth.notna().all(axis=1).to_numpy()
        mhat = np.full(len(idx), np.nan)
        for Yi in range(2018, Y):
            inner = tr & (tyear == Yi)
            fit = tr & (tyear != Yi)
            mhat[inner] = median_model(X[fit], z[fit]).predict(X[inner])
        mhat[te] = median_model(X[tr], z[tr]).predict(X[te])
        D = np.column_stack([mhat, drv.to_numpy(), oth.to_numpy()])
        mu, sd = np.nanmean(D[tr], axis=0), np.nanstd(D[tr], axis=0) + 1e-9
        zm, zs = z[tr].mean(), z[tr].std()
        Dtr = torch.tensor((D[tr] - mu) / sd, dtype=torch.float32)
        ytr = torch.tensor(((z[tr] - zm) / zs).to_numpy(), dtype=torch.float32)[:, None]
        net = torch.nn.Sequential(torch.nn.Linear(9, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(),
                                  torch.nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)

        def sample(Din, n_rep=1):
            Dr = Din.repeat(n_rep, 1)
            noise = torch.zeros_like(Dr)
            noise[:, 1:4] = s_noise * torch.randn(len(Dr), 3)
            eps = torch.randn(len(Dr), 2)
            return net(torch.cat([Dr + noise, eps], dim=1))
        for _ in range(epochs):
            opt.zero_grad()
            g1, g2 = sample(Dtr), sample(Dtr)
            loss = ((g1 - ytr).abs() + (g2 - ytr).abs()).mean() / 2 - 0.5 * (g1 - g2).abs().mean()
            loss.backward()
            opt.step()
        Dte = np.where(np.isfinite(D[te]), D[te], mu)
        with torch.no_grad():
            g = sample(torch.tensor((Dte - mu) / sd, dtype=torch.float32), draws).numpy().reshape(draws, -1)
        Z = np.quantile(g * zs + zm, TAUS, axis=0).T
        rows.append(out_frame(idx, h, y, te, Y, Z))
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------- C19
def station_rows(city, X, h):
    st = pd.read_parquet(INTERIM / "daily_station.parquet", columns=["station_id", "date", "pm25", "pm25_last6h"])
    st["date"] = pd.to_datetime(st["date"])
    own = [f"pm25_l{k}" for k in range(7)] + ["pm25_last6h_l0", "pm25_ma3", "pm25_ma7"]
    frames = []
    for sid, g in st.groupby("station_id"):
        s = g.set_index("date")["pm25"].reindex(city.index)
        l6 = g.set_index("date")["pm25_last6h"].reindex(city.index)
        F = X.copy()
        for k in range(7):
            F[f"pm25_l{k}"] = s.shift(k)
        F["pm25_last6h_l0"] = l6
        F["pm25_ma3"] = s.rolling(3, min_periods=2).mean()
        F["pm25_ma7"] = s.rolling(7, min_periods=4).mean()
        F["sid"] = int(sid)
        F["yt"] = s.shift(-h)
        frames.append(F[F[own[0]].notna()])
    return pd.concat(frames)


def c19(h):
    city, X, y = setup(h)
    idx = city.index
    S = station_rows(city, X, h)
    Xc = X.copy()
    Xc["sid"] = 0
    tdate_s = S.index + pd.Timedelta(days=h)
    base = pd.read_parquet(OUT / f"raw_base0_h{h}.parquet")
    res = []
    for Y in YEARS[1:]:
        tr, te = masks(idx, h, y, Y)
        str_ = (tdate_s >= pd.Timestamp("2018-01-01")) & (tdate_s <= pd.Timestamp(f"{Y - 1}-12-31")) & \
            S["yt"].notna().to_numpy()
        P = pd.concat([S.loc[str_].drop(columns="yt"), Xc[tr]])
        lab = np.r_[np.log(S.loc[str_, "yt"].to_numpy()), np.log(y[tr].to_numpy())]
        m = lgb.LGBMRegressor(objective="quantile", alpha=0.5, random_state=0, **P2)
        m.fit(P, lab, categorical_feature=["sid"])
        bst = m.booster_
        L_tr = bst.predict(Xc[tr], pred_leaf=True)
        L_te = bst.predict(Xc[te], pred_leaf=True)
        ytr = np.log(y[tr].to_numpy())
        F_tr = np.full(len(ytr), np.median(ytr))
        F_te = np.full(L_te.shape[0], np.median(ytr))
        lr = P2["learning_rate"]
        for t in range(L_tr.shape[1]):
            r = ytr - F_tr
            vals = {}
            for leaf in np.unique(L_tr[:, t]):
                sel = L_tr[:, t] == leaf
                vals[leaf] = lr * np.median(r[sel]) if sel.sum() >= 3 else 0.0
            F_tr += np.array([vals[v] for v in L_tr[:, t]])
            F_te += np.array([vals.get(v, 0.0) for v in L_te[:, t]])
        pooled_raw = m.predict(Xc[te])
        yte = np.log(y[te].to_numpy())
        b = base[base["year"] == Y].set_index("issue")["z9"].reindex(idx[te]).to_numpy()

        def pin(q):
            u = yte - q
            return np.nanmean(np.maximum(0.5 * u, -0.5 * u))
        res.append({"h": h, "year": Y, "n": len(yte), "pin_leaf": pin(F_te), "pin_pooled": pin(pooled_raw),
                    "pin_base0": pin(b)})
    return pd.DataFrame(res)


# ----------------------------------------------------------------------------- C20
def pit_from_q(y, q):
    """PIT of y under piecewise-linear quantiles in log space with linear tails to 0 and 1."""
    lz, ly = np.log(q), np.log(y)
    out = np.empty(len(y))
    for i in range(len(y)):
        zr = lz[i]
        lo = zr[0] - (zr[1] - zr[0]) * TAUS[0] / (TAUS[1] - TAUS[0])
        hi = zr[-1] + (zr[-1] - zr[-2]) * (1 - TAUS[-1]) / (TAUS[-1] - TAUS[-2])
        out[i] = np.interp(ly[i], np.r_[lo, zr, hi], np.r_[0.0, TAUS, 1.0])
    return np.clip(out, 1e-4, 1 - 1e-4)


def qf_from_u(u, q):
    lz = np.log(q)
    out = np.empty(u.shape)
    for i in range(q.shape[0]):
        zr = lz[i]
        lo = zr[0] - (zr[1] - zr[0]) * TAUS[0] / (TAUS[1] - TAUS[0])
        hi = zr[-1] + (zr[-1] - zr[-2]) * (1 - TAUS[-1]) / (TAUS[-1] - TAUS[-2])
        out[:, i] = np.interp(u[:, i], np.r_[0.0, TAUS, 1.0], np.r_[lo, zr, hi])
    return np.exp(out)


def c20(draws=2000):
    city = load_city()
    mats = load_hourly_matrices()
    fires = load_fires(city.index)
    idx = city.index
    X3 = assemble(city, mats, 3, None, fires)[0]
    pm = city["pm25"]
    targets = {"m123": (pm.shift(-1) + pm.shift(-2) + pm.shift(-3)) / 3, "m23": (pm.shift(-2) + pm.shift(-3)) / 2}
    cal = {h: calib(pd.read_parquet(OUT / f"raw_base0_h{h}.parquet"), h) for h in (1, 2, 3)}
    res = []
    for name, agg in targets.items():
        hs = (1, 2, 3) if name == "m123" else (2, 3)
        z = np.log(agg)
        rows = []
        for Y in YEARS:
            tr = target_mask(idx, 3, "2018-01-01", f"{Y - 1}-12-31") & agg.notna().to_numpy()
            te = target_mask(idx, 3, f"{Y}-01-01", f"{Y}-12-31") & agg.notna().to_numpy()
            q = fit_lgb_quantiles(X3[tr], z[tr], X3[te])
            df = pd.DataFrame({"issue": idx[te], "target": (idx + pd.Timedelta(days=3))[te], "year": Y,
                               "mode": "pp", "h": 3, "y": agg[te].to_numpy()})
            q = np.sort(q, axis=1)
            for k in range(K):
                df[f"z{k}"] = q[:, k]
            rows.append(df)
        raw = pd.concat(rows, ignore_index=True)
        raw.to_parquet(OUT / f"raw_c20_{name}.parquet", index=False)
        ca = calib(raw, 3)
        ca = ca[ca["year"].isin(SCORED)].set_index("issue")
        # bottom-up: calibrated daily forecasts joined by a Gaussian copula from the previous year's PITs
        J = None
        for h in hs:
            c = cal[h].set_index("issue")[["year", "y"] + QC].add_suffix(f"_{h}")
            J = c if J is None else J.join(c, how="inner")
        J = J.join(ca[["y"] + QC].add_prefix("agg_"), how="inner")
        rng = np.random.default_rng(0)
        crps_bu, crps_ag = [], []
        raw0 = {h: pd.read_parquet(OUT / f"raw_base0_h{h}.parquet").set_index("issue") for h in hs}
        for Y in SCORED:
            # copula from the PITs of the previous year's raw daily forecasts (2020 has no calibrated forecasts)
            prev = pd.concat([raw0[h].loc[raw0[h]["year"] == Y - 1, ["y"] + ZC].add_suffix(f"_{h}") for h in hs],
                             axis=1, join="inner")
            Zp = np.column_stack([stats.norm.ppf(pit_from_q(prev[f"y_{h}"].to_numpy(),
                                                            np.exp(prev[[f"{c}_{h}" for c in ZC]].to_numpy())))
                                  for h in hs])
            R = np.corrcoef(Zp.T)
            cur = J[J[f"year_{hs[0]}"] == Y]
            G = rng.multivariate_normal(np.zeros(len(hs)), R, size=draws)
            U = stats.norm.cdf(G)
            sims = np.zeros((draws, len(cur)))
            for j, h in enumerate(hs):
                Q = cur[[f"{c}_{h}" for c in QC]].to_numpy()
                sims += qf_from_u(np.repeat(U[:, [j]], len(cur), axis=1), Q) / len(hs)
            qbu = np.quantile(sims, TAUS, axis=0).T
            yv = cur["agg_y"].to_numpy()
            crps_bu.append(crps_from_quantiles(yv, qbu, TAUS))
            crps_ag.append(crps_from_quantiles(yv, cur[[f"agg_{c}" for c in QC]].to_numpy(), TAUS))
        a, b = np.concatenate(crps_ag), np.concatenate(crps_bu)
        res.append({"target": name, "n": len(a), "crps_agg": a.mean(), "crps_bottom_up": b.mean(),
                    "rel": a.mean() / b.mean() - 1})
    return pd.DataFrame(res)


def job(args):
    c, h = args
    t0 = time.time()
    out = globals()[c](h)
    out.to_parquet(OUT / f"tmp_{c}_h{h}.parquet", index=False)
    return c, h, round(time.time() - t0)


def main(which="c15,c16,c17,c18,c19,c20"):
    cs = [c for c in which.split(",") if c]
    per_h = [c for c in cs if c != "c20"]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for c, h, secs in pool.map(job, [(c, h) for c in per_h for h in (1, 2, 3)]):
            print(f"{c} h={h} {secs} s (elapsed {time.time() - t0:.0f} s)", flush=True)
    for c in per_h:
        parts = {h: pd.read_parquet(OUT / f"tmp_{c}_h{h}.parquet") for h in (1, 2, 3)}
        if c == "c19":
            r = pd.concat(parts.values(), ignore_index=True)
            r.to_csv(OUT / "c19_check.csv", index=False)
            g = r.groupby("h")[["pin_leaf", "pin_pooled", "pin_base0"]].mean()
            g["rel_leaf"] = g["pin_leaf"] / g["pin_base0"] - 1
            g["rel_pooled"] = g["pin_pooled"] / g["pin_base0"] - 1
            print("c19 check (median pinball, 2021-2023):\n", g.round(4).to_string(), flush=True)
        else:
            record(c, "a", parts, "base0", note=c)
    if "c20" in cs:
        r = c20()
        r.to_csv(OUT / "c20_check.csv", index=False)
        print("c20 check:\n", r.round(4).to_string(), flush=True)
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:2])
