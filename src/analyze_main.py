"""Calibration (CQR, ACI) and evaluation of the main rolling-origin run.

Steps for each learner, horizon h and meteorology mode
1. Map learner-space quantiles z_ik to PM2.5 with the learner's monotone map T_i
     log, qrf : T(z) = exp(z)
     vbox     : T(z) = G_i (C_b + exp(z) V_i^-alpha), with V_i, G_i the meteorology used for that forecast
2. Conformity scores s_ik = T_i^{-1}(y_i) - z_ik, so that y_i <= T_i(z_ik + d) exactly when s_ik <= d.
3. CQR (XB115): static offsets from the previous year's scores, d_k = s_(ceil((n+1) tau_k)).
4. ACI-style quantile tracking (XB123): d_k <- d_k + eta (1{s_ik > d_ik} - (1 - tau_k)), applied when the
   outcome of a forecast is known, i.e. at the end of its target day; eta is chosen on 2021-2023.
5. Point, event, probabilistic metrics; Diebold-Mariano tests and moving-block bootstrap intervals.
6. Warning rule: an exceedance of c is forecast when P(C > c) >= p*_c, with p*_c the level of PSTAR_GRID that
   maximises the CSI of the learner on the validation years 2021-2023 (ERA5 meteorology); scored as w_* columns.

Usage: python -I src/analyze_main.py [main_dir]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from common import EPS, RESULTS, THRESHOLDS, event_metrics, load_city  # noqa: E402

ETAS = (0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16)  # 0.08 and 0.16 added before the main analysis: the smoke test chose the edge of the grid
LEARNERS = ("log", "qrf", "vbox")
DL_LEARNERS = ("cnnbilstm", "tide")
WINTER = (10, 11, 12, 1, 2)
VAL_YEARS = (2021, 2022, 2023)
TEST_START, NWP_START, END = "2024-01-01", "2024-03-15", "2026-09-30"
PSTAR_GRID = tuple(np.round(np.arange(0.05, 0.851, 0.05), 2))
ETA_MAX = 1.28  # rule fixed before the main analysis: if the best eta lies at the upper edge, double the grid edge


def select_eta(r, name, theta, taus, source):
    """Step size of the quantile tracking chosen by the CRPS on the validation years with ERA5 meteorology.
    If the best value is the largest of the grid, the grid is extended by doubling its largest value, up to ETA_MAX,
    so that the chosen value is interior. Returns (eta, validation CRPS, calibrated validation table, grid)."""
    grid, res = list(ETAS), {}
    sub = r[(r["mode"] == "pp") & r["year"].isin((2020,) + VAL_YEARS)]
    while True:
        for eta in grid:
            if eta in res:
                continue
            cal = calibrate(sub, name, theta, taus, eta, lambda Y: source(Y, "pp"))
            cal = cal[cal["year"].isin(VAL_YEARS)]
            q = cal[[f"q{k}" for k in range(len(taus))]].to_numpy()
            res[eta] = (float(crps_from_quantiles(cal["y"].to_numpy(), q, taus).mean()), cal)
        best = min(grid, key=lambda e: res[e][0])
        if best < max(grid) or max(grid) >= ETA_MAX:
            return best, res[best][0], res[best][1], grid
        grid.append(round(2 * max(grid), 4))


def choose_pstar(y, p, c):
    """Probability level that maximises the CSI of the warning 'P(C > c) >= p*' on the given days; ties go to the
    higher level, which raises fewer false alarms."""
    best = None
    for ps in PSTAR_GRID:
        csi = event_metrics(y, np.where(p >= ps, c + 1, c - 1), c)["csi"]
        csi = -1.0 if not np.isfinite(csi) else csi
        if best is None or csi >= best[1]:
            best = (float(ps), csi)
    return best[0]


# ----------------------------------------------------------------------------- transforms
def make_maps(name, df, theta):
    if name != "vbox":
        return (lambda z: np.exp(z)), (lambda c: np.log(np.maximum(c, EPS)))
    V, G = df["V"].to_numpy()[:, None], df["G"].to_numpy()[:, None]
    a, cb = theta["alpha"], theta["cb"]

    def fwd(z):
        return G * (cb + np.exp(z) * V ** (-a))

    def inv(c):
        return np.log(np.maximum(c / G - cb, EPS)) + a * np.log(V)
    return fwd, inv


# ----------------------------------------------------------------------------- calibration
def cqr_offsets(scores, taus):
    n = len(scores)
    s = np.sort(scores, axis=0)
    k = np.minimum(np.ceil((n + 1) * taus).astype(int), n) - 1
    return s[k, np.arange(len(taus))]


def aci_track(df, scores, d0, eta, taus):
    """Offsets used for each forecast; the outcome of forecast j updates the offsets for every forecast issued
    at the end of its target day or later (the observation of day t is known at the end of day t)."""
    issue = df["issue"].to_numpy()
    target = df["target"].to_numpy()
    order = np.argsort(issue, kind="stable")
    by_target = np.argsort(target, kind="stable")
    used = np.zeros_like(scores)
    done = np.zeros(len(df), dtype=bool)
    d = d0.copy()
    ptr = 0
    for i in order:
        while ptr < len(by_target) and target[by_target[ptr]] <= issue[i]:
            j = by_target[ptr]
            if done[j]:
                d = d + eta * ((scores[j] > used[j]).astype(float) - (1 - taus))
            ptr += 1
        used[i] = d
        done[i] = True
    return used


def calibrate(raw, name, theta, taus, eta, calib_source):
    """Return calibrated PM2.5 quantiles (n x K) and learner-space ones for one learner, horizon and mode.

    raw: rows of all years for this learner/h/mode; calib_source(Y) -> DataFrame of the previous year's rows
    (with columns of the same learner and horizon) used for the static CQR offsets."""
    zc = [c for c in raw.columns if c.startswith("z")]
    out = []
    for Y, df in raw.groupby("year"):
        prev = calib_source(Y)
        if prev is None or len(prev) < 100:
            continue
        fp, ip = make_maps(name, prev, theta)
        sp = ip(prev["y"].to_numpy()[:, None]) - prev[zc].to_numpy()
        d0 = cqr_offsets(sp, taus)
        fwd, inv = make_maps(name, df, theta)
        z = df[zc].to_numpy()
        s = inv(df["y"].to_numpy()[:, None]) - z
        used = aci_track(df, s, d0, eta, taus) if eta > 0 else np.repeat(d0[None, :], len(df), axis=0)
        zcal = np.sort(z + used, axis=1)
        res = df[["issue", "target", "year", "mode", "h", "y"]].copy()
        qr = np.sort(fwd(z), axis=1)
        qc = np.sort(fwd(zcal), axis=1)
        for k in range(len(taus)):
            res[f"r{k}"] = qr[:, k]
            res[f"q{k}"] = qc[:, k]
        out.append(res)
    return pd.concat(out, ignore_index=True) if out else None


# ----------------------------------------------------------------------------- metrics
def crps_from_quantiles(y, q, taus):
    u = y[:, None] - q
    pin = np.maximum(taus * u, (taus - 1) * u)
    return 2.0 / (len(taus) + 1) * pin.sum(axis=1)


def exceed_prob(q, taus, c):
    """P(Y > c) from sorted quantiles with exponential tails matched to the end densities."""
    n, K = q.shape
    F = np.empty(n)
    for i in range(n):
        qi = q[i]
        if c < qi[0]:
            w = max(qi[1] - qi[0], 1e-6)
            f1 = (taus[1] - taus[0]) / w
            F[i] = taus[0] * np.exp((c - qi[0]) * f1 / taus[0])
        elif c > qi[-1]:
            w = max(qi[-1] - qi[-2], 1e-6)
            fK = (taus[-1] - taus[-2]) / w
            F[i] = 1 - (1 - taus[-1]) * np.exp(-(c - qi[-1]) * fK / (1 - taus[-1]))
        else:
            F[i] = np.interp(c, qi, taus)
    return 1 - F


def clim_prob(train_y, train_doy, doy, c, half=15):
    p = np.empty(len(doy))
    for i, d in enumerate(doy):
        dd = np.abs(((train_doy - d + 182) % 365) - 182)
        sel = dd <= half
        p[i] = np.mean(train_y[sel] > c) if sel.any() else np.nan
    return p


def roc_auc(p, o):
    o = o.astype(bool)
    if o.all() or (~o).all():
        return np.nan
    r = stats.rankdata(p)
    return (r[o].sum() - o.sum() * (o.sum() + 1) / 2) / (o.sum() * (~o).sum())


def dm_test(la, lb, h):
    d = np.asarray(la) - np.asarray(lb)
    d = d[np.isfinite(d)]
    n = len(d)
    L = max(h - 1, 0) + 7
    dc = d - d.mean()
    gamma = [np.sum(dc[k:] * dc[:n - k]) / n for k in range(L + 1)]
    var = gamma[0] + 2 * sum((1 - k / (L + 1)) * gamma[k] for k in range(1, L + 1))
    stat = d.mean() / np.sqrt(var / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat *= hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return float(d.mean()), float(stat), float(p)


def block_bootstrap_ci(fn, n, block=14, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    vals = []
    for _ in range(reps):
        starts = rng.integers(0, n - block + 1, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        vals.append(fn(idx))
    vals = np.array(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate(df, taus, clim_ref, persistence, pstar=None):
    """All metrics for one calibrated table (rows aligned with persistence and climatological probabilities);
    pstar maps a threshold to the probability level of the warning rule."""
    y = df["y"].to_numpy()
    q = df[[f"q{k}" for k in range(len(taus))]].to_numpy()
    med = q[:, list(np.round(taus, 3)).index(0.5)]
    pers = persistence
    err = med - y
    out = {"n": len(y), "mae": np.mean(np.abs(err)), "rmse": np.sqrt(np.mean(err ** 2)), "bias": np.mean(err),
           "r2": 1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)}
    okp = np.isfinite(pers)
    out["ss_mae_pers"] = 1 - np.mean(np.abs(err[okp])) / np.mean(np.abs(pers[okp] - y[okp]))
    crps = crps_from_quantiles(y, q, taus)
    out["crps"] = crps.mean()
    # CRPS skill against persistence on the same days (persistence needs an observation on the issue day);
    # persistence is a point forecast, so its CRPS equals its absolute error
    out["crpss_pers"] = 1 - np.mean(crps[okp]) / np.mean(np.abs(pers[okp] - y[okp]))
    i05, i95 = 0, len(taus) - 1
    i10, i90 = list(np.round(taus, 3)).index(0.1), list(np.round(taus, 3)).index(0.9)
    out["picp90"] = np.mean((y >= q[:, i05]) & (y <= q[:, i95]))
    out["width90"] = np.mean(q[:, i95] - q[:, i05])
    out["picp80"] = np.mean((y >= q[:, i10]) & (y <= q[:, i90]))
    out["width80"] = np.mean(q[:, i90] - q[:, i10])
    for c in THRESHOLDS:
        tag = int(c)
        o = (y > c).astype(float)
        p = exceed_prob(q, taus, c)
        out[f"bs_{tag}"] = np.mean((p - o) ** 2)
        pr = clim_ref[tag]
        out[f"bss_{tag}"] = 1 - out[f"bs_{tag}"] / np.mean((pr - o) ** 2)
        out[f"auc_{tag}"] = roc_auc(p, o)
        for k, v in event_metrics(y, med, c).items():
            out[f"{k}_{tag}"] = v
        for k, v in event_metrics(y, np.where(p >= 0.5, c + 1, c - 1), c).items():
            if k in ("pod", "far", "csi", "hss"):
                out[f"p50_{k}_{tag}"] = v
        if pstar is not None and tag in pstar:
            out[f"w_pstar_{tag}"] = pstar[tag]
            for k, v in event_metrics(y, np.where(p >= pstar[tag], c + 1, c - 1), c).items():
                if k in ("hits", "misses", "false_alarms", "pod", "far", "csi", "hss", "acc"):
                    out[f"w_{k}_{tag}"] = v
    return out, crps, np.abs(err), med


def period_table():
    """name -> (mode, first target day, last target day, months or None)."""
    return {"val_2021_2023": ("pp", "2021-01-01", "2023-12-31", None),
            "test_pp_full": ("pp", TEST_START, END, None),
            "test_pp_common": ("pp", NWP_START, END, None),
            "test_nwp": ("nwp", NWP_START, END, None),
            "test_pp_ONDJF": ("pp", TEST_START, END, WINTER),
            "test_nwp_ONDJF": ("nwp", NWP_START, END, WINTER),
            "test_pp_ON": ("pp", TEST_START, END, (10, 11)),
            "test_pp_DJF": ("pp", TEST_START, END, (12, 1, 2)),
            "test_nwp_ON": ("nwp", NWP_START, END, (10, 11)),
            "test_nwp_DJF": ("nwp", NWP_START, END, (12, 1, 2)),
            # seasons of the operational WRF-Chem DSS evaluation of Govardhan et al. (2024)
            "pm2021": ("pp", "2021-10-01", "2021-11-30", None),
            "w2122": ("pp", "2021-12-01", "2022-02-28", None)}


def in_period(target, a, b, months):
    t = pd.to_datetime(target)
    sel = (t >= pd.Timestamp(a)) & (t <= pd.Timestamp(b))
    if months is not None:
        sel &= t.dt.month.isin(months) if hasattr(t, "dt") else t.month.isin(months)
    return np.asarray(sel)


def main(main_dir=None):
    main_dir = Path(main_dir) if main_dir else RESULTS / "main"
    meta = json.loads((main_dir / "meta.json").read_text())
    taus = np.array(meta["taus"])
    theta_all = meta["theta"]

    def theta_for(h):
        return theta_all[str(h)] if str(h) in theta_all else theta_all

    learners = LEARNERS + tuple(n for n in DL_LEARNERS
                                if all((main_dir / f"raw_{n}_h{h}.parquet").exists() for h in (1, 2, 3)))
    raw = {(n, h): pd.read_parquet(main_dir / f"raw_{n}_h{h}.parquet") for n in learners + ("l2",) for h in (1, 2, 3)}
    # observed daily city-mean PM2.5 from the training start: persistence and climatological references
    allobs = load_city()["pm25"]
    allobs = allobs[allobs.index >= pd.Timestamp("2018-01-01")].dropna()
    rows, tests, calib_tables, etas = [], [], {}, {}
    for h in (1, 2, 3):
        theta = theta_for(h)
        for name in learners:
            r = raw[(name, h)]

            def source(Y, mode, r=r):
                prev = r[(r["year"] == Y - 1) & (r["mode"] == mode)]
                if mode == "nwp" and len(prev) < 100:
                    prev = r[(r["year"] == Y - 1) & (r["mode"] == "pp")]
                return prev

            # eta from validation years, pp mode
            eta, _, _, grid = select_eta(r, name, theta, taus, source)
            etas[f"{name}_h{h}"] = eta
            if len(grid) > len(ETAS):
                etas[f"{name}_h{h}_grid"] = grid
            for mode in ("pp", "nwp"):
                rm = r[r["mode"] == mode]
                if mode == "nwp":
                    rm = pd.concat([r[(r["mode"] == "pp") & (r["year"] == 2023)], rm])
                cal_aci = calibrate(rm, name, theta, taus, eta, lambda Y, mode=mode: source(Y, mode))
                cal_cqr = calibrate(rm, name, theta, taus, 0.0, lambda Y, mode=mode: source(Y, mode))
                for variant, cal in (("cqr_aci", cal_aci), ("cqr", cal_cqr), ("raw", cal_aci)):
                    if cal is None:
                        continue
                    cal = cal.copy()
                    if variant == "raw":
                        for k in range(len(taus)):
                            cal[f"q{k}"] = cal[f"r{k}"]
                    if mode == "nwp":
                        cal = cal[cal["year"] >= 2024]
                    calib_tables[(name, h, mode, variant)] = cal
        # point baselines
        for mode in ("pp", "nwp"):
            l2 = raw[("l2", h)]
            calib_tables[("l2", h, mode, "point")] = l2[l2["mode"] == mode]
    (main_dir / "etas.json").write_text(json.dumps(etas, indent=2))
    # warning rule: probability level per learner, horizon and threshold, chosen on the validation years (ERA5)
    pstars = {}
    for (name, h, mode, variant), cal in calib_tables.items():
        if variant != "cqr_aci" or mode != "pp":
            continue
        v = cal[cal["year"].isin(VAL_YEARS)]
        if len(v) < 50:
            continue
        qv = v[[f"q{k}" for k in range(len(taus))]].to_numpy()
        pstars[(name, h)] = {int(c): choose_pstar(v["y"].to_numpy(), exceed_prob(qv, taus, c), c) for c in THRESHOLDS}
    (main_dir / "warning_levels.json").write_text(json.dumps({f"{n}_h{h}": v for (n, h), v in pstars.items()},
                                                             indent=2))
    # ------------------------------------------------------------------ evaluation per period
    periods = period_table()
    for (name, h, mode, variant), cal in calib_tables.items():
        for pname, (pmode, a, b, months) in periods.items():
            if pmode != mode:
                continue
            sel = cal[in_period(cal["target"], a, b, months)].sort_values("issue")
            if len(sel) < 50:
                continue
            pers = allobs.reindex(sel["issue"]).to_numpy()
            yv = sel["y"].to_numpy()
            if variant == "point":
                ph = sel["point"].to_numpy()
                err = ph - yv
                r = {"n": len(yv), "mae": np.mean(np.abs(err)), "rmse": np.sqrt(np.mean(err ** 2)),
                     "bias": np.mean(err), "r2": 1 - np.sum(err ** 2) / np.sum((yv - yv.mean()) ** 2)}
                okp = np.isfinite(pers)
                r["ss_mae_pers"] = 1 - np.mean(np.abs(err[okp])) / np.mean(np.abs(pers[okp] - yv[okp]))
                for c in THRESHOLDS:
                    for k, v in event_metrics(yv, ph, c).items():
                        r[f"{k}_{int(c)}"] = v
            else:
                train = allobs[allobs.index < pd.Timestamp(f"{sel['year'].min()}-01-01")]
                tdoy = sel["target"].dt.dayofyear.to_numpy()
                clim_ref = {int(c): clim_prob(train.to_numpy(), train.index.dayofyear.to_numpy(), tdoy, c)
                            for c in THRESHOLDS}
                # the warning levels were chosen on the cqr_aci tables, so the warning rule is scored only there
                r, _, _, _ = evaluate(sel, taus, clim_ref, pers,
                                      pstars.get((name, h)) if variant == "cqr_aci" else None)
            r.update({"learner": name, "h": h, "mode": mode, "variant": variant, "period": pname})
            rows.append(r)
    res = pd.DataFrame(rows)
    # ------------------------------------------------------------------ persistence reference rows
    prow = []
    # target days of each mode's sample, so that persistence is scored on exactly the days of that period
    base_targets = {(h, md): raw[("log", h)][raw[("log", h)]["mode"] == md]["target"].drop_duplicates().sort_values()
                    for h in (1, 2, 3) for md in ("pp", "nwp")}
    for h in (1, 2, 3):
        for pname, (pmode, a, b, months) in periods.items():
            bt = base_targets[(h, pmode)]
            tt = bt[in_period(bt, a, b, months)]
            yv = allobs.reindex(tt).to_numpy()
            pers = allobs.reindex(tt - pd.Timedelta(days=h)).to_numpy()
            ok = np.isfinite(pers) & np.isfinite(yv)
            yv, ph = yv[ok], pers[ok]
            if len(yv) < 50:
                continue
            err = ph - yv
            r = {"learner": "persistence", "h": h, "mode": pmode, "variant": "point", "period": pname, "n": len(yv),
                 "mae": np.mean(np.abs(err)), "rmse": np.sqrt(np.mean(err ** 2)), "bias": np.mean(err),
                 "r2": 1 - np.sum(err ** 2) / np.sum((yv - yv.mean()) ** 2), "ss_mae_pers": 0.0}
            for c in THRESHOLDS:
                for k, v in event_metrics(yv, ph, c).items():
                    r[f"{k}_{int(c)}"] = v
            prow.append(r)
    res = pd.concat([res, pd.DataFrame(prow)], ignore_index=True)
    res.to_csv(main_dir / "metrics.csv", index=False)
    # ------------------------------------------------------------------ paired tests: vbox against each learner
    test_periods = ("test_pp_full", "test_nwp", "val_2021_2023", "test_pp_ONDJF", "test_nwp_ONDJF")
    for h in (1, 2, 3):
        for pname in test_periods:
            mode, a, b, months = periods[pname]
            A = calib_tables.get(("vbox", h, mode, "cqr_aci"))
            for other in learners:
                if other == "vbox":
                    continue
                B = calib_tables.get((other, h, mode, "cqr_aci"))
                if A is None or B is None:
                    continue
                m = A.merge(B, on=["issue", "target", "y"], suffixes=("_a", "_b"))
                m = m[in_period(m["target"], a, b, months)].sort_values("issue")
                if len(m) < 50:
                    continue
                yv = m["y"].to_numpy()
                qa = m[[f"q{k}_a" for k in range(len(taus))]].to_numpy()
                qb = m[[f"q{k}_b" for k in range(len(taus))]].to_numpy()
                ia = list(np.round(taus, 3)).index(0.5)
                ca, cb_ = crps_from_quantiles(yv, qa, taus), crps_from_quantiles(yv, qb, taus)
                aa, ab = np.abs(qa[:, ia] - yv), np.abs(qb[:, ia] - yv)
                n = len(yv)
                rec = {"h": h, "mode": mode, "period": pname, "vs": other, "n": n}
                rec["dmae"], rec["dm_mae_stat"], rec["dm_mae_p"] = dm_test(aa, ab, h)
                rec["dcrps"], rec["dm_crps_stat"], rec["dm_crps_p"] = dm_test(ca, cb_, h)
                rec["dmae_ci"] = block_bootstrap_ci(lambda i: np.mean(aa[i] - ab[i]), n)
                rec["dcrps_ci"] = block_bootstrap_ci(lambda i: np.mean(ca[i] - cb_[i]), n)
                for c in THRESHOLDS:
                    o = yv > c
                    pa, pb = exceed_prob(qa, taus, c), exceed_prob(qb, taus, c)
                    la, lb = (pa - o) ** 2, (pb - o) ** 2
                    rec[f"dbs_{int(c)}"] = float(np.mean(la) - np.mean(lb))
                    rec[f"dm_bs_{int(c)}_p"] = dm_test(la, lb, h)[2]
                    rec[f"dbs_{int(c)}_ci"] = block_bootstrap_ci(lambda i, la=la, lb=lb: np.mean(la[i] - lb[i]), n)

                    def dcsi(i, c=c):
                        ea = event_metrics(yv[i], qa[i, ia], c)["csi"]
                        eb = event_metrics(yv[i], qb[i, ia], c)["csi"]
                        return ea - eb
                    rec[f"dcsi_{int(c)}"] = dcsi(np.arange(n))
                    rec[f"dcsi_{int(c)}_ci"] = block_bootstrap_ci(dcsi, n, reps=1000)
                tests.append(rec)
    pd.DataFrame(tests).to_csv(main_dir / "tests.csv", index=False)
    for key, cal in calib_tables.items():
        if key[3] in ("cqr_aci", "point", "raw", "cqr"):
            cal.to_parquet(main_dir / f"cal_{key[0]}_h{key[1]}_{key[2]}_{key[3]}.parquet", index=False)
    cols = ["learner", "variant", "h", "n", "mae", "rmse", "r2", "crps", "picp80", "picp90", "bss_250", "auc_250",
            "csi_250", "pod_250", "far_250", "csi_120", "bss_120"]
    with pd.option_context("display.width", 260, "display.max_rows", 500, "display.precision", 3):
        for pname in ("val_2021_2023", "test_pp_full", "test_nwp", "test_pp_ONDJF", "test_nwp_ONDJF"):
            sub = res[(res["period"] == pname) & (res["variant"].isin(["cqr_aci", "point"]))]
            print("=====", pname)
            print(sub[[c for c in cols if c in sub.columns]].sort_values(["h", "mae"]).to_string(index=False))
        print(pd.DataFrame(tests)[["h", "mode", "period", "vs", "n", "dmae", "dm_mae_p", "dcrps", "dm_crps_p",
                                   "dbs_250", "dm_bs_250_p", "dcsi_250"]].to_string(index=False))
    print("etas", etas)


if __name__ == "__main__":
    main(*sys.argv[1:])
