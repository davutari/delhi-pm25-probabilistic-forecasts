"""Shared code of the validation screen of hybrid candidates built on LightGBM-log.

Protocol (supplementary section S2), written down before any candidate result: forecasts for target years 2020-2023 with ERA5 meteorology (pp), 2020 only as the CQR source of
2021, scored on 2021-2023 at h = 1, 2, 3; CQR offsets from the candidate's own forecasts of the previous year plus
ACI with the step of LightGBM-log (results/main/etas.json); pass rule P1-P3 in judge().
Refit candidates use seed 0 and are compared with a LightGBM-log refit with seed 0 ('base0'); candidates that
post-process stored forecasts are compared with the stored LightGBM-log (seeds 0 and 1, 'stored').
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import calibrate, crps_from_quantiles, dm_test, exceed_prob, make_maps  # noqa: E402
from common import RESULTS, load_city, load_hourly_matrices, target_mask  # noqa: E402
from experiment import PARAMS, assemble, load_fires, transformed_target  # noqa: E402

TAUS = np.round(np.arange(1, 20) / 20, 3)
K = len(TAUS)
ZC = [f"z{k}" for k in range(K)]
QC = [f"q{k}" for k in range(K)]
YEARS = (2020, 2021, 2022, 2023)
SCORED = (2021, 2022, 2023)
OUT = RESULTS / "smoke"
CACHE = OUT / "cache"
ETAS = json.loads((RESULTS / "main" / "etas.json").read_text())
META = json.loads((RESULTS / "main" / "meta.json").read_text())
MEMBERS = ("log", "qrf", "vbox", "cnnbilstm", "tide")
KEYS = ["issue", "target", "year", "mode", "h", "y"]


# ----------------------------------------------------------------------------- stored forecasts
def stored(member, h, years=YEARS, mode="pp"):
    """Stored out-of-sample raw quantiles of a learner as log-PM2.5 quantiles (vbox mapped with its theta)."""
    d = pd.read_parquet(RESULTS / "main" / f"raw_{member}_h{h}.parquet")
    d = d[(d["mode"] == mode) & d["year"].isin(years)].copy()
    if member == "vbox":
        fwd, _ = make_maps("vbox", d, META["theta"][str(h)])
        d[ZC] = np.log(np.maximum(np.sort(fwd(d[ZC].to_numpy()), axis=1), 1.0))
    d = d[KEYS + ZC].sort_values("issue").reset_index(drop=True)
    d["issue"] = pd.to_datetime(d["issue"])
    d["target"] = pd.to_datetime(d["target"])
    return d


def members(h, names=MEMBERS, years=YEARS, mode="pp"):
    """Stored forecasts of several learners on their common issue days: (keys frame, dict name -> n x K array)."""
    ds = {n: stored(n, h, years, mode) for n in names}
    common = None
    for d in ds.values():
        ok = d.dropna(subset=ZC)["issue"]
        common = set(ok) if common is None else common & set(ok)
    keys = ds[names[0]]
    keys = keys[keys["issue"].isin(common)][KEYS].reset_index(drop=True)
    zs = {n: d.set_index("issue").loc[keys["issue"], ZC].to_numpy() for n, d in ds.items()}
    return keys, zs


# ----------------------------------------------------------------------------- calibration and scores
def calib(raw, h, eta=None):
    """CQR offsets from the previous year of the same candidate plus ACI with the LightGBM-log step."""
    eta = ETAS[f"log_h{h}"] if eta is None else eta
    raw = raw.sort_values("issue").reset_index(drop=True)
    return calibrate(raw, "log", None, TAUS, eta, lambda Y: raw[raw["year"] == Y - 1])


def score(cal, years=SCORED):
    c = cal[cal["year"].isin(years)].sort_values("issue").reset_index(drop=True)
    y, q = c["y"].to_numpy(), c[QC].to_numpy()
    out = c[["issue", "target", "year", "y"]].copy()
    out["crps"] = crps_from_quantiles(y, q, TAUS)
    for t in (120, 250):
        out[f"bs{t}"] = (exceed_prob(q, TAUS, float(t)) - (y > t)) ** 2
    out["cov90"] = ((y >= q[:, 0]) & (y <= q[:, -1])).astype(float)
    return out


def compare(cand, base, h):
    m = cand.merge(base, on=["issue", "target", "year", "y"], suffixes=("_c", "_b")).sort_values("issue")
    rec = {"h": h, "n": len(m), "crps_c": m["crps_c"].mean(), "crps_b": m["crps_b"].mean()}
    rec["rel"] = rec["crps_c"] / rec["crps_b"] - 1
    rec["dm_p"] = dm_test(m["crps_c"].to_numpy(), m["crps_b"].to_numpy(), h)[2]
    for t in (120, 250):
        rec[f"bs{t}_c"], rec[f"bs{t}_b"] = m[f"bs{t}_c"].mean(), m[f"bs{t}_b"].mean()
    rec["cov90_c"], rec["cov90_b"] = m["cov90_c"].mean(), m["cov90_b"].mean()
    rec["first"], rec["last"] = str(m["target"].min().date()), str(m["target"].max().date())
    return rec


def judge(recs):
    """Pass rule fixed in the protocol: P1 CRPS <= -2 % at h = 2 and 3; P2 <= +0.5 % at h = 1;
    P3 mean Brier score at 250 over h = 1-3 not more than 2 % above the baseline."""
    r = {d["h"]: d for d in recs}
    p1 = bool(r[2]["rel"] <= -0.02 and r[3]["rel"] <= -0.02)
    p2 = bool(r[1]["rel"] <= 0.005)
    bc = np.mean([r[h]["bs250_c"] for h in (1, 2, 3)])
    bb = np.mean([r[h]["bs250_b"] for h in (1, 2, 3)])
    p3 = bool(bc <= 1.02 * bb)
    return {"P1": p1, "P2": p2, "P3": p3, "pass": p1 and p2 and p3,
            "gain_h23": -0.5 * (r[2]["rel"] + r[3]["rel"]), "bs250_rel": bc / bb - 1}


def baseline_scores(kind, h, years=SCORED):
    """Scores of the baseline: 'stored' (main run, seeds 0 and 1) or 'base0' (refit with seed 0)."""
    raw = stored("log", h) if kind == "stored" else pd.read_parquet(OUT / f"raw_base0_h{h}.parquet")
    return score(calib(raw, h), years)


def record(cand, arm, raws, kind, years=SCORED, note="", eta=None, calibrated=None):
    """Score one arm at h = 1, 2, 3 against its baseline, append to results/smoke/summary.csv, return the verdict.
    raws: dict h -> raw log-space forecasts (KEYS + z columns), or None when `calibrated` gives h -> calibrated
    frames (KEYS + q columns) directly."""
    OUT.mkdir(parents=True, exist_ok=True)
    recs = []
    for h in (1, 2, 3):
        cal = calibrated[h] if calibrated is not None else calib(raws[h], h, eta)
        if raws is not None:
            raws[h].to_parquet(OUT / f"raw_{cand}{arm}_h{h}.parquet", index=False)
        cs = score(cal, years)
        bs = baseline_scores(kind, h, years)
        rec = compare(cs, bs, h)
        rec.update({"cand": cand, "arm": arm, "baseline": kind, "years": "-".join(map(str, years)), "note": note})
        recs.append(rec)
    v = judge(recs)
    for r in recs:
        r.update(v)
    f = OUT / "summary.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    if len(old):
        old = old[~((old["cand"] == cand) & (old["arm"] == arm))]
    pd.concat([old, pd.DataFrame(recs)], ignore_index=True).to_csv(f, index=False)
    line = " ".join(f"h{r['h']} {100 * r['rel']:+.2f}%" for r in recs)
    print(f"{cand}{arm}: {line} | BS250 {100 * v['bs250_rel']:+.1f}% | P1 {v['P1']} P2 {v['P2']} P3 {v['P3']}"
          f" -> {'PASS' if v['pass'] else 'fail'}", flush=True)
    return v


# ----------------------------------------------------------------------------- LightGBM-log refits
def fit_lgb_quantiles(Xtr, ztr, Xte, w=None, seed=0, params=None):
    params = dict(PARAMS, n_jobs=2) if params is None else params
    q = np.zeros((len(Xte), K))
    for k, t in enumerate(TAUS):
        m = lgb.LGBMRegressor(objective="quantile", alpha=float(t), random_state=seed, **params)
        m.fit(Xtr, ztr, sample_weight=w)
        q[:, k] = m.predict(Xte)
    return q


def refit(h, extra=None, weight=None, augment=None, ref=None, seed=0, years=YEARS):
    """LightGBM-log as in the main run (features, PARAMS, rolling origin from 2018), one seed, with optional
    extra features extra(city, mats, h, X) -> frame, pinball weights weight(city, mats, h, X) -> series,
    training augmentation augment(Xtr, ztr, w, rng) and a reference ref(X, z, tr) -> series that the learner's
    target is taken relative to. Returns log-space raw quantiles for target years `years` (pp)."""
    city = load_city()
    mats = load_hourly_matrices()
    fires = load_fires(city.index)
    idx = city.index
    X = assemble(city, mats, h, None, fires)[0]
    if extra is not None:
        X = pd.concat([X, extra(city, mats, h, X)], axis=1)
    z, _ = transformed_target(city, h, None, None, "level")
    y = city["pm25"].shift(-h)
    wall = weight(city, mats, h, X) if weight is not None else None
    tdate = idx + pd.Timedelta(days=h)
    rows = []
    for Y in years:
        tr = target_mask(idx, h, "2018-01-01", f"{Y - 1}-12-31") & y.notna().to_numpy() & z.notna().to_numpy()
        te = target_mask(idx, h, f"{Y}-01-01", f"{Y}-12-31") & y.notna().to_numpy()
        rr = ref(X, z, tr) if ref is not None else pd.Series(0.0, index=idx)
        zz = z - rr
        tr = tr & zz.notna().to_numpy()
        Xtr, ztr = X[tr], zz[tr]
        w = None
        if wall is not None:
            w = wall[tr].to_numpy(dtype=float)
            w = np.where(np.isfinite(w), w, np.nanmedian(w))
            w = w / w.mean()
        if augment is not None:
            Xtr, ztr, w = augment(Xtr, ztr, w, np.random.default_rng(1000 * h + Y))
        q = fit_lgb_quantiles(Xtr, ztr, X[te], w, seed)
        zq = np.sort(q + rr[te].fillna(0.0).to_numpy()[:, None], axis=1)
        df = pd.DataFrame({"issue": idx[te], "target": tdate[te], "year": Y, "mode": "pp", "h": h,
                           "y": y[te].to_numpy()})
        for k in range(K):
            df[f"z{k}"] = zq[:, k]
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def timed(fn, *a, **kw):
    t0 = time.time()
    out = fn(*a, **kw)
    return out, round(time.time() - t0, 1)
