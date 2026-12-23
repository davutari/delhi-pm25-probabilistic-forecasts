"""Station-level national air quality index of CPCB (2015) reconstructed from the hourly panel, averaged over
the stations of Delhi and compared with the PM2.5 proxies of the Letter (city mean above 120 and 250 ug m-3).

Usage: python -I -X utf8 src/revision2/aqi_reconstruct.py [out dir, default results/revision2/aqi]

Inputs, read only
  data/interim/delhi_hourly_long.parquet          hourly station panel (build_panel.py); IST hours, CO in mg m-3,
                                                  every other pollutant in ug m-3, as the CPCB export headers state
  data/interim/daily_city.parquet                 the Letter's target, through common.load_city()
  results/revision/hw/cal_log_h1_nwp_cqr_aci.parquet  target dates scored with IFS forecasts at day 1
  literature/official_documents/CPCB2014_NAQI/... the index report, cited by pdf page of the stored copy

Rules taken from CPCB (2015), National Air Quality Index, CUPS/82/2014-15 (pdf pages of the stored file)
  R1 breakpoints, Table 3.11, pdf p 37 (printed p 35); the per-pollutant Tables 3.3-3.10, pdf pp 26-37, list the same
     upper breakpoints. Averaging: 24 h for PM10, PM2.5, NO2, SO2, NH3; 8 h for CO and O3. The O3 breakpoints of very
     poor and severe, 748 ug m-3, come from 1-h values "for mathematical calculation only" and are applied as printed.
  R2 sub-index: segmented linear function between breakpoints, pdf p 23 and the formula on pdf p 39.
  R3 overall index = maximum sub-index, pdf p 2 and p 20 (AQI = Max(I1..In)) and pdf p 39.
  R4 an index needs at least three pollutants, one of them PM2.5 or PM10, and a sub-index needs at least 16 hours
     of data, pdf p 46 (also pdf p 2).
  R5 categories Good 0-50, Satisfactory 51-100, Moderate 101-200, Poor 201-300, Very poor 301-400, Severe 401-500,
     Table 3.2, pdf p 20. GRAP stages II 301-400, III 401-450, IV >450, CAQM (2022) p 1, the same in 2024 and 2025.

Conventions where the report leaves the rule open (all stated in numbers.md)
  C1 continuous segments: the segment of each category starts at the upper breakpoint of the one below, so
     I = I_lo + (I_hi - I_lo) (C - B_lo) / (B_hi - B_lo) with B_lo the previous upper breakpoint. The literal integer
     ranges of Table 3.11 with "subtract one from ILO" (pdf p 39) leave concentrations between two ranges undefined
     and differ from C1 by up to dI * step / width at the bottom of a range (5 points for CO at 1.1 mg m-3, 3.3 for
     PM2.5 at 61 and 91 ug m-3); they are kept as the variant 'literal formula'.
  C2 severe band: no upper breakpoint exists; the band repeats the concentration width of the very poor band
     (PM2.5 250-380, PM10 430-510, ...), i.e. the very poor slope continues. Primary: the sub-index is capped at 500,
     the top of the 0-500 scale of Tables 3.2 and 3.11; variant: no cap, as in the worked example of pdf pp 40-41,
     which prints sub-indices above 500.
  C3 8-h pollutants: running 8-h means inside the IST calendar day (17 windows starting 00-16 h), a window valid with
     at least 6 of 8 hours (the 75 % completeness of the Letter's 18-of-24-hour rule); the day's value is the largest
     valid window mean; the day also needs 16 valid hours (R4).
  C4 every numeric hourly value is valid, no range filter, as for the Letter's target.
  C5 city index: mean of the qualifying station indices on days with at least 10 of them (the Letter's PM2.5 rule);
     variant: their median. Categories use the unrounded index: > 300 very poor or worse, > 400 severe, > 450 stage IV.
  C6 the pollutant that sets a station index is the argmax of the uncapped sub-indices (ties at the cap of 500).

Outputs: station_day_aqi.parquet, city_day_aqi.parquet, numbers.json, numbers.md, table_s_aqi.tex, run.log
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from common import ROOT, load_city  # noqa: E402

POLL = ("pm25", "pm10", "no2", "o3", "co", "so2", "nh3")
H24 = ("pm25", "pm10", "no2", "so2", "nh3")
H8 = ("o3", "co")
LABEL = {"pm25": "PM2.5", "pm10": "PM10", "no2": "NO2", "o3": "O3", "co": "CO", "so2": "SO2", "nh3": "NH3"}
# upper breakpoints of Good, Satisfactory, Moderate, Poor and Very poor; Table 3.11, pdf p 37 (CO in mg m-3)
BP = {"pm10": (50.0, 100.0, 250.0, 350.0, 430.0),
      "pm25": (30.0, 60.0, 90.0, 120.0, 250.0),
      "no2": (40.0, 80.0, 180.0, 280.0, 400.0),
      "o3": (50.0, 100.0, 168.0, 208.0, 748.0),
      "co": (1.0, 2.0, 10.0, 17.0, 34.0),
      "so2": (40.0, 80.0, 380.0, 800.0, 1600.0),
      "nh3": (200.0, 400.0, 800.0, 1200.0, 1800.0)}
NODES_I = np.array([0.0, 50.0, 100.0, 200.0, 300.0, 400.0])
MIN_HOURS = 16          # R4, pdf p 46
MIN_POLL = 3            # R4, pdf p 46
WIN, WIN_MIN = 8, 6     # C3
MIN_STATIONS = 10       # C5
TARGET_HOURS = 18       # the Letter's station-day rule for PM2.5 (build_daily.py)
CATS = ("Good", "Satisfactory", "Moderate", "Poor", "Very poor", "Severe")
CUTS = (50.0, 100.0, 200.0, 300.0, 400.0)
PM_BINS = (30.0, 60.0, 90.0, 120.0, 250.0)
PM_BIN_LABELS = ("0-30", "30-60", "60-90", "90-120", "120-250", ">250")
PAIRS = (("vp", 120.0, 300.0), ("severe", 250.0, 400.0))
PERIOD = ("2018-01-01", "2026-09-30")
TEST = ("2024-01-01", "2026-09-30")
WINTER = (10, 11, 12, 1, 2)

PANEL = ROOT / "data" / "interim" / "delhi_hourly_long.parquet"
CITY = ROOT / "data" / "interim" / "daily_city.parquet"
IFS_FILE = ROOT / "results" / "revision" / "hw" / "cal_log_h1_nwp_cqr_aci.parquet"
CPCB_PDF = ROOT / "literature" / "official_documents" / "CPCB2014_NAQI" / "CPCB_2014_National_Air_Quality_Index_CUPS-82-2014-15.pdf"


# ----------------------------------------------------------------------------------------------------------- helpers
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def subindex(x, p: str, cap: bool = True) -> np.ndarray:
    """Sub-index of pollutant p (C1, C2): continuous segments, very poor slope continued into the severe band."""
    x = np.asarray(x, dtype=float)
    b = np.concatenate([[0.0], BP[p]])
    out = np.interp(x, b, NODES_I)
    hi = x > b[-1]
    out[hi] = 400.0 + 100.0 * (x[hi] - b[-1]) / (b[-1] - b[-2])
    if cap:
        out = np.minimum(out, 500.0)
    out[~np.isfinite(x)] = np.nan
    return out


GAP = {p: (0.1 if p == "co" else 1.0) for p in POLL}   # reporting step of the integer ranges of Table 3.11


def subindex_literal(x, p: str) -> np.ndarray:
    """Variant of C1: Table 3.11 read literally. Concentrations rounded half up to the step of its ranges (1, CO 0.1),
    ranges [B_k-1 + step, B_k], formula of pdf p 39 with ILO reduced by one when above 50; severe band as in C2,
    capped at 500."""
    g = GAP[p]
    x = np.asarray(x, dtype=float)
    xr = np.floor(x / g + 0.5 + 1e-9) * g
    b = (0.0,) + BP[p]
    out = np.full(x.shape, np.nan)
    m = np.isfinite(xr) & (xr <= b[1] + 1e-9)
    out[m] = 50.0 * xr[m] / b[1]
    for k in range(2, 6):
        lo, hi, ilo, ihi = b[k - 1] + g, b[k], NODES_I[k - 1], NODES_I[k]
        m = np.isfinite(xr) & (xr >= lo - 1e-9) & (xr <= hi + 1e-9)
        out[m] = (ihi - ilo) / (hi - lo) * (xr[m] - lo) + ilo
    lo, hi = b[5] + g, b[5] + (b[5] - b[4])
    m = np.isfinite(xr) & (xr >= lo - 1e-9)
    out[m] = np.minimum(100.0 / (hi - lo) * (xr[m] - lo) + 400.0, 500.0)
    out[~np.isfinite(x)] = np.nan
    return out


def literal_gap() -> dict:
    """Largest difference between C1 and the literal formula: at the lower end of each band, dI * step / width."""
    out = {}
    for p in POLL:
        b = (0.0,) + BP[p]
        d = {CATS[k - 1]: (NODES_I[k] - NODES_I[k - 1]) * GAP[p] / (b[k] - b[k - 1]) for k in range(2, 6)}
        out[LABEL[p]] = d
    return out


def inverse_subindex(i: float, p: str) -> float:
    """Concentration at which the uncapped sub-index of p reaches i (for the stage IV cut)."""
    b = np.concatenate([[0.0], BP[p]])
    if i <= 400.0:
        return float(np.interp(i, NODES_I, b))
    return float(b[-1] + (i - 400.0) * (b[-1] - b[-2]) / 100.0)


def category(i) -> np.ndarray:
    """0 Good ... 5 Severe on the unrounded index; NaN stays -1."""
    i = np.asarray(i, dtype=float)
    c = np.digitize(i, CUTS, right=True)
    c = np.where(np.isfinite(i), c, -1)
    return c


def pm_bin(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.where(np.isfinite(x), np.digitize(x, PM_BINS, right=True), -1)


def nat(o):
    """JSON-safe copy with native types and rounded floats."""
    if isinstance(o, dict):
        return {str(k): nat(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [nat(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if not np.isfinite(v) else round(v, 6)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return o.strftime("%Y-%m-%d")
    return o


def two_by_two(proxy: np.ndarray, index: np.ndarray) -> dict:
    """Proxy against the index category taken as reference: counts, agreement, hit rate, FAR, kappa."""
    proxy, index = np.asarray(proxy, bool), np.asarray(index, bool)
    a = int(np.sum(proxy & index)); b = int(np.sum(proxy & ~index))
    c = int(np.sum(~proxy & index)); d = int(np.sum(~proxy & ~index))
    n = a + b + c + d
    po = (a + d) / n if n else np.nan
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / n ** 2 if n else np.nan
    kappa = (po - pe) / (1 - pe) if n and pe < 1 else np.nan
    return {"n": n, "both": a, "proxy_only": b, "index_only": c, "neither": d,
            "proxy_events": a + b, "index_events": a + c, "agreement": po,
            "hit_rate": a / (a + c) if a + c else np.nan, "far": b / (a + b) if a + b else np.nan,
            "freq_bias": (a + b) / (a + c) if a + c else np.nan, "kappa": kappa}


def kappa_multi(r: np.ndarray, c: np.ndarray, k: int, weights: str | None = None) -> dict:
    """Cohen's kappa for k ordered categories, unweighted or linearly weighted."""
    m = np.zeros((k, k))
    for i, j in zip(r, c):
        m[i, j] += 1
    n = m.sum()
    p = m / n
    pr, pc = p.sum(1), p.sum(0)
    if weights == "linear":
        w = 1.0 - np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1)
    else:
        w = np.eye(k)
    po = float((w * p).sum()); pe = float((w * np.outer(pr, pc)).sum())
    return {"po": po, "pe": pe, "kappa": (po - pe) / (1 - pe)}


# ------------------------------------------------------------------------------------------------- station-day index
def station_days(long: pd.DataFrame) -> pd.DataFrame:
    long = long.copy()
    long["date"] = long["time"].dt.floor("D")
    long["hour"] = long["time"].dt.hour
    g = long.groupby(["station_id", "date"])
    cnt = g[list(POLL)].count()
    mean = g[list(H24)].mean()
    out = pd.DataFrame(index=cnt.index)
    for p in H24:
        out[f"n_{p}"] = cnt[p].astype(int)
        out[f"c_{p}"] = mean[p].where(cnt[p] >= MIN_HOURS)
    # the Letter's station-day PM2.5 (>= 18 h), to rebuild the target and isolate the averaging of sub-indices
    out["pm25_target"] = mean["pm25"].where(cnt["pm25"] >= TARGET_HOURS)
    wide_idx = out.index
    for p in H8:
        m = long.set_index(["station_id", "date", "hour"])[p].unstack("hour")
        m = m.reindex(index=wide_idx, columns=range(24))
        a = m.to_numpy(dtype=float)
        v = np.isfinite(a)
        z = np.where(v, a, 0.0)
        best = np.full(len(a), np.nan)
        for s in range(0, 24 - WIN + 1):
            n = v[:, s:s + WIN].sum(1)
            w = np.where(n >= WIN_MIN, z[:, s:s + WIN].sum(1) / np.maximum(n, 1), np.nan)
            best = np.fmax(best, w)
        nday = v.sum(1)
        out[f"n_{p}"] = nday.astype(int)
        out[f"c_{p}"] = np.where(nday >= MIN_HOURS, best, np.nan)
    for p in POLL:
        out[f"s_{p}"] = subindex(out[f"c_{p}"].to_numpy(), p, cap=True)
        out[f"u_{p}"] = subindex(out[f"c_{p}"].to_numpy(), p, cap=False)
        out[f"l_{p}"] = subindex_literal(out[f"c_{p}"].to_numpy(), p)
    S = out[[f"s_{p}" for p in POLL]].to_numpy()
    U = out[[f"u_{p}" for p in POLL]].to_numpy()
    Lt = out[[f"l_{p}" for p in POLL]].to_numpy()
    avail = np.isfinite(S)
    out["n_sub"] = avail.sum(1)
    out["has_pm"] = avail[:, 0] | avail[:, 1]
    out["qualifies"] = (out["n_sub"] >= MIN_POLL) & out["has_pm"]
    q = out["qualifies"].to_numpy()
    with np.errstate(all="ignore"):
        aqi = np.nanmax(np.where(avail, S, -np.inf), axis=1)
        aqi_u = np.nanmax(np.where(avail, U, -np.inf), axis=1)
        aqi_l = np.nanmax(np.where(avail, Lt, -np.inf), axis=1)
        gov = np.argmax(np.where(avail, U, -np.inf), axis=1)
        pm_only = np.nanmax(np.where(avail[:, :2], S[:, :2], -np.inf), axis=1)
    # strict maximum of the capped sub-indices; ties (in practice at the cap of 500) kept apart
    with np.errstate(invalid="ignore"):   # rows without any sub-index give -inf - (-inf); avail masks them
        at_max = avail & (np.abs(np.where(avail, S, -np.inf) - aqi[:, None]) < 1e-9)
    n_at_max = at_max.sum(1)
    out["aqi"] = np.where(q, aqi, np.nan)
    out["aqi_uncapped"] = np.where(q, aqi_u, np.nan)
    out["aqi_literal"] = np.where(q, aqi_l, np.nan)
    out["governing"] = np.where(q, np.array(POLL)[gov], None)
    out["governing_strict"] = np.where(q, np.where(n_at_max == 1, np.array(POLL)[np.argmax(at_max, axis=1)], "tie"),
                                       None)
    out["tie_pollutants"] = np.where(q & (n_at_max > 1),
                                     ["+".join(np.array(POLL)[r]) for r in at_max], None)
    out["pm_index"] = np.where(q & out["has_pm"].to_numpy(), pm_only, np.nan)   # max of PM2.5 and PM10 sub-indices
    out["pm25_index"] = np.where(q, out["s_pm25"].to_numpy(), np.nan)           # PM2.5 sub-index, qualifying stations
    out["pm25_target_index"] = subindex(out["pm25_target"].to_numpy(), "pm25", cap=True)
    out["category"] = category(out["aqi"].to_numpy())
    return out.reset_index()


def city_days(st: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    q = st[st["qualifies"]]
    g = q.groupby("date")
    c = pd.DataFrame({"n_stations": g["aqi"].count(), "aqi_mean": g["aqi"].mean(), "aqi_median": g["aqi"].median(),
                      "aqi_mean_uncapped": g["aqi_uncapped"].mean(), "aqi_median_uncapped": g["aqi_uncapped"].median(),
                      "aqi_mean_literal": g["aqi_literal"].mean(),
                      "pm_index_mean": g["pm_index"].mean(), "pm25_index_mean": g["pm25_index"].mean(),
                      "n_pm25_index": g["pm25_index"].count()})
    t = st[st["pm25_target"].notna()].groupby("date")
    c = c.join(pd.DataFrame({"pm25_rebuilt": t["pm25_target"].mean(), "n_pm25_target": t["pm25_target"].count(),
                             "pm25_target_index_mean": t["pm25_target_index"].mean()}), how="outer")
    c = c.reindex(days)
    few = c["n_stations"].fillna(0) < MIN_STATIONS
    for col in ("aqi_mean", "aqi_median", "aqi_mean_uncapped", "aqi_median_uncapped", "aqi_mean_literal",
                "pm_index_mean", "pm25_index_mean"):
        c.loc[few, col] = np.nan
    few_t = c["n_pm25_target"].fillna(0) < MIN_STATIONS
    c.loc[few_t, ["pm25_rebuilt", "pm25_target_index_mean"]] = np.nan
    c["n_stations"] = c["n_stations"].fillna(0).astype(int)
    c["category"] = category(c["aqi_mean"].to_numpy())
    c.index.name = "date"
    return c


# -------------------------------------------------------------------------------------------------------- analysis
def contingencies(df: pd.DataFrame, col: str) -> dict:
    out = {}
    for name, cpm, cidx in PAIRS:
        ok = df["pm25"].notna() & df[col].notna()
        out[name] = two_by_two(df.loc[ok, "pm25"].to_numpy() > cpm, df.loc[ok, col].to_numpy() > cidx)
    return out


def ladder(df: pd.DataFrame) -> dict:
    """Steps from the proxy to the full index, each scored against the full index (mean, capped)."""
    steps = (("L0 proxy: city-mean PM2.5 of the target", "pm25", "pm"),
             ("L1 mean of station PM2.5 sub-indices, target stations (>= 18 h)", "pm25_target_index_mean", "idx"),
             ("L2 mean of station PM2.5 sub-indices, qualifying stations (>= 16 h)", "pm25_index_mean", "idx"),
             ("L3 mean of station max(PM2.5, PM10) sub-indices, qualifying stations", "pm_index_mean", "idx"),
             ("L4 full index: mean of station max over all sub-indices", "aqi_mean", "idx"))
    out = {}
    for name, cpm, cidx in PAIRS:
        ok = df["pm25"].notna() & df["aqi_mean"].notna()
        for _, col, _k in steps:
            ok &= df[col].notna()
        sub = df[ok]
        ref = sub["aqi_mean"].to_numpy() > cidx
        rows, prev = [], None
        for label, col, kind in steps:
            x = sub[col].to_numpy() > (cpm if kind == "pm" else cidx)
            r = two_by_two(x, ref)
            rows.append({"step": label, "events": int(x.sum()), "agreement_with_L4": r["agreement"],
                         "kappa_with_L4": r["kappa"], "n": r["n"],
                         "changed_from_previous": None if prev is None else int(np.sum(x != prev)),
                         "up_from_previous": None if prev is None else int(np.sum(x & ~prev)),
                         "down_from_previous": None if prev is None else int(np.sum(~x & prev))})
            prev = x
        out[name] = rows
    return out


def attribution(df: pd.DataFrame) -> dict:
    """Why the proxy and the full index disagree, day by day."""
    out = {}
    for name, cpm, cidx in PAIRS:
        ok = df["pm25"].notna() & df["aqi_mean"].notna()
        sub = df[ok]
        proxy = sub["pm25"].to_numpy() > cpm
        full = sub["aqi_mean"].to_numpy() > cidx
        a1 = sub["pm25_target_index_mean"].to_numpy() > cidx
        a2 = sub["pm25_index_mean"].to_numpy() > cidx
        b = sub["pm_index_mean"].to_numpy() > cidx
        winter = sub.index.month.isin(WINTER)
        miss = ~proxy & full            # index above the cut, proxy not
        fa = proxy & ~full              # proxy above, index not
        r = {"index_only_days": int(miss.sum()), "proxy_only_days": int(fa.sum()),
             "index_only": {
                 "PM2.5 sub-indices alone already above the cut (averaging and station set)": int((miss & a2).sum()),
                 "PM10 lifts the index above the cut": int((miss & ~a2 & b).sum()),
                 "gaseous pollutants lift the index above the cut": int((miss & ~a2 & ~b).sum()),
                 "October-February": int((miss & winter).sum()), "March-September": int((miss & ~winter).sum())},
             "proxy_only": {
                 "PM2.5 sub-indices of the target stations already below the cut (averaging alone)": int((fa & ~a1).sum()),
                 "below only with the qualifying station set and the 16-h rule": int((fa & a1 & ~a2).sum()),
                 "PM2.5 sub-indices of the qualifying stations above the cut": int((fa & a2).sum()),
                 "October-February": int((fa & winter).sum()), "March-September": int((fa & ~winter).sum())},
             "dates_index_only": [d.strftime("%Y-%m-%d") for d in sub.index[miss]],
             "dates_proxy_only": [d.strftime("%Y-%m-%d") for d in sub.index[fa]]}
        for key, m in (("index_only", miss), ("proxy_only", fa)):
            pm, ix = sub["pm25"].to_numpy()[m], sub["aqi_mean"].to_numpy()[m]
            r[f"{key}_range"] = {"pm25_min": float(pm.min()) if m.any() else np.nan,
                                 "pm25_max": float(pm.max()) if m.any() else np.nan,
                                 "index_min": float(ix.min()) if m.any() else np.nan,
                                 "index_max": float(ix.max()) if m.any() else np.nan}
        out[name] = r
    return out


def cross_table(df: pd.DataFrame, col: str = "aqi_mean") -> dict:
    ok = df["pm25"].notna() & df[col].notna()
    r = pm_bin(df.loc[ok, "pm25"].to_numpy())
    c = category(df.loc[ok, col].to_numpy())
    tab = pd.crosstab(pd.Categorical(r, categories=range(6)), pd.Categorical(c, categories=range(6)), dropna=False)
    tab.index = PM_BIN_LABELS
    tab.columns = CATS
    return {"table": tab, "n": int(ok.sum()), "unweighted": kappa_multi(r, c, 6),
            "linear": kappa_multi(r, c, 6, "linear")}


def governing(st: pd.DataFrame, df: pd.DataFrame, col: str = "aqi_mean") -> dict:
    """Pollutant that sets the station indices, pooled over the station-days of the city-days of each category.
    strict: the single largest capped sub-index, ties at the cap kept apart; c6: largest uncapped sub-index (C6)."""
    out = {}
    ok = df[col].notna() & df["pm25"].notna()
    cat = pd.Series(category(df[col].to_numpy()), index=df.index)[ok]
    q = st[st["qualifies"]].set_index("date")
    groups = [(CATS[k], [k]) for k in range(1, 6)] + [("Very poor or severe", [4, 5])]
    for cname, ks in groups:
        days = cat.index[cat.isin(ks)]
        sub = q.loc[q.index.isin(days)]
        s, ss = sub["governing"], sub["governing_strict"]
        n = len(s)
        share = s.value_counts(normalize=True).reindex(list(POLL)).fillna(0.0)
        counts = s.value_counts().reindex(list(POLL)).fillna(0).astype(int)
        sshare = ss.value_counts(normalize=True).reindex(list(POLL) + ["tie"]).fillna(0.0)
        ties = sub.loc[ss == "tie", "tie_pollutants"].value_counts()
        plural = sub.groupby(level=0)["governing"].agg(lambda x: x.value_counts().index[0]) if n else pd.Series(dtype=object)
        pl = plural.value_counts().reindex(list(POLL)).fillna(0).astype(int)
        out[cname] = {"city_days": int(len(days)), "station_days": int(n),
                      "strict_share": {**{LABEL[p]: float(sshare[p]) for p in POLL}, "tie at 500": float(sshare["tie"])},
                      "strict_other": float(sum(sshare[p] for p in POLL[2:])),
                      "ties_by_pollutants": {str(k): int(v) for k, v in ties.items()},
                      "c6_share": {LABEL[p]: float(share[p]) for p in POLL},
                      "c6_counts": {LABEL[p]: int(counts[p]) for p in POLL},
                      "share_PM2.5": float(share["pm25"]), "share_PM10": float(share["pm10"]),
                      "share_other": float(1.0 - share["pm25"] - share["pm10"]) if n else np.nan,
                      "city_plurality_days": {LABEL[p]: int(pl[p]) for p in POLL}}
    return out


def stage_table(df: pd.DataFrame, col: str) -> dict:
    ok = df["pm25"].notna() & df[col].notna()
    pm = df.loc[ok, "pm25"].to_numpy()
    ix = df.loc[ok, col].to_numpy()
    rows = (("PM2.5 <= 120", pm <= 120), ("120 < PM2.5 <= 250", (pm > 120) & (pm <= 250)), ("PM2.5 > 250", pm > 250))
    cols = (("index <= 300", ix <= 300), ("II 300-400", (ix > 300) & (ix <= 400)),
            ("III 400-450", (ix > 400) & (ix <= 450)), ("IV > 450", ix > 450))
    tab = pd.DataFrame([[int(np.sum(r & c)) for _, c in cols] for _, r in rows],
                       index=[r for r, _ in rows], columns=[c for c, _ in cols])
    iv = ix > 450
    pm_iv = pm[iv]
    cut450 = inverse_subindex(450.0, "pm25")
    return {"table": tab, "n": int(ok.sum()), "stage_iv_days": int(iv.sum()),
            "pm25_on_stage_iv": {"min": float(pm_iv.min()) if iv.any() else np.nan,
                                 "median": float(np.median(pm_iv)) if iv.any() else np.nan,
                                 "max": float(pm_iv.max()) if iv.any() else np.nan},
            "severe_proxy_vs_iv": two_by_two(pm > 250, iv),
            "pm25_cut_for_450": cut450,
            "pm25_above_cut_vs_iv": two_by_two(pm > cut450, iv),
            "iv_dates": [d.strftime("%Y-%m-%d") for d in df.index[ok][iv]]}


def near_cuts(df: pd.DataFrame, col: str = "aqi_mean") -> dict:
    x = df[col].dropna()
    return {str(int(c)): int(((x - c).abs() < 0.5).sum()) for c in (300.0, 400.0, 450.0)}


def rounded_contingencies(df: pd.DataFrame) -> dict:
    """CPCB publishes integer index values: categories from the index rounded half up."""
    d = df.copy()
    d["aqi_rounded"] = np.floor(d["aqi_mean"] + 0.5)
    return contingencies(d, "aqi_rounded")


# ------------------------------------------------------------------------------------------------------------ output
def ndays(n: int, what: str = "test day") -> str:
    return f"{n} {what}" if n == 1 else f"{n} {what}s"


def fmt(v, nd=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:.{nd}f}"


def tex_num(v, nd=2):
    s = fmt(v, nd)
    return s.replace("-", "$-$") if s.startswith("-") else s


def md_2x2(name: str, r: dict) -> str:
    return (f"| {name} | {r['n']} | {r['both']} | {r['proxy_only']} | {r['index_only']} | {r['neither']} | "
            f"{r['proxy_events']} | {r['index_events']} | {fmt(r['agreement'], 3)} | {fmt(r['hit_rate'], 3)} | "
            f"{fmt(r['far'], 3)} | {fmt(r['kappa'], 3)} |")


MD_2X2_HEAD = ("| Pair | n | both | proxy only | index only | neither | proxy events | index events | agreement | "
               "hit rate | FAR | kappa |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
PAIR_NAME = {"vp": "PM2.5 > 120 vs index > 300", "severe": "PM2.5 > 250 vs index > 400"}


def write_tex(path: Path, res: dict) -> None:
    lines = [r"% Written by src/revision2/aqi_reconstruct.py; captions_r2.py adds the caption. The suggested caption and",
             r"% label are in results/revision2/aqi/numbers.md. Reconstructed index: mean of the station indices of",
             r"% CPCB (2015), sub-index capped at 500, on days with at least 10 qualifying stations.",
             r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.6pt}",
             r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r" & & \multicolumn{4}{c}{Days} & & & & \\",
             r"\cmidrule(lr){3-6}",
             r"Proxy against index & $n$ & both & proxy only & index only & neither & agreement & hit rate & FAR & "
             r"$\kappa$\\", r"\midrule"]
    blocks = (("test", r"Test days, 1 January 2024 to 30 September 2026"),
              ("ifs", r"Test days scored with IFS forecasts, 15 March 2024 to 30 September 2026"))
    names = {"vp": r"\pmt\ $>$ 120 vs index $>$ 300", "severe": r"\pmt\ $>$ 250 vs index $>$ 400"}
    for key, title in blocks:
        lines.append(r"\multicolumn{10}{l}{\textit{" + title + r"}}\\")
        for pair in ("vp", "severe"):
            r = res["contingency"][key]["mean_capped"][pair]
            lines.append(r"\quad " + names[pair] + f" & {r['n']} & {r['both']} & {r['proxy_only']} & "
                         f"{r['index_only']} & {r['neither']} & {tex_num(r['agreement'])} & {tex_num(r['hit_rate'])} & "
                         f"{tex_num(r['far'])} & {tex_num(r['kappa'])}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_md(path: Path, res: dict, st_summary: dict, extra: dict) -> None:
    T = res["contingency"]
    L = []
    w = L.append
    w("# Reconstructed national air quality index against the PM2.5 proxies")
    w("")
    w(f"Written by `src/revision2/aqi_reconstruct.py` on {extra['run_date']} in {extra['seconds']:.0f} s "
      f"({extra['machine']}). Every result below is computed by the script; the rules, their page references and the "
      f"values quoted from the report are written into it.")
    w("Machine-readable copy: `numbers.json`; station-day and city-day values: `station_day_aqi.parquet`, "
      "`city_day_aqi.parquet`.")
    w("")
    w("## Inputs")
    w("")
    w("| Input | Use | SHA-256 |")
    w("|---|---|---|")
    for k, v in extra["inputs"].items():
        w(f"| `{k}` | {v['use']} | `{v['sha256']}` |")
    w("")
    w("## Rules of CPCB (2015) and the conventions used")
    w("")
    w("Source: CPCB 2015, National Air Quality Index, Control of Urban Pollution Series CUPS/82/2014-15, the copy in "
      "`literature/official_documents/CPCB2014_NAQI/`. Page numbers are pdf pages of that file; printed page numbers "
      "are two lower from pdf p 19 on. Text extracted with pdftotext into the scratch folder `aqi/`.")
    w("")
    w("Rules taken from the report:")
    w("")
    w("- R1 Breakpoints, Table 3.11 on pdf p 37, printed p 35; the Indian columns of Tables 3.3 to 3.10 on pdf pp 26 "
      "to 37 give the same upper breakpoints. Units µg m-3, CO mg m-3. Upper breakpoints of Good, Satisfactory, "
      "Moderate, Poor and Very poor, with Severe above the last:")
    w("")
    w("| Pollutant | Averaging | Good | Satisfactory | Moderate | Poor | Very poor | Severe |")
    w("|---|---|---|---|---|---|---|---|")
    avg = {"pm25": "24 h", "pm10": "24 h", "no2": "24 h", "so2": "24 h", "nh3": "24 h", "o3": "8 h", "co": "8 h"}
    for p in ("pm10", "pm25", "no2", "o3", "co", "so2", "nh3"):
        b = BP[p]
        w(f"| {LABEL[p]} | {avg[p]} | 0-{b[0]:g} | {b[0]:g}-{b[1]:g} | {b[1]:g}-{b[2]:g} | {b[2]:g}-{b[3]:g} | "
          f"{b[3]:g}-{b[4]:g} | >{b[4]:g} |")
    w("")
    w("  The O3 breakpoints of very poor and severe, 748 µg m-3, are marked in Table 3.11 as one-hourly values "
      "\"for mathematical calculation only\" (pdf p 37); pdf pp 33-34 state that a 1-h value of 750 nearly matches "
      "350 µg m-3 as an 8-h mean. They are applied to the 8-h value as printed.")
    w("- R2 Sub-index: segmented linear functions between breakpoints, pdf p 23; formula "
      "Ip = (IHI - ILO)/(BHI - BLO) (Cp - BLO) + ILO on pdf p 39.")
    w("- R3 Overall index = maximum sub-index: foreword pdf p 2 (\"the worst sub-index reflects overall AQI\"), "
      "AQI = Max(I1, ..., In) on pdf p 20 and pdf p 39.")
    w("- R4 Data sufficiency, pdf p 46: the overall index needs at least three pollutants, one of them PM2.5 or PM10; "
      "a sub-index needs at least 16 hours of data. The foreword, pdf p 2, repeats the three-pollutant rule.")
    w("- R5 Categories, Table 3.2 on pdf p 20: Good 0-50, Satisfactory 51-100, Moderate 101-200, Poor 201-300, "
      "Very poor 301-400, Severe 401-500. GRAP stages: I Poor 201-300, II Very poor 301-400, III Severe 401-450, "
      "IV Severe+ above 450, CAQM 2022 p 1 paragraph 1; the schedules of 13 December 2024 and 21 November 2025 "
      "repeat the same ranges on their p 1 paragraph 1.")
    w("")
    w("Conventions where the report leaves the rule open:")
    w("")
    lg = res["literal_gap"]
    w("- C1 Continuous segments. Each category's segment starts at the upper breakpoint of the category below, e.g. "
      "PM2.5 sub-index = 300 + 100 (C - 120)/130 for 120 < C <= 250, as the segmented linear functions of pdf p 23 "
      "and the example there, SO2 41-80 µg m-3 mapping linearly to 51-100, describe. With C1, index > 300 holds "
      "exactly when the governing concentration exceeds the Poor upper breakpoint, e.g. PM2.5 > 120 µg m-3, the cut "
      "of the Letter's proxy. The formula of pdf p 39 read literally on the integer ranges of Table 3.11, with "
      "\"subtract one from ILO, if ILO is greater than 50\", leaves concentrations between two ranges, e.g. 120.5 "
      "µg m-3, undefined and gives the bottom of each range the top index of the range below; it differs from C1 "
      f"by up to {max(max(v.values()) for v in lg.values()):.1f} index points (CO at 1.1 mg m-3), "
      f"{max(lg['PM2.5'].values()):.1f} for PM2.5 (61 and 91 µg m-3) and {lg['PM2.5']['Very poor']:.2f} at the "
      "PM2.5 cut of 300. Variant 'literal formula': concentrations rounded half up to the step of the ranges, 1 or "
      "0.1 mg m-3 for CO, then the formula as printed, severe band as in C2 with the cap.")
    bands = ", ".join(f"{LABEL[p]} {BP[p][-1]:g}-{BP[p][-1] + BP[p][-1] - BP[p][-2]:g}"
                      for p in ("pm25", "pm10", "no2", "o3", "co", "so2", "nh3"))
    w("- C2 Severe band. The report gives no upper breakpoint (Table 3.11, \"250+\" for PM2.5). The severe band "
      f"repeats the concentration width of the very poor band, i.e. the very poor slope continues: {bands} map to "
      "400-500. Primary: the "
      "sub-index is capped at 500, the top of the 0-500 scale of Table 3.2 (pdf p 20) and of the title of Table 3.11 "
      "(pdf p 37). Variant: no cap; the worked example of Delhi and Kanpur, pdf pp 40-43, prints sub-indices above "
      "500, e.g. PM10 1765 at Anand Vihar on 14 November 2013 (pdf p 41), so the report itself is not consistent on "
      f"the cap. Under C2 the PM2.5 sub-index reaches 450, stage IV, at {res['stage_iv']['test']['mean_capped']['pm25_cut_for_450']:.0f} µg m-3.")
    w("- C3 8-h pollutants CO and O3: running 8-h means inside the IST calendar day, 17 windows starting at 00 to 16 h, "
      "a window valid with at least 6 of its 8 hours, the 75 % completeness of the Letter's 18-of-24-hour rule; the "
      "day's value is the largest valid window mean, and the day needs 16 valid hours (R4). The report computes "
      "\"running 8-hr averages\" (pdf p 40) without stating the windows; the windows inside the day keep every "
      "station-day on its own calendar day, like the 24-h pollutants.")
    w("- C4 Valid hour: every numeric hourly value, no range or spike filter, as for the Letter's target "
      "(supplement, data paragraph). Hours are IST and a day is the calendar day of the time stamps, as in "
      f"`build_daily.py`; the hourly O3 mean of {PERIOD[0][:4]} to {PERIOD[1][:4]} peaks at the time stamp "
      f"{res['hourly_checks']['o3_peak_hour']:02d}:00, which confirms local time.")
    w("- C5 City index: mean of the indices of the qualifying stations on days with at least 10 of them, the Letter's "
      "rule for PM2.5; variant: their median. The report has no rule for a city value. Categories use the unrounded "
      "index: very poor or worse > 300, severe > 400, stage IV > 450. A variant rounds the city index half up to an "
      "integer first, as published values are integers.")
    w("- C6 The pollutant that sets a station index is the one with the largest uncapped sub-index, which separates "
      "ties at the cap of 500.")
    w("")
    w("## Station-days")
    w("")
    for key, title in (("test", f"Test period {TEST[0]} to {TEST[1]}, all days"),
                       ("full", f"Letter period {PERIOD[0]} to {PERIOD[1]}")):
        s = st_summary[key]
        w(f"- {title}: {s['station_days']} station-days in the panel, {s['qualifying']} qualify for an index "
          f"({fmt(100 * s['qualifying'] / s['station_days'], 1)} %); {s['no_pm']} lack a PM2.5 and a PM10 sub-index, "
          f"{s['fewer_than_3']} more have a PM sub-index but fewer than three sub-indices. Station-days with a "
          f"PM2.5 target value, at least 18 h: {s['pm25_target_days']}.")
    s = st_summary["test"]
    w(f"- Sub-index available on qualifying station-days of the test period: " +
      ", ".join(f"{LABEL[p]} {fmt(100 * s['avail'][p], 1)} %" for p in POLL) + ".")
    w(f"- Number of sub-indices on qualifying station-days of the test period: " +
      ", ".join(f"{k}: {v}" for k, v in s["n_sub_dist"].items()) + ".")
    w(f"- Station-day categories in the test period, qualifying station-days: " +
      ", ".join(f"{CATS[int(k)]} {v}" for k, v in s["categories"].items()) + ".")
    w("")
    w("## City-days")
    w("")
    for key, title in (("test", "Test dates, valid target"), ("ifs", "IFS-scored dates")):
        cdd = res["city"][key]
        w(f"- {title}: {cdd['dates']} dates; reconstructed city index available on {cdd['with_index']}; qualifying "
          f"stations per day median {cdd['stations_median']}, minimum {cdd['stations_min']}, maximum "
          f"{cdd['stations_max']}; PM2.5 target stations per day median {cdd['target_stations_median']}.")
    w(f"- The target rebuilt from the panel by the same rules matches `daily_city.parquet` on "
      f"{res['city']['rebuild_check']['equal_days']} of {res['city']['rebuild_check']['days']} days, largest absolute "
      f"difference {res['city']['rebuild_check']['max_abs_diff']:.2e} µg m-3.")
    w(f"- Test dates without a city index: {', '.join(res['city']['test']['dates_without_index']) or 'none'}.")
    w("")
    w("## 2x2 contingencies, proxy against the reconstructed index")
    w("")
    w("Definitions. Proxy events: the Letter's target, city-mean PM2.5, above 120 or 250 µg m-3. Index events: the "
      "reconstructed city index above 300 or 400. Both: days with both events; proxy only: proxy event without index "
      "event; index only: index event without proxy event. Agreement = (both + neither)/n. Hit rate of the proxy = "
      "both/(both + index only), the share of index events the proxy flags. FAR = proxy only/(both + proxy only), the "
      "share of proxy events without an index event. Cohen's kappa = (po - pe)/(1 - pe) with pe from the margins. "
      "n: dates with both a valid target and a city index.")
    w("")
    for key, title in (("test", f"Test dates, {TEST[0]} to {TEST[1]}"),
                       ("ifs", f"IFS-scored dates: the {res['city']['ifs']['dates']} target dates of "
                               "`results/revision/hw/cal_log_h1_nwp_cqr_aci.parquet`, 15 March 2024 to 30 September 2026")):
        w(f"### {title}")
        w("")
        w(MD_2X2_HEAD)
        for var, vt in (("mean_capped", "mean, capped (primary)"), ("median_capped", "median, capped"),
                        ("mean_uncapped", "mean, uncapped"), ("mean_rounded", "mean, capped, rounded"),
                        ("mean_literal", "mean, literal formula")):
            for pair in ("vp", "severe"):
                w(md_2x2(f"{PAIR_NAME[pair]}, {vt}", T[key][var][pair]))
        w("")
    ifs_obs = res["contingency"]["ifs_issue_obs"]["mean_capped"]
    w(f"Of the {res['city']['ifs']['dates']} IFS-scored dates, {res['city']['ifs_issue_obs_dates']} have an "
      f"observation on the issue day, the "
      f"sample of the day-1 scores in Table 1 and Table S1; on them the primary kappas are "
      f"{fmt(ifs_obs['vp']['kappa'], 3)} and {fmt(ifs_obs['severe']['kappa'], 3)}, with counts "
      f"{ifs_obs['vp']['both']}/{ifs_obs['vp']['proxy_only']}/{ifs_obs['vp']['index_only']}/{ifs_obs['vp']['neither']} "
      f"and {ifs_obs['severe']['both']}/{ifs_obs['severe']['proxy_only']}/{ifs_obs['severe']['index_only']}/"
      f"{ifs_obs['severe']['neither']} (both/proxy only/index only/neither).")
    w("")
    nc = res["near_cuts"]["test"]
    w(f"City index within 0.5 of a cut on the test dates, where rounding could change the category: 300: {nc['300']}, "
      f"400: {nc['400']}, 450: {nc['450']} days.")
    w("")
    full = res["contingency"]["full_period"]["mean_capped"]
    w(f"Context, all valid days {PERIOD[0]} to {PERIOD[1]}: n = {full['vp']['n']}, kappa {fmt(full['vp']['kappa'], 3)} "
      f"for > 120 vs > 300 and {fmt(full['severe']['kappa'], 3)} for > 250 vs > 400.")
    w("")
    w("## Why the proxy and the index disagree, test dates")
    w("")
    w("Ladder from the proxy to the full index; each step scored against the full index, mean of station indices "
      "capped at 500, on the test dates where every step is defined.")
    w("")
    for pair in ("vp", "severe"):
        w(f"{PAIR_NAME[pair]}:")
        w("")
        w("| Step | events | days changed from the step above: up, down | agreement with L4 | kappa with L4 | n |")
        w("|---|---|---|---|---|---|")
        for r in res["ladder"]["test"][pair]:
            ch = "" if r["changed_from_previous"] is None else f"{r['up_from_previous']}, {r['down_from_previous']}"
            w(f"| {r['step']} | {r['events']} | {ch} | {fmt(r['agreement_with_L4'], 3)} | "
              f"{fmt(r['kappa_with_L4'], 3)} | {r['n']} |")
        w("")
    for pair in ("vp", "severe"):
        a = res["attribution"]["test"][pair]
        w(f"{PAIR_NAME[pair]}: {a['index_only_days']} index-only days, {a['proxy_only_days']} proxy-only days.")
        w("")
        for key, lab in (("index_only", "Index-only"), ("proxy_only", "Proxy-only")):
            rg = a[f"{key}_range"]
            if np.isfinite(rg["pm25_min"]):
                w(f"- {lab} days: city-mean PM2.5 {fmt(rg['pm25_min'], 1)} to {fmt(rg['pm25_max'], 1)} µg m-3, "
                  f"reconstructed index {fmt(rg['index_min'], 1)} to {fmt(rg['index_max'], 1)}.")
        w("- Index only: " + "; ".join(f"{k}: {v}" for k, v in a["index_only"].items()) + ".")
        w("- Proxy only: " + "; ".join(f"{k}: {v}" for k, v in a["proxy_only"].items()) + ".")
        w("- Index-only dates: " + (", ".join(a["dates_index_only"]) or "none") + ".")
        w("- Proxy-only dates: " + (", ".join(a["dates_proxy_only"]) or "none") + ".")
        w("")
    w("## Full category cross-table")
    w("")
    w("Rows: city-mean PM2.5, the target, in the bins of the CPCB PM2.5 breakpoints, upper bounds inclusive; columns: "
      "category of the reconstructed city index, mean of station indices capped at 500. The diagonal is the agreement "
      "of the PM2.5 sub-index category of the city mean with the index category.")
    w("")
    for key, title in (("test", "Test dates"), ("ifs", "IFS-scored dates")):
        ct = res["cross"][key]
        tab = pd.DataFrame.from_dict(ct["table"], orient="index")
        w(f"### {title}, n = {ct['n']}")
        w("")
        w("| PM2.5 µg m-3 | " + " | ".join(CATS) + " | total |")
        w("|---|" + "---|" * (len(CATS) + 1))
        for i, row in tab.iterrows():
            w(f"| {i} | " + " | ".join(str(int(v)) for v in row.to_numpy()) + f" | {int(row.sum())} |")
        w(f"| total | " + " | ".join(str(int(v)) for v in tab.sum(0).to_numpy()) + f" | {int(tab.to_numpy().sum())} |")
        w("")
        w(f"Exact category agreement {fmt(ct['unweighted']['po'], 3)}, Cohen's kappa {fmt(ct['unweighted']['kappa'], 3)}, "
          f"linearly weighted kappa {fmt(ct['linear']['kappa'], 3)}.")
        w("")
    w("## Pollutant that sets the index on very poor and severe days")
    w("")
    w("Shares of the qualifying station-days on the city-days of each reconstructed category, primary city index. "
      "Strict: the single largest capped sub-index sets the station index; tie: two or more sub-indices at the cap "
      "of 500. Ties split: each station-day assigned to the largest uncapped sub-index (C6). Gases: NO2, O3, CO, SO2 "
      "and NH3 together. City plurality: city-days on which the pollutant sets most station indices, ties split.")
    w("")
    for key, title in (("test", "Test dates"), ("ifs", "IFS-scored dates")):
        w(f"### {title}")
        w("")
        w("| City category | city-days | station-days | PM2.5 strict | PM10 strict | tie at 500 | gases strict | "
          "PM2.5, ties split | PM10, ties split | gases, ties split | city plurality |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        for cname, g in res["governing"][key].items():
            sh = g["strict_share"]
            plural = ", ".join(f"{k} {v}" for k, v in g["city_plurality_days"].items() if v)
            w(f"| {cname} | {g['city_days']} | {g['station_days']} | {fmt(sh['PM2.5'], 3)} | {fmt(sh['PM10'], 3)} | "
              f"{fmt(sh['tie at 500'], 3)} | {fmt(g['strict_other'], 3)} | {fmt(g['share_PM2.5'], 3)} | "
              f"{fmt(g['share_PM10'], 3)} | {fmt(g['share_other'], 3)} | {plural} |")
        w("")
    gv = res["governing"]["test"]
    for cname in ("Very poor", "Severe"):
        g = gv[cname]
        gas = ", ".join(f"{k} {v}" for k, v in g["c6_counts"].items() if k not in ("PM2.5", "PM10") and v) or "none"
        ties = ", ".join(f"{k.replace('pm25', 'PM2.5').replace('pm10', 'PM10')} {v}"
                         for k, v in g["ties_by_pollutants"].items()) or "none"
        w(f"- {cname}, test dates: station-days set by gases, ties split: {gas}; ties at 500 by pollutants: {ties}.")
    w("")
    w("## Stage IV, index above 450, against the PM2.5 proxies")
    w("")
    for key, title in (("test", "Test dates"), ("ifs", "IFS-scored dates")):
        for var, vt in (("mean_capped", "mean, capped (primary)"), ("mean_uncapped", "mean, uncapped"),
                        ("median_capped", "median, capped")):
            s = res["stage_iv"][key][var]
            tab = pd.DataFrame.from_dict(s["table"], orient="index")
            w(f"### {title}, {vt}, n = {s['n']}")
            w("")
            w("| | " + " | ".join(tab.columns) + " |")
            w("|---|" + "---|" * len(tab.columns))
            for i, row in tab.iterrows():
                w(f"| {i} | " + " | ".join(str(int(v)) for v in row.to_numpy()) + " |")
            w("")
            pm = s["pm25_on_stage_iv"]
            sv, cu = s["severe_proxy_vs_iv"], s["pm25_above_cut_vs_iv"]
            w(f"Stage IV days: {s['stage_iv_days']}; city-mean PM2.5 on them: minimum {fmt(pm['min'], 1)}, median "
              f"{fmt(pm['median'], 1)}, maximum {fmt(pm['max'], 1)} µg m-3. Severe proxy, PM2.5 > 250, against index "
              f"> 450: both {sv['both']}, proxy only {sv['proxy_only']}, index only {sv['index_only']}, hit rate "
              f"{fmt(sv['hit_rate'], 3)}, FAR {fmt(sv['far'], 3)}, kappa {fmt(sv['kappa'], 3)}. PM2.5 > "
              f"{s['pm25_cut_for_450']:.0f} µg m-3, where the PM2.5 sub-index reaches 450 under C2, against index > 450: "
              f"both {cu['both']}, proxy only {cu['proxy_only']}, index only {cu['index_only']}, kappa "
              f"{fmt(cu['kappa'], 3)}.")
            if s["iv_dates"] and var == "mean_capped":
                w("")
                w("Stage IV dates: " + ", ".join(s["iv_dates"]) + ".")
            w("")
    w("## Problems with the data or the rules")
    w("")
    for item in extra["problems"]:
        w(f"- {item}")
    w("")
    w("## Suggested caption for table_s_aqi.tex")
    w("")
    vt, it = T["test"]["mean_capped"], T["ifs"]["mean_capped"]
    w("Label suggestion: `tab:s_aqi`.")
    w("")
    w("> Agreement of the \\pmt\\ warning events with the categories of the national air quality index "
      "reconstructed from the station data. For each station and day the index is the largest sub-index of PM$_{10}$, "
      "\\pmt, NO$_2$, SO$_2$ and NH$_3$ as 24-h means and of CO and O$_3$ as the largest 8-h mean, with the breakpoints "
      "of \\rf{CPCB2015}{CPCB (2015)}; a sub-index needs 16 hours of data, an index three sub-indices, one of them "
      "\\pmt\\ or PM$_{10}$. The sub-index continues the slope of the very poor band into the severe band and stops at "
      "500. The city index is the mean of the station indices on days with at least ten of them. Both: days on which "
      "the city-mean \\pmt\\ and the index both exceed the threshold; proxy only and index only: one of them; hit "
      "rate, share of the index events that the \\pmt\\ event flags; FAR, share of the \\pmt\\ events without an "
      f"index event; $\\kappa$, Cohen's kappa. With the median of the station indices $\\kappa$ is "
      f"{fmt(T['test']['median_capped']['vp']['kappa'])} and {fmt(T['test']['median_capped']['severe']['kappa'])} on "
      f"the test days; without the cap at 500 it is {fmt(T['test']['mean_uncapped']['vp']['kappa'])} and "
      f"{fmt(T['test']['mean_uncapped']['severe']['kappa'])}.")
    w("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# -------------------------------------------------------------------------------------------------------------- main
def main(out_dir: Path) -> None:
    t0 = time.time()
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')}  {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("reading hourly panel")
    long = pd.read_parquet(PANEL, columns=["time", "station_id", *POLL])
    long = long[(long["time"] >= pd.Timestamp(PERIOD[0])) & (long["time"] < pd.Timestamp(PERIOD[1]) + pd.Timedelta(days=1))]
    log(f"rows {len(long):,}, stations {long['station_id'].nunique()}")
    hourly_checks = {
        "o3_peak_hour": int(long.groupby(long["time"].dt.hour)["o3"].mean().idxmax()),
        "max": {LABEL[p]: float(long[p].max()) for p in POLL},
        "negative": {LABEL[p]: int((long[p] < 0).sum()) for p in POLL},
        "zero": {LABEL[p]: int((long[p] == 0).sum()) for p in POLL},
        "co_zero_share": float((long["co"] == 0).sum() / long["co"].notna().sum()),
        "co_zero_stations": {int(k): int(v) for k, v in
                             long.loc[long["co"] == 0, "station_id"].value_counts().head(3).items()},
        "pm_at_1000": {LABEL[p]: int((long[p] >= 1000).sum()) for p in ("pm25", "pm10")},
    }
    trunc_days = {}
    for p in ("pm25", "pm10"):
        t = long.loc[long[p] >= 1000, ["station_id", "time"]]
        trunc_days[p] = pd.DataFrame({"station_id": t["station_id"].to_numpy(),
                                      "date": t["time"].dt.floor("D").to_numpy()}).drop_duplicates()
    log("station-days")
    st = station_days(long)
    del long
    days = pd.date_range(*PERIOD, freq="D")
    city = city_days(st, days)
    target = load_city()
    city["pm25"] = target["pm25"].reindex(city.index)
    city["n_target_stations"] = target["n_stations"].reindex(city.index)

    # rebuild check of the target
    both = city["pm25"].notna() & city["pm25_rebuilt"].notna()
    diff = (city.loc[both, "pm25"] - city.loc[both, "pm25_rebuilt"]).abs()
    rebuild = {"days": int(city["pm25"].notna().sum()), "rebuilt_days": int(city["pm25_rebuilt"].notna().sum()),
               "equal_days": int((diff < 1e-3).sum()), "max_abs_diff": float(diff.max())}
    log(f"target rebuild: {rebuild}")

    # date sets
    test_mask = (city.index >= pd.Timestamp(TEST[0])) & (city.index <= pd.Timestamp(TEST[1])) & city["pm25"].notna()
    test_dates = city.index[test_mask]
    ifs = pd.read_parquet(IFS_FILE, columns=["issue", "target"])
    ifs_dates = pd.DatetimeIndex(sorted(pd.to_datetime(ifs["target"]).unique()))
    allobs = target["pm25"]
    allobs = allobs[allobs.index >= pd.Timestamp("2018-01-01")].dropna()
    issue_ok = allobs.reindex(pd.to_datetime(ifs["issue"])).notna().to_numpy()
    ifs_obs_dates = pd.DatetimeIndex(sorted(pd.to_datetime(ifs.loc[issue_ok, "target"]).unique()))
    full_dates = city.index[city["pm25"].notna()]
    sets = {"test": city.loc[test_dates], "ifs": city.loc[ifs_dates], "ifs_issue_obs": city.loc[ifs_obs_dates],
            "full_period": city.loc[full_dates]}
    assert sets["ifs"]["pm25"].notna().all()

    res = {"rules": {"breakpoints": {LABEL[p]: BP[p] for p in POLL}, "min_hours": MIN_HOURS, "min_pollutants": MIN_POLL,
                     "window_8h": WIN, "window_min_hours": WIN_MIN, "min_stations": MIN_STATIONS},
           "hourly_checks": hourly_checks, "contingency": {}, "city": {"rebuild_check": rebuild}}

    def city_summary(df):
        idx = df["aqi_mean"].notna()
        return {"dates": int(len(df)), "with_index": int(idx.sum()),
                "stations_median": float(df["n_stations"].median()), "stations_min": int(df["n_stations"].min()),
                "stations_max": int(df["n_stations"].max()),
                "target_stations_median": float(df["n_target_stations"].median()),
                "dates_without_index": [d.strftime("%Y-%m-%d") for d in df.index[~idx]]}

    for key in ("test", "ifs"):
        res["city"][key] = city_summary(sets[key])
    res["city"]["ifs_issue_obs_dates"] = int(len(ifs_obs_dates))

    for key, df in sets.items():
        res["contingency"][key] = {"mean_capped": contingencies(df, "aqi_mean"),
                                   "median_capped": contingencies(df, "aqi_median"),
                                   "mean_uncapped": contingencies(df, "aqi_mean_uncapped"),
                                   "median_uncapped": contingencies(df, "aqi_median_uncapped"),
                                   "mean_rounded": rounded_contingencies(df),
                                   "mean_literal": contingencies(df, "aqi_mean_literal")}
    res["literal_gap"] = literal_gap()
    res["near_cuts"] = {k: near_cuts(sets[k]) for k in ("test", "ifs")}
    res["ladder"] = {k: ladder(sets[k]) for k in ("test", "ifs")}
    res["attribution"] = {k: attribution(sets[k]) for k in ("test", "ifs")}
    res["cross"] = {}
    for k in ("test", "ifs"):
        ct = cross_table(sets[k])
        res["cross"][k] = {"table": ct["table"].to_dict(orient="index"), "n": ct["n"], "unweighted": ct["unweighted"],
                           "linear": ct["linear"]}
        res["cross"][k]["table"] = {r: {c: int(v) for c, v in row.items()} for r, row in res["cross"][k]["table"].items()}
    res["governing"] = {k: governing(st, sets[k]) for k in ("test", "ifs")}
    res["stage_iv"] = {}
    for k in ("test", "ifs"):
        res["stage_iv"][k] = {}
        for var, col in (("mean_capped", "aqi_mean"), ("mean_uncapped", "aqi_mean_uncapped"),
                         ("median_capped", "aqi_median")):
            s = stage_table(sets[k], col)
            s["table"] = {r: {c: int(v) for c, v in row.items()} for r, row in s["table"].to_dict(orient="index").items()}
            res["stage_iv"][k][var] = s

    # station-day summaries
    stab = pd.read_csv(ROOT / "data" / "interim" / "station_table.csv").set_index("station_id")
    dup = stab["name"].duplicated(keep=False)
    names = {k: (f"{r['name']} {r['agency']}" if dup[k] else r["name"]).replace("_", " ") for k, r in stab.iterrows()}

    def st_sum(mask):
        s = st[mask]
        q = s[s["qualifies"]]
        return {"station_days": int(len(s)), "qualifying": int(len(q)), "no_pm": int((~s["has_pm"]).sum()),
                "fewer_than_3": int((s["has_pm"] & (s["n_sub"] < MIN_POLL)).sum()),
                "pm25_target_days": int(s["pm25_target"].notna().sum()),
                "avail": {p: float(q[f"s_{p}"].notna().mean()) for p in POLL},
                "n_sub_dist": {str(k): int(v) for k, v in q["n_sub"].value_counts().sort_index().items()},
                "categories": {str(k): int(v) for k, v in q["category"].value_counts().sort_index().items()},
                "governing_all": {LABEL[p]: int(v) for p, v in q["governing"].value_counts().items()},
                "above_poor_by_gas": {LABEL[p]: int((q[f"s_{p}"] > 300).sum()) for p in POLL},
                "above_severe_by_gas": {LABEL[p]: int((q[f"s_{p}"] > 400).sum()) for p in POLL},
                "o3_8h_above_208": int((q["c_o3"] > 208).sum()), "o3_8h_above_350": int((q["c_o3"] > 350).sum()),
                "o3_8h_above_208_oct_feb": int(((q["c_o3"] > 208) & q["date"].dt.month.isin(WINTER)).sum()),
                "o3_8h_above_208_stations": {str(names.get(k, k)): int(v) for k, v in
                                             q.loc[q["c_o3"] > 208, "station_id"].value_counts().head(5).items()},
                "o3_8h_max": float(q["c_o3"].max()),
                "uncapped_above_500": int((q["aqi_uncapped"] > 500).sum()),
                "ties_at_500": int((q["governing_strict"] == "tie").sum()),
                "ties_pm25_pm10_only": int((q["tie_pollutants"] == "pm25+pm10").sum())}

    tmask = (st["date"] >= pd.Timestamp(TEST[0])) & (st["date"] <= pd.Timestamp(TEST[1]))
    st_summary = {"test": st_sum(tmask), "full": st_sum(st["date"].notna())}
    # station-days with a truncated hour (1000 ug m-3) whose daily mean stays below the concentration of the cap
    trunc = {}
    for p in ("pm25", "pm10"):
        b = BP[p]
        cap_c = b[-1] + (b[-1] - b[-2])
        flag = st[["station_id", "date"]].merge(trunc_days[p].assign(trunc=True), on=["station_id", "date"],
                                                 how="left")["trunc"].eq(True).to_numpy(dtype=bool)
        m = pd.Series(flag, index=st.index) & st["qualifies"]
        trunc[LABEL[p]] = {"station_days": int(m.sum()), "test_station_days": int((m & tmask).sum()),
                           "test_below_cap_concentration": int((m & tmask & (st[f"c_{p}"] < cap_c)).sum()),
                           "cap_concentration": cap_c}
    hourly_checks["truncated_station_days"] = trunc
    hourly_checks["co_zero_station_names"] = {str(names.get(k, k)): v for k, v in hourly_checks["co_zero_stations"].items()}
    st_summary["test"]["o3_8h_above_208_nov_jan"] = int(((st["c_o3"] > 208) & st["qualifies"] & tmask &
                                                         st["date"].dt.month.isin((11, 12, 1))).sum())
    res["station_days"] = st_summary

    # problems found in the data or the rules, written from the numbers
    s = st_summary["test"]
    gas_vp = {k: v for k, v in s["above_poor_by_gas"].items() if k not in ("PM2.5", "PM10") and v}
    lad = {pair: {r["step"][:2]: r for r in res["ladder"]["test"][pair]} for pair in ("vp", "severe")}
    gas_days = {pair: lad[pair]["L4"]["changed_from_previous"] for pair in ("vp", "severe")}
    set_days = {pair: lad[pair]["L2"]["changed_from_previous"] for pair in ("vp", "severe")}
    tst = sets["test"]
    lit_moves = {name: int(np.sum((tst["aqi_mean"].to_numpy() > cidx) != (tst["aqi_mean_literal"].to_numpy() > cidx)))
                 for name, _, cidx in PAIRS}
    res["literal_moves_test"] = lit_moves
    lg = res["literal_gap"]
    problems = [
        "The report leaves four rules open: the city value (C5), the upper end of the severe band (C2), the 8-h "
        "windows and their completeness (C3), and how concentrations between two integer ranges map (C1). It is "
        "inconsistent on the cap: Tables 3.2 and 3.11 define a 0-500 scale, the worked example prints sub-indices up to "
        "1765 (pdf pp 40-43).",
        "The published index of Delhi that GRAP reads cannot be rebuilt exactly: the report gives no rule for a city "
        "value, its stations and its time window, and the bulletin values are not in the project; the comparison is "
        "with an index rebuilt by stated conventions, not with the published one.",
        f"Stage IV depends on the open severe band: under C2 a station's PM2.5 sub-index reaches 450 at "
        f"{res['stage_iv']['test']['mean_capped']['pm25_cut_for_450']:.0f} µg m-3, a value set by the convention, and "
        f"the number of stage IV test days is {res['stage_iv']['test']['mean_capped']['stage_iv_days']} with the cap "
        f"at 500, {res['stage_iv']['test']['mean_uncapped']['stage_iv_days']} without it and "
        f"{res['stage_iv']['test']['median_capped']['stage_iv_days']} with the median of the stations.",
        f"Hourly PM2.5 and PM10 stop at 1000 µg m-3 in the export, the largest value present: "
        f"{hourly_checks['pm_at_1000']['PM2.5']} and {hourly_checks['pm_at_1000']['PM10']} hours at 1000 from "
        f"{PERIOD[0]}, on {trunc['PM2.5']['station_days']} and {trunc['PM10']['station_days']} qualifying station-days. "
        f"Such an hour can only lower a daily mean, and the sub-index only where the mean stays below the "
        f"concentration of the cap, 380 for PM2.5 and 510 for PM10: on {trunc['PM2.5']['test_below_cap_concentration']} "
        f"and {trunc['PM10']['test_below_cap_concentration']} station-days of the test period. Index events can "
        f"therefore only be undercounted.",
        f"No negative values. Zeros make up {100 * hourly_checks['co_zero_share']:.1f} % of the CO hours, most at "
        f"{', '.join(f'{k} {v}' for k, v in hourly_checks['co_zero_station_names'].items())} hours; they count as "
        f"valid under C4 and can only lower CO sub-indices, which set "
        f"{res['governing']['test']['Very poor or severe']['c6_counts']['CO'] or 'none of the'} station indices on "
        f"the very poor and severe city-days of the test period.",
        f"Gaseous sub-indices above 300 on qualifying station-days of the test period: "
        f"{', '.join(f'{k} {v}' for k, v in gas_vp.items()) or 'none'}. O3 8-h maxima above 208 µg m-3, very poor by "
        f"O3: {s['o3_8h_above_208']} station-days, {s['o3_8h_above_208_oct_feb']} of them in October to February and "
        f"{s['o3_8h_above_208_nov_jan']} in November to January, when ozone formation is weakest; above 350: "
        f"{s['o3_8h_above_350']}, largest {s['o3_8h_max']:.0f}; most at "
        f"{', '.join(f'{k} {v}' for k, v in s['o3_8h_above_208_stations'].items())}. The winter values are doubtful; "
        f"they enter unscreened under C4 but change little: adding every gas to the PM index, ladder step L3 to L4, "
        f"changes the city category on {ndays(gas_days['vp'])} at the 300 cut and on {ndays(gas_days['severe'])} at "
        f"the 400 cut.",
        f"The station sets differ: the index uses stations with three sub-indices and 16 h, the target stations with "
        f"18 h of PM2.5; on the test dates the median numbers per day are {res['city']['test']['stations_median']:.0f} "
        f"and {res['city']['test']['target_stations_median']:.0f}. Passing from the target stations to the qualifying "
        f"stations, ladder step L1 to L2, changes the city category on {ndays(set_days['vp'])} at the 300 cut and "
        f"on {ndays(set_days['severe'])} at the 400 cut.",
        f"Ties at the cap: {s['ties_at_500']} qualifying station-days of the test period have two or more sub-indices "
        f"at 500, {s['ties_pm25_pm10_only']} of them PM2.5 and PM10 alone, so on severe days the pollutant that sets "
        f"the index is often both; the shares are given with ties apart and with ties split by the uncapped "
        f"sub-index (C6).",
        f"The literal formula of pdf p 39 is not continuous: with \"subtract one from ILO\" a concentration at the "
        f"bottom of a range gets the top index of the range below, e.g. PM2.5 121 µg m-3, a very poor concentration "
        f"in Table 3.11, gets 300, a Poor index; it differs from C1 by up to "
        f"{max(max(v.values()) for v in lg.values()):.1f} index points (CO at 1.1 mg m-3), "
        f"{max(lg['PM2.5'].values()):.1f} for PM2.5 at 61 and 91 µg m-3, and by "
        f"{lg['PM2.5']['Very poor']:.2f} for PM2.5 at the 300 cut. In the contingency tables the variant 'literal "
        f"formula' moves {ndays(lit_moves['vp'])} across the 300 cut and {ndays(lit_moves['severe'])} across the 400 "
        f"cut.",
        "The supplement has its own reference list, which lacks CPCB 2015; the suggested caption cites it with "
        "\\rf{CPCB2015}, so the entry of main.tex (line 231) must be added to the supplement's list, or the caption "
        "must cite it without the link.",
    ]
    secs = time.time() - t0
    extra = {"run_date": time.strftime("%Y-%m-%d %H:%M"), "seconds": secs,
             "machine": f"{platform.system()} {platform.release()}, Python {platform.python_version()}, "
                        f"pandas {pd.__version__}, NumPy {np.__version__}, below-normal priority",
             "inputs": {"data/interim/delhi_hourly_long.parquet": {"use": "hourly station panel", "sha256": sha256(PANEL)},
                        "data/interim/daily_city.parquet": {"use": "the Letter's target (common.load_city)",
                                                            "sha256": sha256(CITY)},
                        "results/revision/hw/cal_log_h1_nwp_cqr_aci.parquet": {"use": "IFS-scored target dates",
                                                                               "sha256": sha256(IFS_FILE)},
                        "literature/official_documents/CPCB2014_NAQI/CPCB_2014_National_Air_Quality_Index_CUPS-82-2014-15.pdf":
                            {"use": "rules of the index", "sha256": sha256(CPCB_PDF)}},
             "problems": problems}
    res["problems"] = problems
    res["run"] = {k: v for k, v in extra.items() if k != "problems"}

    # files
    keep = ["station_id", "date", "qualifies", "n_sub", "aqi", "aqi_uncapped", "aqi_literal", "governing",
            "governing_strict", "tie_pollutants", "category", "pm25_target"] + [f"c_{p}" for p in POLL] + \
           [f"n_{p}" for p in POLL] + [f"s_{p}" for p in POLL]
    st[keep].to_parquet(out_dir / "station_day_aqi.parquet", index=False)
    city.to_parquet(out_dir / "city_day_aqi.parquet")
    (out_dir / "numbers.json").write_text(json.dumps(nat(res), indent=1, ensure_ascii=False), encoding="utf-8")
    write_tex(out_dir / "table_s_aqi.tex", res)
    write_md(out_dir / "numbers.md", res, st_summary, extra)
    log(f"done in {secs:.1f} s")
    (out_dir / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "revision2" / "aqi")
