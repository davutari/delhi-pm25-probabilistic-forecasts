"""Shared code of the scripts src/revision2/mf_*.py. Analysis only: stored forecasts and observations are read, nothing is fitted or downloaded, no existing
file is changed, and every output goes to results/revision2/contrasts.

Own implementations, checked against the project's functions and the stored tables by mf_harness.py:
  crps_q        CRPS of the 19 quantiles, 2/(K+1) sum_k pinball_tau_k (equation 3 of the letter; analyze_main)
  exceed_p      P(C > c): linear between the quantiles, exponential tails matched to the end densities
                (analyze_main.exceed_prob)
  clim_p        climatological exceedance probability of 2018 to the year before the first scored year, within
                15 days of the day of year (warn_scores.clim_for)
  choose_level  warning level of PSTAR_GRID with the highest CSI, ties to the higher level (analyze_main.choose_pstar)
  hmf/pod/far/csi  counts and scores; a score whose denominator is zero is NaN (warn_scores.py)
  dm_p          Diebold-Mariano p: Bartlett long-run variance at a given lag (default h + 6), the small-sample
                correction of Harvey et al (1997), t distribution with n - 1 df (analyze_main.dm_test, dm_robust.dm_p)
  resampling    month_sets   calendar-month cluster bootstrap of resample.py (2000 resamples, seed 0);
                season_sets  the same, months drawn within October-February and within March-September apart;
                episode_sets episodes (runs of event days widened by a buffer, overlapping windows merged) and the
                             remaining days in calendar-month blocks, the two strata drawn apart.
  pct_ci        percentile interval after dropping non-finite replicates, with their count.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "4"  # at most four threads

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for _p in (SRC, SRC / "revision"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

HW = ROOT / "results" / "revision" / "hw"
OUT = ROOT / "results" / "revision2" / "contrasts"
PARTS = OUT / "parts"
# further directories of the paired contrasts of table S4(a), as passed to warn_scores.py (name=dir)
SETTINGS = {"first": ROOT / "results" / "main", "cons": ROOT / "results" / "revision" / "cons",
            "hw_era5d": ROOT / "results" / "revision" / "hw_era5d",
            "la_era5d": ROOT / "results" / "revision" / "la_era5d"}
LEARNERS = ("log", "qrf", "vbox", "cnnbilstm", "tide")
CHAIN = "log"

NWP_START, END = "2024-03-15", "2026-09-30"
WINTER = (10, 11, 12, 1, 2)          # analyze_main.WINTER: October to February
VAL_YEARS = (2021, 2022, 2023)
PSTAR_GRID = tuple(np.round(np.arange(0.05, 0.851, 0.05), 2))
THRESHOLDS = (120.0, 250.0)
REPS, SEED = 2000, 0
TAUS = np.array(json.loads((HW / "meta.json").read_text())["taus"])


# ----------------------------------------------------------------------------------------------- process
def low_priority():
    """Below-normal priority for this process only; no other process is touched."""
    try:
        import psutil
        psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
        return "below normal (psutil)"
    except Exception:  # pragma: no cover
        if os.name == "nt":
            import ctypes
            k = ctypes.windll.kernel32
            k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
            return "below normal (ctypes)"
        os.nice(10)
        return "nice 10"


def write_part(name, obj):
    PARTS.mkdir(parents=True, exist_ok=True)
    f = PARTS / f"{name}.json"
    f.write_text(json.dumps(obj, indent=1, default=_json_default), encoding="utf-8")
    return f


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp,)):
        return x.strftime("%Y-%m-%d")
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def rnd(x, nd=4):
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else round(x, nd)


# ----------------------------------------------------------------------------------------------- data
def obs_full():
    """Daily city-mean PM2.5 on the calendar 2017-2026, NaN where missing (common.load_city)."""
    from common import load_city
    return load_city()["pm25"]


def obs_ref():
    """Observed means from 2018 without gaps, as references.py and warn_scores.py use them."""
    s = obs_full()
    return s[s.index >= pd.Timestamp("2018-01-01")].dropna()


def cal(d, name, h, mode, calib="cqr_aci"):
    return pd.read_parquet(Path(d) / f"cal_{name}_h{h}_{mode}_{calib}.parquet")


def levels(d=HW):
    return json.loads((Path(d) / "warning_levels.json").read_text())


def pstar(name, h, d=HW):
    return {int(k): float(v) for k, v in levels(d)[f"{name}_h{h}"].items()}


def qmat(df, suffix=""):
    return df[[f"q{k}{suffix}" for k in range(len(TAUS))]].to_numpy()


def in_test(target):
    t = pd.to_datetime(pd.Series(target))
    return np.asarray((t >= pd.Timestamp(NWP_START)) & (t <= pd.Timestamp(END)))


def warn_rows(h, d=HW, name=CHAIN, obs=None):
    """Days of table S1(b) at lead h: IFS forecasts for targets 15 March 2024 to 30 September 2026 with an
    observation on the issue day, sorted by issue (warn_scores.warn_scores, mode nwp, period all)."""
    obs = obs_ref() if obs is None else obs
    c = cal(d, name, h, "nwp")
    c = c[in_test(c["target"])].sort_values("issue")
    pers = obs.reindex(c["issue"]).to_numpy()
    ok = np.isfinite(pers)
    c = c[ok].reset_index(drop=True)
    c["pers"] = pers[ok]
    return c


# ----------------------------------------------------------------------------------------------- scores
def crps_q(y, q, taus=TAUS):
    u = np.asarray(y, float)[:, None] - np.asarray(q, float)
    pin = np.maximum(taus * u, (taus - 1) * u)
    return 2.0 / (len(taus) + 1) * pin.sum(axis=1)


def exceed_p(q, taus, c):
    """P(C > c) per row: linear interpolation between the quantiles, exponential tails whose rates match the
    density of the outermost interval (vectorised; the interior keeps np.interp row by row)."""
    q = np.asarray(q, float)
    n = len(q)
    F = np.empty(n)
    lo, hi = c < q[:, 0], c > q[:, -1]
    mid = ~(lo | hi)
    f1 = (taus[1] - taus[0]) / np.maximum(q[:, 1] - q[:, 0], 1e-6)
    fK = (taus[-1] - taus[-2]) / np.maximum(q[:, -1] - q[:, -2], 1e-6)
    F[lo] = taus[0] * np.exp((c - q[lo, 0]) * f1[lo] / taus[0])
    F[hi] = 1 - (1 - taus[-1]) * np.exp(-(c - q[hi, -1]) * fK[hi] / (1 - taus[-1]))
    for i in np.flatnonzero(mid):
        F[i] = np.interp(c, q[i], taus)
    return 1 - F


def clim_p(days, obs, c, half=15):
    days = pd.DatetimeIndex(days)
    tr = obs[obs.index < pd.Timestamp(f"{days.year.min()}-01-01")]
    ty, tdoy = tr.to_numpy(), tr.index.dayofyear.to_numpy()
    out = np.empty(len(days))
    for i, d in enumerate(days.dayofyear.to_numpy()):
        dd = np.abs(((tdoy - d + 182) % 365) - 182)
        sel = dd <= half
        out[i] = np.mean(ty[sel] > c) if sel.any() else np.nan
    return out


def hmf(o, w):
    o, w = np.asarray(o, bool), np.asarray(w, bool)
    return int(np.sum(o & w)), int(np.sum(o & ~w)), int(np.sum(~o & w))


def pod(o, w):
    H, M, _ = hmf(o, w)
    return H / (H + M) if H + M else np.nan


def far(o, w):
    H, _, F = hmf(o, w)
    return F / (H + F) if H + F else np.nan


def csi(o, w):
    H, M, F = hmf(o, w)
    return H / (H + M + F) if H + M + F else np.nan


def choose_level(y, p, c, grid=PSTAR_GRID):
    """(level, CSI) maximising the CSI of 'P >= level'; ties go to the higher level; an undefined CSI counts -1."""
    o = np.asarray(y) > c
    best = None
    for ps in grid:
        v = csi(o, np.asarray(p) >= ps)
        v = -1.0 if not np.isfinite(v) else v
        if best is None or v >= best[1]:
            best = (float(ps), float(v))
    return best


def dm_p(d, h, lags=None):
    """(p, statistic) of the Diebold-Mariano test of mean(d) = 0 with HLN correction."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    L = h + 6 if lags is None else int(lags)
    dc = d - d.mean()
    gamma = [np.sum(dc[k:] * dc[:n - k]) / n for k in range(L + 1)]
    var = gamma[0] + 2 * sum((1 - k / (L + 1)) * gamma[k] for k in range(1, L + 1))
    stat = d.mean() / np.sqrt(var / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(2 * stats.t.sf(abs(stat), df=n - 1)), float(stat)


def andrews_lags(d):
    """Automatic Bartlett bandwidth of Andrews (1991) under AR(1), as dm_robust.andrews_lags."""
    d = np.asarray(d, float) - np.mean(d)
    r = float(np.sum(d[1:] * d[:-1]) / np.sum(d * d))
    a = 4 * r ** 2 / ((1 - r) ** 2 * (1 + r) ** 2)
    return int(np.floor(1.1447 * (a * len(d)) ** (1 / 3))), r


# ----------------------------------------------------------------------------------------------- resampling
def _month_groups(labels):
    m = pd.DatetimeIndex(labels).to_period("M")
    codes, uniq = pd.factorize(m)
    return [np.flatnonzero(codes == k) for k in range(len(uniq))], list(uniq)


def month_sets(labels, reps=REPS, seed=SEED):
    """Index sets of the calendar-month cluster bootstrap (resample.month_bootstrap): months of the labels in the
    order of first appearance, drawn with replacement as many times as there are months."""
    groups, _ = _month_groups(labels)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        pick = rng.integers(0, len(groups), len(groups))
        out.append(np.concatenate([groups[g] for g in pick]))
    return out


def season_sets(labels, reps=REPS, seed=SEED, months=WINTER):
    """Month blocks drawn within two strata, winter (October-February) and the other months, each as many times as
    it has months, so that every resample holds the observed number of winter months."""
    groups, uniq = _month_groups(labels)
    gw = [g for g, u in zip(groups, uniq) if u.month in months]
    gr = [g for g, u in zip(groups, uniq) if u.month not in months]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        pw = rng.integers(0, len(gw), len(gw))
        pr = rng.integers(0, len(gr), len(gr))
        out.append(np.concatenate([gw[g] for g in pw] + [gr[g] for g in pr]))
    return out, {"winter_months": len(gw), "other_months": len(gr)}


def runs_of(days):
    """(first, last) day of each run of consecutive calendar days."""
    d = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(days))))
    if len(d) == 0:
        return []
    gap = np.diff(d.values).astype("timedelta64[D]").astype(int) > 1
    starts = np.r_[0, np.flatnonzero(gap) + 1]
    ends = np.r_[np.flatnonzero(gap), len(d) - 1]
    return [(d[s], d[e]) for s, e in zip(starts, ends)]


def episode_units(labels, events, buffer):
    """Episodes: each run of event days widened by `buffer` days on both sides; windows that overlap or touch are
    merged. Returns the row indices of each episode, the remaining rows grouped by calendar month, the runs and the
    merged windows."""
    t = pd.DatetimeIndex(labels)
    runs = runs_of(t[np.asarray(events, bool)])
    one, b = pd.Timedelta(days=1), pd.Timedelta(days=buffer)
    wins = []
    for s, e in runs:
        a, z = s - b, e + b
        if wins and a <= wins[-1][1] + one:
            wins[-1] = [wins[-1][0], max(wins[-1][1], z), wins[-1][2] + 1]
        else:
            wins.append([a, z, 1])
    eid = np.full(len(t), -1)
    for k, (a, z, _) in enumerate(wins):
        eid[(t >= a) & (t <= z)] = k
    ep = [np.flatnonzero(eid == k) for k in range(len(wins))]
    rest = np.flatnonzero(eid < 0)
    codes, uniq = pd.factorize(t[rest].to_period("M"))
    blocks = [rest[codes == k] for k in range(len(uniq))]
    return ep, blocks, runs, wins


def episode_sets(labels, events, buffer=3, reps=REPS, seed=SEED):
    """Two-stratum cluster bootstrap: the K episodes drawn K times with replacement and the M non-episode month
    blocks drawn M times, apart, so that every resample holds K episodes and none lacks event days."""
    ep, blocks, runs, wins = episode_units(labels, events, buffer)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        pe = rng.integers(0, len(ep), len(ep))
        pb = rng.integers(0, len(blocks), len(blocks))
        out.append(np.concatenate([ep[g] for g in pe] + [blocks[g] for g in pb]))
    info = {"buffer_days": buffer, "runs": len(runs), "episodes": len(ep), "runs_per_episode": [w[2] for w in wins],
            "episode_days": [int(len(e)) for e in ep], "nonepisode_blocks": len(blocks),
            "nonepisode_days": int(sum(len(b) for b in blocks)),
            "windows": [[w[0].strftime("%Y-%m-%d"), w[1].strftime("%Y-%m-%d")] for w in wins]}
    return out, info


def boot(fn, sets):
    return np.array([fn(i) for i in sets], dtype=float)


def pct_ci(v, how="month_ci"):
    """Percentile 95 % interval of the finite replicates and the number of non-finite ones. how='month_ci' takes the
    levels as resample.month_ci computes them, (1 - 0.95) / 2 in floating point; 'direct' takes 2.5 and 97.5 as
    warn_scores.contrasts and numbers_sheet do."""
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if how == "month_ci":
        a = (1 - 0.95) / 2
        lo, hi = np.percentile(v[ok], 100 * a), np.percentile(v[ok], 100 * (1 - a))
    else:
        lo, hi = np.percentile(v[ok], [2.5, 97.5])
    return float(lo), float(hi), int((~ok).sum())


# ----------------------------------------------------------------------------------------------- binomial
def binom_cis(k, n):
    """Clopper-Pearson (exact) and Wilson 95 % intervals of k successes in n trials."""
    if n == 0:
        return {"exact": [None, None], "wilson": [None, None]}
    r = stats.binomtest(int(k), int(n))
    ex = r.proportion_ci(confidence_level=0.95, method="exact")
    wi = r.proportion_ci(confidence_level=0.95, method="wilson")
    return {"exact": [float(ex.low), float(ex.high)], "wilson": [float(wi.low), float(wi.high)]}


def mcnemar_exact(a, b):
    """Exact McNemar p of two paired binary outcomes (two-sided binomial test on the discordant pairs)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    if n10 + n01 == 0:
        return {"a_only": n10, "b_only": n01, "p": 1.0}
    return {"a_only": n10, "b_only": n01, "p": float(stats.binomtest(n10, n10 + n01, 0.5).pvalue)}
