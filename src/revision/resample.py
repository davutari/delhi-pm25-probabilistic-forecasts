"""Resampling intervals that keep episodes together.

Calendar-month cluster bootstrap: the scored days are grouped by the calendar month of their target day, the months
are drawn with replacement as many times as there are months, and the statistic is recomputed on the concatenated
days. Every run of consecutive event days inside one month stays whole; runs that cross a month boundary are split
(episode_structure counts them). 2000 resamples, percentile intervals, fixed seed.
"""
import numpy as np
import pandas as pd

REPS = 2000


def month_groups(targets):
    """List of index arrays, one per calendar month of the target days (rows in their given order)."""
    m = pd.DatetimeIndex(targets).to_period("M")
    codes, uniq = pd.factorize(m)
    return [np.flatnonzero(codes == k) for k in range(len(uniq))]


def month_bootstrap(fn, targets, reps=REPS, seed=0):
    """Bootstrap replicates of fn(idx) under the calendar-month cluster bootstrap."""
    groups = month_groups(targets)
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for r in range(reps):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[g] for g in pick])
        out[r] = fn(idx)
    return out


def month_ci(fn, targets, reps=REPS, seed=0, level=0.95):
    v = month_bootstrap(fn, targets, reps, seed)
    v = v[np.isfinite(v)]
    a = (1 - level) / 2
    return float(np.percentile(v, 100 * a)), float(np.percentile(v, 100 * (1 - a)))


def episode_structure(targets, events):
    """Runs of consecutive calendar days with an event: number, longest, and how many cross a month boundary."""
    t = pd.DatetimeIndex(targets)[np.asarray(events, bool)].sort_values()
    if len(t) == 0:
        return {"runs": 0, "longest": 0, "cross_month": 0}
    new = np.r_[True, np.diff(t.values).astype("timedelta64[D]").astype(int) > 1]
    rid = np.cumsum(new)
    runs = [t[rid == k] for k in np.unique(rid)]
    return {"runs": len(runs), "longest": int(max(len(r) for r in runs)),
            "cross_month": int(sum(r[0].to_period("M") != r[-1].to_period("M") for r in runs))}
