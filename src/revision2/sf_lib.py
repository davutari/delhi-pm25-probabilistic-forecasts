"""Shared helpers of the scripts src/revision2/sf_*.py.

Import this module before numpy: it limits the numerical libraries to two threads and lowers the priority of the
current process to below normal (only this process; no other process is touched). Inputs are read from the stored
forecasts of results/revision/hw (the operational setting of the letter) and from data/interim; every output
goes to results/revision2/details.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import psutil  # noqa: E402

psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)  # this process only

P = Path(__file__).resolve().parents[2]
SRC = P / "src"
for _d in (SRC, SRC / "revision", SRC / "revision2"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

threadpool_limits(2)

from analyze_main import (END, NWP_START, TEST_START, VAL_YEARS, WINTER, choose_pstar, crps_from_quantiles,  # noqa: E402,F401
                          exceed_prob, in_period)
from common import load_city  # noqa: E402
from resample import month_bootstrap, month_ci  # noqa: E402,F401

HW = P / "results" / "revision" / "hw"
OUT = P / "results" / "revision2" / "details"
PARTS = OUT / "parts"
TAUS = np.array(json.loads((HW / "meta.json").read_text())["taus"])
LEVELS = json.loads((HW / "warning_levels.json").read_text())
THR = (120, 250)


def pstar(name, h, c):
    return float(LEVELS[f"{name}_h{h}"][str(int(c))])


def allobs():
    """Observed daily city mean from 2018, missing days dropped (as warn_scores.py and references.py)."""
    a = load_city()["pm25"]
    return a[a.index >= pd.Timestamp("2018-01-01")].dropna()


def cal(name, h, mode="nwp", variant="cqr_aci", d=HW):
    return pd.read_parquet(d / f"cal_{name}_h{h}_{mode}_{variant}.parquet")


def qmat(df, prefix="q", K=None):
    K = K or len(TAUS)
    return df[[f"{prefix}{k}" for k in range(K)]].to_numpy()


def test_days(name, h, ao, need_issue_obs=True, mode="nwp"):
    """Calibrated forecasts of the IFS test period (targets 15 March 2024 to 30 September 2026), sorted by issue day;
    with need_issue_obs, only days with an observation on the issue day, as warn_scores.py does."""
    c = cal(name, h, mode)
    start = NWP_START if mode == "nwp" else TEST_START
    c = c[in_period(c["target"], start, END, None)].sort_values("issue")
    pers = ao.reindex(c["issue"]).to_numpy()
    if need_issue_obs:
        ok = np.isfinite(pers)
        c, pers = c[ok], pers[ok]
    c = c.reset_index(drop=True)
    return c, pers


def hmf(o, w):
    o, w = np.asarray(o, bool), np.asarray(w, bool)
    return int(np.sum(o & w)), int(np.sum(o & ~w)), int(np.sum(~o & w))


def csi(o, w):
    H, M, F = hmf(o, w)
    return H / (H + M + F) if H + M + F else np.nan


def pod(o, w):
    H, M, _ = hmf(o, w)
    return H / (H + M) if H + M else np.nan


def far(o, w):
    H, _, F = hmf(o, w)
    return F / (H + F) if H + F else np.nan


def warn_summary(o, w, targets, with_ci=True):
    """Hits, misses, false alarms, POD, FAR, CSI and their calendar-month intervals (resample.py, 2000, seed 0)."""
    H, M, F = hmf(o, w)
    r = {"n": int(len(o)), "events": int(np.sum(o)), "hits": H, "misses": M, "false_alarms": F,
         "pod": pod(o, w), "far": far(o, w), "csi": csi(o, w)}
    if with_ci:
        for k, fn in (("pod", pod), ("far", far), ("csi", csi)):
            r[f"{k}_ci"] = list(month_ci(lambda i, fn=fn: fn(o[i], w[i]), targets))
    return r


def dcsi_ci(o, wa, wb, targets):
    """CSI(a) - CSI(b) with its calendar-month interval."""
    return {"d_csi": csi(o, wa) - csi(o, wb),
            "d_csi_ci": list(month_ci(lambda i: csi(o[i], wa[i]) - csi(o[i], wb[i]), targets))}


def clean(x):
    """JSON-safe copy: numpy scalars to Python, NaN to None, floats rounded to 6 significant decimals."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return None if not np.isfinite(x) else round(x, 6)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp,)):
        return str(x.date())
    return x


def write_part(name, obj, script):
    PARTS.mkdir(parents=True, exist_ok=True)
    obj = {"script": f"src/revision2/{script}", "written": time.strftime("%Y-%m-%d %H:%M:%S"), **obj}
    (PARTS / f"{name}.json").write_text(json.dumps(clean(obj), indent=1, ensure_ascii=False), encoding="utf-8")
    print("written", PARTS / f"{name}.json", flush=True)
