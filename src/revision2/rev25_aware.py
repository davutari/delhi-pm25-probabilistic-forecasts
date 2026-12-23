"""Delayed station feed, step 6: the chain trained for a known delay of the station feed.

Steps 2 to 5 keep the models of the chain, trained on complete days, and truncate only the day-D inputs of the
forecasts (L3, L6). Their loss mixes the information of the missing hours with a mismatch: the learner is fitted on
the mean of the stamps 18-23, its most used station input one day ahead, and receives that of the stamps 15-20 (L3) or
12-17 (L6), another part of the diurnal cycle. An operator who knows the delay builds the training features from the
same truncated feed. This step measures the loss that then remains.

Specification, written before any fit of this step (time stamp in results/revision2/latency/aware_spec.txt):
  R3, R6   the day-D station inputs of the training rows are truncated exactly as those of the forecasts (dayD_inputs
           of L3 and L6, rev25_lib.py). All else as the chain: training days, 19 levels, seeds 0 and 1, PARAMS,
           perfect-prognosis training features, IFS at issue (setting hw) for the forecasts, CQR offsets from the
           previous year's forecasts of the same variant, ACI with eta 0.01, stored warning levels p*.
  Scores   as rev25_score.py on the 919 IFS test days per lead: CRPS change against the chain and against L3 or L6,
           month-cluster interval, DM p, warnings at p*.
  Beside them, from stored forecasts and observations only: persistence with the complete and the truncated day, and
  the previous issue (the chain's forecast of the same target day issued on D-1 with lead h+1, h = 1 and 2), which
  needs no station value of day D.
  All of these are reported whatever the outcome. Nothing is selected on them and the chain does not change.

Usage: python -I -X utf8 src/revision2/rev25_aware.py fit <lead>     (one process per lead)
       python -I -X utf8 src/revision2/rev25_aware.py score
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rev25_lib import (DAYD_COLS, END, HW, LEADS, NWP_START, OUT, YEARS, load_dayd, low_priority,  # noqa: E402
                       override, same, write_json)
from rev25_harness import calibrate_chain  # noqa: E402
from rev25_refit import N_JOBS, design, fold, rows  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import crps_from_quantiles, dm_test, exceed_prob, in_period  # noqa: E402
from exp_main import SEEDS, TAUS  # noqa: E402
from experiment import PARAMS  # noqa: E402
from resample import month_bootstrap, month_ci  # noqa: E402
from warn_scores import csi, far, pod  # noqa: E402

AWARE = {"R3": "L3", "R6": "L6"}
THR = (120, 250)


def fit(h):
    meta = json.loads((HW / "meta.json").read_text())
    params = dict(PARAMS, n_jobs=N_JOBS)
    dayd = load_dayd()
    D = design(h, meta["theta"][str(h)])
    checks, out, t00 = [], [], time.time()
    for Y in YEARS:
        okl, sel, X, mode = fold(D, h, Y)
        Xtr0, ztr = D["Xl_pp"][okl], D["zl"][okl]
        # the override used on the training rows below must leave complete days unchanged
        ok = same(override(Xtr0, dayd["L0"])[DAYD_COLS].to_numpy(dtype=float), Xtr0[DAYD_COLS].to_numpy(dtype=float))
        checks.append(dict(check=f"h{h} Y{Y}: complete day-D inputs leave the training features unchanged", ok=bool(ok)))
        if not ok:
            sys.exit(checks[-1]["check"] + ": failed")
        for v, src in AWARE.items():
            t0 = time.time()
            Xtr, Xte = override(Xtr0, dayd[src]), override(X[sel], dayd[src])
            q = np.zeros((len(Xte), len(TAUS)))
            for k, t in enumerate(TAUS):
                for s in SEEDS:
                    m = lgb.LGBMRegressor(objective="quantile", alpha=float(t), random_state=s, **params).fit(Xtr, ztr)
                    q[:, k] += m.predict(Xte) / len(SEEDS)
            df = rows(D, h, Y, sel, mode, np.sort(q, axis=1))
            df.insert(0, "variant", v)
            out.append(df)
            print(f"h={h} Y={Y} {v}: train {len(Xtr)} test {len(Xte)} fold {time.time() - t0:.0f} s, "
                  f"total {time.time() - t00:.0f} s", flush=True)
    pd.concat(out, ignore_index=True).to_parquet(OUT / f"raw_log_aware_h{h}.parquet", index=False)
    write_json(OUT / f"aware_checks_h{h}.json", checks)
    print(f"h={h} done, {time.time() - t00:.0f} s", flush=True)


def warn(o, w):
    return {"hits": int(np.sum(o & w)), "misses": int(np.sum(o & ~w)), "false_alarms": int(np.sum(~o & w)),
            "csi": csi(o, w), "pod": pod(o, w), "far": far(o, w)}


def contrast(a, b, h, tg):
    """CRPS of a against b: change in %, month-cluster interval, DM p."""
    d = a - b
    rep = month_bootstrap(lambda i: 100 * d[i].mean() / b[i].mean(), tg)
    lo, hi = np.percentile(rep, [2.5, 97.5])
    return {"n": len(d), "crps": float(a.mean()), "crps_ref": float(b.mean()),
            "change_pct": float(100 * d.mean() / b.mean()), "lo": float(lo), "hi": float(hi),
            "dm_p": float(dm_test(a, b, h)[2])}


def score():
    levels = json.loads((HW / "warning_levels.json").read_text())
    dayd = load_dayd()
    cal = pd.read_parquet(OUT / "cal_log_latency.parquet")   # L0, L3, L6, MISS as scored by rev25_score.py
    checks = [c for h in LEADS for c in json.loads((OUT / f"aware_checks_h{h}.json").read_text())]
    if not all(c["ok"] for c in checks):
        sys.exit("a check of the fit stage failed: nothing is scored")
    qc = [f"q{k}" for k in range(len(TAUS))]
    res, cal_out = {}, []
    for h in LEADS:
        base = cal[(cal["variant"] == "L0") & (cal["h"] == h)].sort_values("issue").reset_index(drop=True)
        y, tg, issue = base["y"].to_numpy(), base["target"], pd.DatetimeIndex(base["issue"])
        taus = np.asarray(TAUS, dtype=float)
        Q = {"L0": base[qc].to_numpy()}
        for v in ("L3", "L6", "MISS"):
            Q[v] = cal[(cal["variant"] == v) & (cal["h"] == h)].set_index("issue").loc[issue, qc].to_numpy()
        raw = pd.read_parquet(OUT / f"raw_log_aware_h{h}.parquet")
        for v in AWARE:
            c, _, _ = calibrate_chain(raw[raw["variant"] == v].drop(columns="variant"), h)
            c = c[in_period(c["target"], NWP_START, END, None)].set_index("issue").loc[issue]
            assert np.array_equal(c["y"].to_numpy(), y) and (c["target"].to_numpy() == tg.to_numpy()).all()
            Q[v] = c[qc].to_numpy()
            f = c.reset_index()[["issue", "target", "year", "y"] + qc]
            f.insert(0, "variant", v)
            f.insert(1, "h", h)
            cal_out.append(f)
        C = {v: crps_from_quantiles(y, q, taus) for v, q in Q.items()}
        r = {"n": len(y), "crps": {v: float(c.mean()) for v, c in C.items()},
             "against_chain": {v: contrast(C[v], C["L0"], h, tg) for v in ("L3", "L6", "MISS", "R3", "R6")},
             "retrained_against_unchanged": {v: contrast(C[v], C[s], h, tg) for v, s in AWARE.items()}, "warnings": {}}
        pst = {int(k): float(x) for k, x in levels[f"log_h{h}"].items()}
        for thr in THR:
            o = y > thr
            W = {v: exceed_prob(q, taus, thr) >= pst[thr] for v, q in Q.items()}
            r["warnings"][str(thr)] = {v: warn(o, w) for v, w in W.items()}
            for v in ("L3", "L6", "MISS", "R3", "R6"):
                lo, hi = month_ci(lambda i, v=v: csi(o[i], W[v][i]) - csi(o[i], W["L0"][i]), tg)
                r["warnings"][str(thr)][v].update(d_csi=csi(o, W[v]) - csi(o, W["L0"]), d_csi_lo=lo, d_csi_hi=hi)
        # persistence, a point forecast scored by the same formula, on the days with a city mean of day D
        r["persistence"] = {}
        for v in ("L0", "L3", "L6"):
            p = dayd[v].reindex(issue)["pm25_l0"].to_numpy(dtype=float)
            ok = np.isfinite(p)
            cp = crps_from_quantiles(y[ok], np.repeat(p[ok, None], len(taus), axis=1), taus)
            r["persistence"][v] = {"n": int(ok.sum()), "crps": float(cp.mean())}
            if v == "L0":
                for u in ("L0", "L3", "L6", "MISS", "R3", "R6"):
                    r["persistence"][f"{u}_against_complete_day_persistence"] = contrast(C[u][ok], cp, h, tg[ok].reset_index(drop=True))
        # the previous issue: same target day, issued on D-1 with lead h+1; needs no station value of day D
        if h < 3:
            prev = cal[(cal["variant"] == "L0") & (cal["h"] == h + 1)].set_index("target")
            ok = tg.isin(prev.index).to_numpy()
            pv = prev.loc[tg[ok]]
            assert np.array_equal(pv["y"].to_numpy(), y[ok])
            r["previous_issue_against_chain"] = contrast(crps_from_quantiles(y[ok], pv[qc].to_numpy(), taus), C["L0"][ok], h,
                                                        tg[ok].reset_index(drop=True))
        res[str(h)] = r
        a = r["against_chain"]
        print(f"h={h}: " + "; ".join(f"{v} {a[v]['change_pct']:+.1f} % [{a[v]['lo']:+.1f}, {a[v]['hi']:+.1f}]" for v in a), flush=True)
    pd.concat(cal_out, ignore_index=True).to_parquet(OUT / "cal_log_aware.parquet", index=False)
    write_json(OUT / "aware_numbers.json", {"item": "delayed station feed, step 6", "checks": checks, "by_lead": res})
    print("written", flush=True)


if __name__ == "__main__":
    print("priority:", low_priority(), flush=True)
    if len(sys.argv) == 3 and sys.argv[1] == "fit":
        fit(int(sys.argv[2]))
    elif len(sys.argv) == 2 and sys.argv[1] == "score":
        score()
    else:
        sys.exit("usage: rev25_aware.py fit <lead> | score")
