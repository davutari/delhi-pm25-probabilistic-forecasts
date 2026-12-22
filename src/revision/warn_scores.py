"""Warning scores against reference warnings, and paired contrasts of
meteorology, learner, prior and warning level, with intervals that keep episodes together.

Input: a results directory laid out like results/main (cal_<learner>_h<h>_<mode>_cqr_aci.parquet, warning_levels.json,
meta.json). Optional further directories (name=path) add the contrast of their forecast-driven chain against this one.

1. warn_scores.csv. For each lead h, meteorology (pp: ERA5 of the target day; nwp: the forecast meteorology of the
   directory), period (all test days; October-February) and threshold c in {120, 250} ug m-3, three warnings on the same
   days: the chain (P(C > c) >= p*_c, levels of warning_levels.json chosen on 2021-2023 with ERA5), persistence (the
   observed mean of the issue day exceeds c) and climatology (climatological probability >= its own level, chosen on
   2021-2023 like p*). Events, hits, misses, false alarms, POD, FAR and CSI with 95 % intervals; the paired CSI
   difference of the chain against each reference; the Brier skill score of the chain against climatology. Days
   without an observation on the issue day are dropped for all three.
2. contrasts.csv. On the forecast-driven days common to all forecasts compared, paired differences (other minus
   chain): meteorology (chain with forecast meteorology against the chain with ERA5 of the target day), each other
   learner (VentBox-CQR is the prior), the warning level (P >= 0.5 against p*) and the chains of the further
   directories. Change of the mean CRPS and of the Brier score in per cent of the chain's, change of CSI, with 95 %
   intervals, the Diebold-Mariano p-value of the CRPS difference, and the minimum detectable CRPS change (2.8 bootstrap
   standard errors, 80 % power at the 5 % level).
3. brier_decomposition.csv. Reliability, resolution and uncertainty (ten equal probability bins) of every forecast and
   reference on the same days, both thresholds.
Intervals: calendar-month cluster bootstrap of the target days (resample.py), 2000 resamples.

Usage: python -I src/revision/warn_scores.py <results dir> [name=dir ...]
"""
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "revision"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import (END, NWP_START, TEST_START, VAL_YEARS, WINTER, choose_pstar, clim_prob,  # noqa: E402
                          crps_from_quantiles, dm_test, exceed_prob, in_period)
from common import THRESHOLDS, load_city  # noqa: E402
from resample import episode_structure, month_bootstrap, month_ci  # noqa: E402

LEARNERS = ("log", "qrf", "vbox", "cnnbilstm", "tide")
CHAIN = "log"


def csi(o, w):
    H = np.sum(o & w); M = np.sum(o & ~w); F = np.sum(~o & w)
    return H / (H + M + F) if H + M + F else np.nan


def pod(o, w):
    H = np.sum(o & w); M = np.sum(o & ~w)
    return H / (H + M) if H + M else np.nan


def far(o, w):
    H = np.sum(o & w); F = np.sum(~o & w)
    return F / (H + F) if H + F else np.nan


def clim_for(days, allobs, c):
    """Climatological exceedance probability of each target day from 2018 to the year before the first scored year,
    as the climatological reference of analyze_main.py."""
    days = pd.DatetimeIndex(days)
    tr = allobs[allobs.index < pd.Timestamp(f"{days.year.min()}-01-01")]
    return clim_prob(tr.to_numpy(), tr.index.dayofyear.to_numpy(), days.dayofyear.to_numpy(), c)


def brier_terms(p, o, bins=10):
    p, o = np.asarray(p, float), np.asarray(o, float)
    k = np.minimum((p * bins).astype(int), bins - 1)
    ob = o.mean()
    rel = res = 0.0
    for b in range(bins):
        s = k == b
        if s.any():
            rel += s.sum() * (p[s].mean() - o[s].mean()) ** 2
            res += s.sum() * (o[s].mean() - ob) ** 2
    n = len(p)
    return {"bs": float(np.mean((p - o) ** 2)), "rel": rel / n, "res": res / n, "unc": ob * (1 - ob)}


class Dir:
    def __init__(self, path):
        self.path = Path(path)
        self.taus = np.array(json.loads((self.path / "meta.json").read_text())["taus"])
        self.levels = json.loads((self.path / "warning_levels.json").read_text())

    def cal(self, name, h, mode):
        f = self.path / f"cal_{name}_h{h}_{mode}_cqr_aci.parquet"
        return pd.read_parquet(f) if f.exists() else None

    def pstar(self, name, h):
        return {int(k): v for k, v in self.levels[f"{name}_h{h}"].items()}


def qmat(df, taus, suffix=""):
    return df[[f"q{k}{suffix}" for k in range(len(taus))]].to_numpy()


def warn_scores(D, allobs):
    rows = []
    for h in (1, 2, 3):
        pst = D.pstar(CHAIN, h)
        val = D.cal(CHAIN, h, "pp")
        val = val[val["year"].isin(VAL_YEARS)]
        pclim = {int(c): choose_pstar(val["y"].to_numpy(), clim_for(val["target"], allobs, c), c) for c in THRESHOLDS}
        for mode in ("pp", "nwp"):
            cal = D.cal(CHAIN, h, mode)
            start = TEST_START if mode == "pp" else NWP_START
            for pname, months in (("all", None), ("ONDJF", WINTER)):
                sel = cal[in_period(cal["target"], start, END, months)].sort_values("issue")
                pers = allobs.reindex(sel["issue"]).to_numpy()
                ok = np.isfinite(pers)
                sel, pers = sel[ok].reset_index(drop=True), pers[ok]
                y, q, tg = sel["y"].to_numpy(), qmat(sel, D.taus), sel["target"]
                for c in THRESHOLDS:
                    tag = int(c)
                    o = y > c
                    p = exceed_prob(q, D.taus, c)
                    pc = clim_for(tg, allobs, c)
                    warns = {"chain": p >= pst[tag], "persistence": pers > c, "climatology": pc >= pclim[tag]}
                    bs, bsc = (p - o) ** 2, (pc - o) ** 2
                    ep = episode_structure(tg, o)
                    base = {"h": h, "mode": mode, "period": pname, "threshold": tag, "n": len(y),
                            "events": int(o.sum()), "episodes": ep["runs"], "longest_run": ep["longest"],
                            "runs_crossing_month": ep["cross_month"], "pstar_chain": pst[tag],
                            "pstar_clim": pclim[tag]}
                    for wname, w in warns.items():
                        H = int(np.sum(o & w)); M = int(np.sum(o & ~w)); F = int(np.sum(~o & w))
                        r = dict(base, warning=wname, hits=H, misses=M, false_alarms=F, pod=pod(o, w), far=far(o, w),
                                 csi=csi(o, w))
                        for k, fn in (("csi", csi), ("pod", pod), ("far", far)):
                            r[f"{k}_lo"], r[f"{k}_hi"] = month_ci(lambda i, w=w, fn=fn: fn(o[i], w[i]), tg)
                        if wname == "chain":
                            r["bss_clim"] = 1 - bs.mean() / bsc.mean()
                            r["bss_lo"], r["bss_hi"] = month_ci(lambda i: 1 - bs[i].mean() / bsc[i].mean(), tg)
                        else:
                            wc = warns["chain"]
                            r["d_csi"] = csi(o, wc) - csi(o, w)
                            r["d_csi_lo"], r["d_csi_hi"] = month_ci(
                                lambda i, w=w, wc=wc: csi(o[i], wc[i]) - csi(o[i], w[i]), tg)
                        rows.append(r)
        print("warning scores h", h, flush=True)
    return pd.DataFrame(rows)


def contrasts(D, others, allobs):
    rows, decomp = [], []
    for h in (1, 2, 3):
        base = D.cal(CHAIN, h, "nwp")
        base = base[in_period(base["target"], NWP_START, END, None)]
        comps = {"meteorology: ERA5 of the target day": ("pp", D, CHAIN)}
        for n in LEARNERS:
            if n != CHAIN and D.cal(n, h, "nwp") is not None:
                comps[f"learner: {n}"] = ("nwp", D, n)
        for name, other in others.items():
            comps[f"setting: {name}"] = ("nwp", other, CHAIN)
        # common days of all compared forecasts
        m = base[["issue", "target", "y"]]
        tabs = {}
        for key, (mode, d, n) in comps.items():
            t = d.cal(n, h, mode)
            tabs[key] = t
            m = m.merge(t[["issue"]], on="issue")
        m = m.sort_values("issue").reset_index(drop=True)
        y, tg = m["y"].to_numpy(), m["target"]
        cb = base.set_index("issue").loc[m["issue"]]
        qc = qmat(cb, D.taus)
        crps_c = crps_from_quantiles(y, qc, D.taus)
        pst = D.pstar(CHAIN, h)
        fc = {"chain": (qc, D.taus, pst)}
        for key, (mode, d, n) in comps.items():
            t = tabs[key].set_index("issue").loc[m["issue"]]
            fc[key] = (qmat(t, d.taus), d.taus, d.pstar(n, h))
        fc["level: P >= 0.5"] = (qc, D.taus, {int(c): 0.5 for c in THRESHOLDS})
        for key, (q, taus, ps) in fc.items():
            if key == "chain":
                continue
            r = {"h": h, "contrast": key, "n": len(y)}
            if not key.startswith("level"):
                cr = crps_from_quantiles(y, q, taus)
                d = cr - crps_c
                r["crps_chain"], r["crps_other"] = float(crps_c.mean()), float(cr.mean())
                r["dcrps_pct"] = 100 * d.mean() / crps_c.mean()
                rep = month_bootstrap(lambda i: 100 * d[i].mean() / crps_c[i].mean(), tg)
                r["dcrps_lo"], r["dcrps_hi"] = np.percentile(rep, [2.5, 97.5])
                r["mde_crps_pct"] = 2.8 * np.std(rep)
                r["dm_p"] = dm_test(cr, crps_c, h)[2]
            for c in THRESHOLDS:
                tag = int(c)
                o = y > c
                pa, pb = exceed_prob(q, taus, c), exceed_prob(qc, D.taus, c)
                la, lb = (pa - o) ** 2, (pb - o) ** 2
                if not key.startswith("level"):
                    r[f"dbs_{tag}_pct"] = 100 * (la.mean() - lb.mean()) / lb.mean()
                    r[f"dbs_{tag}_lo"], r[f"dbs_{tag}_hi"] = month_ci(
                        lambda i: 100 * (la[i].mean() - lb[i].mean()) / lb[i].mean(), tg)
                wa, wb = pa >= ps[tag], pb >= pst[tag]
                r[f"dcsi_{tag}"] = csi(o, wa) - csi(o, wb)
                r[f"dcsi_{tag}_lo"], r[f"dcsi_{tag}_hi"] = month_ci(lambda i: csi(o[i], wa[i]) - csi(o[i], wb[i]), tg)
            rows.append(r)
        # Brier decomposition of every forecast and of climatology on these days
        for c in THRESHOLDS:
            o = y > c
            for key, (q, taus, _) in fc.items():
                if key.startswith("level"):
                    continue
                decomp.append(dict(h=h, threshold=int(c), forecast=key, n=len(y),
                                   **brier_terms(exceed_prob(q, taus, c), o)))
            decomp.append(dict(h=h, threshold=int(c), forecast="climatology", n=len(y),
                               **brier_terms(clim_for(tg, allobs, c), o)))
        print("contrasts h", h, "on", len(y), "days", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(decomp)


def main(main_dir, *others):
    D = Dir(main_dir)
    oth = {a.split("=", 1)[0]: Dir(a.split("=", 1)[1]) for a in others}
    allobs = load_city()["pm25"]
    allobs = allobs[allobs.index >= pd.Timestamp("2018-01-01")].dropna()
    ws = warn_scores(D, allobs)
    ws.to_csv(D.path / "warn_scores.csv", index=False)
    ct, bd = contrasts(D, oth, allobs)
    ct.to_csv(D.path / "contrasts.csv", index=False)
    bd.to_csv(D.path / "brier_decomposition.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 400, "display.precision", 3):
        sel = ws[(ws["mode"] == "nwp") & (ws["period"] == "all")]
        print(sel[["h", "threshold", "warning", "events", "episodes", "hits", "false_alarms", "csi", "csi_lo",
                   "csi_hi", "d_csi", "d_csi_lo", "d_csi_hi", "bss_clim", "bss_lo", "bss_hi"]].to_string(index=False))
        print(ct.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
