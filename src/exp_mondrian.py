"""Seasonal Mondrian CQR+ACI against the pooled CQR+ACI of the main run (adoption rule fixed before the run).

Mondrian calibration: target days are split into October-February and March-September; for each group the static
CQR offsets come from the previous year's scores of the same group and the ACI tracking runs within the group
(the outcome of a forecast updates only the offsets of its own group). Learners from results/main/raw_<learner>_h<h>
with the ACI step of the main run (results/main/etas.json). Metrics on the validation years 2021-2023 (pp) decide;
the test years 2024-2026 (pp and nwp) follow.

A second taxonomy (argument 'level') groups the forecasts by their uncalibrated median, above or below 120 ug/m3,
instead of the season of the target day.

Usage: python -I src/exp_mondrian.py [learners] [season|level]     defaults: log season
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import (aci_track, calibrate, clim_prob, cqr_offsets, crps_from_quantiles, dm_test,  # noqa: E402
                          evaluate, exceed_prob, make_maps)
from common import RESULTS, THRESHOLDS, load_city  # noqa: E402
from exp_main import NWP_START, TAUS  # noqa: E402

WINTER = (10, 11, 12, 1, 2)
OUT = RESULTS / "mondrian"


TAXONOMY = {"kind": "season"}


def group(df):
    if TAXONOMY["kind"] == "level":
        return np.exp(df["z9"].to_numpy()) > 120.0  # median of the log learner before calibration
    return df["target"].dt.month.isin(WINTER).to_numpy()


def calibrate_mondrian(raw, name, theta, taus, eta, calib_source):
    zc = [c for c in raw.columns if c.startswith("z")]
    out = []
    for Y, df in raw.groupby("year"):
        prev = calib_source(Y)
        if prev is None or len(prev) < 100:
            continue
        fp, ip = make_maps(name, prev, theta)
        sp = ip(prev["y"].to_numpy()[:, None]) - prev[zc].to_numpy()
        gp = group(prev)
        fwd, inv = make_maps(name, df, theta)
        z = df[zc].to_numpy()
        s = inv(df["y"].to_numpy()[:, None]) - z
        g = group(df)
        used = np.zeros_like(z)
        for flag in (True, False):
            sel = g == flag
            if not sel.any():
                continue
            src = sp[gp == flag] if (gp == flag).sum() >= 40 else sp
            d0 = cqr_offsets(src, taus)
            sub = df[sel]
            used[sel] = aci_track(sub, s[sel], d0, eta, taus) if eta > 0 else np.repeat(d0[None, :], sel.sum(), 0)
        zcal = np.sort(z + used, axis=1)
        res = df[["issue", "target", "year", "mode", "h", "y"]].copy()
        qc = np.sort(fwd(zcal), axis=1)
        for k in range(len(taus)):
            res[f"q{k}"] = qc[:, k]
        out.append(res)
    return pd.concat(out, ignore_index=True) if out else None


def main(learners="log", kind="season"):
    global OUT
    TAXONOMY["kind"] = kind
    if kind != "season":
        OUT = RESULTS / f"mondrian_{kind}"
    OUT.mkdir(parents=True, exist_ok=True)
    etas = json.loads((RESULTS / "main" / "etas.json").read_text())
    allobs = load_city()["pm25"]
    allobs = allobs[allobs.index >= pd.Timestamp("2018-01-01")].dropna()
    rows, tests = [], []
    for learner in learners.split(","):
        for h in (1, 2, 3):
            raw = pd.read_parquet(RESULTS / "main" / f"raw_{learner}_h{h}.parquet")
            eta = etas[f"{learner}_h{h}"]
            for mode in ("pp", "nwp"):
                rm = raw[raw["mode"] == mode]
                if mode == "nwp":
                    rm = pd.concat([raw[(raw["mode"] == "pp") & (raw["year"] == 2023)], rm])

                def source(Y, mode=mode):
                    prev = raw[(raw["year"] == Y - 1) & (raw["mode"] == mode)]
                    if mode == "nwp" and len(prev) < 100:
                        prev = raw[(raw["year"] == Y - 1) & (raw["mode"] == "pp")]
                    return prev
                cals = {"pooled": calibrate(rm, learner, None, TAUS, eta, source),
                        "mondrian": calibrate_mondrian(rm, learner, None, TAUS, eta, source)}
                for period, years in (("val", (2021, 2022, 2023)), ("test", (2024, 2025, 2026))):
                    if mode == "nwp" and period == "val":
                        continue
                    train = allobs[allobs.index < pd.Timestamp(f"{years[0]}-01-01")]
                    sub = {}
                    for k, c in cals.items():
                        c = c[c["year"].isin(years)]
                        if mode == "nwp":
                            c = c[c["target"] >= pd.Timestamp(NWP_START)]
                        sub[k] = c.sort_values("issue").reset_index(drop=True)
                    for season, months in (("winter", WINTER), ("all", tuple(range(1, 13)))):
                        for k, c in sub.items():
                            c = c[c["target"].dt.month.isin(months)].reset_index(drop=True)
                            tdoy = c["target"].dt.dayofyear.to_numpy()
                            clim = {int(t): clim_prob(train.to_numpy(), train.index.dayofyear.to_numpy(), tdoy, t)
                                    for t in THRESHOLDS}
                            r = evaluate(c, TAUS, clim, allobs.reindex(c["issue"]).to_numpy())[0]
                            q = c[[f"q{j}" for j in range(len(TAUS))]].to_numpy()
                            cov = np.array([np.mean(c["y"].to_numpy() <= q[:, j]) for j in range(len(TAUS))])
                            r.update({"learner": learner, "h": h, "mode": mode, "period": period, "season": season,
                                      "calibration": k, "cov_mae": np.mean(np.abs(cov - TAUS)),
                                      "cov05": cov[0], "cov95": cov[-1], "p250": exceed_prob(q, TAUS, 250.).mean(),
                                      "o250": np.mean(c["y"].to_numpy() > 250)})
                            rows.append(r)
                        a = sub["mondrian"][sub["mondrian"]["target"].dt.month.isin(months)]
                        b = sub["pooled"][sub["pooled"]["target"].dt.month.isin(months)]
                        m = a.merge(b, on=["issue", "target", "y"], suffixes=("_a", "_b"))
                        yv = m["y"].to_numpy()
                        qa = m[[f"q{j}_a" for j in range(len(TAUS))]].to_numpy()
                        qb = m[[f"q{j}_b" for j in range(len(TAUS))]].to_numpy()
                        ca, cb = crps_from_quantiles(yv, qa, TAUS), crps_from_quantiles(yv, qb, TAUS)
                        t = {"learner": learner, "h": h, "mode": mode, "period": period, "season": season,
                             "n": len(yv), "rel_crps": ca.mean() / cb.mean() - 1}
                        t["dcrps"], _, t["p_crps"] = dm_test(ca, cb, h)
                        for thr in THRESHOLDS:
                            o = yv > thr
                            la, lb = (exceed_prob(qa, TAUS, thr) - o) ** 2, (exceed_prob(qb, TAUS, thr) - o) ** 2
                            t[f"dbs_{int(thr)}"], _, t[f"p_bs_{int(thr)}"] = dm_test(la, lb, h)
                            t[f"rel_bs_{int(thr)}"] = la.mean() / lb.mean() - 1 if lb.mean() > 0 else np.nan
                        tests.append(t)
    res, tst = pd.DataFrame(rows), pd.DataFrame(tests)
    res.to_csv(OUT / "metrics.csv", index=False)
    tst.to_csv(OUT / "tests.csv", index=False)
    cols = ["learner", "period", "mode", "season", "h", "calibration", "crps", "bss_250", "bss_120", "picp90",
            "cov_mae", "cov05", "cov95", "p250", "o250"]
    with pd.option_context("display.width", 250, "display.max_rows", 300, "display.precision", 4):
        v = res[res["period"] == "val"]
        print(v[cols].sort_values(["season", "h", "calibration"]).to_string(index=False))
        print(tst[tst["period"] == "val"].to_string(index=False))
    (OUT / "README.txt").write_text("Validation decides; test rows in metrics.csv and tests.csv.\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
