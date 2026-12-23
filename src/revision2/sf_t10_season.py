"""Where the severe-day warnings fail, October-November against December-February.

Descriptive split, computed after the test; nothing is selected on it. Stored forecasts of
the chain (results/revision/hw, CQR and ACI, eta 0.01) with IFS at issue (nwp) and with ERA5 of the days D to D+h (pp),
the stored warning levels p*, persistence (issue-day mean above c). Warning sample of table S1(b): 919 IFS test days
per lead with an observation on the issue day. First the totals of table S1(b) are reproduced.

Severe days, c = 250, for October-November, the same without the record of 13-19 November 2024, and December-February:
  warnings        hits H, misses M, false alarms F and CSI of the chain, the chain with ERA5 and persistence
  discrimination  area under the ROC curve within the season of P(C > 250) and, for persistence, of the issue-day mean
  levels          H, M, F and CSI of the chain at other warning levels, 0.15 to 0.40
  CRPS            change of the mean CRPS with ERA5 of the days D to D+h
  intervals       95 %, 2000 moving-block resamples of target days, blocks of 7 days within each October-November and
                  December-February, seed 0, as in the protocol of the frozen test: a season holds four or six calendar
                  months of the test, too few for the month resampling of the letter
  learners        the area under the curve of all five probabilistic learners with either meteorology, minus that of the
                  issue-day mean, same intervals
Also H, M, F for c = 120 and 250 by season with the exact McNemar p of the hits of chain and persistence (days taken as
independent, which they are not: a lower bound on p).

Usage: python -I -X utf8 src/revision2/sf_t10_season.py
Writes results/revision2/details/parts/t10_season.json and manuscript/tables/tableS12_season_r2.tex.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "revision"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest, rankdata  # noqa: E402

from analyze_main import crps_from_quantiles, exceed_prob  # noqa: E402
from exp_main import TAUS  # noqa: E402

HW = ROOT / "results" / "revision" / "hw"
OUT = ROOT / "results" / "revision2" / "details" / "parts" / "t10_season.json"
TEX = ROOT / "manuscript" / "tables" / "tableS12_season_r2.tex"
KNOWN = {(1, 250): (23, 17, 9), (2, 250): (20, 20, 16), (3, 250): (12, 28, 4),
         (1, 120): (198, 10, 26), (2, 120): (200, 8, 39), (3, 120): (198, 10, 37)}
SEASONS = {"Oct-Nov": (10, 11), "Dec-Feb": (12, 1, 2), "Mar-Sep": (3, 4, 5, 6, 7, 8, 9)}
PANELS = {"Oct-Nov": "October and November", "Oct-Nov, no record": "October and November without 13 to 19 November 2024",
          "Dec-Feb": "December to February"}
LEARNERS = {"log": "LightGBM-log", "vbox": "VentBox-CQR", "qrf": "QRF", "cnnbilstm": "CNN-BiLSTM-Att", "tide": "TiDE"}
LEVELS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
Q = [f"q{k}" for k in range(19)]


def hmf(o, w):
    return [int((o & w).sum()), int((o & ~w).sum()), int((~o & w).sum())]


def csi(t):
    return t[0] / sum(t) if sum(t) else None


def auc(o, x):
    n1 = int(o.sum())
    n0 = len(o) - n1
    if not n1 or not n0:
        return None
    return float((rankdata(x)[o].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_rows(o, x):
    """AUC of every row of a resampled matrix, nan where a row holds one class only."""
    n1 = o.sum(1)
    n0 = o.shape[1] - n1
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((n1 > 0) & (n0 > 0),
                        ((rankdata(x, axis=1) * o).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0), np.nan)


def csi_rows(o, w):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (o & w).sum(1) / (o | w).sum(1)


def block_indices(dates, B=2000, L=7):
    """Moving-block resamples of the days of one season, one per row; blocks stay within a contiguous stretch of days."""
    d = np.asarray(dates, dtype="datetime64[D]")
    seg = np.concatenate([[0], np.cumsum(np.diff(d).astype(int) > 1)])
    starts = np.array([i for i in range(len(d) - L + 1) if seg[i] == seg[i + L - 1]])
    k, rng = int(np.ceil(len(d) / L)), np.random.default_rng(0)
    first = np.stack([rng.choice(starts, k) for _ in range(B)])
    return (first[:, :, None] + np.arange(L)).reshape(B, -1)[:, : len(d)]


def interval(v):
    """2.5 and 97.5 percentiles of the defined resamples and the number of undefined ones."""
    ok = np.isfinite(v)
    return [float(x) for x in np.percentile(v[ok], [2.5, 97.5])] + [int((~ok).sum())]


def boot(dates, ca, cb, o, pa, pb, conc, wa, wb, wp):
    i = block_indices(dates)
    a, b, q = (csi_rows(o[i], w[i]) for w in (wa, wb, wp))
    u, v, r = (auc_rows(o[i], x[i]) for x in (pa, pb, conc))
    return {"crps_era5_change_pct": interval(100 * (cb[i].mean(1) / ca[i].mean(1) - 1)),
            "csi_chain_minus_persistence": interval(a - q), "csi_era5_minus_chain": interval(b - a),
            "auc_chain_minus_persistence": interval(u - r), "auc_era5_minus_persistence": interval(v - r)}


def panel(dates, s, o, pa, pb, pers, wa, wb, wp, ca, cb):
    """All severe-day numbers of one set of days, with block intervals."""
    r = {"n": int(s.sum()), "events": int(o[s].sum())}
    for lab, w in (("chain", wa), ("chain_era5", wb), ("persistence", wp)):
        t = hmf(o[s], w[s])
        r[lab] = {"HMF": t, "csi": csi(t)}
    r["auc"] = {"chain": auc(o[s], pa[s]), "chain_era5": auc(o[s], pb[s]), "issue_day_mean": auc(o[s], pers[s])}
    r["levels"] = {f"{v:.2f}": {"HMF": hmf(o[s], pa[s] >= v), "csi": csi(hmf(o[s], pa[s] >= v))} for v in LEVELS}
    r["crps_era5_change_pct"] = float(100 * (cb[s].mean() / ca[s].mean() - 1))
    r["ci"] = boot(dates[s], ca[s], cb[s], o[s], pa[s], pb[s], pers[s], wa[s], wb[s], wp[s])
    return r


def learners(h, city, taus):
    """AUC of P(C > 250) of every learner within the two seasons beside that of the issue-day mean."""
    out = {}
    ref = pd.to_datetime(pd.read_parquet(HW / f"cal_log_h{h}_nwp_cqr_aci.parquet")["issue"])
    for name in LEARNERS:
        for mode in ("nwp", "pp"):
            d = pd.read_parquet(HW / f"cal_{name}_h{h}_{mode}_cqr_aci.parquet")
            d["issue"], d["target"] = pd.to_datetime(d["issue"]), pd.to_datetime(d["target"])
            d = d[d["issue"].isin(ref)].sort_values("target")
            assert len(d) == 919
            y, pers = d["y"].to_numpy(float), city["pm25"].reindex(d["issue"]).to_numpy(float)
            x, mon = exceed_prob(d[Q].to_numpy(float), taus, 250), d["target"].dt.month.to_numpy()
            for season in ("Oct-Nov", "Dec-Feb"):
                s = np.isfinite(pers) & np.isfinite(y) & np.isin(mon, SEASONS[season])
                o, a, b, days = y[s] > 250, x[s], pers[s], d["target"].to_numpy()[s]
                i = block_indices(days)
                out[f"h{h}_{season}_{name}_{mode}"] = {
                    "auc": auc(o, a), "issue_day_mean": auc(o, b),
                    "difference": auc(o, a) - auc(o, b), "ci": interval(auc_rows(o[i], a[i]) - auc_rows(o[i], b[i]))}
    return out


def num(v, d=2):
    t = f"{abs(v):.{d}f}"
    return ("$-$" if v < 0 and float(t) != 0 else "") + t


def table(res):
    eol = r"\\"
    lines = [
        r"% Written by src/revision2/sf_t10_season.py. Numbered S12 by hand, as S10 and S11.",
        r"\begin{table}[!htbp]", r"\centering", r"\renewcommand{\thetable}{S12}",
        r"\caption{Severe days by season, a split made after the test. (a) Warnings above 250\,\ugm\ of the chain with IFS "
        r"forecasts at issue, of the chain with ERA5 of the days $D$ to $D+h$ and of persistence, on the days of "
        r"table~S1(b). H, hits, M, misses, F, false alarms; $\Delta$CSI, critical success index of the chain with IFS "
        r"minus that of persistence; AUC, area under the receiver operating characteristic curve within the season of the "
        r"probability of exceeding 250\,\ugm\ and, for persistence, of the mean of the issue day, 0.5 without skill; "
        r"$\Delta$AUC, the chain with IFS minus persistence. Brackets, 95\% intervals from 2000 moving-block resamples of "
        r"the days of a season, in blocks of 7 days, as a season holds only four or six months of the test. (b) AUC of every "
        r"probabilistic learner with IFS forecasts and with ERA5; from December to February each value exceeds that of "
        r"persistence with an interval that excludes zero, in October and November none does.}\label{tab:s12}",
        r"\addtocounter{table}{-1}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lcccccccc}",
        r"\toprule", r"\multicolumn{9}{l}{(a) Chain and persistence}" + eol, r"\midrule",
        r" & \multicolumn{3}{c}{H/M/F} & & \multicolumn{3}{c}{AUC} & " + eol,
        r"\cmidrule(lr){2-4}\cmidrule(lr){6-8}",
        r"Lead & IFS & ERA5 & persistence & $\Delta$CSI & IFS & ERA5 & persistence & $\Delta$AUC" + eol, r"\midrule"]
    for i, (name, title) in enumerate(PANELS.items()):
        ev = res["panels"][f"h1_{name}"]["events"]
        lines.append((r"\addlinespace " if i else "") + r"\multicolumn{9}{l}{\textit{" + f"{title}, {ev} severe days"
                     + "}}" + eol)
        for h in (1, 2, 3):
            r = res["panels"][f"h{h}_{name}"]
            assert r["events"] == ev
            counts = ["/".join(map(str, r[k]["HMF"])) for k in ("chain", "chain_era5", "persistence")]
            dc = r["chain"]["csi"] - r["persistence"]["csi"]
            da = r["auc"]["chain"] - r["auc"]["issue_day_mean"]
            c1, c2 = r["ci"]["csi_chain_minus_persistence"], r["ci"]["auc_chain_minus_persistence"]
            cells = [f"{h} d", *counts, f"{num(dc)} [{num(c1[0])}, {num(c1[1])}]",
                     *(num(r["auc"][k]) for k in ("chain", "chain_era5", "issue_day_mean")),
                     f"{num(da)} [{num(c2[0])}, {num(c2[1])}]"]
            lines.append(" & ".join(cells) + eol)
    lines += [r"\bottomrule", r"\end{tabular}\par\medskip", r"\begin{tabular}{lcccccc}", r"\toprule",
              r"\multicolumn{7}{l}{(b) AUC, IFS / ERA5}" + eol, r"\midrule",
              r" & \multicolumn{3}{c}{October and November} & \multicolumn{3}{c}{December to February}" + eol,
              r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"Learner & 1 d & 2 d & 3 d & 1 d & 2 d & 3 d" + eol, r"\midrule"]
    grid = [(season, h) for season in ("Oct-Nov", "Dec-Feb") for h in (1, 2, 3)]
    for season, sign in (("Oct-Nov", False), ("Dec-Feb", True)):  # the statement of the caption
        assert all((r["ci"][0] > 0) == sign for k, r in res["learners"].items() if season in k)
    for name, label in LEARNERS.items():
        cells = [" / ".join(num(res["learners"][f"h{h}_{season}_{name}_{mode}"]["auc"]) for mode in ("nwp", "pp"))
                 for season, h in grid]
        lines.append(" & ".join([label, *cells]) + eol)
    lines.append(" & ".join(["persistence", *(num(res["learners"][f"h{h}_{season}_log_nwp"]["issue_day_mean"])
                                             for season, h in grid)]) + eol)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    TEX.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    taus = np.asarray(TAUS)
    levels = json.loads((HW / "warning_levels.json").read_text(encoding="utf-8"))
    city = pd.read_parquet(ROOT / "data" / "interim" / "daily_city.parquet")
    if "date" in city:
        city = city.set_index("date")
    city.index = pd.to_datetime(city.index)
    res = {"checks": [], "seasons": {}, "panels": {}, "learners": {}}
    for h in (1, 2, 3):
        res["learners"].update(learners(h, city, taus))
        a = pd.read_parquet(HW / f"cal_log_h{h}_nwp_cqr_aci.parquet")
        b = pd.read_parquet(HW / f"cal_log_h{h}_pp_cqr_aci.parquet")
        for d in (a, b):
            d["issue"], d["target"] = pd.to_datetime(d["issue"]), pd.to_datetime(d["target"])
        m = a.merge(b[["issue", "y"] + Q], on="issue", suffixes=("", "_pp")).sort_values("target")
        assert len(m) == len(a) == 919 and np.allclose(m["y"], m["y_pp"], equal_nan=True)
        y = m["y"].to_numpy(float)
        pers = city["pm25"].reindex(m["issue"]).to_numpy(float)
        ok = np.isfinite(pers) & np.isfinite(y)
        qa, qb = m[Q].to_numpy(float), m[[f"{c}_pp" for c in Q]].to_numpy(float)
        ca, cb = crps_from_quantiles(y, qa, taus), crps_from_quantiles(y, qb, taus)
        dates = m["target"].to_numpy()
        mon = m["target"].dt.month.to_numpy()
        for c in (250, 120):
            pa, pb = exceed_prob(qa, taus, c), exceed_prob(qb, taus, c)
            ps = levels[f"log_h{h}"][str(c)]
            o, wa, wb, wp = y > c, pa >= ps, pb >= ps, pers > c
            tot = tuple(hmf(o[ok], wa[ok]))
            res["checks"].append({"h": h, "c": c, "totals": tot, "ok": tot == KNOWN[(h, c)]})
            assert tot == KNOWN[(h, c)]
            for name, months in SEASONS.items():
                s = ok & np.isin(mon, months)
                e = s & o
                only_c, only_p = int((wa & ~wp & e).sum()), int((wp & ~wa & e).sum())
                res["seasons"][f"h{h}_c{c}_{name}"] = {
                    "n": int(s.sum()), "events": int(e.sum()), "chain": hmf(o[s], wa[s]), "chain_era5": hmf(o[s], wb[s]),
                    "persistence": hmf(o[s], wp[s]), "discordant_hits": [only_c, only_p],
                    "mcnemar_p": float(binomtest(only_c, only_c + only_p, 0.5).pvalue) if only_c + only_p else None,
                    "mean_p_on_events": float(pa[e].mean()) if e.any() else None,
                    "mean_p": float(pa[s].mean()), "frequency": float(o[s].mean())}
            if c == 250:
                rec = ((m["target"] >= "2024-11-13") & (m["target"] <= "2024-11-19")).to_numpy()
                on, djf = ok & np.isin(mon, (10, 11)), ok & np.isin(mon, (12, 1, 2))
                for name, z in zip(PANELS, (on, on & ~rec, djf)):
                    res["panels"][f"h{h}_{name}"] = panel(dates, z, o, pa, pb, pers, wa, wb, wp, ca, cb)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    table(res)
    for season in ("Oct-Nov", "Dec-Feb"):
        g = {k: r for k, r in res["learners"].items() if season in k}
        d = [r["difference"] for r in g.values()]
        print(season, "AUC minus issue-day mean:", round(min(d), 3), "to", round(max(d), 3), "| above zero with interval:",
              sum(r["ci"][0] > 0 for r in g.values()), "of", len(g), "| below:", sum(r["ci"][1] < 0 for r in g.values()))


if __name__ == "__main__":
    main()
