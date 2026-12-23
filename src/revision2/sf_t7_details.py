"""Details of the test sample, the references and the tables, from the stored data, tables and code (no new analysis).

1  October-November against December-February: the days above 250 ug m-3 of the IFS test period (targets 15 March
   2024 to 30 September 2026) and the issue days of the run event (all three target days above 250, IFS, 912 issue
   days); with the runs of consecutive days quoted in the caption of table S1 (40 days in 18 runs, 208 above 120 in 27).
2  Dressed persistence: window and update rule of its log ratios (references.reference_quantiles, quoted), and the
   number of ratios behind each forecast of the IFS test.
3  The days on which the persistence rows of table S1(a) are scored (metrics.csv) against the n of its headings.
4  The rounding rule of the tables (make_tables.fmt, quoted).
5  Every value that table 1 and table S1(a) share, compared cell by cell; disagreements are traced by recomputing the
   MAE of the median and the CRPS of each learner on the two samples (all target days; days with an issue-day
   observation and a forecast of every learner, as references.py).
Writes results/revision2/details/parts/t7_details.json
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sf_lib  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import sf_episodes as SE  # noqa: E402
from analyze_main import period_table  # noqa: E402
from make_tables import fmt  # noqa: E402
from references import circ  # noqa: E402
from sf_lib import END, HW, NWP_START, P, TAUS, allobs, crps_from_quantiles, in_period, write_part  # noqa: E402

TAB = P / "manuscript" / "tables"
ON, DJF = (10, 11), (12, 1, 2)
NAMES = {"Persistence": "persistence", "Dressed persistence": "dressed", "Climatology": "climatology",
         "LightGBM-L2": "l2", "QRF": "qrf", "CNN-BiLSTM-Att": "cnnbilstm", "TiDE": "tide",
         "VentBox-CQR": "vbox", "LightGBM-log": "log"}


def runs(days):
    days = pd.DatetimeIndex(sorted(days))
    if len(days) == 0:
        return 0
    return int(1 + np.sum(np.diff(days.values).astype("timedelta64[D]").astype(int) > 1))


def season_split(days):
    m = pd.DatetimeIndex(days).month
    return {"ON": int(np.isin(m, ON).sum()), "DJF": int(np.isin(m, DJF).sum()),
            "other": int((~np.isin(m, ON + DJF)).sum())}


def part1(ao):
    days = pd.date_range(NWP_START, END, freq="D")
    y = ao.reindex(days)
    out = {}
    for c in (250, 120):
        sev = y.index[y > c]
        out[f"days_above_{c}"] = {"n": int(len(sev)), "runs_of_consecutive_days": runs(sev), **season_split(sev),
                                  "by_winter": {f"{Y}-{Y + 1 - 2000}": int(((sev >= f"{Y}-10-01")
                                                                            & (sev < f"{Y + 1}-03-01")).sum())
                                                for Y in (2024, 2025)}}
        if c == 250:
            out[f"days_above_{c}"]["dates"] = [str(d.date()) for d in sev]
    from sf_lib import test_days
    t1, _ = test_days("log", 1, ao)
    tg1 = pd.DatetimeIndex(t1["target"])
    out["warning_sample_h1"] = {"n": int(len(tg1))}
    for c in (250, 120):
        sev = tg1[t1["y"].to_numpy() > c]
        out["warning_sample_h1"][f"above_{c}"] = {"n": int(len(sev)), "runs_of_consecutive_days": runs(sev),
                                                  **season_split(sev)}
    cal_days = set(y.index[y > 120]) - set(tg1[t1["y"].to_numpy() > 120])
    out["warning_sample_h1"]["above_120_calendar_days_not_in_sample"] = sorted(str(d.date()) for d in cal_days)
    J = SE.load("log", "nwp")
    ev = (J["y"] > 250).all(axis=1)
    iss = pd.DatetimeIndex(J["issue"])[ev]
    tgt_last = iss + pd.Timedelta(days=3)
    out["run_event_issue_days"] = {"n": int(ev.sum()), "issue_days_n": int(len(J["issue"])),
                                   "clusters_of_consecutive_issue_days": runs(iss), "by_issue_month": season_split(iss),
                                   "by_month_of_third_day": season_split(tgt_last),
                                   "issue_dates": [str(d.date()) for d in iss]}
    return out


def part2(ao):
    import inspect
    import references as R
    src = inspect.getsource(R.reference_quantiles)
    counts = {}
    for h in (1, 2, 3):
        ref = pd.read_parquet(HW / f"ref_quantiles_h{h}_test_nwp.parquet")
        tg = pd.DatetimeIndex(ref["target"])
        start = pd.Timestamp(f"{tg.year.min()}-01-01")
        tr = ao[(ao.index < start) & (ao.index >= "2018-01-01")]
        pairs = pd.DataFrame({"y0": tr, "y1": tr.reindex(tr.index + pd.Timedelta(days=h)).to_numpy()},
                             index=tr.index).dropna()
        pairs = pairs[pairs.index + pd.Timedelta(days=h) < start]
        tdoy = (pairs.index + pd.Timedelta(days=h)).dayofyear.to_numpy()
        n = np.array([(circ(tdoy, d) <= 30).sum() for d in tg.dayofyear])
        counts[f"h{h}"] = {"pairs_total": int(len(pairs)), "first_issue": str(pairs.index.min().date()),
                           "last_target": str((pairs.index.max() + pd.Timedelta(days=h)).date()),
                           "ratios_per_forecast_min": int(n.min()), "median": float(np.median(n)),
                           "max": int(n.max()), "test_targets": int(len(tg))}
    return {"code": src, "counts": counts,
            "rule": ("static: the log ratios ln(max(y(D+h),1)/max(y(D),1)) of issue days D from 1 January 2018 whose "
                     "target D+h falls before 1 January of the first scored year (2024 for both test periods); for a "
                     "target T the ratios whose target day of year lies within 30 days of that of T (circular "
                     "distance, a 61-day window); not updated during the test")}


def part3():
    m = pd.read_csv(HW / "metrics.csv")
    p = m[(m["learner"] == "persistence") & m["period"].isin(["test_pp_full", "test_nwp", "test_nwp_ONDJF"])]
    lg = m[(m["learner"] == "log") & (m["variant"] == "cqr_aci")
           & m["period"].isin(["test_pp_full", "test_nwp", "test_nwp_ONDJF"])]
    return {"persistence_n": {f"{r.period}_h{r.h}": int(r.n) for r in p.itertuples()},
            "learner_n": {f"{r.period}_h{r.h}": int(r.n) for r in lg.itertuples()},
            "persistence_crps_in_s1_is": "0.95 x MAE of the persistence row (make_tables_rev.table_s1, line 212)"}


def part4():
    import inspect
    import make_tables as MT
    ex = {str(v): fmt(v, 1) for v in (30.65, 0.125, -0.004, 12.25)}
    ex.update({f"{v} (2 d.)": fmt(v, 2) for v in (0.125, 0.135, -0.004)})
    return {"code": inspect.getsource(MT.fmt), "examples": ex,
            "python_round_would_give": {"30.65": round(30.65, 1), "0.125 (2 d.)": round(0.125, 2)}}


def clean_cell(s):
    s = s.strip()
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = s.replace("$^{*}$", "").replace("$^{\\dagger}$", "").replace("$-$", "-").strip()
    return s


def parse_table1():
    rows, panel = {}, None
    for line in (TAB / "table1_skill.tex").read_text(encoding="utf-8").splitlines():
        if "textit{ERA5" in line:
            panel = "era5"
        elif "textit{IFS" in line:
            panel = "ifs"
        elif panel and "&" in line and line.rstrip().endswith("\\\\"):
            cells = [clean_cell(c) for c in line.rstrip()[:-2].split("&")]
            if cells[0] in NAMES:
                for k, h in enumerate((1, 2, 3)):
                    mae, crps, b250, b120 = cells[1 + 4 * k: 5 + 4 * k]
                    rows[(panel, NAMES[cells[0]], h)] = {"MAE": mae, "CRPS": crps, "BSS250": b250, "BSS120": b120}
    return rows


def parse_s1():
    rows, panel, lead = {}, None, None
    for line in (TAB / "tableS1_full.tex").read_text(encoding="utf-8").splitlines():
        if "textit{ERA5" in line:
            panel = "era5"
        elif "textit{IFS forecasts available at issue, 15 March" in line:
            panel = "ifs"
        elif "October to February only" in line:
            panel = "ifs_ondjf"
        elif "{(b) Warnings" in line:  # the caption also mentions (b)
            break
        elif panel and "&" in line and line.rstrip().endswith("\\\\"):
            cells = [clean_cell(c) for c in line.rstrip()[:-2].split("&")]
            if cells[0]:
                lead = int(cells[0])
            if cells[1] in NAMES:
                keys = ("MAE", "RMSE", "CRPS", "C80", "C90", "W80", "BSS250", "AUC250", "CSIm250", "POD250", "FAR250",
                        "CSI250", "CSI120")
                rows[(panel, NAMES[cells[1]], lead)] = dict(zip(keys, cells[2:]))
    return rows


_CACHE = {}


def recompute(name, h, mode, period):
    """MAE of the median and CRPS on all target days of the period and on the references.py sample."""
    key = (name, h, mode, period)
    if key not in _CACHE:
        _CACHE[key] = _recompute(name, h, mode, period)
    return _CACHE[key]


_AO = None


def _recompute(name, h, mode, period):
    global _AO
    per = period_table()[period]
    chain = pd.read_parquet(HW / f"cal_log_h{h}_{mode}_cqr_aci.parquet")
    sel = chain[in_period(chain["target"], per[1], per[2], per[3])].sort_values("issue")
    tabs = {}
    for n in ("log", "qrf", "vbox", "cnnbilstm", "tide"):
        t = pd.read_parquet(HW / f"cal_{n}_h{h}_{mode}_cqr_aci.parquet").set_index("issue")
        tabs[n] = t
        sel = sel[sel["issue"].isin(t.index)]
    if _AO is None:
        _AO = allobs()
    ok = np.isfinite(_AO.reindex(sel["target"] - pd.Timedelta(days=h)).to_numpy())
    ref_issue = sel["issue"][ok]
    out = {}
    if name == "l2":
        t = pd.read_parquet(HW / f"cal_l2_h{h}_{mode}_point.parquet")
        t = t[in_period(t["target"], per[1], per[2], per[3])].set_index("issue")
        col = [c for c in t.columns if c not in ("target", "year", "mode", "h", "y")][0]
        for tag, iss in (("all_days", t.index), ("ref_sample", ref_issue)):
            e = np.abs(t.loc[iss, col].to_numpy() - t.loc[iss, "y"].to_numpy())
            out[tag] = {"n": int(len(e)), "MAE": e.mean(), "CRPS": 0.95 * e.mean()}
        return out
    t = tabs[name]
    full = t[in_period(t["target"], per[1], per[2], per[3])]
    i50 = list(np.round(TAUS, 3)).index(0.5)
    for tag, d in (("all_days", full), ("ref_sample", t.loc[ref_issue])):
        q = d[[f"q{k}" for k in range(len(TAUS))]].to_numpy()
        y = d["y"].to_numpy()
        out[tag] = {"n": int(len(y)), "MAE": float(np.mean(np.abs(q[:, i50] - y))),
                    "CRPS": float(crps_from_quantiles(y, q, TAUS).mean())}
    return out


def part5():
    t1, s1 = parse_table1(), parse_s1()
    cmp, dis = [], []
    for key, a in t1.items():
        if key not in s1:
            continue
        b = s1[key]
        for col in ("MAE", "CRPS", "BSS250"):
            va, vb = a.get(col), b.get(col)
            if va in (None, "--") or vb in (None, "--"):
                continue
            rec = {"panel": key[0], "forecast": key[1], "lead": key[2], "column": col, "table1": va, "tableS1a": vb,
                   "agree": va == vb}
            cmp.append(rec)
            if va != vb:
                dis.append(rec)
    traced = []
    for r in dis:
        if r["column"] in ("MAE", "CRPS") and r["forecast"] not in ("persistence",):
            mode, period = ("pp", "test_pp_full") if r["panel"] == "era5" else ("nwp", "test_nwp")
            rc = recompute(r["forecast"], r["lead"], mode, period)
            r = dict(r, recomputed=rc, table1_from_ref_sample=fmt(rc["ref_sample"][r["column"]], 1) == r["table1"],
                     s1_from_all_days=fmt(rc["all_days"][r["column"]], 1) == r["tableS1a"])
        traced.append(r)
    return {"n_common_values": len(cmp), "n_agree": int(sum(c["agree"] for c in cmp)),
            "n_disagree": len(dis), "disagreements": traced, "all_common": cmp}


def main():
    ao = allobs()
    out = {"1_on_djf": part1(ao), "2_dressed_persistence": part2(ao), "3_s1a_persistence_days": part3(),
           "4_rounding": part4(), "5_table1_vs_s1a": part5()}
    p5 = out["5_table1_vs_s1a"]
    print("severe days", out["1_on_djf"]["days_above_250"]["n"], out["1_on_djf"]["days_above_250"]["runs_of_consecutive_days"],
          {k: out["1_on_djf"]["days_above_250"][k] for k in ("ON", "DJF", "other")})
    print("above 120", out["1_on_djf"]["days_above_120"]["n"], out["1_on_djf"]["days_above_120"]["runs_of_consecutive_days"])
    print("run events", out["1_on_djf"]["run_event_issue_days"]["by_issue_month"],
          out["1_on_djf"]["run_event_issue_days"]["by_month_of_third_day"])
    print("dressed counts", out["2_dressed_persistence"]["counts"])
    print("S1 persistence n", out["3_s1a_persistence_days"])
    print("rounding examples", out["4_rounding"]["examples"])
    print("table 1 vs S1(a): common", p5["n_common_values"], "agree", p5["n_agree"], "disagree", p5["n_disagree"])
    for r in p5["disagreements"]:
        print("  ", r["panel"], r["forecast"], r["lead"], r["column"], r["table1"], "vs", r["tableS1a"],
              "| traced:", r.get("table1_from_ref_sample"), r.get("s1_from_all_days"))
    write_part("t7_details", out, "sf_t7_details.py")


if __name__ == "__main__":
    main()
