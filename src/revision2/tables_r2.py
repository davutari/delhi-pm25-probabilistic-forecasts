"""Tables 1, S1, S3, S4, S5, S7 and S9 of the letter, written to manuscript/tables/*_r2.tex.

No number is typed by hand: the cells come from the stored forecasts of results/revision/hw and from the parts of
results/revision2/contrasts and results/revision2/details; the tables of make_tables_rev.py are read, not changed.

table1_skill_r2.tex      body of table1_skill.tex; caption with the days, the learner's choice and the window of the
                         dressed persistence.
tableS1_full_r2.tex      (a) every learner on the days of table 1, so that the shared values agree; (b) warnings
                         with the tuned persistence and the share of days warned; (c) first days of runs;
                         (d) intervals of the severe-day scores under other resampling schemes.
tableS3_levels_r2.tex    calibration by test year added below the calibration steps.
tableS4_vpath_r2.tex     (c) direct contrasts of target-day ERA5 with the two best alternatives; family-wise
                         statement in the caption.
tableS5_episodes_r2.tex  (b) run event under every copula and with rescaled marginals; (c) its intervals
                         under other resampling schemes.
tableS7_screen_r2.tex    name of the conformal PID control in the row title.
table2_external_r2.tex   table S9: caption after the check of the cited tables.
results/revision2/tables_r2_numbers.json  the printed values and the checks.

Usage: python -I -X utf8 src/revision2/tables_r2.py [1] [S1] [S3] [S4] [S5] [S7] [S9]   (no name: all)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "revision"), str(ROOT / "src" / "revision2")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import make_tables as MT  # noqa: E402
import make_tables_rev as MR  # noqa: E402
from analyze_main import END, NWP_START, TEST_START, WINTER, evaluate, event_metrics, in_period  # noqa: E402
from common import load_city  # noqa: E402
from make_tables import NAMES, fmt, fmt_p  # noqa: E402
from warn_scores import clim_for  # noqa: E402

HW = ROOT / "results" / "revision" / "hw"
R2 = ROOT / "results" / "revision2"
TAB = ROOT / "manuscript" / "tables"
CHECKS = {}


def part(name):
    return json.loads((R2 / name).read_text(encoding="utf-8"))


def ci(t, nd=2, scale=1.0):
    """[value, low, high] as printed in the tables."""
    v, lo, hi = (scale * float(x) for x in t)
    return f"{fmt(v, nd)} [{fmt(lo, nd)}, {fmt(hi, nd)}]"


def check(name, ok, info=""):
    CHECKS[name] = {"ok": bool(ok), "info": str(info)}
    assert ok, (name, info)


def continued(name, text, size, sep):
    """Opening lines of the second page of a table: no caption, so that no new number is given."""
    return [r"\begin{table}[p]", r"\centering", r"\parbox{\textwidth}{\footnotesize\textbf{Table " + name + r".} Continued. " + text + r"}\par\medskip",
            size, r"\setlength{\tabcolsep}{" + sep + "}"]


def caption_swap(tex, caption):
    i = tex.index(r"\caption{")
    d = 0
    for k in range(i + len(r"\caption"), len(tex)):
        d += (tex[k] == "{") - (tex[k] == "}")
        if d == 0:
            return tex[:i] + r"\caption{" + caption + "}" + tex[k + 1:]
    raise ValueError("caption not closed")


# --------------------------------------------------------------------------------------------------- table 1
def table1():
    t = (TAB / "table1_skill.tex").read_text(encoding="utf-8")
    cap = (r"Scores of the forecasts of the daily city-mean \pmt\ in the test period. Every row of a panel is scored on the same days, those "
           r"with an observation on the issue day. MAE, mean absolute error of the median, and CRPS, continuous ranked probability score, in "
           r"\ugm; every forecast is scored with equation~(\ref{eq:crps}) on its 19 quantiles, so that a point forecast scores 0.95 times its "
           r"absolute error. BSS$_c$, Brier skill score of the probability of exceeding $c$\,\ugm\ against climatology; a point forecast gives "
           r"the probability 0 or 1. Dressed persistence multiplies the mean of the issue day by the quantiles of the ratios of target to "
           r"issue day at the same lead in 2018 to 2023, within 30 days of the day of year of the target; climatology gives the quantiles of the "
           r"daily means of 2018 to 2023 within 15 days of it. IFS: forecasts of the runs initialised up to 06\,UTC of the issue day, all "
           r"available at the issue time, 18:30\,UTC. Bold marks the best value of each column; $^{*}$, a CRPS higher than that of LightGBM-log, "
           r"and $^{\dagger}$, a lower one, with $p<0.05$ in the Diebold--Mariano test. The chain was designed with VentBox-CQR, LightGBM-log "
           r"with the box-model transform, as its learner; LightGBM-log replaced it, and the copula, which these scores do not involve, was "
           r"added, after the test. The 18 exploratory hybrid candidates, screened on the validation years, are in supplementary section~S2.")
    out = "% Written by src/revision2/tables_r2.py: body of table1_skill.tex, final caption.\n" + caption_swap(t, cap)
    (TAB / "table1_skill_r2.tex").write_text(out, encoding="utf-8")


# -------------------------------------------------------------------------------------------------- table S1
def point_scores(y, f):
    r = {"n": len(y), "mae": np.mean(np.abs(f - y)), "rmse": np.sqrt(np.mean((f - y) ** 2))}
    r["crps"] = 0.95 * r["mae"]
    r["csi_250"] = event_metrics(y, f, 250.0)["csi"]
    return r


def s1a():
    """Scores of every learner; common=True on the days of table 1, False on all forecast days (check against metrics.csv)."""
    taus = np.array(json.loads((HW / "meta.json").read_text())["taus"])
    levels = json.loads((HW / "warning_levels.json").read_text())
    allobs = load_city()["pm25"]
    allobs = allobs[allobs.index >= pd.Timestamp("2018-01-01")].dropna()
    stored = pd.read_csv(HW / "metrics.csv")
    panels = (("test_pp_full", "pp", TEST_START, None), ("test_nwp", "nwp", NWP_START, None), ("test_nwp_ONDJF", "nwp", NWP_START, WINTER))
    res, dev = {}, 0.0
    for pname, mode, start, months in panels:
        for h in (1, 2, 3):
            for n, v in MT.ROWS:
                if n == "persistence":
                    continue
                cal = pd.read_parquet(HW / f"cal_{n}_h{h}_{mode}_{v}.parquet")
                cal = cal[in_period(cal["target"], start, END, months)].sort_values("issue")
                pers = allobs.reindex(cal["issue"]).to_numpy()
                for common in (False, True):
                    s = cal[np.isfinite(pers)] if common else cal
                    p = pers[np.isfinite(pers)] if common else pers
                    y = s["y"].to_numpy()
                    if v == "point":
                        r = point_scores(y, s["point"].to_numpy())
                    else:
                        clim = {c: clim_for(s["target"], allobs, float(c)) for c in (120, 250)}
                        ps = {int(k): x for k, x in levels[f"{n}_h{h}"].items()}
                        r = evaluate(s, taus, clim, p, ps)[0]
                    if common:
                        res[(pname, h, n)] = r
                        if n == "log":
                            res[(pname, h, "persistence")] = point_scores(y, p)
                    else:
                        q = stored[(stored["period"] == pname) & (stored["h"] == h) & (stored["learner"] == n) & (stored["variant"] == v)].iloc[0]
                        keys = [c for c, _, _ in MT.SCOLS if c in r and not (v == "point" and c == "crps")]
                        dev = max(dev, max(abs(float(r[c]) - float(q[c])) for c in keys))
    check("S1a all-day scores equal metrics.csv", dev < 1e-9, dev)
    return res


def table_s1(numbers):
    a = s1a()
    t1 = json.loads((TAB / "table_numbers_rev.json").read_text(encoding="utf-8"))["table1"]
    worst, n_cmp = 0.0, 0
    for (p, h, n), r in a.items():
        if p in t1 and f"{n}_h{h}" in t1[p]:
            for k in ("mae", "crps", "bss_250"):
                if k in r and np.isfinite(r[k]):
                    worst, n_cmp = max(worst, abs(round(float(r[k]), 4) - t1[p][f"{n}_h{h}"][k])), n_cmp + 1
    check("S1a equals table 1 where both print a value", worst < 1e-9, f"{n_cmp} values, largest difference {worst}")
    ncol = 2 + len(MT.SCOLS)
    cap = (r"All scores of the test period, on the days of table~1 of the letter, those with an observation on the issue day; values are "
           r"rounded half up. (a) MAE, mean absolute error, and RMSE, root mean squared error of the median, and CRPS, continuous ranked "
           r"probability score, in \ugm, the CRPS of a point forecast by equation~(3) of the letter; C$_{80}$ and C$_{90}$, coverage of the "
           r"central 80\% and 90\% intervals; W$_{80}$, mean width of the 80\% interval in \ugm; BSS$_{250}$ and AUC$_{250}$, Brier skill score "
           r"against climatology and area under the receiver operating characteristic curve of the probability of exceeding 250\,\ugm; "
           r"CSI$^{m}_{250}$, critical success index of the median; POD, probability of detection, FAR, false alarm ratio, and CSI of the warning "
           r"rule $P(C > c) \ge p^*_c$ with $p^*_c$ chosen on the validation years. IFS: forecasts available at the issue time. Parts (b) to (d) "
           r"are on the next page.")
    cap2 = (r"(b) Warnings of the chain with IFS forecasts against persistence, a warning when the mean of the issue day exceeds $c$; tuned persistence, the same "
           r"with the threshold of highest CSI on the validation years, @T120@\,\ugm\ for 120 and @T250@\,\ugm\ for 250\,\ugm\ at every lead; and "
           r"climatology, a warning when the climatological probability reaches the level chosen for it on the validation years. Hits H, misses "
           r"M and false alarms F for @E120@ days above 120\,\ugm\ in @R120@ runs of consecutive days and @E250@ above 250\,\ugm\ in @R250@; "
           r"warned, share of the days with a warning; brackets, 95\% intervals from 2000 resamples of calendar months; SEDI, symmetric extremal "
           r"dependence index; $\Delta$CSI, the chain minus the reference; BSS, Brier skill score of the chain against climatology. (c) First "
           r"days of runs: hits with the exact binomial 95\% interval of the hit rate; of these, the hits on the first days, @O120@ for either "
           r"$c$, that follow at least a week at or below it; false alarms on the one or two days before a run that were not above $c$, over the number of such days; "
           r"$p$, exact McNemar test of the chain against persistence. (d) The severe-day scores of the chain, $c$ = 250\,\ugm, resampled "
           r"by calendar month, as in (b); by month within October to February and March to September apart; and by episode, a run of severe days "
           r"widened by 3, 0 or 7 days on either side, windows that overlap or touch counting as one, drawn apart from the calendar months of the "
           r"other days. Of the @MON@ months @MSEV@ held severe days; "
           r"resamples that leave a ratio undefined, at most @DROP@ of 2000, were dropped.")
    lines = [r"\begin{tabular}{ll" + "r" * len(MT.SCOLS) + "}", r"\toprule", r"\multicolumn{" + str(ncol) + r"}{l}{(a) Scores of the learners}\\",
             "Lead & Learner & " + " & ".join(c[1] for c in MT.SCOLS) + r"\\", r"\midrule"]
    rec = {}
    for pname, plabel in MT.SPANELS:
        ns = [int(a[(pname, h, "log")]["n"]) for h in (1, 2, 3)]
        ntxt = str(ns[0]) if len(set(ns)) == 1 else f"{min(ns)} to {max(ns)}"
        lines.append(r"\multicolumn{" + str(ncol) + r"}{l}{\textit{" + plabel.replace("IFS forecast meteorology", "IFS forecasts available at issue")
                     + r", $n$ = " + ntxt + r" days}}\\")
        for h in (1, 2, 3):
            for i, (n, _) in enumerate(MT.ROWS):
                r = a[(pname, h, n)]
                lines.append((str(h) if i == 0 else "") + " & " + NAMES[n] + " & "
                             + " & ".join(fmt(float(r.get(c, np.nan)), nd) for c, _, nd in MT.SCOLS) + r"\\")
                rec[f"{pname}_h{h}_{n}"] = {c: round(float(r[c]), 4) for c, _, _ in MT.SCOLS if c in r and np.isfinite(r[c])}
            lines.append(r"\addlinespace")
        lines[-1] = r"\midrule"
    lines[-1] = r"\bottomrule"
    head = ["% Written by src/revision2/tables_r2.py.", r"\begin{table}[p]", r"\centering", r"\caption{@CAP@}", r"\label{tab:s1}", r"\scriptsize",
            r"\setlength{\tabcolsep}{2.2pt}"]
    # (b)
    w = pd.read_csv(HW / "warn_scores.csv")
    w = w[(w["mode"] == "nwp") & (w["period"] == "all")]
    tuned, freq, ons, iv = (part(p) for p in ("details/parts/t1_tuned_persistence.json", "contrasts/parts/rev39_levels.json",
                                              "contrasts/parts/rev40_onsets.json", "contrasts/parts/rev20_intervals.json"))
    b = [r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lllrrrrlllrll}", r"\toprule",
         r"\multicolumn{13}{l}{(b) Warnings with IFS forecasts available at issue, 15 March 2024 to 30 September 2026}\\",
         r"Lead & $c$ & Warning & H & M & F & warned (\%) & POD & FAR & CSI & SEDI & $\Delta$CSI & BSS\\", r"\midrule"]
    ths = {120: set(), 250: set()}
    for h in (1, 2, 3):
        for c in (120, 250):
            sub = w[(w["h"] == h) & (w["threshold"] == c)].set_index("warning")
            tu = tuned[f"h{h}_{c}"]
            ths[c].add(tu["validation_2021_2023"]["tuned_threshold"])
            for i, k in enumerate(("chain", "persistence", "tuned", "climatology")):
                if k == "tuned":
                    x = tu["test_ifs"]["tuned_persistence"]
                    H, M, F, N = x["hits"], x["misses"], x["false_alarms"], x["n"]
                    pod, far, cs, d = [[x[s], *x[s + "_ci"]] for s in ("pod", "far", "csi", "d_csi")]
                else:
                    r = sub.loc[k]
                    H, M, F, N = (int(r[s]) for s in ("hits", "misses", "false_alarms", "n"))
                    pod, far, cs, d = [[r[s], r[s + "_lo"], r[s + "_hi"]] for s in ("pod", "far", "csi", "d_csi")]
                    fr = freq["frequency"][f"h{h}_c{c}"][k]
                    check(f"S1b counts h{h} {c} {k}", (fr["H"], fr["M"], fr["F"]) == (H, M, F))
                r0 = sub.loc["chain"]
                b.append(" & ".join([str(h) if c == 120 and i == 0 else "", str(c) if i == 0 else "",
                                     {"chain": "Chain", "persistence": "Persistence", "tuned": "Tuned persistence", "climatology": "Climatology"}[k],
                                     str(H), str(M), str(F), fmt(100 * (H + F) / N, 1), ci(pod), ci(far), ci(cs), fmt(MR.sedi(H, M, F, N), 2),
                                     "" if k == "chain" else ci(d), ci([r0["bss_clim"], r0["bss_lo"], r0["bss_hi"]]) if k == "chain" else ""]) + r"\\")
            b.append(r"\addlinespace")
    b[-1] = r"\bottomrule"
    b += [r"\end{tabular}}", r"\par\medskip"]
    # (c)
    T = ons["thresholds"]
    b += [r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llrlllrrrrrrr}", r"\toprule", r"\multicolumn{13}{l}{(c) Warnings of the first days of runs}\\",
          r" & & & \multicolumn{3}{c}{Hits} & \multicolumn{3}{c}{after a week $\le c$} & \multicolumn{3}{c}{False alarms before a run} & \\",
          r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}",
          r"Lead & $c$ & Runs & Chain & Persistence & Climatology & Chain & Pers. & Clim. & Chain & Pers. & Clim. & $p$\\", r"\midrule"]
    for h in (1, 2, 3):
        for c in (120, 250):
            x = T[str(c)]["by_lead"][str(h)]
            ks = ("chain", "persistence", "climatology")
            b.append(" & ".join([str(h) if c == 120 else "", str(c), str(x["onsets_scored"])]
                                + [f"{x[k]['onset_hits']} [{fmt(x[k]['onset_hit_rate_exact_ci'][0], 2)}, {fmt(x[k]['onset_hit_rate_exact_ci'][1], 2)}]" for k in ks]
                                + [str(x[k]["opening_onset_hits"]) for k in ks]
                                + [f"{x[k]['pre_onset_false_alarms']}/{x[k]['pre_onset_eligible']}" for k in ks]
                                + [fmt_p(x["mcnemar_chain_vs_persistence"]["p"])]) + r"\\")
    b += [r"\bottomrule", r"\end{tabular}}", r"\par\medskip"]
    # (d)
    sch = (("month", "month"), ("season", "month by season"), ("episode_b3", r"episode $\pm$ 3 days"), ("episode_b0", r"episode $\pm$ 0 days"),
           ("episode_b7", r"episode $\pm$ 7 days"))
    b += [r"\begin{tabular}{llrlllll}", r"\toprule", r"\multicolumn{8}{l}{(d) Severe days, 95\% intervals by resampled unit}\\",
          r"Lead & Score & Value & " + " & ".join(s for _, s in sch) + r"\\", r"\midrule"]
    drop = 0
    for h in (1, 2, 3):
        C = iv["c_severe"][str(h)]
        rows = (("POD", "chain", "pod"), ("FAR", "chain", "far"), ("CSI", "chain", "csi"), (r"$\Delta$CSI, persistence", "persistence", "d_csi"),
                (r"$\Delta$CSI, climatology", "climatology", "d_csi"), ("BSS", "chain", "bss"))
        for i, (lab, who, s) in enumerate(rows):
            b.append(" & ".join([str(h) if i == 0 else "", lab, fmt(C["month"][who][s][0], 2)]
                                + [f"[{fmt(C[k][who][s][1], 2)}, {fmt(C[k][who][s][2], 2)}]" for k, _ in sch]) + r"\\")
            drop = max(drop, max(C[k][who][s + "_dropped"] for k, _ in sch))
        b.append(r"\addlinespace")
    b[-1] = r"\bottomrule"
    b += [r"\end{tabular}", r"\end{table}"]
    blk = iv["a_blocks"]["1"]
    check("one tuned threshold per event", all(len(v) == 1 for v in ths.values()), ths)
    fill = {"T120": fmt(min(ths[120]), 0), "T250": fmt(min(ths[250]), 0), "E120": T["120"]["by_lead"]["1"]["events"], "E250": T["250"]["by_lead"]["1"]["events"],
            "R120": T["120"]["by_lead"]["1"]["runs_on_scored_days"], "R250": T["250"]["by_lead"]["1"]["runs_on_scored_days"],
            "O120": T["120"]["by_lead"]["1"]["chain"]["opening_onsets"], "O250": T["250"]["by_lead"]["1"]["chain"]["opening_onsets"],
            "MON": blk["months"], "MSEV": blk["months_with_severe"], "DROP": drop}
    check("as many first days after a calm week for both thresholds", fill["O120"] == fill["O250"], (fill["O120"], fill["O250"]))
    for k, v in fill.items():
        cap2 = cap2.replace(f"@{k}@", str(v))
    check("no open field in the S1 caption", "@" not in cap + cap2)
    cont = [r"\end{tabular}", r"\end{table}", "", *continued("S1", cap2, r"\scriptsize", "2.2pt")]
    txt = "\n".join(head + lines + cont + b).replace("@CAP@", cap)
    (TAB / "tableS1_full_r2.tex").write_text(txt + "\n", encoding="utf-8")
    numbers["S1a"] = rec
    numbers["S1_caption"] = {k: str(v) for k, v in fill.items()}


# -------------------------------------------------------------------------------------------------- table S3
def table_s3(numbers):
    t = (TAB / "tableS3_levels.tex").read_text(encoding="utf-8")
    y4 = part("details/parts/t4_by_year.json")
    cap = (r"Step $\eta$ of adaptive conformal inference, ACI, and probability levels $p^*_{120}$ and $p^*_{250}$ of the warning rule, chosen for "
           r"each learner and lead time on the validation years 2021 to 2023 with ERA5 meteorology@DAG@. Middle: test scores of LightGBM-log, the "
           r"learner of the warning chain, on all forecast days, without calibration, with the offsets of the previous year by conformalised quantile regression, CQR, "
           r"alone and with the adaptive update; CRPS in \ugm, C$_{80}$ and C$_{90}$ coverage of the central 80\% and 90\% intervals, BSS$_{250}$ "
           r"Brier skill score of the probability of exceeding 250\,\ugm, and the share of the reduction in CRPS that the offsets alone achieve. "
           r"Bottom: calibration of the chain with IFS forecasts by test year, on all @N@ forecast days: coverage, and for the days of October to "
           r"February the mean forecast probability $\bar P$ of exceeding 120 and 250\,\ugm\ beside the observed frequency $\bar o$. The offsets "
           r"of 2024 came from the forecasts of 2023 with ERA5, those of 2025 and 2026 from the IFS forecasts of the year before.")
    dag = ""
    if r"^{\dagger}" in t[t.index(r"\begin{tabular}"):]:
        dag = r"; $^{\dagger}$ the largest value of the first grid was best, and the grid was extended by doubling"
    rows = [r"\par\medskip", r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
            r" & & & & & \multicolumn{5}{c}{October to February}\\", r"\cmidrule(lr){6-10}",
            r"Lead & Year & $n$ & C$_{80}$ & C$_{90}$ & $n$ & $\bar P_{120}$ & $\bar o_{120}$ & $\bar P_{250}$ & $\bar o_{250}$\\", r"\midrule"]
    lab = {"2024": "2024, from 15 March", "2025": "2025", "2026": "2026, to September", "all": "all"}
    rng = {"cov80": [], "cov90": []}
    for h in (1, 2, 3):
        for i, k in enumerate(("2024", "2025", "2026", "all")):
            r = y4[f"h{h}"][k]
            o = r["oct_feb"]
            rows.append(" & ".join([str(h) if i == 0 else "", lab[k], str(r["n"]), fmt(r["cov80"], 2), fmt(r["cov90"], 2), str(o["n"]), fmt(o["p120_mean"], 2),
                                    fmt(o["obs120"], 2), fmt(o["p250_mean"], 2), fmt(o["obs250"], 2)]) + r"\\")
            if k != "all":
                for s in rng:
                    rng[s].append(r[s])
        rows.append(r"\addlinespace")
    rows[-1] = r"\bottomrule"
    rows += [r"\end{tabular}", r"\end{table}"]
    check("letter: 80% coverage 76 to 81% in each test year", (fmt(100 * min(rng["cov80"]), 0), fmt(100 * max(rng["cov80"]), 0)) == ("76", "81"), rng["cov80"])
    check("letter: 90% coverage 88 to 92% in each test year", (fmt(100 * min(rng["cov90"]), 0), fmt(100 * max(rng["cov90"]), 0)) == ("88", "92"), rng["cov90"])
    body = caption_swap(t, cap.replace("@DAG@", dag).replace("@N@", str(y4["h1"]["n_all"]))).rstrip()
    assert body.endswith(r"\end{table}")
    body = body[:-len(r"\end{table}")].rstrip() + "\n" + "\n".join(rows) + "\n"
    body = body.replace(r"\begin{table}[t]", r"\begin{table}[p]").replace(r"\small", r"\footnotesize", 1)
    (TAB / "tableS3_levels_r2.tex").write_text("% Written by src/revision2/tables_r2.py from tableS3_levels.tex and t4_by_year.json.\n" + body, encoding="utf-8")
    numbers["S3_by_year"] = rng


# -------------------------------------------------------------------------------------------------- table S4
def table_s4(numbers):
    t = (TAB / "tableS4_vpath.tex").read_text(encoding="utf-8")
    od, ca = part("contrasts/parts/rev19_ordering.json"), part("contrasts/parts/rev19_cams.json")
    c = pd.read_csv(HW / "contrasts.csv")
    L = c[c["contrast"].str.startswith("learner")]
    ex = [(int(r["h"]), r["contrast"], k, float(r[f"dcsi_{k}"])) for _, r in L.iterrows() for k in (120, 250)
          if r[f"dcsi_{k}_lo"] > 0 or r[f"dcsi_{k}_hi"] < 0]
    n_c = 2 * len(L)
    check("two of 24 index contrasts of the learners exclude zero", (len(ex), n_c) == (2, 24), ex)
    i = t.index(r"\caption{") + len(r"\caption{")
    d, k = 1, i
    while d:
        d += (t[k] == "{") - (t[k] == "}")
        k += 1
    old = t[i:k - 1]
    a, b = old.split(" (b) Mean CRPS", 1)
    diag = "ERA5 ventilation $V$ and humidity factor $G$ in the inverse transform."
    check("caption of S4(b): text of the diagnostic found once", b.count(diag) == 1)
    b = b.replace(diag, "ERA5 ventilation $V$ and humidity factor $G$ of the target day in the transform, for the conformity scores as for the inverse.")
    cap = (a + r" The rows are not adjusted for multiplicity: of the 24 index contrasts of the learners, 1.2 would exclude zero by chance and two do, "
           r"so that single cells are not read as findings. Parts (b) and (c) are on the next page.")
    cap2 = (r"(b) Mean CRPS" + b
            + r" (c) The chain with target-day ERA5 against the two alternatives of lowest CRPS under IFS forecasts, picked on the test days: the online combination "
            r"of the five learners and the hybrid with CAMS forecasts, both of section~S2, the latter driven by the runs of the day before the "
            r"issue; change of the mean CRPS with its 95\% interval, whose lower end is the largest gain compatible with the data, and $p$ of the "
            r"Diebold--Mariano test. Three days ahead the second look of section~S2, on @NC@ days, gave the CAMS hybrid a gain of @GC@\%.")
    look = next(r["mine"] for r in ca["harness"] if r["h"] == 3)
    check("letter: CAMS hybrid 3.9% better three days ahead in the second look", fmt(-100 * look["rel_change"], 1) == "3.9", (look["n"], look["rel_change"]))
    cap2 = cap2.replace("@NC@", str(int(look["n"]))).replace("@GC@", fmt(-100 * look["rel_change"], 1))
    rows = [r"\par\medskip", r"\begin{tabular}{llll}", r"\toprule", r"\multicolumn{4}{l}{(c) Direct contrasts}\\",
            r"Lead & Contrast & $\Delta$CRPS (\%) & $p$\\", r"\midrule"]
    for h in ("1", "2", "3"):
        o, m = od["b_direct"][h]["vs_each_alternative"]["hybrid: online combination"], ca["by_lead"][h]
        g = next(r for r in od["a_compatible_gains"][h]["rows"] if r["family"] == "hybrid")
        for j, (lab, v, iv, p) in enumerate((
                ("Combination, against the chain", g["dcrps_pct"], g["ci"], g["dm_p"]),
                ("CAMS hybrid, against LightGBM-log on the same runs", m["vs_log_same_runs"]["dcrps_pct"], m["vs_log_same_runs"]["ci"], m["vs_log_same_runs"]["dm_p"]),
                ("Target-day ERA5, against the combination", o["rel_pct"], o["rel_pct_ci"], o["dm_p_lag_h6"]),
                ("Target-day ERA5, against the CAMS hybrid", m["direct_vs_cams_hybrid"]["rel_pct"], m["direct_vs_cams_hybrid"]["rel_pct_ci"],
                 m["direct_vs_cams_hybrid"]["dm_p_lag_h6"]))):
            rows.append(" & ".join([h if j == 0 else "", lab, ci([v, *iv], 1), fmt_p(p)]) + r"\\")
        rows.append(r"\addlinespace")
    rows[-1] = r"\bottomrule"
    rows.append(r"\end{tabular}")
    body = (t[:i] + cap + t[k - 1:]).rstrip()
    tail, cut = r"\end{sidewaystable}", "\n\\bigskip\n\n\\begin{tabular}{lrrr}"
    assert body.endswith(tail) and body.count(cut) == 1
    one, two = body[:-len(tail)].rstrip().split(cut)
    body = (one + "\n" + tail + "\n\n" + "\n".join(continued("S4", cap2, r"\footnotesize", "4pt")) + "\n\\begin{tabular}{lrrr}" + two + "\n"
            + "\n".join(rows) + "\n\\end{table}\n")
    (TAB / "tableS4_vpath_r2.tex").write_text("% Written by src/revision2/tables_r2.py from tableS4_vpath.tex, contrasts.csv and the parts of mf_ordering.py and mf_cams.py.\n" + body,
                                              encoding="utf-8")
    numbers["S4_index_contrasts_excluding_zero"] = ex


# -------------------------------------------------------------------------------------------------- table S5
def table_s5(numbers):
    t = (TAB / "tableS5_episodes.tex").read_text(encoding="utf-8")
    cp, iv, runs = part("details/parts/t2_copulas.json"), part("contrasts/parts/rev20_intervals.json"), part("details/parts/t3_runs.json")
    A, B = cp["A_stored_copulas"]["log_nwp"], cp["B_decomposition_log_ifs"]
    vs = [-A[k]["vs_change_pct"] for k in ("gauss_s", "emp")]
    cap = (r"Joint forecasts of the three target days, 2024 to 2026, calibrated forecasts with CQR and ACI, on the $n$ issue days whose three "
           r"target days all have a forecast and an observation. (a) The Gaussian copula takes the correlation of the normal scores of the "
           r"forecasts of the earlier years; independence is its special case with zero correlation, and both share the 1000 draws of each day. ES "
           r"and VS, energy and variogram score of order one half, change of the copula against independence in per cent with the $p$-value of the "
           r"Diebold--Mariano test on daily differences; $P_3$, mean forecast probability that all three days exceed 250\,\ugm, against its "
           r"observed frequency; BS$_3$, change of the Brier score of this event. The event was one of six scored together, two or three of "
           r"the days or any above 120 or 250\,\ugm, and was not fixed beforehand. (b) The event for LightGBM-log with IFS forecasts, @EV@ of the "
           r"@N@ issue days: ratio of $P_3$ to the observed frequency and BS$_3$ with its change against independence, 95\% intervals from 2000 "
           r"resamples of issue months, for the Gaussian copula, the same with separate correlations for October to February and March to September "
           r"and the empirical copula of the three-day sequences observed in earlier years within 15 days of the day of year, which lowered VS by "
           r"@VS2@ and @VS1@\%. Below, exploratory, the Gaussian copula with the quantiles of the October to February forecasts "
           r"scaled by one factor per year and lead so that their mean probability of a severe day equals the winter frequency from 2018 to the year before, or that of the test "
           r"days themselves, computed exactly; the Monte Carlo standard error of the ratios is at most @SE@. (c) The intervals of (b) by "
           r"resampled unit: issue month; month within October to February and March to September apart; or episode, the issue days of a run "
           r"widened by 3, 0 or 7 days on either side, windows that overlap or touch counting as one, drawn apart from the months of the other days. The event fell in @EM@ of the @IM@ issue months; resamples without it, at most "
           r"@DROP@ of 2000, were dropped.")
    blocks = part("contrasts/parts/rev20_intervals.json")["a_blocks"]["run_event"]
    cap = cap.replace("@EM@", str(blocks["months_with_run_event"])).replace("@IM@", str(blocks["issue_months"]))
    check("the run event in 5 of 31 issue months", (blocks["months_with_run_event"], blocks["issue_months"]) == (5, 31), blocks["run_events_by_month"])
    se = max(v["mc_se_ratio"] for v in runs["mc"]["nwp"].values() if isinstance(v, dict))
    rows = [r"\par\medskip", r"\begin{tabular}{lrlrlr}", r"\toprule", r"\multicolumn{6}{l}{(b) Three severe days, LightGBM-log with IFS forecasts}\\",
            r"Dependence & $P_3$ (\%) & $P_3$ / observed & BS$_3$ ($10^{-3}$) & change (\%) & $p$\\", r"\midrule"]
    for k, lab in (("ind", "Independence"), ("gauss", "Gaussian copula, of the chain"), ("gauss_s", "Gaussian copula by season"), ("emp", "Empirical copula")):
        r = A[k]
        rows.append(" & ".join([lab, fmt(r["p3_pct"], 2), ci([r["ratio_to_obs"], *r["ratio_ci"]]), fmt(1000 * r["bs3"], 2)]
                               + (["", ""] if k == "ind" else [ci([r["bs3_change_pct"], *r["bs3_change_ci"]], 1), fmt_p(r["bs3_dm_p"])])) + r"\\")
    rows.append(r"\addlinespace")
    for k, lab in (("gauss|ex_ante", "Gaussian, scaled to earlier winters"), ("gauss|oracle", "Gaussian, scaled to the test winters")):
        r = B[k]
        rows.append(" & ".join([lab, fmt(r["p3_pct"], 2), ci([r["ratio_to_obs"], *r["ratio_ci"]]), fmt(1000 * r["bs3"], 2), "", ""]) + r"\\")
    rows += [r"\bottomrule", r"\end{tabular}", r"\par\medskip"]
    R = iv["c_run_event"]
    sch = (("month", "month"), ("season", "month by season"), ("episode_b3", r"$\pm$ 3 days"), ("episode_b0", r"$\pm$ 0 days"), ("episode_b7", r"$\pm$ 7 days"))
    items = ((r"$P_3$ / observed, independence", "ratio_ind", 1, 2), (r"$P_3$ / observed, copula", "ratio_gauss", 1, 2),
             (r"BS$_3$, change (\%)", "brier_change", 100, 1), (r"VS, change (\%)", "vs_change", 100, 1))
    drop = max(R[k][key + "_dropped"] for k, _ in sch for _, key, _, _ in items)
    rows += [r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lrlllll}", r"\toprule", r" & & & & \multicolumn{3}{c}{episode}\\", r"\cmidrule(lr){5-7}",
             r"(c) Resampled unit & Value & " + " & ".join(s for _, s in sch) + r"\\", r"\midrule"]
    for lab, key, sc, nd in items:
        rows.append(" & ".join([lab, fmt(sc * R["month"][key][0], nd)] + [f"[{fmt(sc * R[k][key][1], nd)}, {fmt(sc * R[k][key][2], nd)}]" for k, _ in sch]) + r"\\")
    rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    check("run ratios agree between the two result sets", abs(R["month"][items[1][1]][0] - A["gauss"]["ratio_to_obs"]) < 1e-5)
    cap = cap.replace("@EV@", str(A["events"])).replace("@N@", str(A["n"])).replace("@VS1@", fmt(max(vs), 0)).replace("@VS2@", fmt(min(vs), 0))
    cap = cap.replace("@SE@", fmt(se, 3)).replace("@DROP@", str(drop))
    check("no open field in the S5 caption", "@" not in cap)
    numbers["S5_rescaled"] = {k: B[k] for k in ("gauss|ex_ante", "gauss|oracle", "gauss|forecast")}
    numbers["S5_mc_se_ratio"] = se
    body = caption_swap(t, cap).rstrip()
    body = body.replace(r"\midrule" + "\nLightGBM-log & ERA5", r"\midrule" + "\n" + r"\multicolumn{12}{l}{(a) Copula against independence}\\" + "\nLightGBM-log & ERA5", 1)
    check("panel title of S5(a) placed", "(a) Copula against independence" in body)
    body = body[:-len(r"\end{table}")].rstrip() + "\n" + "\n".join(rows) + "\n"
    body = body.replace(r"\begin{table}[t]", r"\begin{table}[p]").replace(r"\small", r"\footnotesize", 1)
    (TAB / "tableS5_episodes_r2.tex").write_text("% Written by src/revision2/tables_r2.py from tableS5_episodes.tex, t2_copulas.json and rev20_intervals.json.\n" + body,
                                                 encoding="utf-8")


# -------------------------------------------------------------------------------------------------- tables S7 and S9, wording only
def swap(path, pairs):
    t = path.read_text(encoding="utf-8")
    for a, b in pairs:
        check(f"{path.name}: text found once, {a[:40]}", t.count(a) == 1)
        t = t.replace(a, b)
    return t


def table_s7(numbers):
    """The row title names the method, conformal PID control; captions_r2.py writes it too."""
    f = TAB / "tableS7_screen_r2.tex"
    if "Conformal PID control in place of ACI" not in f.read_text(encoding="utf-8"):
        f.write_text(swap(f, [("Conformal control in place of ACI", "Conformal PID control in place of ACI")]), encoding="utf-8")


def table_s9(numbers):
    """Caption of table S9 after the check of the cited tables; the cells are those of table2_external.tex."""
    t = swap(TAB / "table2_external.tex", [
        (r"DM-Chem1.0 at 330\,m severe and very poor categories with no lead time stated", r"DM-Chem1.0, with an inner domain of 330\,m, severe and very poor categories with no lead time stated"),
        (r"\rf{Jayakumar2025}{Jayakumar et al 2025}, tables 1 and 2;", r"\rf{Jayakumar2025}{Jayakumar et al 2025}, table 2;"),
        (r"\rf{Yadav2025}{Yadav et al 2025}, tables 2 and 3.", r"\rf{Yadav2025}{Yadav et al 2025}, table 3."),
        ("published values to their printed precision;", "published values rounded to at most one decimal;")])
    (TAB / "table2_external_r2.tex").write_text("% Written by src/revision2/tables_r2.py from table2_external.tex.\n" + t, encoding="utf-8")


def main():
    out = R2 / "tables_r2_numbers.json"
    names = ("1", "S1", "S3", "S4", "S5", "S7", "S9")
    want = set(sys.argv[1:]) or set(names)
    numbers = json.loads(out.read_text(encoding="utf-8")) if out.exists() and len(want) < len(names) else {"checks": {}}
    for name, f in (("1", lambda n: table1()), ("S1", table_s1), ("S3", table_s3), ("S4", table_s4), ("S5", table_s5), ("S7", table_s7), ("S9", table_s9)):
        if name in want:
            f(numbers)
    numbers["checks"].update(CHECKS)
    out.write_text(json.dumps(numbers, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    bad = [k for k, v in CHECKS.items() if not v["ok"]]
    print(len(CHECKS), "checks,", len(bad), "failed")
    for k, v in CHECKS.items():
        if v["info"]:
            print(" ", k, "|", v["info"][:200])


if __name__ == "__main__":
    main()
