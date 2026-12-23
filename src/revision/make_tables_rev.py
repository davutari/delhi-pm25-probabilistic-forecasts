"""Tables of the letter, from the issue-time-clean results, so that no number is copied by hand.

table1_skill.tex      Table 1. Every forecast scored with Eq. (3) on its 19 quantiles (a point forecast as a distribution
                      whose quantiles all sit at the point, 0.95 times its absolute error), on the test days with an
                      observation on the issue day: ERA5 of the target day (perfect prognosis) and IFS forecasts
                      available at issue (setting hw). References: persistence, dressed persistence, climatology
                      (references.py). Markers from the Diebold-Mariano test of the CRPS against the chain.
tableS1_full.tex      Table S1. (a) every score of every learner, lead time and sample (metrics.csv of hw); (b) the
                      chain's warnings with IFS against persistence and climatological warnings (warn_scores.py):
                      counts, POD, FAR, CSI with calendar-month cluster intervals, SEDI, difference of CSI.
table2_external.tex   Table S9. Evaluation windows of published systems (perfect-prognosis forecasts of results/main,
                      which the clean rerun leaves unchanged), LightGBM-log, with hits, misses and false alarms.
table3_ablation.tex   Table S8. Ablation of the clean rerun (exp_clean_ablation.py), exploratory, Holm-adjusted p.
tableS3_levels.tex    Table S3 and tableS5_episodes.tex, Table S5: the builders of make_tables.py on the clean results.
tableS4_vpath.tex     Table S4. (a) paired contrasts on the common test days with IFS: CRPS change with interval, minimum
                      detectable effect and Diebold-Mariano p; Brier score changes and CSI differences with intervals
                      (warn_scores.py); (b) the ventilation path of VentBox-CQR (diag_vpath.py, exp_vcal.py).

Usage: python -I src/revision/make_tables_rev.py [results dir, default results/revision/hw] [out dir] [with_s5 0|1]
"""
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "revision"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import make_tables as MT  # noqa: E402
from analyze_main import END, NWP_START, TEST_START, crps_from_quantiles, dm_test, exceed_prob, in_period  # noqa: E402
from common import RESULTS, ROOT, load_city  # noqa: E402
from make_tables import DASH, NAMES, fmt, fmt_p  # noqa: E402
from warn_scores import clim_for  # noqa: E402

NAMES = dict(NAMES, dressed="Dressed persistence", climatology="Climatology")
T1_ROWS = ("persistence", "dressed", "climatology", "l2", "qrf", "cnnbilstm", "tide", "vbox", "log")
POINT = {"persistence", "l2"}
REFS = {"persistence", "dressed", "climatology"}
CHAIN = "log"
T1_PANELS = (("test_pp_full", "pp", TEST_START, "ERA5 meteorology of the target day, 1 January 2024 to 30 September 2026"),
             ("test_nwp", "nwp", NWP_START, "IFS forecasts available at issue, 15 March 2024 to 30 September 2026"))
T1_COLS = (("mae", "MAE", 1, "min"), ("crps", "CRPS", 1, "min"), ("bss_250", r"BSS$_{250}$", 2, "max"),
           ("bss_120", r"BSS$_{120}$", 2, "max"))


def ci(v, lo, hi, nd=2):
    return f"{fmt(v, nd)} [{fmt(lo, nd)}, {fmt(hi, nd)}]"


def t1_scores(d, pname, mode, start, h, allobs, taus):
    """Scores of every row of Table 1 for one panel and lead, on the chain's days with an issue-day observation."""
    chain = pd.read_parquet(d / f"cal_{CHAIN}_h{h}_{mode}_cqr_aci.parquet")
    chain = chain[in_period(chain["target"], start, END, None)].sort_values("issue")
    pers = allobs.reindex(chain["issue"]).to_numpy()
    chain = chain[np.isfinite(pers)].reset_index(drop=True)
    pers = pers[np.isfinite(pers)]
    y, tg = chain["y"].to_numpy(), chain["target"]
    ref = pd.read_parquet(d / f"ref_quantiles_h{h}_{pname}.parquet").set_index("target").loc[tg]
    assert np.allclose(ref["y"].to_numpy(), y)
    K = len(taus)
    fc = {}
    for n in T1_ROWS:
        if n == "persistence":
            fc[n] = ("point", pers)
        elif n == "l2":
            t = pd.read_parquet(d / f"cal_l2_h{h}_{mode}_point.parquet").set_index("target").loc[tg]
            fc[n] = ("point", t["point"].to_numpy())
        elif n == "dressed":
            fc[n] = ("q", np.sort(ref[[f"dp{k}" for k in range(K)]].to_numpy(), axis=1))
        elif n == "climatology":
            fc[n] = ("q", np.sort(ref[[f"cl{k}" for k in range(K)]].to_numpy(), axis=1))
        else:
            f = d / f"cal_{n}_h{h}_{mode}_cqr_aci.parquet"
            if not f.exists():
                continue
            t = pd.read_parquet(f).set_index("target").loc[tg]
            assert np.allclose(t["y"].to_numpy(), y)
            fc[n] = ("q", t[[f"q{k}" for k in range(K)]].to_numpy())
    pclim = {c: clim_for(tg, allobs, c) for c in (120.0, 250.0)}
    out, loss = {}, {}
    for n, (kind, f) in fc.items():
        if kind == "point":
            med, cr = f, K / (K + 1) * np.abs(y - f)
            probs = {c: (f > c).astype(float) for c in (120.0, 250.0)}
        else:
            med, cr = f[:, K // 2], crps_from_quantiles(y, f, taus)
            probs = {c: exceed_prob(f, taus, c) for c in (120.0, 250.0)}
        r = {"mae": float(np.mean(np.abs(y - med))), "crps": float(cr.mean()), "n": len(y)}
        for c in (120.0, 250.0):
            o = (y > c).astype(float)
            r[f"bss_{int(c)}"] = float(1 - np.mean((probs[c] - o) ** 2) / np.mean((pclim[c] - o) ** 2))
        out[n], loss[n] = r, cr
    for n in out:
        if n != CHAIN:
            dmean, _, p = dm_test(loss[n], loss[CHAIN], h)
            out[n]["dm_d"], out[n]["dm_p"] = float(dmean), float(p)
    return out


def table1(d, out_dir, numbers):
    taus = np.array(json.loads((d / "meta.json").read_text())["taus"])
    allobs = load_city()["pm25"]
    allobs = allobs[allobs.index >= pd.Timestamp("2018-01-01")].dropna()  # as references.py and warn_scores.py
    lines = [r"\begin{table*}[!tbp]", r"\centering",
             r"\caption{Scores of the forecasts of the daily city-mean \pmt\ in the test period, on the days with an "
             r"observation on the issue day. MAE of the median and CRPS in \ugm; every forecast is scored with "
             r"equation~(\ref{eq:crps}) on its 19 quantiles, so that a point forecast scores 0.95 times its absolute "
             r"error. BSS$_c$, Brier skill score of the probability of exceeding $c$\,\ugm\ against climatology; a "
             r"point forecast gives the probability 0 or 1. Dressed persistence multiplies the mean of the issue day "
             r"by the quantiles of its past log ratios at the same lead; climatology gives the quantiles of the daily "
             r"means of 2018 to 2023 within 15 days of the day of year of the target. IFS: forecasts of the runs "
             r"initialised up to 06\,UTC of the issue day, all available at the issue time, 18:30\,UTC. Bold marks the "
             r"best value of each column; $^{*}$, a CRPS higher than that of LightGBM-log, the learner of the warning "
             r"chain, and $^{\dagger}$, a lower one, with $p<0.05$ in the Diebold--Mariano test. VentBox-CQR is "
             r"LightGBM-log with the box-model transform.}",
             r"\label{tab:skill}", r"\footnotesize", r"\setlength{\tabcolsep}{2.6pt}",
             r"\begin{tabular}{l" + "rrrr" * 3 + "}", r"\toprule",
             r" & \multicolumn{4}{c}{1 day} & \multicolumn{4}{c}{2 days} & \multicolumn{4}{c}{3 days}\\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
             "Forecast & " + " & ".join([c[1] for c in T1_COLS] * 3) + r"\\", r"\midrule"]
    rec = {}
    for pname, mode, start, label in T1_PANELS:
        sc = {h: t1_scores(d, pname, mode, start, h, allobs, taus) for h in (1, 2, 3)}
        ns = sorted({sc[h][CHAIN]["n"] for h in (1, 2, 3)})
        ntxt = str(ns[0]) if len(ns) == 1 else " to ".join(str(v) for v in (ns[0], ns[-1]))
        lines.append(r"\multicolumn{13}{l}{\textit{" + label + r", $n$ = " + ntxt + r" days}}\\")
        best = {}
        for h in (1, 2, 3):
            for c, _, nd, how in T1_COLS:
                vals = [(round(sc[h][n][c], nd), n) for n in sc[h] if np.isfinite(sc[h][n][c])
                        and not (n == "climatology" and c.startswith("bss"))]
                target = min(vals)[0] if how == "min" else max(vals)[0]
                best[(h, c)] = {n for x, n in vals if x == target}
        for n in T1_ROWS:
            if n not in sc[1]:
                continue
            cells = []
            for h in (1, 2, 3):
                r = sc[h][n]
                for c, _, nd, _ in T1_COLS:
                    if n == "climatology" and c.startswith("bss"):
                        cells.append(DASH)
                        continue
                    s = fmt(r[c], nd)
                    if n in best[(h, c)]:
                        s = r"\textbf{" + s + "}"
                    if c == "crps" and n != CHAIN and r["dm_p"] < 0.05:
                        s += "$^{*}$" if r["dm_d"] > 0 else r"$^{\dagger}$"
                    cells.append(s)
            lines.append(NAMES[n] + " & " + " & ".join(cells) + r"\\")
            if n == "climatology":
                lines.append(r"\addlinespace")
        lines.append(r"\midrule")
        rec[pname] = {f"{n}_h{h}": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sc[h][n].items()}
                      for h in (1, 2, 3) for n in sc[h]}
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    (out_dir / "table1_skill.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    numbers["table1"] = rec


def sedi(H, M, F, N):
    CN = N - H - M - F
    hr, fr = H / (H + M), F / (F + CN)
    if hr in (0.0, 1.0) or fr in (0.0, 1.0):
        return float("nan")
    a, b, c, e = np.log(fr), np.log(hr), np.log(1 - fr), np.log(1 - hr)
    return float((a - b - c + e) / (a + b + c + e))


def table_s1(d, out_dir, numbers):
    m = pd.read_csv(d / "metrics.csv")
    present = [(n, v) for n, v in MT.ROWS if ((m["learner"] == n) & (m["variant"] == v)).any()]
    ncol = 2 + len(MT.SCOLS)
    lines = [r"\begin{table}[p]", r"\centering",
             r"\caption{All scores of the test period. (a) MAE, RMSE and CRPS in \ugm, the CRPS of a point forecast "
             r"by equation~(3) of the letter; C$_{80}$ and C$_{90}$, coverage of the central 80\% and 90\% intervals; W$_{80}$, "
             r"mean width of the 80\% interval in \ugm; BSS$_{250}$ and AUC$_{250}$, Brier skill score against "
             r"climatology and area under the ROC curve of the probability of exceeding 250\,\ugm; CSI$^{m}_{250}$, "
             r"critical success index of the median; POD, FAR and CSI of the warning rule $P(C > c) \ge p^*_c$ with "
             r"$p^*_c$ chosen on the validation years. IFS: forecasts available at the issue time. (b) Warnings of "
             r"the chain with IFS forecasts against persistence, a warning when the mean of the issue day exceeds "
             r"$c$, and climatology, a warning when the climatological probability reaches the level chosen for it "
             r"on the validation years: events, hits H, misses M and false alarms F, POD, FAR and CSI with 95\% "
             r"intervals from 2000 resamples of calendar months, the symmetric extremal dependence index SEDI, the "
             r"CSI of the chain minus that of the reference with its interval, and the Brier skill score of the "
             r"chain against climatology. The 40 days above 250\,\ugm\ fell in 18 runs of consecutive days, the 208 "
             r"days above 120\,\ugm\ in 27.}",
             r"\label{tab:s1}", r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}",
             r"\begin{tabular}{ll" + "r" * len(MT.SCOLS) + "}", r"\toprule",
             r"\multicolumn{" + str(ncol) + r"}{l}{(a) Scores of the learners}\\",
             "Lead & Learner & " + " & ".join(c[1] for c in MT.SCOLS) + r"\\", r"\midrule"]
    rec = {}
    for pname, plabel in MT.SPANELS:
        sub = m[m["period"] == pname]
        if sub.empty:
            continue
        nv = [int(v) for v in sub[(sub["learner"] == CHAIN) & (sub["variant"] == "cqr_aci")].sort_values("h")["n"]]
        ntxt = str(nv[0]) if len(set(nv)) == 1 else ", ".join(str(v) for v in nv) + " for leads 1, 2 and 3"
        plabel = plabel.replace("IFS forecast meteorology", "IFS forecasts available at issue")
        lines.append(r"\multicolumn{" + str(ncol) + r"}{l}{\textit{" + plabel + r", $n$ = " + ntxt + r" days}}\\")
        for h in (1, 2, 3):
            for i, (n, v) in enumerate(present):
                r = sub[(sub["learner"] == n) & (sub["variant"] == v) & (sub["h"] == h)]
                cells = []
                for c, _, nd in MT.SCOLS:
                    val = float(r[c].iloc[0]) if len(r) and c in r else float("nan")
                    if c == "crps" and v == "point" and len(r):
                        val = 0.95 * float(r["mae"].iloc[0])
                    cells.append(fmt(val, nd))
                    rec.setdefault(pname, {})[f"{n}_h{h}_{c}"] = None if not np.isfinite(val) else round(val, 4)
                lines.append((str(h) if i == 0 else "") + " & " + NAMES[n] + " & " + " & ".join(cells) + r"\\")
            lines.append(r"\addlinespace")
        lines[-1] = r"\midrule"
    lines[-1] = r"\bottomrule"
    # (b) on a page of its own: with (a) the table is taller than the page; no caption, so no new number
    lines += [r"\end{tabular}", r"\end{table}", "", r"\begin{table}[p]", r"\centering",
              r"{\small\textbf{Table S1.} Continued.}\par\medskip", r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}"]
    # (b) warnings against the reference warnings
    w = pd.read_csv(d / "warn_scores.csv")
    w = w[(w["mode"] == "nwp") & (w["period"] == "all")]
    lines += [r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lllrrrrlllrll}", r"\toprule",
              r"\multicolumn{13}{l}{(b) Warnings with IFS forecasts available at issue, 15 March 2024 to 30 "
              r"September 2026}\\",
              r"Lead & $c$ & Warning & Events & H & M & F & POD & FAR & CSI & SEDI & $\Delta$CSI of the chain & BSS\\",
              r"\midrule"]
    names = {"chain": "Chain", "persistence": "Persistence", "climatology": "Climatology"}
    rb = {}
    for h in (1, 2, 3):
        for c in (120, 250):
            sub = w[(w["h"] == h) & (w["threshold"] == c)].set_index("warning")
            for i, k in enumerate(("chain", "persistence", "climatology")):
                r = sub.loc[k]
                H, M, F, N = int(r["hits"]), int(r["misses"]), int(r["false_alarms"]), int(r["n"])
                s = sedi(H, M, F, N)
                cells = [str(h) if (c == 120 and i == 0) else "", str(c) if i == 0 else "", names[k],
                         str(int(r["events"])) if i == 0 else "", str(H), str(M), str(F),
                         ci(r["pod"], r["pod_lo"], r["pod_hi"]), ci(r["far"], r["far_lo"], r["far_hi"]),
                         ci(r["csi"], r["csi_lo"], r["csi_hi"]), fmt(s, 2),
                         ci(r["d_csi"], r["d_csi_lo"], r["d_csi_hi"]) if k != "chain" else "",
                         ci(r["bss_clim"], r["bss_lo"], r["bss_hi"]) if k == "chain" else ""]
                lines.append(" & ".join(cells) + r"\\")
                rb[f"h{h}_{c}_{k}"] = {"H": H, "M": M, "F": F, "n": N, "sedi": None if not np.isfinite(s) else round(s, 3),
                                       "pod": [round(float(r[x]), 3) for x in ("pod", "pod_lo", "pod_hi")],
                                       "far": [round(float(r[x]), 3) for x in ("far", "far_lo", "far_hi")],
                                       "csi": [round(float(r[x]), 3) for x in ("csi", "csi_lo", "csi_hi")]}
            lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}}", r"\end{table}"]
    (out_dir / "tableS1_full.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    numbers["tableS1"] = {"a": rec, "b": rb}


T2_ORDER = (("govardhan_pm2021", "gt120", ("pod", "far", "csi")), ("govardhan_w2122", "gt120", ("pod", "far", "csi")),
            ("jayakumar_jan23", "gt250", ("csi", "far")), ("jayakumar_jan23", "band120_250", ("csi", "far")),
            ("yadav_2324", "gt250", ("csi", "far")), ("yadav_2324", "gt120", ("csi", "far")))
T2_MISMATCH = {"govardhan_pm2021": "AQI $>300$, not a ratio of days", "govardhan_w2122": "AQI $>300$, not a ratio of days",
               "jayakumar_jan23": "lead not stated, not a ratio of days", "yadav_2324": "hourly values"}


def table2(main_dir, out_dir, numbers):
    ext = pd.read_csv(main_dir / "external_windows.csv")
    ext = ext[ext["learner"] == CHAIN]
    bench = pd.read_csv(ROOT / "literature" / "notes" / "benchmarks_external.csv", dtype={"value": str})
    lines = [r"\begin{table}[!tbp]", r"\centering",
             r"\caption{Context, not a comparison on equal terms: scores in the evaluation windows of published Delhi "
             r"forecast systems beside those of the chain. The published scores differ from those of the chain in "
             r"event, unit and sample: the WRF-Chem decision support system scored the air quality index above 300, "
             r"\rf{Govardhan2024}{Govardhan et al 2024}, tables 4 and 5, and DM-Chem1.0 at 330\,m severe and very "
             r"poor categories with no lead time stated, so that its values span the three leads, "
             r"\rf{Jayakumar2025}{Jayakumar et al 2025}, tables 1 and 2; the categorical scores of both papers are "
             r"not ratios of days. The WRF-Chem of the operational early warning system was scored on hourly "
             r"values, \rf{Yadav2025}{Yadav et al 2025}, tables 2 and 3. The chain scored exceedances of its median "
             r"by the daily city mean with ERA5 meteorology of the target day, and every window except January 2024 "
             r"lies in the validation years on which its settings were chosen; both favour the chain. POD, FAR and "
             r"CSI in percent, published values to their printed precision; H/M/F, hits, misses and false alarms of "
             r"the chain, and $n$ its days in the window.}",
             r"\label{tab:external}", r"\small", r"\setlength{\tabcolsep}{3.2pt}",
             r"\begin{tabular}{llr" + "rrr" * 2 + "}", r"\toprule",
             r" & & & \multicolumn{3}{c}{Published} & \multicolumn{3}{c}{Chain}\\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
             r"Window and source & \pmt & Score & 1 d & 2 d & 3 d & 1 d & 2 d & 3 d\\", r"\midrule"]
    rec, last_win = {}, None
    for win, ev, scores in T2_ORDER:
        sub = ext[(ext["window"] == win) & (ext["event"] == ev)].set_index("h")
        for j, sc in enumerate(scores):
            pub = MT.published(bench, (win, "all" if ev == "all" else ev, sc))
            if 0 in pub:
                pcells = [r"\multicolumn{3}{c}{" + fmt(pub[0][0], pub[0][2]) + "}"]
            else:
                pcells = [fmt(pub[h][0], pub[h][2]) if h in pub else "" for h in (1, 2, 3)]
            ours = [fmt(float(sub.loc[h, sc]), 1) if h in sub.index else DASH for h in (1, 2, 3)]
            wl = ""
            if win != last_win and j == 0:
                wl, last_win = MT.WINDOW_LABEL[win][0], win
            el = MT.EVENT_LABEL[ev] if j == 0 else ""
            lines.append(f"{wl} & {el} & {sc.upper()} & " + " & ".join(pcells + ours) + r"\\")
            for k, (v, loc, _) in pub.items():
                rec[f"{win}_{ev}_{sc}_published_h{k}"] = [v, loc]
            for h in (1, 2, 3):
                if h in sub.index:
                    rec[f"{win}_{ev}_{sc}_chain_h{h}"] = round(float(sub.loc[h, sc]), 2)
        hmf = []
        for h in (1, 2, 3):
            r = sub.loc[h]
            H = int(round(r["pod"] / 100 * r["events"]))
            F, M = int(r["forecast_events"]) - H, int(r["events"]) - H
            hmf.append(f"{H}/{M}/{F}")
            rec[f"{win}_{ev}_hmf_h{h}"] = [H, M, F, int(r["n"])]
        src = MT.WINDOW_LABEL[win][1] if ev == T2_ORDER[[o[0] for o in T2_ORDER].index(win)][1] else ""
        nlab = r"$n$ = " + str(int(sub["n"].max()))
        lines.append(f"{src} & {nlab} & H/M/F & " + r"\multicolumn{3}{c}{" + T2_MISMATCH[win] + "} & "
                     + " & ".join(hmf) + r"\\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    (out_dir / "table2_external.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    numbers["table2"] = rec


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def table3(abl_dir, out_dir, numbers):
    f = abl_dir / "tests.csv"
    if not f.exists():
        print("no ablation tests yet:", f)
        return
    t = pd.read_csv(f)
    pairs = [(v, r) for _, items in MT.ABL for v, r, _ in items]
    t = t[[(a, b) in pairs for a, b in zip(t["variant"], t["ref"])]].copy()
    t["p_holm"] = np.nan
    for mode in ("pp", "nwp"):
        s = t["mode"] == mode
        t.loc[s, "p_holm"] = holm(t.loc[s, "dm_crps_p"].to_numpy())
    nfam = int((t["mode"] == "nwp").sum())
    lines = [r"\begin{table}[!tbp]", r"\centering",
             r"\caption{Exploratory ablation of the box-model prior and the fire features with one seed on the "
             r"test period: January 2024 to September 2026 with ERA5 of the target day and 15 March 2024 to "
             r"September 2026 with IFS forecasts available at issue. Change of the mean CRPS in percent of the "
             r"reference when the element is added, changed or removed; negative values favour the change. "
             r"$^{*}$, $p<0.05$ in the Diebold--Mariano test after the Holm adjustment over the " + str(nfam) +
             r" tests of each meteorology; single cells are not findings.}",
             r"\label{tab:ablation}", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{p{0.42\linewidth}rrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{ERA5} & \multicolumn{3}{c}{IFS}\\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Change & 1 d & 2 d & 3 d & 1 d & 2 d & 3 d\\", r"\midrule"]
    rec = {}
    for group, items in MT.ABL:
        lines.append(r"\multicolumn{7}{l}{\textit{" + group + r"}}\\")
        for variant, ref, label in items:
            cells = []
            for mode in ("pp", "nwp"):
                for h in (1, 2, 3):
                    r = t[(t["variant"] == variant) & (t["ref"] == ref) & (t["h"] == h) & (t["mode"] == mode)]
                    if r.empty:
                        cells.append(DASH)
                        continue
                    r = r.iloc[0]
                    pct = 100.0 * (r["crps_variant"] - r["crps_ref"]) / r["crps_ref"]
                    cells.append(fmt(pct, 1) + ("$^{*}$" if r["p_holm"] < 0.05 else ""))
                    rec[f"{variant}_vs_{ref}_{mode}_h{h}"] = {"pct": round(float(pct), 3), "p": float(r["dm_crps_p"]),
                                                              "p_holm": float(r["p_holm"]), "n": int(r["n"])}
            lines.append(r"\quad " + label + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out_dir / "table3_ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    numbers["table3"] = rec


S4_ROWS = (("meteorology: ERA5 of the target day", "ERA5 of the target day"),
           ("setting: hw_era5d", "ERA5 of the issue day, IFS later"),
           ("setting: la_era5d", "ERA5 of the issue day, runs disseminated after issue"),
           ("setting: cons", "runs up to 18\\,UTC of the day before"),
           ("learner: vbox", "VentBox-CQR"), ("learner: qrf", "QRF"),
           ("learner: cnnbilstm", "CNN-BiLSTM-Att"), ("learner: tide", "TiDE"),
           ("level: P >= 0.5", "warning level 0.5"))


def table_s4(d, out_dir, numbers):
    c = pd.read_csv(d / "contrasts.csv")
    lines = [r"\begin{sidewaystable}", r"\centering",
             r"\caption{Where the warnings lose. (a) Paired contrasts against the chain, LightGBM-log with CQR, ACI "
             r"and IFS forecasts available at issue, on the 919 common test days: change of the mean CRPS and of the "
             r"Brier scores of the probabilities of exceeding 120 and 250\,\ugm\ in percent, and the CSI of the "
             r"warnings minus that of the chain; brackets, 95\% intervals from 2000 resamples of calendar months; "
             r"MDE, the change detectable with 80\% power at the 5\% level, 2.8 times the resampled standard "
             r"deviation; $p$, Diebold--Mariano test of the CRPS. Rows replace one element of the chain: the "
             r"meteorology, the learner, or the warning level $p^*$, raised to 0.5. The meteorology rows take ERA5 of "
             r"the target day; ERA5 of the issue day in place of its IFS forecast; ERA5 of the issue day and, for the "
             r"later days, runs initialised up to 18\,UTC of the issue day, disseminated up to 6\,h after the issue; "
             r"or only the runs of the day before the issue. (b) Mean CRPS of VentBox-CQR and "
             r"LightGBM-log in \ugm\ on the same days. ERA5: ERA5 meteorology of the target day. Diagnostic, not a "
             r"forecast: IFS forecasts in the predictors, ERA5 ventilation $V$ and humidity factor $G$ in the inverse "
             r"transform. Regression-calibrated $V$, specified before it was run: $\ln V$ of each forecast replaced by "
             r"$a + b \ln V$, fitted by least squares against ERA5 on the forecasts of the same lead whose target days "
             r"fell within the 365 days before $D-5$, ERA5 being available after about five days. The share is the "
             r"part of the rise in CRPS of VentBox-CQR from ERA5 to IFS that the diagnostic removes; last rows, mean "
             r"and standard deviation of the difference between the forecast and the ERA5 log ventilation.}",
             r"\label{tab:s4}", r"\scriptsize", r"\setlength{\tabcolsep}{2.4pt}",
             r"\begin{tabular}{llrrlllll}", r"\toprule",
             r"\multicolumn{9}{l}{(a) Paired contrasts}\\",
             r"Lead & Replaced by & $\Delta$CRPS (\%) & MDE & $p$ & $\Delta$BS$_{120}$ (\%) & $\Delta$BS$_{250}$ (\%) "
             r"& $\Delta$CSI$_{120}$ & $\Delta$CSI$_{250}$\\", r"\midrule"]
    rec = {}
    for h in (1, 2, 3):
        sub = c[c["h"] == h].set_index("contrast")
        for i, (key, label) in enumerate(S4_ROWS):
            r = sub.loc[key]
            lvl = key.startswith("level")
            cells = [str(h) if i == 0 else "", label,
                     DASH if lvl else ci(r["dcrps_pct"], r["dcrps_lo"], r["dcrps_hi"], 1),
                     DASH if lvl else fmt(r["mde_crps_pct"], 1), DASH if lvl else fmt_p(r["dm_p"]),
                     DASH if lvl else ci(r["dbs_120_pct"], r["dbs_120_lo"], r["dbs_120_hi"], 1),
                     DASH if lvl else ci(r["dbs_250_pct"], r["dbs_250_lo"], r["dbs_250_hi"], 1),
                     ci(r["dcsi_120"], r["dcsi_120_lo"], r["dcsi_120_hi"]),
                     ci(r["dcsi_250"], r["dcsi_250_lo"], r["dcsi_250_hi"])]
            lines.append(" & ".join(cells) + r"\\")
            rec[f"h{h}_{key}"] = {k: (None if not np.isfinite(r[k]) else round(float(r[k]), 4))
                                  for k in r.index if k not in ("h",) and isinstance(r[k], (int, float, np.floating))}
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\bigskip", ""]
    numbers["tableS4a"] = rec
    # (b) the ventilation path, as make_tables.table_s4 but as a second tabular of the same table
    fd, fv, fe = d / "diag_vpath.csv", d / "exp_vcal.csv", d / "diag_vpath_verr.json"
    dd = pd.read_csv(fd).set_index(["version", "h"])["crps"]
    v = pd.read_csv(fv).set_index(["version", "h"])
    e = {r["h"]: r for r in json.loads(fe.read_text())}
    rows = (("VentBox-CQR, ERA5", lambda h: dd[("vbox_pp", h)]),
            ("VentBox-CQR, diagnostic", lambda h: dd[("vbox_hybrid", h)]),
            ("VentBox-CQR, IFS", lambda h: dd[("vbox_nwp", h)]),
            ("VentBox-CQR, IFS, regression-calibrated $V$", lambda h: v.loc[("vbox_vcal", h), "crps"]),
            ("LightGBM-log, ERA5", lambda h: dd[("log_pp", h)]),
            ("LightGBM-log, IFS", lambda h: dd[("log_nwp", h)]))
    lines += [r"\begin{tabular}{lrrr}", r"\toprule", r"\multicolumn{4}{l}{(b) Ventilation path}\\",
              r" & 1 d & 2 d & 3 d\\", r"\midrule"]
    rb = {}
    for label, get in rows:
        vals = [float(get(h)) for h in (1, 2, 3)]
        lines.append(label + " & " + " & ".join(fmt(x, 2) for x in vals) + r"\\")
        rb[label] = vals
    share = [100.0 * (dd[("vbox_nwp", h)] - dd[("vbox_hybrid", h)]) / (dd[("vbox_nwp", h)] - dd[("vbox_pp", h)])
             for h in (1, 2, 3)]
    lines += [r"\addlinespace", r"Share through $V$ and $G$ (\%) & " + " & ".join(fmt(x, 0) for x in share) + r"\\",
              r"Bias of forecast $\ln V$ & " + " & ".join(fmt(e[h]["bias_lnV"], 2) for h in (1, 2, 3)) + r"\\",
              r"Standard deviation of its error & " + " & ".join(fmt(e[h]["sd_lnV"], 2) for h in (1, 2, 3)) + r"\\",
              r"\bottomrule", r"\end{tabular}", r"\end{sidewaystable}"]
    rb["share_pct"] = [float(x) for x in share]
    rb["n"] = int(pd.read_csv(fd)["n"].iloc[0])
    numbers["tableS4b"] = rb
    (out_dir / "tableS4_vpath.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(d=None, out_dir=None, with_s5="0"):
    with_s5 = with_s5 == "1"
    d = Path(d) if d else RESULTS / "revision" / "hw"
    out_dir = Path(out_dir) if out_dir else ROOT / "manuscript" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    nf = out_dir / "table_numbers_rev.json"
    numbers = json.loads(nf.read_text(encoding="utf-8")) if nf.exists() else {}
    table1(d, out_dir, numbers)
    table_s1(d, out_dir, numbers)
    table2(RESULTS / "main", out_dir, numbers)
    table3(d / "ablation", out_dir, numbers)
    MT.table_s3(d, out_dir, numbers)
    table_s4(d, out_dir, numbers)
    # Table S5 is written only with with_s5=1; tables_r2.py reads it
    if with_s5:
        MT.table_s5(d / "episodes", out_dir, numbers)
    nf.write_text(json.dumps(numbers, indent=1, default=float), encoding="utf-8")
    print("tables written to", out_dir)


if __name__ == "__main__":
    main(*sys.argv[1:4])
