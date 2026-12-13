"""LaTeX tables of the letter, written from the result files so that no number is copied by hand.

table1_skill.tex     scores of the test period by learner and lead time, ERA5 and IFS meteorology; asterisks from
                     tests_chain.csv (LightGBM-log, the learner of the warning chain, against each learner)
table2_external.tex  scores in the evaluation windows of published Delhi systems, published values beside ours;
                     the published values are read from literature/notes/benchmarks_external.csv by row, and each
                     row's metric, lead and source location are checked before use
table3_ablation.tex  change of CRPS when one element of VentBox-CQR is removed, with Diebold-Mariano p-values
tableS1_full.tex     supplementary: every score of every learner and lead, ERA5, IFS and IFS October-February
tableS2_theta.tex    supplementary: transform parameters chosen by CMA-ES and their validation scores
tableS3_levels.tex   supplementary: step eta of the adaptive update and warning levels p*, per learner and lead
tableS4_vpath.tex    supplementary: CRPS of VentBox-CQR with ERA5, diagnostic and IFS ventilation, regression
                     calibration of the forecast ventilation, error of the forecast log ventilation
tableS5_episodes.tex supplementary: joint three-day forecasts, Gaussian copula against independence (exp_episodes.py)
tableS6_footprint.tex supplementary: back-trajectory footprints, validation screening and test (exp_footprint.py)

Usage: python -I src/make_tables.py [main_dir] [ablation_dir] [out_dir]
"""
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import RESULTS, ROOT  # noqa: E402

NAMES = {"persistence": "Persistence", "l2": "LightGBM-L2", "log": "LightGBM-log", "qrf": "QRF",
         "cnnbilstm": "CNN-BiLSTM-Att", "tide": "TiDE", "vbox": "VentBox-CQR"}
ROWS = (("persistence", "point"), ("l2", "point"), ("qrf", "cqr_aci"), ("cnnbilstm", "cqr_aci"),
        ("tide", "cqr_aci"), ("vbox", "cqr_aci"), ("log", "cqr_aci"))
CHAIN = "log"  # learner of the calibrated early-warning chain
PANELS = (("test_pp_full", "ERA5 meteorology of the target day, 1 January 2024 to 30 September 2026"),
          ("test_nwp", "IFS forecast meteorology, 15 March 2024 to 30 September 2026"))
COLS = (("mae", "MAE", 1, "min"), ("crps", "CRPS", 1, "min"), ("bss_250", r"BSS$_{250}$", 2, "max"),
        ("bss_120", r"BSS$_{120}$", 2, "max"))
DASH = "--"


def fmt(v, nd):
    """Round half up on the decimal representation, so that a printed 30.65 becomes 30.7 as in the source."""
    if v is None or not np.isfinite(v):
        return DASH
    q = Decimal(1).scaleb(-nd)
    s = str(Decimal(repr(float(v))).quantize(q, rounding=ROUND_HALF_UP))
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s.replace("-", "$-$") if s.startswith("-") else s


def table1(main_dir, out_dir, numbers):
    m = pd.read_csv(main_dir / "metrics.csv")
    tf = main_dir / "tests_chain.csv"
    tests = pd.read_csv(tf) if tf.exists() else pd.DataFrame()
    present = [(n, v) for n, v in ROWS if ((m["learner"] == n) & (m["variant"] == v)).any()]
    lines = [r"\begin{table*}[!tbp]", r"\centering",
             r"\caption{Scores of the forecasts of the daily city-mean \pmt\ in the test period. MAE of the median and "
             r"CRPS in \ugm; BSS$_c$, Brier skill score of the probability of exceeding $c$\,\ugm\ against "
             r"climatology. For the point forecasts the CRPS equals the MAE. Bold marks the best value of each column; "
             r"an asterisk marks a CRPS higher than that of LightGBM-log, the learner of the warning chain, with $p<0.05$ "
             r"in the Diebold--Mariano test. VentBox-CQR is LightGBM-log with the box-model transform.}",
             r"\label{tab:skill}", r"\footnotesize", r"\setlength{\tabcolsep}{2.7pt}",
             r"\begin{tabular}{l" + "rrrr" * 3 + "}", r"\toprule",
             r" & \multicolumn{4}{c}{1 day} & \multicolumn{4}{c}{2 days} & \multicolumn{4}{c}{3 days}\\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
             "Learner & " + " & ".join([c[1] for c in COLS] * 3) + r"\\", r"\midrule"]
    for pname, plabel in PANELS:
        sub = m[m["period"] == pname]
        if sub.empty:
            continue
        nv = sub[(sub["learner"] == CHAIN) & (sub["variant"] == "cqr_aci")].set_index("h")["n"]
        nvals = [int(nv.get(h)) for h in (1, 2, 3) if h in nv.index]
        ntxt = str(nvals[0]) if len(set(nvals)) == 1 else ", ".join(str(v) for v in nvals)
        lines.append(r"\multicolumn{13}{l}{\textit{" + plabel + r", $n$ = " + ntxt + r" days}}\\")
        grid = {}
        for n, v in present:
            for h in (1, 2, 3):
                r = sub[(sub["learner"] == n) & (sub["variant"] == v) & (sub["h"] == h)]
                for c, _, nd, _ in COLS:
                    val = float(r[c].iloc[0]) if len(r) and c in r else float("nan")
                    if c == "crps" and v == "point" and len(r):
                        val = float(r["mae"].iloc[0])
                    grid[(n, h, c)] = val
        best = {}
        for h in (1, 2, 3):
            for c, _, nd, how in COLS:
                vals = [(round(grid[(n, h, c)], nd), n) for n, _ in present if np.isfinite(grid[(n, h, c)])]
                if vals:
                    target = min(vals)[0] if how == "min" else max(vals)[0]
                    best[(h, c)] = {n for x, n in vals if x == target}
        star = set()  # (learner, h) whose CRPS exceeds that of the chain with p < 0.05
        if not tests.empty:
            t = tests[(tests["period"] == pname) & (tests["ref"] == CHAIN)]
            star = {(r.vs, int(r.h)) for r in t.itertuples() if r.dcrps < 0 and r.dm_crps_p < 0.05}
        for n, _ in present:
            cells = []
            for h in (1, 2, 3):
                for c, _, nd, _ in COLS:
                    s = fmt(grid[(n, h, c)], nd)
                    if n in best.get((h, c), set()) and s != DASH:
                        s = r"\textbf{" + s + "}"
                    if c == "crps" and (n, h) in star:
                        s += "$^{*}$"
                    cells.append(s)
            lines.append(NAMES[n] + " & " + " & ".join(cells) + r"\\")
        lines.append(r"\midrule" if pname != PANELS[-1][0] else r"\bottomrule")
        numbers.setdefault("table1", {})[pname] = {f"{n}_h{h}_{c}": round(grid[(n, h, c)], 4)
                                                  for n, _ in present for h in (1, 2, 3) for c, *_ in COLS}
    if lines[-1] != r"\bottomrule":
        lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    (out_dir / "table1_skill.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


SCOLS = (("mae", "MAE", 1), ("rmse", "RMSE", 1), ("crps", "CRPS", 1), ("picp80", r"C$_{80}$", 2),
         ("picp90", r"C$_{90}$", 2), ("width80", r"W$_{80}$", 0), ("bss_250", r"BSS$_{250}$", 2),
         ("auc_250", r"AUC$_{250}$", 2), ("csi_250", r"CSI$^{m}_{250}$", 2), ("w_pod_250", r"POD$_{250}$", 2),
         ("w_far_250", r"FAR$_{250}$", 2), ("w_csi_250", r"CSI$_{250}$", 2), ("w_csi_120", r"CSI$_{120}$", 2))
SPANELS = (("test_pp_full", "ERA5 meteorology, 1 January 2024 to 30 September 2026"),
           ("test_nwp", "IFS forecast meteorology, 15 March 2024 to 30 September 2026"),
           ("test_nwp_ONDJF", "IFS forecast meteorology, October to February only"))


def table_s1(main_dir, out_dir, numbers):
    """Supplementary table: every score of every learner, lead time and test sample."""
    m = pd.read_csv(main_dir / "metrics.csv")
    present = [(n, v) for n, v in ROWS if ((m["learner"] == n) & (m["variant"] == v)).any()]
    ncol = 2 + len(SCOLS)
    lines = [r"\begin{table}[p]", r"\centering",
             r"\caption{All scores of the test period. MAE, RMSE and CRPS in \ugm; C$_{80}$ and C$_{90}$, coverage of the "
             r"central 80\% and 90\% intervals; W$_{80}$, mean width of the 80\% interval in \ugm; BSS$_{250}$ and "
             r"AUC$_{250}$, Brier skill score against climatology and area under the ROC curve of the probability of "
             r"exceeding 250\,\ugm; CSI$^{m}_{250}$, critical success index of the median; POD, FAR and CSI of the "
             r"warning rule $P(C > c) \ge p^*_c$ with $p^*_c$ chosen on the validation years.}",
             r"\label{tab:s1}", r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}",
             r"\begin{tabular}{ll" + "r" * len(SCOLS) + "}", r"\toprule",
             "Lead & Learner & " + " & ".join(c[1] for c in SCOLS) + r"\\", r"\midrule"]
    for pname, plabel in SPANELS:
        sub = m[m["period"] == pname]
        if sub.empty:
            continue
        nv = [int(v) for v in sub[(sub["learner"] == "vbox") & (sub["variant"] == "cqr_aci")].sort_values("h")["n"]]
        ntxt = str(nv[0]) if len(set(nv)) == 1 else ", ".join(str(v) for v in nv) + " for leads 1, 2 and 3"
        lines.append(r"\multicolumn{" + str(ncol) + r"}{l}{\textit{" + plabel + r", $n$ = " + ntxt + r" days}}\\")
        for h in (1, 2, 3):
            for i, (n, v) in enumerate(present):
                r = sub[(sub["learner"] == n) & (sub["variant"] == v) & (sub["h"] == h)]
                cells = []
                for c, _, nd in SCOLS:
                    val = float(r[c].iloc[0]) if len(r) and c in r else float("nan")
                    if c == "crps" and v == "point" and len(r):
                        val = float(r["mae"].iloc[0])
                    cells.append(fmt(val, nd))
                    numbers.setdefault("tableS1", {}).setdefault(pname, {})[f"{n}_h{h}_{c}"] = (
                        None if not np.isfinite(val) else round(val, 4))
                lines.append((str(h) if i == 0 else "") + " & " + NAMES[n] + " & " + " & ".join(cells) + r"\\")
            lines.append(r"\addlinespace")
        lines[-1] = r"\midrule"
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    (out_dir / "tableS1_full.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# published values: (row index in benchmarks_external.csv, expected first author, metric prefix, lead, scale)
PUB = {
    ("govardhan_pm2021", "gt120", "pod"): [(2, "Govardhan", "POD", 1), (6, "Govardhan", "POD", 2), (10, "Govardhan", "POD", 3)],
    ("govardhan_pm2021", "gt120", "far"): [(1, "Govardhan", "FAR", 1), (5, "Govardhan", "FAR", 2), (9, "Govardhan", "FAR", 3)],
    ("govardhan_pm2021", "gt120", "csi"): [(3, "Govardhan", "CSI", 1), (7, "Govardhan", "CSI", 2), (11, "Govardhan", "CSI", 3)],
    ("govardhan_w2122", "gt120", "pod"): [(14, "Govardhan", "POD", 1), (18, "Govardhan", "POD", 2), (22, "Govardhan", "POD", 3)],
    ("govardhan_w2122", "gt120", "far"): [(13, "Govardhan", "FAR", 1), (17, "Govardhan", "FAR", 2), (21, "Govardhan", "FAR", 3)],
    ("govardhan_w2122", "gt120", "csi"): [(15, "Govardhan", "CSI", 1), (19, "Govardhan", "CSI", 2), (23, "Govardhan", "CSI", 3)],
    ("jayakumar_jan23", "gt250", "csi"): [(45, "Jayakumar", "CSI", None)],
    ("jayakumar_jan23", "gt250", "far"): [(44, "Jayakumar", "FAR", None)],
    ("jayakumar_jan23", "band120_250", "csi"): [(48, "Jayakumar", "CSI", None)],
    ("jayakumar_jan23", "band120_250", "far"): [(47, "Jayakumar", "FAR", None)],
    ("jayakumar_jan23", "all", "rmse"): [(38, "Jayakumar", "RMSE", None)],
    ("yadav_2324", "gt250", "csi"): [(127, "Yadav", "CSI", 1), (128, "Yadav", "CSI", 2), (129, "Yadav", "CSI", 3)],
    ("yadav_2324", "gt250", "far"): [(130, "Yadav", "FAR", 1), (131, "Yadav", "FAR", 2), (132, "Yadav", "FAR", 3)],
    ("yadav_2324", "gt120", "csi"): [(121, "Yadav", "CSI", 1), (122, "Yadav", "CSI", 2), (123, "Yadav", "CSI", 3)],
    ("yadav_2324", "gt120", "far"): [(124, "Yadav", "FAR", 1), (125, "Yadav", "FAR", 2), (126, "Yadav", "FAR", 3)],
    ("yadav_2324", "all", "rmse"): [(97, "Yadav", "RMSE", 1), (98, "Yadav", "RMSE", 2), (99, "Yadav", "RMSE", 3)],
}
WINDOW_LABEL = {"govardhan_pm2021": (r"Oct--Nov 2021", r"\rf{Govardhan2024}{Govardhan et al 2024}"),
                "govardhan_w2122": (r"Dec 2021--Feb 2022", r"\rf{Govardhan2024}{Govardhan et al 2024}"),
                "jayakumar_jan23": (r"Jan 2023", r"\rf{Jayakumar2025}{Jayakumar et al 2025}"),
                "yadav_2324": (r"Oct 2023--Jan 2024", r"\rf{Yadav2025}{Yadav et al 2025}")}
EVENT_LABEL = {"gt120": r"$>120$", "gt250": r"$>250$", "band120_250": r"120--250", "all": "all days"}
ORDER = (("govardhan_pm2021", "gt120", ("pod", "far", "csi")), ("govardhan_w2122", "gt120", ("pod", "far", "csi")),
         ("jayakumar_jan23", "gt250", ("csi", "far")), ("jayakumar_jan23", "band120_250", ("csi", "far")),
         ("jayakumar_jan23", "all", ("rmse",)),
         ("yadav_2324", "gt250", ("csi", "far")), ("yadav_2324", "gt120", ("csi", "far")),
         ("yadav_2324", "all", ("rmse",)))


def published(bench, key):
    """Published values of one row of table 2 at the precision printed in the source: a fraction (0.17) becomes a
    percentage with two fewer decimals (17), and no value gets more than one decimal. Keys are lead days, 0 when the
    source states no lead time."""
    out = {}
    for idx, author, metric, lead in PUB.get(key, []):
        r = bench.loc[idx]
        assert author in str(r["first_author"]), (key, idx, r["first_author"])
        assert str(r["metric"]).upper().startswith(metric), (key, idx, r["metric"])
        if lead is not None:
            assert str(r["lead_days"]) == str(lead), (key, idx, r["lead_days"])
        raw = str(r["value"]).strip()
        nd = len(raw.split(".")[1]) if "." in raw else 0
        v = float(raw)
        if str(r["unit"]).strip().lower() == "fraction" and metric in ("CSI", "FAR", "POD"):
            v *= 100.0
            nd = max(nd - 2, 0)
        out[lead if lead is not None else 0] = (v, str(r["location_in_pdf"]), min(nd, 1))
    return out


def table2(main_dir, out_dir, numbers):
    ext = pd.read_csv(main_dir / "external_windows.csv")
    bench = pd.read_csv(ROOT / "literature" / "notes" / "benchmarks_external.csv", dtype={"value": str})
    lines = [r"\begin{table*}[!tbp]", r"\centering",
             r"\caption{Scores in the evaluation windows of published Delhi forecast systems. POD, FAR and CSI in "
             r"percent for exceedances of the median forecast, RMSE in \ugm. Published values, to one decimal or to "
             r"the coarser precision of the source: WRF-Chem decision support system, AQI above 300, \rf{Govardhan2024}{Govardhan et al 2024}, "
             r"tables 4 and 5; DM-Chem1.0 at 330\,m, lead time not stated, so its values span the three lead times, "
             r"\rf{Jayakumar2025}{Jayakumar et al 2025}, tables 1 and 2; WRF-Chem of the operational early warning "
             r"system, scored on hourly values, \rf{Yadav2025}{Yadav et al 2025}, tables 2 and 3. The categorical "
             r"scores of the first two papers are not ratios of days, so they do not score a daily city mean. The "
             r"forecasts of this study use ERA5 for the target day, and 2021 to 2023 were selection years; both "
             r"favour this study.}",
             r"\label{tab:external}", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{llr" + "rrr" * 3 + "}", r"\toprule",
             r" & & & \multicolumn{3}{c}{Published} & \multicolumn{3}{c}{LightGBM-log} & "
             r"\multicolumn{3}{c}{VentBox-CQR}\\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}",
             r"Window & \pmt & Score & 1 d & 2 d & 3 d & 1 d & 2 d & 3 d & 1 d & 2 d & 3 d\\", r"\midrule"]
    last_win, last_ev = None, None
    rec = {}
    for win, ev, scores in ORDER:
        for sc in scores:
            pub = published(bench, (win, ev, sc))
            if 0 in pub:   # no lead time in the source: one value across the three lead columns
                pcells = [r"\multicolumn{3}{c}{" + fmt(pub[0][0], pub[0][2]) + "}"]
            else:
                pcells = [fmt(pub[h][0], pub[h][2]) if h in pub else "" for h in (1, 2, 3)]
            ours = []
            for learner in ("log", "vbox"):
                for h in (1, 2, 3):
                    evq = "gt120" if ev == "all" else ev
                    r = ext[(ext["learner"] == learner) & (ext["h"] == h) & (ext["window"] == win) & (ext["event"] == evq)]
                    v = float(r[sc].iloc[0]) if len(r) else float("nan")
                    ours.append(fmt(v, 1))
                    rec[f"{win}_{ev}_{sc}_{learner}_h{h}"] = None if not np.isfinite(v) else round(v, 2)
            wl, el = "", ""
            if win != last_win:
                wl, last_ev = WINDOW_LABEL[win][0], None
                last_win = win
            if ev != last_ev:
                el, last_ev = EVENT_LABEL[ev], ev
            lines.append(f"{wl} & {el} & {sc.upper()} & " + " & ".join(pcells + ours) + r"\\")
            for k, (v, loc, _) in pub.items():
                rec[f"{win}_{ev}_{sc}_published_h{k}"] = [v, loc]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (out_dir / "table2_external.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    nwin = ext.groupby("window")["n"].max().to_dict()
    numbers["table2"] = {"values": rec, "n_days": {k: int(v) for k, v in nwin.items()}}


# groups of (variant, reference, label); the change is the variant against its reference
ABL = ((r"VentBox-CQR against LightGBM-log", (
            ("full", "log", r"transform and index features"),
            ("full", "log_elag", r"transform alone"),
            ("log_elag", "log", r"index features alone"))),
       (r"Elements of the prior in VentBox-CQR", (
            ("theta0", "full", r"$\theta$ fixed at the start of the search"),
            ("alpha0", "full", r"no ventilation scaling, $\alpha=0$"),
            ("arith", "full", r"arithmetic-mean ventilation, $p=-1$"),
            ("kappa0", "full", r"no humidity factor, $\kappa=0$"),
            ("cb0", "full", r"no background, $C_b=0$"))),
       (r"Fire features removed", (
            ("log_nofire", "log", r"from LightGBM-log"),
            ("nofire", "full", r"from VentBox-CQR"))))


def table3(abl_dir, out_dir, numbers):
    f = abl_dir / "tests.csv"
    if not f.exists():
        print("no ablation tests yet:", f)
        return
    t = pd.read_csv(f)
    lines = [r"\begin{table}[!tbp]", r"\centering",
             r"\caption{Tests of the box-model prior with one seed, 2024 to September 2026. Change of the mean CRPS "
             r"in percent of the reference when the element is added, changed or removed; negative values favour the "
             r"change. $^{*}$ $p<0.05$, $^{**}$ $p<0.01$, Diebold--Mariano test.}",
             r"\label{tab:ablation}", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{p{0.42\linewidth}rrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{ERA5} & \multicolumn{3}{c}{IFS}\\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Change & 1 d & 2 d & 3 d & 1 d & 2 d & 3 d\\", r"\midrule"]
    rec = {}
    for group, items in ABL:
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
                    p = r["dm_crps_p"]
                    mark = "$^{**}$" if p < 0.01 else ("$^{*}$" if p < 0.05 else "")
                    cells.append(fmt(pct, 1) + mark)
                    rec[f"{variant}_vs_{ref}_{mode}_h{h}"] = {"pct": round(float(pct), 3), "p": float(p),
                                                              "n": int(r["n"])}
            lines.append(r"\quad " + label + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out_dir / "table3_ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    numbers["table3"] = rec


def table_s2(tune_dir, out_dir, numbers):
    """Supplementary: transform parameters chosen by CMA-ES per lead time and their validation scores."""
    rows, rec = [], {}
    for h in (1, 2, 3):
        f = tune_dir / f"best_theta_h{h}_level_fire1.json"
        if not f.exists():
            print("no CMA-ES result yet:", f)
            return
        d = json.loads(f.read_text())
        t = d["theta"]
        gain = 100.0 * (d["qs_log_learner"] - d["qs"]) / d["qs_log_learner"]
        cells = [fmt(t["alpha"], 2), fmt(t["p"], 2), fmt(t["kappa"], 3), fmt(t["cb"], 1), fmt(d["qs"], 2),
                 fmt(d["qs_theta0"], 2), fmt(d["qs_log_learner"], 2), fmt(gain, 1)]
        rows.append(f"{h} d & " + " & ".join(cells) + r"\\")
        rec[f"h{h}"] = {"theta": t, "qs": d["qs"], "qs_theta0": d["qs_theta0"], "qs_log": d["qs_log_learner"],
                        "gain_pct": round(gain, 3), "evaluations": d["evaluations"], "seconds": d["seconds"]}
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Parameters of the transform chosen by CMA-ES for each lead time. QS is the mean of twice the "
             r"pinball loss at $\tau = 0.1$, 0.5 and 0.9 on the validation years 2021 to 2023, in \ugm, computed "
             r"with the learner of the search for the chosen $\hat\theta$, for the start of the search "
             r"$\theta_0 = (0.5, 0.25, 0.05, 5)$ and for LightGBM-log, which has neither the transform nor the "
             r"emission-index features; the gain is the reduction of QS against LightGBM-log in percent.}",
             r"\label{tab:s2}", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r"Lead & $\alpha$ & $p$ & $\kappa$ & $C_b$ & QS($\hat\theta$) & QS($\theta_0$) & QS(log) & Gain (\%)\\",
             r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out_dir / "tableS2_theta.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    numbers["tableS2"] = rec


def table_s3(main_dir, out_dir, numbers):
    """Supplementary: step eta of the adaptive update and warning levels p* per learner and lead time, and below
    them the scores of the chain (LightGBM-log) uncalibrated, with the CQR offsets alone and with ACI."""
    fe, fw = main_dir / "etas.json", main_dir / "warning_levels.json"
    if not (fe.exists() and fw.exists()):
        print("no eta or warning levels yet:", main_dir)
        return
    etas, levels = json.loads(fe.read_text()), json.loads(fw.read_text())
    names = [n for n, v in ROWS if v == "cqr_aci" and f"{n}_h1" in etas]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Step $\eta$ of the adaptive conformal update and probability levels $p^*_{120}$ and "
             r"$p^*_{250}$ of the warning rule, chosen for each learner and lead time on the validation years 2021 "
             r"to 2023 with ERA5 meteorology; $^{\dagger}$ the largest value of the first grid was best, and the "
             r"grid was extended by doubling. Below: test scores of LightGBM-log, the learner of the warning chain, "
             r"without calibration, with the CQR offsets of the previous year alone and with the adaptive update; "
             r"CRPS in \ugm, C$_{80}$ and C$_{90}$ coverage of the central 80\% and 90\% intervals, BSS$_{250}$ "
             r"Brier skill score of the probability of exceeding 250\,\ugm, and the share of the reduction in CRPS "
             r"that the offsets alone achieve.}",
             r"\label{tab:s3}", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{$\eta$} & \multicolumn{3}{c}{$p^*_{120}$} & \multicolumn{3}{c}{$p^*_{250}$}\\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
             r"Learner & 1 d & 2 d & 3 d & 1 d & 2 d & 3 d & 1 d & 2 d & 3 d\\", r"\midrule"]
    rec = {}
    for n in names:
        cells = []
        for h in (1, 2, 3):
            e = etas.get(f"{n}_h{h}")
            cells.append((DASH if e is None else f"{e:g}") + (r"$^{\dagger}$" if f"{n}_h{h}_grid" in etas else ""))
            rec[f"{n}_h{h}_eta"] = e
        for c in ("120", "250"):
            for h in (1, 2, 3):
                p = levels.get(f"{n}_h{h}", {}).get(c)
                cells.append(DASH if p is None else fmt(p, 2))
                rec[f"{n}_h{h}_pstar_{c}"] = p
        lines.append(NAMES[n] + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    # effect of each calibration step on the chain, with both meteorologies
    m = pd.read_csv(main_dir / "metrics.csv")
    steps = (("raw", "uncalibrated"), ("cqr", "CQR offsets"), ("cqr_aci", "CQR with ACI"))
    ccols = (("crps", "CRPS"), ("picp80", r"C$_{80}$"), ("picp90", r"C$_{90}$"), ("bss_250", r"BSS$_{250}$"))
    lines += [r"\par\medskip", r"\begin{tabular}{l" + "rrr" * len(ccols) + "}", r"\toprule",
              " & " + " & ".join(r"\multicolumn{3}{c}{" + lab + "}" for _, lab in ccols) + r"\\",
              r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
              "LightGBM-log & " + " & ".join(["1 d", "2 d", "3 d"] * len(ccols)) + r"\\", r"\midrule"]
    for pname, plab in (("test_pp_full", "ERA5 meteorology, 1 January 2024 to 30 September 2026"),
                        ("test_nwp", "IFS forecast meteorology, 15 March 2024 to 30 September 2026")):
        sub = m[(m["learner"] == CHAIN) & (m["period"] == pname)]
        if sub.empty:
            continue
        lines.append(r"\multicolumn{13}{l}{\textit{" + plab + r"}}\\")
        val = {(v, int(r.h), c): float(getattr(r, c)) for v, _ in steps
               for r in sub[sub["variant"] == v].itertuples() for c, _ in ccols}
        for v, lab in steps:
            cells = [fmt(val[(v, h, c)], 2) for c, _ in ccols for h in (1, 2, 3)]
            lines.append(r"\quad " + lab + " & " + " & ".join(cells) + r"\\")
            rec.update({f"chain_{pname}_{v}_h{h}_{c}": round(val[(v, h, c)], 4) for c, _ in ccols for h in (1, 2, 3)})
        share = [100.0 * (val[("raw", h, "crps")] - val[("cqr", h, "crps")])
                 / (val[("raw", h, "crps")] - val[("cqr_aci", h, "crps")]) for h in (1, 2, 3)]
        lines.append(r"\quad share of the offsets (\%) & " + " & ".join(fmt(x, 0) for x in share)
                     + r" & \multicolumn{9}{c}{}\\")
        rec.update({f"chain_{pname}_offset_share_h{h}": round(x, 2) for h, x in zip((1, 2, 3), share)})
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out_dir / "tableS3_levels.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    numbers["tableS3"] = rec


def table_s4(main_dir, out_dir, numbers):
    """Supplementary: where the loss of VentBox-CQR under IFS forecasts goes (diag_vpath.py, exp_vcal.py)."""
    fd, fv, fe = main_dir / "diag_vpath.csv", main_dir / "exp_vcal.csv", main_dir / "diag_vpath_verr.json"
    if not (fd.exists() and fv.exists() and fe.exists()):
        print("no diagnostic results yet:", main_dir)
        return
    d = pd.read_csv(fd).set_index(["version", "h"])["crps"]
    v = pd.read_csv(fv).set_index(["version", "h"])
    e = {r["h"]: r for r in json.loads(fe.read_text())}
    n = int(pd.read_csv(fd)["n"].iloc[0])
    rows = (("VentBox-CQR, ERA5", lambda h: d[("vbox_pp", h)]),
            ("VentBox-CQR, diagnostic", lambda h: d[("vbox_hybrid", h)]),
            ("VentBox-CQR, IFS", lambda h: d[("vbox_nwp", h)]),
            ("VentBox-CQR, IFS, regression-calibrated $V$", lambda h: v.loc[("vbox_vcal", h), "crps"]),
            ("LightGBM-log, ERA5", lambda h: d[("log_pp", h)]),
            ("LightGBM-log, IFS", lambda h: d[("log_nwp", h)]))
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Mean CRPS in \ugm\ on the " + str(n) + r" test days with IFS forecasts. ERA5: ERA5 "
             r"meteorology of the target day in the predictors and in the inverse transform. Diagnostic, not a "
             r"forecast: IFS forecasts in the predictors, ERA5 ventilation $V$ and humidity factor $G$ in the inverse "
             r"transform. IFS: IFS forecasts throughout. Regression-calibrated $V$, specified before it was run: IFS "
             r"forecasts with $\ln V$ of each forecast replaced by $a + b \ln V$, fitted by least squares against ERA5 "
             r"on the forecasts of the same lead whose target days fell within the 365 days before $D-5$, ERA5 being "
             r"available after about five days, provided that at least 60 such forecasts existed. The "
             r"share is the part of the rise in CRPS of VentBox-CQR from ERA5 to IFS that the diagnostic removes. "
             r"Last rows: mean and standard deviation of the difference between the forecast and the ERA5 log "
             r"ventilation of the target day.}",
             r"\label{tab:s4}", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lrrr}", r"\toprule", r" & 1 d & 2 d & 3 d\\", r"\midrule"]
    rec = {}
    for label, get in rows:
        vals = [float(get(h)) for h in (1, 2, 3)]
        lines.append(label + " & " + " & ".join(fmt(x, 2) for x in vals) + r"\\")
        rec[label] = vals
    share = [100.0 * (d[("vbox_nwp", h)] - d[("vbox_hybrid", h)]) / (d[("vbox_nwp", h)] - d[("vbox_pp", h)])
             for h in (1, 2, 3)]
    lines += [r"\addlinespace", r"Share through $V$ and $G$ (\%) & " + " & ".join(fmt(x, 0) for x in share) + r"\\",
              r"Bias of forecast $\ln V$ & " + " & ".join(fmt(e[h]["bias_lnV"], 2) for h in (1, 2, 3)) + r"\\",
              r"Standard deviation of its error & " + " & ".join(fmt(e[h]["sd_lnV"], 2) for h in (1, 2, 3)) + r"\\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    rec["share_pct"] = [float(x) for x in share]
    (out_dir / "tableS4_vpath.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    numbers["tableS4"] = rec


def fmt_p(pv):
    """p-value as printed in the tables: three decimals, '<0.001' below."""
    return r"$<$0.001" if pv < 0.001 else fmt(pv, 3)


def table_s5(ep_dir, out_dir, numbers):
    """Supplementary: joint forecasts of the three lead days, Gaussian copula against independence."""
    learners = (("log", "LightGBM-log"), ("vbox", "VentBox-CQR"), ("qrf", "QRF"))
    if not all((ep_dir / f"tests_{k}_cqr_aci.csv").exists() for k, _ in learners):
        print("no episode results yet:", ep_dir)
        return
    tl = pd.read_csv(ep_dir / "tests_log_cqr_aci.csv")
    alt = -100 * tl[(tl["season"] == "all") & tl["copula"].isin(["gauss_s", "emp"])]["rel_vs"]
    alt_txt = fmt(alt.min(), 0) + " to " + fmt(alt.max(), 0)
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Joint forecasts of the three target days of each issue day, 2024 to 2026, calibrated "
             r"forecasts with CQR and ACI. The Gaussian copula takes the correlation of the normal scores of the "
             r"forecasts of the earlier years; independence is its special case with zero correlation. ES and VS, "
             r"energy and variogram score of order one half, change of the copula against independence in per cent "
             r"with the $p$-value of the Diebold--Mariano test on daily differences; $P_3$, mean forecast probability "
             r"that all three days exceed 250\,\ugm, against its observed frequency; BS$_3$, change of the Brier "
             r"score of this event. Two copulas evaluated alongside, the Gaussian copula with separate "
             r"correlations for October to February and March to September and the empirical copula of the "
             r"observed three-day sequences of earlier years within 15 days of the day of year, lowered the "
             r"variogram score of LightGBM-log by " + alt_txt + r"\% as well.}",
             r"\label{tab:s5}", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{llrrrrrrrrrr}", r"\toprule",
             r" & & & \multicolumn{2}{c}{ES} & \multicolumn{2}{c}{VS} & \multicolumn{3}{c}{$P_3$ (\%)} "
             r"& \multicolumn{2}{c}{BS$_3$}\\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}\cmidrule(lr){11-12}",
             r"Learner & Met. & $n$ & \% & $p$ & \% & $p$ & indep. & copula & obs. & \% & $p$\\", r"\midrule"]
    rec = {}
    for key, name in learners:
        t = pd.read_csv(ep_dir / f"tests_{key}_cqr_aci.csv")
        m = pd.read_csv(ep_dir / f"metrics_{key}_cqr_aci.csv")
        for mode, mlab in (("pp", "ERA5"), ("nwp", "IFS")):
            r = t[(t["mode"] == mode) & (t["season"] == "all") & (t["copula"] == "gauss")].iloc[0]
            mm = m[(m["mode"] == mode) & (m["season"] == "all")].set_index("copula")
            vals = {"n": int(r["n"]), "es": 100 * r["rel_es"], "p_es": r["p_es"], "vs": 100 * r["rel_vs"],
                    "p_vs": r["p_vs"], "p_ind": 100 * mm.loc["ind", "p_all3_250"],
                    "p_cop": 100 * mm.loc["gauss", "p_all3_250"], "obs": 100 * mm.loc["ind", "o_all3_250"],
                    "bs": -100 * r["bss_vs_ind_all3_250"], "p_bs": r["p_bs_all3_250"]}
            rec[f"{key}_{mode}"] = {k: float(v) for k, v in vals.items()}
            lines.append(" & ".join([name if mode == "pp" else "", mlab, str(vals["n"]), fmt(vals["es"], 1),
                                     fmt_p(vals["p_es"]), fmt(vals["vs"], 1), fmt_p(vals["p_vs"]),
                                     fmt(vals["p_ind"], 2), fmt(vals["p_cop"], 2), fmt(vals["obs"], 2),
                                     fmt(vals["bs"], 1), fmt_p(vals["p_bs"])]) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out_dir / "tableS5_episodes.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    numbers["tableS5"] = rec


def table_s6(val_dir, test_dir, out_dir, numbers):
    """Supplementary: footprint screening on the validation years and the test of the selected variant."""
    fv, ft = val_dir / "tests.csv", test_dir / "tests.csv"
    if not (fv.exists() and ft.exists()):
        print("no footprint results yet:", val_dir, test_dir)
        return
    v, t = pd.read_csv(fv), pd.read_csv(ft)
    sel = json.loads((val_dir / "selected.json").read_text())["variant"]
    names = {"log_fp": "MODIS fires", "log_fpv": "VIIRS fires", "log_fps": "MODIS fires and path areas"}
    rows = [("Validation 2021--2023, ERA5", v, var, "pp", names[var] + (", selected" if var == sel else ""))
            for var in ("log_fp", "log_fpv", "log_fps")]
    rows += [("Test 2024--2026, " + names[sel], t, sel, mode, lab) for mode, lab in (("pp", "ERA5"), ("nwp", "IFS"))]
    lines = [r"\begin{table}[!htb]", r"\centering",
             r"\caption{Back-trajectory footprints added to LightGBM-log, CQR and ACI, target days of October to "
             r"February: change of the CRPS against LightGBM-log on the same days in per cent and the $p$-value of the "
             r"Diebold--Mariano test. The variant for the test was fixed on the validation years by the rule of "
             r"section~S1 before the test was run.}",
             r"\label{tab:s6}", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r" & & \multicolumn{2}{c}{1 d} & \multicolumn{2}{c}{2 d} & \multicolumn{2}{c}{3 d}\\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
             r" & $n$ & \% & $p$ & \% & $p$ & \% & $p$\\", r"\midrule"]
    rec, block = {}, None
    bs = []
    for head, df, var, mode, lab in rows:
        if head != block:
            lines.append(r"\multicolumn{8}{l}{\textit{" + head + r"}}\\")
            block = head
        sub = df[(df["variant"] == var) & (df["mode"] == mode) & (df["calibration"] == "cqr_aci")
                 & (df["season"] == "winter")].set_index("h")
        cells = []
        for h in (1, 2, 3):
            cells += [fmt(100 * sub.loc[h, "rel_change"], 1), fmt_p(sub.loc[h, "dm_p"])]
            bs += [float(sub.loc[h, "dm_bs_250_p"])]
        n = int(sub["n"].iloc[0])
        lines.append(lab + " & " + str(n) + " & " + " & ".join(cells) + r"\\")
        rec[f"{head}|{lab}"] = {int(h): {"rel": float(sub.loc[h, "rel_change"]), "p": float(sub.loc[h, "dm_p"]),
                                         "p_bs250": float(sub.loc[h, "dm_bs_250_p"])} for h in (1, 2, 3)}
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out_dir / "tableS6_footprint.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rec["min_p_bs250"] = min(bs)
    numbers["tableS6"] = rec


def main(main_dir=None, abl_dir=None, out_dir=None):
    main_dir = Path(main_dir) if main_dir else RESULTS / "main"
    abl_dir = Path(abl_dir) if abl_dir else RESULTS / "ablation"
    out_dir = Path(out_dir) if out_dir else ROOT / "manuscript" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    numbers = {}
    table1(main_dir, out_dir, numbers)
    table_s1(main_dir, out_dir, numbers)
    table_s2(RESULTS / "tune", out_dir, numbers)
    table_s3(main_dir, out_dir, numbers)
    table_s4(main_dir, out_dir, numbers)
    table_s5(RESULTS / "episodes", out_dir, numbers)
    table_s6(RESULTS / "footprint_val", RESULTS / "footprint_test", out_dir, numbers)
    if (main_dir / "external_windows.csv").exists():
        table2(main_dir, out_dir, numbers)
    table3(abl_dir, out_dir, numbers)
    (out_dir / "table_numbers.json").write_text(json.dumps(numbers, indent=1), encoding="utf-8")
    print("tables written to", out_dir)


if __name__ == "__main__":
    main(*sys.argv[1:])
