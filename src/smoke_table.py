"""Supplement table of the validation screen of hybrid candidates (supplementary section S2) and, when it
exists, the single test of the winner. Writes manuscript/tables/tableS7_screen.tex.
Usage: python -I src/smoke_table.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from smoke_lib import OUT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "c1": ("Online quantile combination", {"a": "equal average of LightGBM-log and QRF",
                                           "b": "exponential weights over five learners",
                                           "c": "the same, two ventilation regimes"}),
    "c2": ("Quantile regression averaging", {"a": "linear", "b": "ventilation interactions, L1 penalty"}),
    "c3": ("Conformal control in place of ACI", {"a": "saturated integrator", "b": "linear scorecaster",
                                                 "c": "kernel scorecaster"}),
    "c4": ("Conditional extremes above the 0.9 quantile", {"a": "upper quantiles replaced",
                                                           "b": "upper quantiles averaged"}),
    "c5": ("Analog ensemble pooled with LightGBM-log", {"a": "weight 0.25", "b": "weight gated by distance"}),
    "c6": ("Generalized Pareto upper tail", {"a": ""}),
    "c7": ("Pinball loss weighted by ventilation change", {"a": "power 0.5", "b": "power 1"}),
    "c8": ("Distributed-lag memory predictor", {"": ""}),
    "c9": ("Hourly box-model predictor", {"": ""}),
    "c10": ("Log-ratio balances of co-pollutants", {"": ""}),
    "c11": ("Ammonium nitrate equilibrium predictors", {"": ""}),
    "c12": ("Critical-slowing-down indicators", {"": ""}),
    "c13": ("Emission-scaled augmentation of high days", {"": ""}),
    "c14": ("Sparse dynamical reference (SINDy)", {"": ""}),
    "c15": ("Distribution regression over 24 thresholds", {"a": ""}),
    "c16": ("Chain of conditional exceedances", {"a": ""}),
    "c17": ("Location and scale, Student $t$", {"a": ""}),
    "c18": ("Engression network on LightGBM median", {"a": ""}),
}
ORDER = [f"c{i}" for i in range(1, 19)]


def pct(x):
    s = f"{100 * x:+.1f}"
    if s in ("+0.0", "-0.0"):
        return "0.0"
    return s.replace("-", "$-$") if s.startswith("-") else s


def main():
    s = pd.read_csv(OUT / "summary.csv", dtype={"arm": str}).fillna({"arm": ""})
    s = s[s["cand"].isin(ORDER)]
    lines = []
    groups = (("Post-processing of the stored forecasts, against LightGBM-log", ORDER[:6]),
              ("Refits of LightGBM-log with seed 0, against the same refit", ORDER[6:14]),
              ("New learners with seed 0, against the same refit", ORDER[14:]))
    n_arms = 0
    for title, cands in groups:
        if not s["cand"].isin(cands).any():
            continue
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{title}}}}}\\\\")
        for c in cands:
            name, arms = NAMES[c]
            sub = s[s["cand"] == c]
            if sub.empty:
                continue
            multi = len(arms) > 1
            if multi:
                lines.append(f"{name} & & & & & & \\\\")
            for arm, g in sub.groupby("arm", sort=True):
                g = g.set_index("h")
                n_arms += 1
                label = f"\\quad {arms.get(arm, arm)}" if multi else name
                yrs = "2022--23" if str(g["years"].iloc[0]).startswith("2022") else "2021--23"
                passed = "yes" if bool(g["pass"].iloc[0]) else "no"
                lines.append(f"{label} & {yrs} & {pct(g.loc[1, 'rel'])} & {pct(g.loc[2, 'rel'])} & "
                             f"{pct(g.loc[3, 'rel'])} & {pct(g['bs250_rel'].iloc[0])} & {passed}\\\\")
    checks = []
    p19 = OUT / "c19_check.csv"
    if p19.exists():
        r = pd.read_csv(p19).groupby("h")[["pin_leaf", "pin_base0"]].mean()
        rel = r["pin_leaf"] / r["pin_base0"] - 1
        checks.append(f"Station rows pooled with the city & 2021--23 & "
                      f"{pct(rel[1])} & {pct(rel[2])} & {pct(rel[3])} & & "
                      f"{'yes' if (rel[2] <= -0.02 and rel[3] <= -0.02) else 'no'}\\\\")
    p20 = OUT / "c20_check.csv"
    if p20.exists():
        r = pd.read_csv(p20).set_index("target")
        checks.append(f"Three-day mean forecast directly & 2021--23 & "
                      f"& & {pct(r.loc['m123', 'rel'])} & & "
                      f"{'yes' if (r['rel'] <= -0.02).all() else 'no'}\\\\")
    if checks:
        lines.append("\\multicolumn{7}{l}{\\textit{Mechanism checks}}\\\\")
        lines.extend(checks)
    test = OUT / "test_c1.csv"
    if test.exists():
        t = pd.read_csv(test)
        lines.append("\\multicolumn{7}{l}{\\textit{Test of the winner, 2024--2026, against LightGBM-log}}\\\\")
        for mode, lab in (("pp", "ERA5"), ("nwp", "IFS")):
            for season, slab in (("all", "all days"), ("winter", "October to February")):
                g = t[(t["mode"] == mode) & (t["season"] == season)].set_index("h")
                if g.empty:
                    continue
                cells = " & ".join(f"{pct(g.loc[h, 'rel_crps'])} ({g.loc[h, 'dm_p_crps']:.3f})" for h in (1, 2, 3))
                bs = g["bs250_c"].mean() / g["bs250_b"].mean() - 1
                lines.append(f"{lab}, {slab} & {int(g['n'].iloc[0])} & {cells} & {pct(bs)} & \\\\")
    body = "\n".join(lines)
    tex = (
        "\\begin{table}[!htb]\n\\centering\n"
        "\\caption{Hybrid and fusion candidates built on LightGBM-log. Screen: target days of 2021 to 2023 with ERA5, "
        "change of the mean CRPS at one, two and three days and of the mean Brier score of \\pmt\\ above 250\\,\\ugm\\ "
        f"over the three leads, in per cent; {n_arms} settings of 18 candidates and two mechanism checks, whose rows give "
        "the change of the median pinball loss and of the CRPS of the mean of the three days. A candidate passed if it "
        "lowered the CRPS by at least 2\\% at two and at three days, raised it by no more than 0.5\\% at one day and "
        "raised the Brier score by no more than 2\\%. Test: the winner on 2024 to 2026 against LightGBM-log, with the "
        "number of target days in the second column and the $p$-values of the Diebold--Mariano test in brackets. All "
        "rules were written down before the results they decided.}\n"
        "\\label{tab:s7}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
        "\\begin{tabular}{lrrrrrr}\n\\toprule\n"
        " & Years & 1 d & 2 d & 3 d & Brier 250 & Pass\\\\\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")
    out = ROOT / "manuscript" / "tables" / "tableS7_screen.tex"
    out.write_text(tex, encoding="utf-8")
    print(f"wrote {out} with {n_arms} settings")


if __name__ == "__main__":
    main()
