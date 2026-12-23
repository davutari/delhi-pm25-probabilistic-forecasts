"""Delayed station feed, step 7: supplementary table S11 (delay of the station feed) and the descriptive numbers of its paragraph.

Reads only stored results: numbers.json (step 5), aware_numbers.json (step 6), cal_log_latency.parquet,
dayD_inputs.parquet and the boosters of the chain. No fit, no selection.
Writes manuscript/tables/tableS11_feed_r2.tex and results/revision2/latency/text_numbers.json:
  last6h_ratio   mean of the last six available hours over that of the complete day, median over the issue days
  gain_share     share of each input in the total split gain of the 38 models of a year, one day ahead, mean of 2024-2026
  median_bias    calibrated median minus observation, October to February
  previous       warnings of the previous issue of the chain (lead h+1, its own level p*) for the same target days

Usage: python -I -X utf8 src/revision2/rev25_table.py
"""
import gzip
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rev25_lib import HW, LEADS, OUT, ROOT, load_dayd, low_priority, write_json  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import exceed_prob  # noqa: E402
from exp_main import TAUS  # noqa: E402
from resample import month_ci  # noqa: E402
from warn_scores import csi  # noqa: E402

TEX = ROOT / "manuscript" / "tables" / "tableS11_feed_r2.tex"
WINTER = [10, 11, 12, 1, 2]
ROWS = [("L3", "ends 3\\,h early", "unchanged"), ("R3", "", "retrained"),
        ("L6", "ends 6\\,h early", "unchanged"), ("R6", "", "retrained"),
        ("MISS", "none", "unchanged"), ("PREV", "none", "previous issue")]


def num(x, nd):
    s = f"{x:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return "$-$" + s[1:] if s.startswith("-") else s


def cell(x, lo, hi, nd):
    return f"{num(x, nd)} [{num(lo, nd)}, {num(hi, nd)}]"


def pval(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def previous(cal, levels):
    """CSI of the previous issue minus that of the chain, target day by target day."""
    q = [f"q{k}" for k in range(len(TAUS))]
    taus, out = np.asarray(TAUS, dtype=float), {}
    for h in (1, 2):
        a = cal[(cal["variant"] == "L0") & (cal["h"] == h)].set_index("target").sort_index()
        b = cal[(cal["variant"] == "L0") & (cal["h"] == h + 1)].set_index("target").reindex(a.index)
        assert b["y"].notna().all() and np.array_equal(a["y"].to_numpy(), b["y"].to_numpy())
        tg = pd.Series(a.index)
        out[str(h)] = {}
        for c in (120, 250):
            o = a["y"].to_numpy() > c
            wa = exceed_prob(a[q].to_numpy(), taus, c) >= float(levels[f"log_h{h}"][str(c)])
            wb = exceed_prob(b[q].to_numpy(), taus, c) >= float(levels[f"log_h{h + 1}"][str(c)])
            lo, hi = month_ci(lambda i: csi(o[i], wb[i]) - csi(o[i], wa[i]), tg)
            out[str(h)][str(c)] = {"csi": float(csi(o, wb)), "d_csi": float(csi(o, wb) - csi(o, wa)), "d_csi_lo": lo, "d_csi_hi": hi}
    return out


def gain_share(h=1, years=(2024, 2025, 2026)):
    per_year = []
    for Y in years:
        store = pickle.loads(gzip.decompress((OUT / "models" / f"boosters_log_h{h}_Y{Y}.pkl.gz").read_bytes()))
        tot = 0
        for _, _, m in store:
            b = lgb.Booster(model_str=m)
            tot = tot + pd.Series(b.feature_importance("gain"), index=b.feature_name())
        per_year.append(tot / tot.sum())
    return pd.concat(per_year, axis=1).mean(axis=1).sort_values(ascending=False)


def main():
    print("priority:", low_priority(), flush=True)
    aw = json.loads((OUT / "aware_numbers.json").read_text(encoding="utf-8"))["by_lead"]
    st = json.loads((OUT / "numbers.json").read_text(encoding="utf-8"))["by_lead"]
    levels = json.loads((HW / "warning_levels.json").read_text())
    cal = pd.read_parquet(OUT / "cal_log_latency.parquet")
    prev = previous(cal, levels)
    # the two score stages must agree on the unchanged models
    for h in map(str, LEADS):
        for v in ("L3", "L6", "MISS"):
            a, s = aw[h]["against_chain"][v], st[h]["variants"][v]
            assert abs(a["change_pct"] - s["dcrps_pct"]) < 1e-9 and abs(a["lo"] - s["dcrps_lo"]) < 1e-9 and abs(a["dm_p"] - s["dm_p"]) < 1e-12
            for c in ("120", "250"):
                assert abs(aw[h]["warnings"][c][v]["d_csi"] - s["warnings"][c]["d_csi"]) < 1e-12
    lines = []
    for h in map(str, LEADS):
        first = True
        for v, rec, mod in ROWS:
            if v == "PREV":
                if h == "3":
                    continue
                r, w = aw[h]["previous_issue_against_chain"], prev[h]
            else:
                r, w = aw[h]["against_chain"][v], {c: aw[h]["warnings"][c][v] for c in ("120", "250")}
            lines.append(" & ".join([h if first else "", rec, mod, cell(r["change_pct"], r["lo"], r["hi"], 1), pval(r["dm_p"])]
                                    + [cell(w[c]["d_csi"], w[c]["d_csi_lo"], w[c]["d_csi_hi"], 2) for c in ("120", "250")]) + r"\\")
            first = False
        if h != "3":
            lines.append(r"\addlinespace")
    cap = (r"Delay of the station feed. Change of the mean CRPS, in percent, and of the critical success indices of the warnings above 120 and "
           r"250\,\ugm\ against the chain, whose station record of the issue day $D$ is complete, on the 919 test days with IFS forecasts; brackets, "
           r"95\% intervals from 2000 resamples of calendar months; $p$, Diebold--Mariano test of the CRPS. The record of day $D$ ends 3 or 6\,h "
           r"before the issue or is missing. Unchanged, the models of the chain, trained on complete days; retrained, models trained on "
           r"days cut at the same hour; previous issue, the forecast of the same target day issued by the chain on $D-1$ at one lead more, which "
           r"needs no value of day $D$.")
    TEX.write_text("\n".join([
        "% Written by src/revision2/rev25_table.py from results/revision2/latency/aware_numbers.json.",
        r"\begin{table}[t]", r"\renewcommand{\thetable}{S11}\renewcommand{\theHtable}{S11}", r"\centering", rf"\caption{{{cap}}}", r"\label{tab:s11}",
        r"\addtocounter{table}{-1}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lllrrrr}", r"\toprule",
        r"Lead & Record of day $D$ & Models & $\Delta$CRPS (\%) & $p$ & $\Delta$CSI$_{120}$ & $\Delta$CSI$_{250}$\\", r"\midrule",
        *lines, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]), encoding="utf-8")
    dayd = load_dayd()
    issue = pd.DatetimeIndex(cal[(cal["variant"] == "L0") & (cal["h"] == 1)]["issue"]).sort_values()
    w = issue.month.isin(WINTER)
    t = {"previous": prev, "last6h_ratio": {}, "city_mean_ratio": {}, "median_bias": {}}
    for v in ("L3", "L6"):
        for name, col in (("last6h_ratio", "pm25_last6h_l0"), ("city_mean_ratio", "pm25_l0")):
            r = (dayd[v].reindex(issue)[col] / dayd["L0"].reindex(issue)[col]).to_numpy(dtype=float)
            t[name][v] = {"Oct-Feb": float(np.nanmedian(r[w])), "Mar-Sep": float(np.nanmedian(r[~w])), "n": int(np.isfinite(r).sum())}
    both = pd.concat([cal, pd.read_parquet(OUT / "cal_log_aware.parquet")], ignore_index=True)
    for h in LEADS:
        for v in ("L0", "L3", "R3", "L6", "R6", "MISS"):
            b = both[(both["variant"] == v) & (both["h"] == h)]
            m = b["target"].dt.month.isin(WINTER)
            t["median_bias"][f"h{h}_{v}"] = float((b["q9"] - b["y"])[m].mean())
    g = gain_share()
    t["gain_share_h1"] = {k: float(x) for k, x in g.head(12).items()}
    write_json(OUT / "text_numbers.json", t)
    print(TEX.read_text(encoding="utf-8"))
    print(json.dumps(t, indent=1))


if __name__ == "__main__":
    main()
