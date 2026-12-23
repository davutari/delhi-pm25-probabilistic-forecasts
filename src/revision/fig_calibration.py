"""Calibration of the chain by season and in the warning season, forecast meteorology.

For a results directory laid out like results/main (calibrated tables of LightGBM-log, mode nwp, 15 March 2024 to
30 September 2026):
  (a) coverage of the central 80 % and 90 % intervals by season and lead;
  (b, c) reliability of P(C > 120) and P(C > 250 ug m-3) on target days of October to February at leads 1 and 3:
      observed frequency against mean forecast probability in eight bins,
      drawn for bins with at least five forecasts; lower panels give the number of forecasts per bin.
All intervals are 95 % calendar-month cluster bootstrap intervals (resample.py). Numbers drawn, with mean interval
widths, go to <dir>/calibration_stats.json; the figure to <out_dir>/fig_calibration.png.

Usage: python -I src/revision/fig_calibration.py <results dir> [out_dir, default manuscript/figures]
"""
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "revision"))

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analyze_main import END, NWP_START, exceed_prob, in_period  # noqa: E402
from common import ROOT  # noqa: E402
from figstyle import BASE, C, GREY, MID, PAGE_W, SMALL, apply_style, panel_letter  # noqa: E402
from resample import month_bootstrap  # noqa: E402

import pandas as pd  # noqa: E402

SEASONS = (("Oct\u2013Nov", (10, 11)), ("Dec\u2013Feb", (12, 1, 2)), ("Mar\u2013May", (3, 4, 5)),
           ("Jun\u2013Sep", (6, 7, 8, 9)))
EDGES = np.array([0, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0001])
MIN_BIN = 5
LEAD_COL = {1: C["vbox"], 2: GREY, 3: C["log"]}


def load(main_dir, h):
    cal = pd.read_parquet(main_dir / f"cal_log_h{h}_nwp_cqr_aci.parquet")
    return cal[in_period(cal["target"], NWP_START, END, None)].sort_values("issue").reset_index(drop=True)


def main(main_dir, out_dir=None):
    main_dir = Path(main_dir)
    out_dir = Path(out_dir) if out_dir else ROOT / "manuscript" / "figures"
    taus = np.round(np.array(json.loads((main_dir / "meta.json").read_text())["taus"]), 3)
    i05, i10, i90, i95 = 0, list(taus).index(0.1), list(taus).index(0.9), len(taus) - 1
    stats = {"coverage": [], "reliability": []}
    apply_style()
    fig = plt.figure(figsize=(PAGE_W, 3.1))
    gs = fig.add_gridspec(2, 3, height_ratios=[3, 1], width_ratios=[1.25, 1, 1], wspace=0.42, hspace=0.12)
    ax = fig.add_subplot(gs[:, 0])
    # ------------------------------------------------------------------ (a) coverage by season and lead
    for h in (1, 2, 3):
        cal = load(main_dir, h)
        y = cal["y"].to_numpy()
        q = cal[[f"q{k}" for k in range(len(taus))]].to_numpy()
        months = cal["target"].dt.month.to_numpy()
        for j, (sname, mm) in enumerate(SEASONS):
            s = np.isin(months, mm)
            ys, qs, tg = y[s], q[s], cal["target"][s]
            for lev, lo, hi, mk in ((80, i10, i90, "o"), (90, i05, i95, "s")):
                inside = (ys >= qs[:, lo]) & (ys <= qs[:, hi])
                cov = inside.mean()
                rep = month_bootstrap(lambda i: inside[i].mean(), tg)
                ci = np.percentile(rep, [2.5, 97.5])
                x = j + (h - 2) * 0.22 + (0.07 if lev == 90 else -0.07)
                ax.errorbar(x, cov, yerr=[[cov - ci[0]], [ci[1] - cov]], fmt=mk, ms=3.6, lw=0.9, capsize=0,
                            color=LEAD_COL[h], mfc=LEAD_COL[h] if lev == 80 else "white")
                stats["coverage"].append({"h": h, "season": sname, "level": lev, "n": int(s.sum()),
                                          "coverage": round(float(cov), 4), "lo": round(float(ci[0]), 4),
                                          "hi": round(float(ci[1]), 4),
                                          "mean_width": round(float(np.mean(qs[:, hi] - qs[:, lo])), 2)})
    for lev in (0.8, 0.9):
        ax.axhline(lev, color=GREY, lw=0.7, ls=":", zorder=0)
    ax.set_xticks(range(len(SEASONS)))
    ax.set_xticklabels([s.replace("\u2013", "\u2013\n") for s, _ in SEASONS], fontsize=SMALL)
    ax.set_xlim(-0.55, len(SEASONS) - 0.45)
    ax.set_ylim(0.55, 1.0)
    ax.set_ylabel("Coverage of the central interval")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=LEAD_COL[h], marker="o", ls="", ms=3.6, label=f"{h}-day lead") for h in (1, 2, 3)]
    handles += [Line2D([], [], color="black", marker="o", ls="", ms=3.6, label="80% interval"),
                Line2D([], [], color="black", marker="s", ls="", ms=3.6, mfc="white", label="90% interval")]
    ax.legend(handles=handles, loc="lower left", fontsize=SMALL, ncol=2, handletextpad=0.2, columnspacing=0.6)
    panel_letter(ax, "a", dx=-0.2, dy=1.02)
    # ------------------------------------------------------------------ (b, c) winter reliability
    centres, widths = (EDGES[:-1] + np.minimum(EDGES[1:], 1)) / 2, np.diff(np.minimum(EDGES, 1))
    for k, c in enumerate((120, 250)):
        ra, hx = fig.add_subplot(gs[0, k + 1]), fig.add_subplot(gs[1, k + 1])
        ra.plot([0, 1], [0, 1], color=GREY, lw=0.7, ls=":")
        for j, h in enumerate((1, 3)):
            cal = load(main_dir, h)
            cal = cal[cal["target"].dt.month.isin((10, 11, 12, 1, 2))].reset_index(drop=True)
            q = cal[[f"q{i}" for i in range(len(taus))]].to_numpy()
            o = (cal["y"].to_numpy() > c).astype(float)
            p = exceed_prob(q, taus, c)
            b = np.clip(np.digitize(p, EDGES) - 1, 0, len(EDGES) - 2)
            for e in range(len(EDGES) - 1):
                s = b == e
                if s.sum() < MIN_BIN:
                    continue
                ob = o[s].mean()
                rep = month_bootstrap(lambda i, s=s: o[i][s[i]].mean() if s[i].any() else np.nan, cal["target"])
                rep = rep[np.isfinite(rep)]
                ci = np.percentile(rep, [2.5, 97.5])
                ra.errorbar(p[s].mean(), ob, yerr=[[ob - ci[0]], [ci[1] - ob]], fmt="o", ms=3.6,
                            lw=0.9, color=LEAD_COL[h], label=f"{h}-day lead" if e == np.min(b) else None)
                stats["reliability"].append({"threshold": c, "h": h, "bin": e, "n": int(s.sum()),
                                             "mean_p": round(float(p[s].mean()), 4), "freq": round(float(ob), 4),
                                             "lo": round(float(ci[0]), 4), "hi": round(float(ci[1]), 4)})
            cnt = np.bincount(b, minlength=len(EDGES) - 1).astype(float)
            hx.bar(centres + (j - 0.5) * 0.42 * widths, np.where(cnt > 0, cnt, np.nan), width=0.42 * widths,
                   color=LEAD_COL[h], lw=0, alpha=0.85)
            stats["reliability"].append({"threshold": c, "h": h, "events": int(o.sum()), "n": int(len(o)),
                                         "mean_p_all": round(float(p.mean()), 4), "freq_all": round(float(o.mean()), 4)})
        ra.set_xlim(-0.02, 1.02)
        ra.set_ylim(-0.02, 1.02)
        ra.set_ylabel("Observed frequency")
        ra.tick_params(labelbottom=False)
        ra.set_title(f"P(PM$_{{2.5}}$ > {c}), Oct\u2013Feb", fontsize=MID)
        # leads coloured as in panel (a), whose legend serves all panels
        panel_letter(ra, "bc"[k], dx=-0.30, dy=1.08)
        hx.set_xlim(-0.02, 1.02)
        hx.set_yscale("log")
        hx.set_ylim(0.7, 1000)
        hx.set_yticks([1, 10, 100])
        hx.set_yticklabels(["1", "10", "100"])
        hx.set_ylabel("Forecasts", fontsize=SMALL)
        hx.set_xlabel("Forecast probability")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_calibration.png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    (main_dir / "calibration_stats.json").write_text(json.dumps(stats, indent=1))
    cov = pd.DataFrame(stats["coverage"])
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(cov.to_string(index=False))
        print(pd.DataFrame([r for r in stats["reliability"] if "freq_all" in r]).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
