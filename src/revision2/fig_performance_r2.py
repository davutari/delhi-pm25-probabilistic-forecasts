"""Figure 7 with the warning levels labelled along the curves.

Same data and drawing as fig_revision.fig_performance (results/revision/hw/tradeoff.csv and warn_scores.csv); new are the
larger dots at the labelled levels and their numbers. Writes manuscript/figures/fig6_performance_r2.png.

Usage: python -I -X utf8 src/revision2/fig_performance_r2.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "revision")]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from fig_revision import LEAD_COL, perf_background  # noqa: E402
from figstyle import BASE, GREY, MID, PAGE_W, SMALL, apply_style, panel_letter  # noqa: E402

HW = ROOT / "results" / "revision" / "hw"
OUT = ROOT / "manuscript" / "figures" / "fig6_performance_r2.png"
# level -> offset of its number in points (dx, dy, ha), by threshold and lead
LAB = {(120, 1): {0.1: (0, 4, "center"), 0.2: (-1, 4, "center"), 0.5: (4, 1, "left"), 0.7: (4, 1, "left")},
       (120, 2): {0.1: (0, 4, "center"), 0.8: (2, 4, "left")},
       (120, 3): {0.1: (-1, -9, "center"), 0.2: (0, -9.5, "center"), 0.5: (2.5, 3, "left"), 0.7: (-4, -3, "right"), 0.8: (-4, -1, "right")},
       (250, 1): {0.1: (4, 2, "left"), 0.2: (1, -9, "left"), 0.5: (4, 2, "left"), 0.7: (4, -5, "left")},
       (250, 2): {0.1: (-4, -3, "right"), 0.2: (-4, -4, "right"), 0.5: (-4, -1, "right")},
       (250, 3): {0.1: (4, 3, "left"), 0.2: (-4, 0, "right"), 0.5: (9, 0, "left")}}


def main():
    apply_style()
    to = pd.read_csv(HW / "tradeoff.csv")
    ws = pd.read_csv(HW / "warn_scores.csv")
    ws = ws[(ws["mode"] == "nwp") & (ws["period"] == "all")]
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, 3.4), gridspec_kw={"wspace": 0.30, "width_ratios": [1, 1]})
    halo = [pe.withStroke(linewidth=1.6, foreground="white")]
    for k, c in enumerate((120, 250)):
        ax = axes[k]
        perf_background(ax, (0.5, 1.0, 0.5, 1.0) if c == 120 else (0.0, 1.0, 0.0, 1.0))
        for h in (1, 2, 3):
            t = to[(to["h"] == h) & (to["threshold"] == c) & (to["hits"] > 0)].sort_values("level")
            ax.plot(1 - t["far"], t["pod"], color=LEAD_COL[h], lw=0.8, marker=".", ms=2.5, zorder=2, clip_on=False)
            for lev, (dx, dy, ha) in LAB[(c, h)].items():
                r = t[(t["level"] - lev).abs() < 1e-9].iloc[0]
                ax.plot(1 - r["far"], r["pod"], marker="o", ms=3.2, color=LEAD_COL[h], ls="", zorder=3)
                ax.annotate(f"{lev:.1f}", (1 - r["far"], r["pod"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center" if dy in (-1, 0, 1) else "baseline",
                            fontsize=SMALL, color=LEAD_COL[h], path_effects=halo, zorder=6)
            w = ws[(ws["h"] == h) & (ws["threshold"] == c)].set_index("warning")
            ch, ch_t = w.loc["chain"], t[t["chosen"]].iloc[0]
            assert int(ch_t["hits"]) == int(ch["hits"]) and int(ch_t["false_alarms"]) == int(ch["false_alarms"])
            print(f"c = {c}, lead {h}: p* = {ch_t['level']:.2f}")
            sr, lo_sr, hi_sr = 1 - ch["far"], 1 - ch["far_hi"], 1 - ch["far_lo"]
            ax.errorbar(sr, ch["pod"], xerr=[[sr - lo_sr], [hi_sr - sr]], yerr=[[ch["pod"] - ch["pod_lo"]], [ch["pod_hi"] - ch["pod"]]],
                        fmt="o", ms=6, color=LEAD_COL[h], mec="white", mew=0.6, elinewidth=0.8, zorder=4)
            p = w.loc["persistence"]
            ax.plot(1 - p["far"], p["pod"], marker="s", ms=5.5, mfc="white", mec=LEAD_COL[h], mew=1.2, ls="", zorder=5)
        cl = ws[(ws["h"] == 1) & (ws["threshold"] == c)].set_index("warning").loc["climatology"]
        ax.plot(1 - cl["far"], cl["pod"], marker="^", ms=6, mfc="white", mec="black", mew=1.0, ls="", zorder=5)
        ax.set_title(f"PM$_{{2.5}}$ > {c} µg m$^{{-3}}$, {int(cl['events'])} days", fontsize=BASE, pad=14)
        panel_letter(ax, "ab"[k], dx=-0.18, dy=1.075)
    handles = [Line2D([], [], color=LEAD_COL[h], lw=0.8, marker="o", ms=5, label=f"Chain, {h}-day lead") for h in (1, 2, 3)]
    handles += [Line2D([], [], color=GREY, marker="s", mfc="white", ls="", ms=5, label="Persistence"),
                Line2D([], [], color="black", marker="^", mfc="white", ls="", ms=5, label="Climatology"),
                Line2D([], [], color="#B0B7BF", lw=0.5, label="CSI isoline"),
                Line2D([], [], color="#B0B7BF", lw=0.5, ls="--", label="Frequency bias 0.5, 1, 2")]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=MID, bbox_to_anchor=(0.5, 0.02), handlelength=1.6, columnspacing=1.0)
    fig.savefig(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
