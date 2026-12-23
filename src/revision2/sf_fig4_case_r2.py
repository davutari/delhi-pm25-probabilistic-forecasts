"""Figure 5 of the letter, file fig4_case_r2.png, with the warning level drawn in panel (c).

A copy of fig_results.fig_case (called by src/revision/fig_revision.py on results/revision/hw), changed in three places
only: panel (c) carries the warning level of the chain for P(PM2.5 > 250) at the 3-day lead
(warning_levels.json, log_h3, 0.40) as a thin dashed horizontal line with a small label at the right edge; the legend
of panel (c) moves from the centre right to the upper right corner, where the curves stay below 0.35 and no severe
day is marked, because the line would otherwise run through its text; and the figure is written to
manuscript/figures/fig4_case_r2.png; manuscript/figures/fig4_case.png and fig_results.py are
left unchanged, and the figure statistics go to results/revision2/details/parts/fig4_case_r2.json instead of
results/revision/hw/figure_stats_rev.json.

Usage: python -I -X utf8 src/revision2/sf_fig4_case_r2.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sf_lib  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402

from analyze_main import crps_from_quantiles, exceed_prob  # noqa: E402
from common import ROOT, load_city  # noqa: E402
from figstyle import BASE, C, GREY, MID, NAMES, PAGE_W, SMALL, apply_style, panel_letter  # noqa: E402
from sf_lib import HW, pstar, write_part  # noqa: E402

FOCAL = "log"  # the chain
CF = dict(C, log=C["vbox"], vbox=C["log"])  # the focal hue goes to the chain
OUT_PNG = ROOT / "manuscript" / "figures" / "fig4_case_r2.png"


def load_cal(main_dir, name, h, mode, variant="cqr_aci"):
    f = main_dir / f"cal_{name}_h{h}_{mode}_{variant}.parquet"
    return pd.read_parquet(f) if f.exists() else None


def fig_case(main_dir, out_png, stats, mode="nwp", a="2024-10-01", b="2025-02-28"):
    taus = np.round(np.array(json.loads((main_dir / "meta.json").read_text())["taus"]), 3)
    i10, i50, i90 = (list(taus).index(t) for t in (0.1, 0.5, 0.9))
    obs = load_city()["pm25"]
    obs = obs[(obs.index >= a) & (obs.index <= b)]
    fig, axes = plt.subplots(3, 1, figsize=(PAGE_W, 4.6), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 0.6], "hspace": 0.25})
    ytop = float(obs.max())
    for k, h in enumerate((2, 3)):
        ax = axes[k]
        v = load_cal(main_dir, "vbox", h, mode)
        lg = load_cal(main_dir, "log", h, mode)
        if v is None or lg is None:
            continue
        v = v[(v["target"] >= a) & (v["target"] <= b)].sort_values("target")
        lg = lg[(lg["target"] >= a) & (lg["target"] <= b)].sort_values("target")
        ax.fill_between(lg["target"], lg[f"q{i10}"], lg[f"q{i90}"], color=CF["log"], alpha=0.22, lw=0,
                        label="LightGBM-log 80 % interval")
        ax.plot(lg["target"], lg[f"q{i50}"], color=CF["log"], lw=1.3, label="LightGBM-log median")
        ax.plot(v["target"], v[f"q{i50}"], color=CF["vbox"], lw=0.9, ls="--", label="VentBox-CQR median")
        ax.plot(obs.index, obs.to_numpy(), color="black", lw=0.9, label="Observed")
        ax.axhline(250, color=GREY, lw=0.6, ls=":")
        ax.text(1.003, 250, "250", transform=ax.get_yaxis_transform(), fontsize=SMALL, color="black", va="center",
                ha="left")
        ytop = max(ytop, float(lg[f"q{i90}"].max()))
        ax.set_ylabel(r"PM$_{2.5}$ (µg m$^{-3}$)")
        ax.set_title(f"{h}-day lead, IFS forecast meteorology", fontsize=BASE)
        ax.margins(x=0.01)
        panel_letter(ax, "ab"[k], dx=-0.075)
        if k == 0:
            sev_handle = plt.Line2D([], [], color="black", marker="|", ls="none", ms=6,
                                    label="Observed day > 250 (panel c)")
            h_, l_ = ax.get_legend_handles_labels()
            ax.legend(h_ + [sev_handle], l_ + [sev_handle.get_label()], loc="lower center", fontsize=MID, ncol=3,
                      bbox_to_anchor=(0.5, 1.15), handlelength=1.8, columnspacing=1.4)
        for n, cal in (("vbox", v), ("log", lg)):
            yv = cal["y"].to_numpy()
            q = cal[[f"q{i}" for i in range(len(taus))]].to_numpy()
            stats.setdefault("case", {})[f"{n}_h{h}"] = {
                "crps": round(float(crps_from_quantiles(yv, q, taus).mean()), 3),
                "mae": round(float(np.mean(np.abs(q[:, i50] - yv))), 3), "n": int(len(yv))}
    for ax in axes[:2]:
        ax.set_ylim(0, 1.05 * ytop)
    ax = axes[2]
    for n, ls in (("log", "-"), ("vbox", "--")):
        cal = load_cal(main_dir, n, 3, mode)
        if cal is None:
            continue
        cal = cal[(cal["target"] >= a) & (cal["target"] <= b)].sort_values("target")
        q = cal[[f"q{i}" for i in range(len(taus))]].to_numpy()
        ax.plot(cal["target"], exceed_prob(q, taus, 250), color=CF[n], ls=ls, lw=1.3 if n == FOCAL else 0.9,
                label=NAMES[n])
    # the warning level of the chain at the 3-day lead (changed from fig_results.fig_case)
    ps = pstar("log", 3, 250)
    ax.axhline(ps, color=GREY, lw=0.7, ls=(0, (4, 2.5)), zorder=1)
    ax.text(1.003, ps, f"$p^*$ = {ps:.2f}", transform=ax.get_yaxis_transform(), fontsize=SMALL, color="black",
            va="center", ha="left")
    stats["pstar_line"] = ps
    sev = obs[obs > 250]
    ax.plot(sev.index, np.full(len(sev), 0.95), "|", color="black", ms=6)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right", fontsize=MID)  # was "center right": the level line would cross its text
    ax.set_ylabel("P(> 250)")
    ax.set_title("Probability of a severe day, 3-day lead", fontsize=BASE)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    panel_letter(ax, "c", dx=-0.075)
    fig.savefig(out_png)
    plt.close(fig)


def main():
    apply_style()
    stats = {}
    fig_case(HW, OUT_PNG, stats)
    old = json.loads((HW / "figure_stats_rev.json").read_text(encoding="utf-8")).get("case", {})
    stats["case_equals_stored_figure_stats"] = old == stats["case"]
    stats["png"] = str(OUT_PNG.relative_to(ROOT))
    write_part("fig4_case_r2", stats, "sf_fig4_case_r2.py")
    print("written", OUT_PNG, "| case statistics equal to the stored ones:", stats["case_equals_stored_figure_stats"])


if __name__ == "__main__":
    main()
