"""Figures of the letter from the issue-time-clean results (results/revision/hw).

fig2_skill.png        Figure 3. (a) CRPS skill against climatology, every forecast scored with equation (3); (b), (c) Brier
                      skill against climatology above 250 and 120 ug m-3; learners and dressed persistence, ERA5 of the
                      target day and IFS forecasts available at issue; 95 % calendar-month intervals for the chain.
                      Values from table_numbers_rev.json (make_tables_rev.py), intervals from references.csv and
                      warn_scores.csv.
fig4_case.png         Figure 5 before sf_fig4_case_r2.py. The winter of 2024-25 with IFS forecasts available at issue
                      (fig_results.fig_case).
fig6_performance.png  Figure 7 before fig_performance_r2.py. Performance diagrams of the warnings above 120 and 250 ug m-3: the
                      chain over the grid of warning levels p (tradeoff.csv), its level chosen on the validation years
                      with 95 % intervals, persistence and climatological warnings (warn_scores.csv).
fig5_contrasts.png    Figure 6. Paired contrasts against the chain on the common test days (contrasts.csv): change of
                      the CRPS and of the Brier score above 250 ug m-3, difference of the CSI above 120 and 250 ug m-3.
figS1_stations.png    Figure S1. Stations with a valid PM2.5 day, all and the core subset (misc_checks.json).

Usage: python -I src/revision/fig_revision.py [results dir, default results/revision/hw] [out dir, default manuscript/figures]
"""
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "revision"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import fig_results as FR  # noqa: E402
from analyze_main import END, TEST_START  # noqa: E402
from common import ROOT  # noqa: E402
from figstyle import BASE, C, GREY, MID, NAMES, PAGE_W, SMALL, apply_style, panel_letter  # noqa: E402

LEAD_COL = {1: C["vbox"], 2: GREY, 3: C["log"]}
LEARNERS = ("log", "vbox", "qrf", "cnnbilstm", "tide")
CF = dict(C, log=C["vbox"], vbox=C["log"])  # the focal hue goes to the chain, as in fig_results.py
MARK = {"vbox": "o", "log": "s", "qrf": "^", "cnnbilstm": "v", "tide": "D", "dressed": "X"}


def fig_skill(d, out_dir, stats):
    """IFS forecasts available at issue only; the cost of forecast meteorology is in fig5_contrasts.png."""
    num = json.loads((ROOT / "manuscript/tables/table_numbers_rev.json").read_text(encoding="utf-8"))["table1"]
    ref = pd.read_csv(d / "references.csv")
    ws = pd.read_csv(d / "warn_scores.csv")
    pname, mode = "test_nwp", "nwp"
    rows = num[pname]
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_W, 2.5), gridspec_kw={"wspace": 0.40})
    x = np.array([1, 2, 3])
    for n in ("dressed",) + LEARNERS[::-1]:
        clim = np.array([rows[f"climatology_h{h}"]["crps"] for h in (1, 2, 3)])
        crps = np.array([rows[f"{n}_h{h}"]["crps"] for h in (1, 2, 3)])
        vals = (1 - crps / clim, [rows[f"{n}_h{h}"]["bss_250"] for h in (1, 2, 3)],
                [rows[f"{n}_h{h}"]["bss_120"] for h in (1, 2, 3)])
        col = "black" if n == "dressed" else CF[n]
        focal = n == "log"
        kw = dict(color=col, marker=MARK[n], ms=5 if focal else 4, lw=1.6 if focal else 0.9, zorder=4 if focal else 2)
        for k in range(3):
            axes[k].plot(x, vals[k], **kw)
        stats.setdefault("skill", {})[n] = {"crpss_clim": [round(float(v), 4) for v in vals[0]],
                                            "bss_250": [round(float(v), 4) for v in vals[1]],
                                            "bss_120": [round(float(v), 4) for v in vals[2]]}
        if focal:
            r = ref[(ref["mode"] == mode) & (ref["period"] == pname) & (ref["forecast"] == "log")].sort_values("h")
            assert np.allclose(r["ss_crps_climatology"].to_numpy(), vals[0], atol=6e-5), "CRPS skill mismatch"
            lo, hi = r["ss_crps_climatology_lo"].to_numpy(), r["ss_crps_climatology_hi"].to_numpy()
            axes[0].vlines(x, lo, hi, color=col, lw=1.0, zorder=3)
            ci = {"crpss_clim": [lo.round(4).tolist(), hi.round(4).tolist()]}
            for k, c in enumerate((250, 120)):
                w = ws[(ws["mode"] == mode) & (ws["period"] == "all") & (ws["threshold"] == c)
                       & (ws["warning"] == "chain")].sort_values("h")
                assert np.allclose(w["bss_clim"].to_numpy(), vals[1 + k], atol=6e-5), "BSS mismatch"
                axes[1 + k].vlines(x, w["bss_lo"], w["bss_hi"], color=col, lw=1.0, zorder=3)
                ci[f"bss_{c}"] = [w["bss_lo"].round(4).tolist(), w["bss_hi"].round(4).tolist()]
            stats["skill"]["log_ci"] = ci
    titles = ("All days", "Severe, > 250", "Very poor or worse, > 120")
    ylabels = ("CRPS skill vs climatology", "Brier skill vs climatology", "Brier skill vs climatology")
    for k, ax in enumerate(axes):
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("Lead time (days)")
        ax.set_ylabel(ylabels[k])
        ax.set_title(titles[k], fontsize=BASE)
        ax.margins(x=0.12, y=0.08)
        ax.axhline(0, color=GREY, lw=0.6)
        panel_letter(ax, "abc"[k], dx=-0.27)
    handles = [Line2D([], [], color=CF[n], marker=MARK[n], lw=1.6 if n == "log" else 0.9, ms=4, label=NAMES[n])
               for n in LEARNERS]
    handles += [Line2D([], [], color="black", marker=MARK["dressed"], lw=0.9, ms=4, label="Dressed persistence")]
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=SMALL, bbox_to_anchor=(0.5, -0.01),
               handlelength=1.6, columnspacing=1.0, handletextpad=0.4)
    fig.savefig(out_dir / "fig2_skill.png")
    plt.close(fig)


def perf_background(ax, lim=(0.0, 1.0, 0.0, 1.0)):
    x0, x1, y0, y1 = lim
    S, P = np.meshgrid(np.linspace(0.005, 1, 300), np.linspace(0.005, 1, 300))
    csi = 1 / (1 / S + 1 / P - 1)
    levels = np.round(np.arange(0.1, 1.0, 0.1), 1)
    ax.contour(S, P, csi, levels=levels, colors="#B0B7BF", linewidths=0.5, zorder=0)
    for c in levels:                      # at a success ratio of 1 the CSI equals the POD
        if y0 < c < y1:
            ax.text(x1 + 0.006 * (x1 - x0) / 0.5, c, f"{c:.1f}", fontsize=SMALL - 1, color=GREY, va="center",
                    ha="left", clip_on=False)
    ax.text(x1 + 0.006 * (x1 - x0) / 0.5, y1, "CSI", fontsize=SMALL - 1, color=GREY, va="bottom", ha="left",
            clip_on=False)
    for bias in (0.5, 1.0, 2.0):
        xx = np.linspace(0.005, 1, 50)
        ok = bias * xx <= 1
        ax.plot(xx[ok], bias * xx[ok], color="#B0B7BF", lw=0.5, ls="--", zorder=0)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("Success ratio, 1 $-$ FAR")
    ax.set_ylabel("Probability of detection")


def fig_performance(d, out_dir, stats):
    to = pd.read_csv(d / "tradeoff.csv")
    ws = pd.read_csv(d / "warn_scores.csv")
    ws = ws[(ws["mode"] == "nwp") & (ws["period"] == "all")]
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, 3.4), gridspec_kw={"wspace": 0.30, "width_ratios": [1, 1]})
    for k, c in enumerate((120, 250)):
        ax = axes[k]
        perf_background(ax, (0.5, 1.0, 0.5, 1.0) if c == 120 else (0.0, 1.0, 0.0, 1.0))
        for h in (1, 2, 3):
            t = to[(to["h"] == h) & (to["threshold"] == c) & (to["hits"] > 0)].sort_values("level")
            ax.plot(1 - t["far"], t["pod"], color=LEAD_COL[h], lw=0.8, marker=".", ms=2.5, zorder=2)
            w = ws[(ws["h"] == h) & (ws["threshold"] == c)].set_index("warning")
            ch = w.loc["chain"]
            ch_t = t[t["chosen"]].iloc[0]
            assert int(ch_t["hits"]) == int(ch["hits"]) and int(ch_t["false_alarms"]) == int(ch["false_alarms"])
            sr, lo_sr, hi_sr = 1 - ch["far"], 1 - ch["far_hi"], 1 - ch["far_lo"]
            ax.errorbar(sr, ch["pod"], xerr=[[sr - lo_sr], [hi_sr - sr]], yerr=[[ch["pod"] - ch["pod_lo"]],
                        [ch["pod_hi"] - ch["pod"]]], fmt="o", ms=6, color=LEAD_COL[h], mec="white", mew=0.6,
                        elinewidth=0.8, zorder=4)
            pe = w.loc["persistence"]
            ax.plot(1 - pe["far"], pe["pod"], marker="s", ms=5.5, mfc="white", mec=LEAD_COL[h], mew=1.2, ls="",
                    zorder=5)
            stats.setdefault("performance", {})[f"h{h}_{c}"] = {
                "chain": [round(float(ch[x]), 3) for x in ("pod", "far", "csi")],
                "persistence": [round(float(pe[x]), 3) for x in ("pod", "far", "csi")],
                "level": float(ch_t["level"])}
        cl = ws[(ws["h"] == 1) & (ws["threshold"] == c)].set_index("warning").loc["climatology"]
        ax.plot(1 - cl["far"], cl["pod"], marker="^", ms=6, mfc="white", mec="black", mew=1.0, ls="", zorder=5)
        stats["performance"][f"clim_{c}"] = [round(float(cl[x]), 3) for x in ("pod", "far", "csi")]
        ax.set_title(f"PM$_{{2.5}}$ > {c} µg m$^{{-3}}$, {int(cl['events'])} days", fontsize=BASE)
        panel_letter(ax, "ab"[k], dx=-0.18)
    handles = [Line2D([], [], color=LEAD_COL[h], lw=0.8, marker="o", ms=5, label=f"Chain, {h}-day lead")
               for h in (1, 2, 3)]
    handles += [Line2D([], [], color=GREY, marker="s", mfc="white", ls="", ms=5, label="Persistence"),
                Line2D([], [], color="black", marker="^", mfc="white", ls="", ms=5, label="Climatology"),
                Line2D([], [], color="#B0B7BF", lw=0.5, label="CSI isoline"),
                Line2D([], [], color="#B0B7BF", lw=0.5, ls="--", label="Frequency bias 0.5, 1, 2")]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=MID, bbox_to_anchor=(0.5, 0.02),
               handlelength=1.6, columnspacing=1.0)
    fig.savefig(out_dir / "fig6_performance.png")
    plt.close(fig)


CONTRASTS = (("meteorology: ERA5 of the target day", "ERA5 of the target day"),
             ("setting: hw_era5d", "ERA5 of the issue day"),
             ("setting: la_era5d", "Runs disseminated after issue"),
             ("setting: cons", "Runs of the day before only"),
             ("learner: vbox", "VentBox-CQR"), ("learner: qrf", "QRF"),
             ("learner: cnnbilstm", "CNN-BiLSTM-Att"), ("learner: tide", "TiDE"),
             ("level: P >= 0.5", "Warning level 0.5"))
GROUPS = (("Meteorology", 0, 4), ("Learner", 4, 8), ("Warning rule", 8, 9))


def fig_contrasts(d, out_dir, stats):
    c = pd.read_csv(d / "contrasts.csv")
    cols = (("dcrps_pct", "dcrps_lo", "dcrps_hi", "CRPS change (%)\n\u2190 better than the chain", -1),
            ("dbs_250_pct", "dbs_250_lo", "dbs_250_hi", "Brier score change\n> 250 (%)\n\u2190 better than the chain", -1),
            ("dcsi_120", "dcsi_120_lo", "dcsi_120_hi", "CSI difference\n> 120\nbetter than the chain \u2192", 1),
            ("dcsi_250", "dcsi_250_lo", "dcsi_250_hi", "CSI difference\n> 250\nbetter than the chain \u2192", 1))
    fig, axes = plt.subplots(1, 4, figsize=(PAGE_W, 3.4), sharey=True, gridspec_kw={"wspace": 0.12})
    ny = len(CONTRASTS)
    ypos = {key: ny - 1 - i + (0.0 if i < 4 else -0.4 if i < 8 else -0.8) for i, (key, _) in enumerate(CONTRASTS)}
    for k, (v, lo, hi, lab, good) in enumerate(cols):
        ax = axes[k]
        ax.axvline(0, color=GREY, lw=0.7)
        for i, (key, _) in enumerate(CONTRASTS):
            for h in (1, 2, 3):
                r = c[(c["h"] == h) & (c["contrast"] == key)]
                if r.empty or not np.isfinite(r[v].iloc[0]):
                    continue
                r = r.iloc[0]
                y = ypos[key] + (2 - h) * 0.22
                ax.plot([r[lo], r[hi]], [y, y], color=LEAD_COL[h], lw=0.9)
                ax.plot(r[v], y, marker="o", ms=3.4, color=LEAD_COL[h], ls="")
        ax.set_xlabel(lab, fontsize=MID)
        ax.tick_params(axis="y", length=0)
        ax.margins(x=0.06)
        panel_letter(ax, "abcd"[k], dx=-0.04 if k else -1.05, dy=1.0)
        for spine in ("left",):
            ax.spines[spine].set_visible(False)
    axes[0].set_yticks([ypos[key] for key, _ in CONTRASTS])
    axes[0].set_yticklabels([lab for _, lab in CONTRASTS], fontsize=MID)
    axes[0].set_ylim(min(ypos.values()) - 0.6, max(ypos.values()) + 0.6)
    for name, a, b in GROUPS:
        keys = [k for k, _ in CONTRASTS[a:b]]
        if a > 0:
            yline = (ypos[CONTRASTS[a - 1][0]] + ypos[keys[0]]) / 2
            for ax in axes:
                ax.axhline(yline, color="#D0D7DE", lw=0.6)
    handles = [Line2D([], [], color=LEAD_COL[h], lw=0.9, marker="o", ms=3.4, label=f"{h}-day lead") for h in (1, 2, 3)]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=MID, bbox_to_anchor=(0.6, -0.11))
    fig.savefig(out_dir / "fig5_contrasts.png")
    plt.close(fig)
    stats["contrasts"] = "contrasts.csv"


def fig_stations(d, out_dir, stats):
    st = pd.read_parquet(ROOT / "data/interim/daily_station.parquet")
    st = st[(st["date"] >= "2018-01-01") & (st["date"] <= END) & st["pm25"].notna()]
    core = json.loads((d / "misc_checks.json").read_text())["core"]["stations"]
    n_all = st.groupby("date")["station_id"].nunique()
    n_core = st[st["station_id"].isin(core)].groupby("date")["station_id"].nunique().reindex(n_all.index).fillna(0)
    fig, ax = plt.subplots(figsize=(PAGE_W, 2.2))
    ax.plot(n_all.index, n_all.to_numpy(), color=C["vbox"], lw=0.5, label="All stations")
    ax.plot(n_core.index, n_core.to_numpy(), color=C["log"], lw=0.5, label=f"Core subset of {len(core)} stations")
    ax.axvspan(pd.Timestamp(TEST_START), pd.Timestamp(END), color="#EEF1F4", zorder=0)
    ax.set_ylabel("Stations with a valid day")
    ax.set_ylim(0, max(40, n_all.max() + 2))
    ax.margins(x=0.01)
    ax.legend(loc="lower left", fontsize=MID, ncol=2)
    fig.savefig(out_dir / "figS1_stations.png")
    plt.close(fig)
    stats["stations"] = {"median_all": float(n_all.median()), "median_core": float(n_core.median()),
                         "n_core": len(core)}


def main(d=None, out_dir=None):
    d = Path(d) if d else ROOT / "results" / "revision" / "hw"
    out_dir = Path(out_dir) if out_dir else ROOT / "manuscript" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_style()
    stats = {}
    fig_skill(d, out_dir, stats)
    FR.fig_case(d, out_dir, stats)
    fig_performance(d, out_dir, stats)
    fig_contrasts(d, out_dir, stats)
    fig_stations(d, out_dir, stats)
    (d / "figure_stats_rev.json").write_text(json.dumps(stats, indent=1, default=float), encoding="utf-8")
    print("figures written to", out_dir)


if __name__ == "__main__":
    main(*sys.argv[1:3])
