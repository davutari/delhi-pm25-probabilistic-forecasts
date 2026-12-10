"""Result figures from the calibrated tables of analyze_main.

fig2_skill        (a) CRPS skill against persistence by horizon, perfect-prognosis and NWP meteorology;
                  (b) Brier skill score for P(PM2.5 > 250) and (c) for P(PM2.5 > 120), test period
fig3_reliability  reliability diagrams of P(PM2.5 > 250) and P(PM2.5 > 120) at h = 3 with forecast meteorology,
                  the chain (LightGBM-log) against its box-model variant VentBox-CQR, with forecast counts per bin
fig4_case         October 2024 to February 2025, h = 2 and h = 3 with forecast meteorology: observed PM2.5,
                  LightGBM-log median and 80 % interval, VentBox-CQR median; and P(PM2.5 > 250)

The calibrated early-warning chain (learner LightGBM-log) is the focal series; VentBox-CQR is its box-model variant.

Usage: python -I src/fig_results.py [main_dir] [out_dir]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402

from analyze_main import crps_from_quantiles, exceed_prob  # noqa: E402
from common import RESULTS, ROOT, load_city  # noqa: E402
from figstyle import BASE, C, GREY, MID, NAMES, PAGE_W, SMALL, apply_style, panel_letter  # noqa: E402

ORDER = ("log", "vbox", "qrf", "cnnbilstm", "tide")
FOCAL = "log"  # the chain
CF = dict(C, log=C["vbox"], vbox=C["log"])  # the focal hue goes to the chain
MARK = {"vbox": "o", "log": "s", "qrf": "^", "cnnbilstm": "v", "tide": "D", "l2": "x"}


def load_cal(main_dir, name, h, mode, variant="cqr_aci"):
    f = main_dir / f"cal_{name}_h{h}_{mode}_{variant}.parquet"
    return pd.read_parquet(f) if f.exists() else None


def fig_skill(main_dir, out_dir, stats):
    m = pd.read_csv(main_dir / "metrics.csv")
    pers = m[(m["learner"] == "persistence")]
    learners = [n for n in ORDER if (m["learner"] == n).any()]
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_W, 2.6), gridspec_kw={"wspace": 0.42})
    for j, (pname, ls, lab) in enumerate((("test_pp_full", "-", "reanalysis"), ("test_nwp", "--", "forecast"))):
        for n in learners:
            sub = m[(m["learner"] == n) & (m["variant"] == "cqr_aci") & (m["period"] == pname)].sort_values("h")
            if sub.empty:
                continue
            # CRPS skill against persistence: persistence is a point forecast, its CRPS equals its MAE
            pm = pers[pers["period"] == pname].set_index("h")["mae"]
            sk = 1 - sub.set_index("h")["crps"] / pm.reindex(sub["h"]).to_numpy()
            kw = dict(color=CF[n], ls=ls, marker=MARK[n], ms=4 if n != FOCAL else 5,
                      lw=1.6 if n == FOCAL else 0.9, mfc=CF[n] if ls == "-" else "white", zorder=3 if n == FOCAL else 2)
            axes[0].plot(sub["h"], sk.to_numpy(), **kw)
            for k, c in enumerate((250, 120)):
                axes[1 + k].plot(sub["h"], sub[f"bss_{c}"].to_numpy(), **kw)
            stats.setdefault("skill", {}).setdefault(pname, {})[n] = {
                "crpss_pers": [round(float(v), 4) for v in sk.to_numpy()],
                "bss_250": [round(float(v), 4) for v in sub["bss_250"]],
                "bss_120": [round(float(v), 4) for v in sub["bss_120"]]}
    titles = ("All days", "Severe, PM$_{2.5}$ > 250", "Very poor or worse, > 120")
    ylabels = ("CRPS skill vs persistence", "Brier skill vs climatology", "Brier skill vs climatology")
    for k, ax in enumerate(axes):
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("Lead time (days)")
        ax.set_ylabel(ylabels[k])
        ax.set_title(titles[k], fontsize=BASE)
        ax.margins(x=0.12, y=0.08)
        ax.axhline(0, color=GREY, lw=0.6)
        panel_letter(ax, "abc"[k], dx=-0.26)
    handles = [plt.Line2D([], [], color=CF[n], marker=MARK[n], lw=1.6 if n == FOCAL else 0.9, ms=4,
                          label=NAMES[n]) for n in learners]
    handles += [plt.Line2D([], [], color=GREY, ls="-", lw=0.9, label="ERA5 meteorology"),
                plt.Line2D([], [], color=GREY, ls="--", lw=0.9, marker="o", mfc="white", ms=4,
                           label="IFS forecasts")]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=MID, bbox_to_anchor=(0.5, -0.02),
               handlelength=1.8, columnspacing=1.2)
    fig.savefig(out_dir / "fig2_skill.png")
    plt.close(fig)


MIN_BIN = 5  # reliability points are drawn for bins with at least this many forecasts


def reliability(p, o, edges):
    """Rows (mean forecast probability, observed frequency, count) for every bin of edges; empty bins give NaN."""
    idx = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        s = idx == b
        rows.append((p[s].mean() if s.any() else np.nan, o[s].mean() if s.any() else np.nan, int(s.sum())))
    return np.array(rows)


def fig_reliability(main_dir, out_dir, stats, h=3, mode="nwp"):
    taus = np.array(json.loads((main_dir / "meta.json").read_text())["taus"])
    fig, axes = plt.subplots(2, 2, figsize=(PAGE_W * 0.72, 3.7), sharex="col",
                             gridspec_kw={"wspace": 0.38, "hspace": 0.1, "height_ratios": [3, 1]})
    edges = np.array([0, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0001])
    centres, widths = (edges[:-1] + np.minimum(edges[1:], 1)) / 2, np.diff(np.minimum(edges, 1))
    for k, c in enumerate((250, 120)):
        ax, hx = axes[0, k], axes[1, k]
        ax.plot([0, 1], [0, 1], color=GREY, lw=0.7, ls=":")
        for j, n in enumerate(("log", "vbox")):
            cal = load_cal(main_dir, n, h, mode)
            if cal is None:
                continue
            cal = cal[(cal["target"] >= "2024-03-15")]
            q = cal[[f"q{i}" for i in range(len(taus))]].to_numpy()
            o = (cal["y"].to_numpy() > c).astype(float)
            p = exceed_prob(q, taus, c)
            r = reliability(p, o, edges)
            ok = r[:, 2] >= MIN_BIN
            ax.plot(r[ok, 0], r[ok, 1], marker=MARK[n], color=CF[n], lw=1.6 if n == FOCAL else 1.0, ms=4,
                    label=NAMES[n], zorder=3 if n == FOCAL else 2)
            # sharpness: number of forecasts in each probability bin, the two learners side by side
            hx.bar(centres + (j - 0.5) * 0.42 * widths, np.where(r[:, 2] > 0, r[:, 2], np.nan), width=0.42 * widths,
                   color=CF[n], alpha=0.85 if n == FOCAL else 0.7, lw=0)
            stats.setdefault("reliability", {})[f"{n}_{c}"] = np.round(r, 4).tolist()
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel("Observed frequency")
        ax.tick_params(labelbottom=False)
        ax.set_title(f"P(PM$_{{2.5}}$ > {c}), {h}-day lead", fontsize=BASE)
        panel_letter(ax, "ab"[k], dx=-0.24)
        hx.set_yscale("log")
        hx.set_ylim(0.7, 3000)
        hx.set_yticks([1, 10, 100, 1000])
        hx.set_yticklabels(["1", "10", "100", "1000"])
        hx.set_ylabel("Forecasts")
        hx.set_xlabel("Forecast probability")
    axes[0, 0].legend(loc="upper left", fontsize=MID)
    fig.savefig(out_dir / "fig3_reliability.png")
    plt.close(fig)


def fig_case(main_dir, out_dir, stats, mode="nwp", a="2024-10-01", b="2025-02-28"):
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
        ax.text(1.003, 250, "250", transform=ax.get_yaxis_transform(), fontsize=SMALL, color=GREY, va="center",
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
    sev = obs[obs > 250]
    ax.plot(sev.index, np.full(len(sev), 0.95), "|", color="black", ms=6)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="center right", fontsize=MID)
    ax.set_ylabel("P(> 250)")
    ax.set_title("Probability of a severe day, 3-day lead", fontsize=BASE)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    panel_letter(ax, "c", dx=-0.075)
    fig.savefig(out_dir / "fig4_case.png")
    plt.close(fig)


def main(main_dir=None, out_dir=None):
    apply_style()
    main_dir = Path(main_dir) if main_dir else RESULTS / "main"
    out_dir = Path(out_dir) if out_dir else ROOT / "manuscript" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    fig_skill(main_dir, out_dir, stats)
    fig_reliability(main_dir, out_dir, stats)
    fig_case(main_dir, out_dir, stats)
    (main_dir / "fig_results_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1)[:3000])


if __name__ == "__main__":
    main(*sys.argv[1:])
