"""Figure 1: Delhi PM2.5 and the ventilation scaling behind the box-model transform.

(a) daily city-mean PM2.5 2018-2026 with the 120 and 250 ug/m3 thresholds; the test period is shaded
(b) PM2.5 against the effective ventilation V(p*) of the same day, October-February 2018-2023: days and binned
    medians, with the least-squares slope in log-log space
(c) variance of log PM2.5 explained by log V(p) as a function of the power p, October-February and March-September
    2018-2023; the per-horizon p of the CMA-ES search is marked when available
Numbers quoted in the text are written to results/fig_data_stats.json.

Usage: python -I src/fig_data.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from common import RESULTS, ROOT, load_city, load_hourly_matrices, ventilation  # noqa: E402
from figstyle import BASE, C, GREY, MID, PAGE_W, SMALL, apply_style, panel_letter  # noqa: E402

WINTER = (10, 11, 12, 1, 2)


def r2(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1] ** 2), int(ok.sum())


def main():
    apply_style()
    out_dir = ROOT / "manuscript" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    city = load_city()
    pm = city["pm25"]
    vc = load_hourly_matrices()["vc10"]
    idx = pm.index
    train = (idx >= "2018-01-01") & (idx <= "2023-12-31")
    win = idx.month.isin(WINTER)
    ps = np.round(np.arange(-1.0, 1.501, 0.05), 2)
    logc = np.log(pm.to_numpy())
    curves = {"win": [], "sum": []}
    for p in ps:
        lv = np.log(ventilation(vc, p).to_numpy())
        curves["win"].append(r2(lv[train & win], logc[train & win])[0])
        curves["sum"].append(r2(lv[train & ~win], logc[train & ~win])[0])
    p_star = float(ps[int(np.argmax(curves["win"]))])
    tuned = {}
    for h in (1, 2, 3):
        f = RESULTS / "tune" / f"best_theta_h{h}_level_fire1.json"
        if f.exists():
            tuned[h] = json.loads(f.read_text())["theta"]
    stats = {"p_star_winter": p_star,
             "r2_winter": {str(p): round(v, 4) for p, v in zip(ps, curves["win"]) if p in (-1.0, 0.0, 0.5, 1.0)},
             "r2_summer": {str(p): round(v, 4) for p, v in zip(ps, curves["sum"]) if p in (-1.0, 0.0, 0.5, 1.0)},
             "r2_winter_at_p_star": round(max(curves["win"]), 4),
             "p_star_summer": float(ps[int(np.argmax(curves["sum"]))]), "r2_summer_max": round(max(curves["sum"]), 4)}
    V = ventilation(vc, p_star).to_numpy()
    sel = train & win & np.isfinite(V) & np.isfinite(logc)
    x, y = np.log(V[sel]), logc[sel]
    slope, icpt = np.polyfit(x, y, 1)
    stats.update({"winter_slope_at_p_star": round(float(slope), 3), "n_winter_days": int(sel.sum())})
    for c in (120, 250):
        stats[f"days_above_{c}_per_year"] = {int(yr): int(((pm > c) & (idx.year == yr)).sum())
                                             for yr in range(2018, 2027)}
    stats["valid_days_per_year"] = {int(yr): int((pm.notna() & (idx.year == yr)).sum()) for yr in range(2018, 2027)}

    fig = plt.figure(figsize=(PAGE_W, 4.9))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.2], hspace=0.5, wspace=0.32)
    # (a) series
    ax = fig.add_subplot(gs[0, :])
    s = pm[pm.index >= "2018-01-01"]
    ax.axvspan(pd.Timestamp("2024-01-01"), s.index.max(), color="#EEEEEE", lw=0, zorder=0)
    ax.plot(s.index, s.to_numpy(), color="#333333", lw=0.6, zorder=2)
    for c, lab in ((120, "very poor, 120"), (250, "severe, 250")):
        ax.axhline(c, color=C["vbox"] if c == 250 else C["log"], lw=0.9, ls="--", zorder=1)
        ax.text(s.index.max() + pd.Timedelta(days=20), c, lab, va="center", ha="left", fontsize=MID,
                color=C["vbox"] if c == 250 else C["log"])
    ax.text(pd.Timestamp("2024-02-01"), 640, "test period", fontsize=MID, color=GREY, va="top")
    ax.set_ylabel(r"PM$_{2.5}$ (µg m$^{-3}$)")
    ax.set_ylim(0, 680)
    ax.set_xlim(s.index.min() - pd.Timedelta(days=15), s.index.max() + pd.Timedelta(days=15))
    ax.set_title("Episodes above the severe threshold recur every October to February")
    panel_letter(ax, "a", dx=-0.065)
    # (b) scaling
    ax = fig.add_subplot(gs[1, 0])
    ax.scatter(np.exp(x), np.exp(y), s=4, color="#9E9E9E", alpha=0.45, lw=0, zorder=1, label="days")
    qs = np.quantile(x, np.linspace(0, 1, 13))
    bx, by = [], []
    for a, b in zip(qs[:-1], qs[1:]):
        m = (x >= a) & (x <= b)
        bx.append(np.exp(np.median(x[m])))
        by.append(np.exp(np.median(y[m])))
    ax.plot(bx, by, "D", ms=4.5, color=C["vbox"], mec="white", mew=0.5, zorder=3, label="binned median")
    xx = np.linspace(x.min(), x.max(), 50)
    ax.plot(np.exp(xx), np.exp(icpt + slope * xx), color=C["vbox"], lw=1.0, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_major_formatter(fmt)
    ax.set_yticks([20, 50, 100, 200, 500])
    ax.set_xticks([200, 500, 1000, 2000, 5000])
    ax.xaxis.set_major_formatter(fmt)
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_xlabel(f"Effective ventilation $V$, $p$ = {p_star:g} (m$^2$ s$^{{-1}}$)".replace("-", "−"))
    ax.set_ylabel(r"PM$_{2.5}$ (µg m$^{-3}$)")
    ax.set_title("Stagnant days are polluted days")
    ax.text(0.97, 0.95, f"slope {slope:.2f}".replace("-", "−") + f"\nn = {sel.sum()} days", transform=ax.transAxes,
            ha="right", va="top",
            fontsize=MID, color=C["vbox"])
    ax.legend(loc="lower left", fontsize=MID, handletextpad=0.3, borderaxespad=0.2, markerscale=1.5)
    ax.margins(0.04)
    panel_letter(ax, "b", dx=-0.17)
    # (c) R2 against p
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(ps, curves["win"], color=C["vbox"], lw=1.4)
    ax.plot(ps, curves["sum"], color=C["log"], lw=1.2, ls="--")
    iw = int(np.argmax(curves["win"]))
    ax.text(ps[iw], curves["win"][iw] + 0.012, "October to February", fontsize=MID, color=C["vbox"], ha="center",
            va="bottom")
    k = int(np.argmin(np.abs(ps - 0.35)))
    ax.text(ps[k] + 0.08, curves["sum"][k] - 0.012, "March to September", fontsize=MID, color=C["log"], ha="left",
            va="top")
    ax.axvline(-1, color=GREY, lw=0.6, ls=":")
    ax.text(-0.97, 0.125, "arithmetic\nmean", fontsize=SMALL, color=GREY, va="bottom")
    for h, t in tuned.items():
        ax.plot([t["p"]], [0], marker="^", ms=5, color="black", clip_on=False, zorder=4)
        ax.text(t["p"], 0.012, f"{h}", fontsize=SMALL, ha="center", va="bottom")
    ax.set_xlabel("Power $p$ of the ventilation mean")
    ax.set_ylabel(r"$R^2$ of log PM$_{2.5}$ on log $V(p)$")
    ax.set_title("Weighting stagnant hours explains more")
    ax.set_ylim(0, max(curves["win"]) * 1.3)
    ax.set_xlim(-1.08, 1.55)
    panel_letter(ax, "c", dx=-0.17)
    for ext in ("png",):
        fig.savefig(out_dir / f"fig1_data.{ext}")
    (RESULTS / "fig_data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
