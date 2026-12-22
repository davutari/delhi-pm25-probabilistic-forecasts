"""Figure 1: from observation to warning, the data and forecast chain drawn with the data of one forecast.

Observe  MODIS active fires in India of 4 to 13 November 2024 (confidence >= 30, vegetation fires, the detections
         behind the fire predictors) over the EDGAR v8.1 anthropogenic PM2.5 emissions of 2022 (orientation only),
         the ERA5 100 m wind averaged over the IST day of 13 November 2024 on the 2 degree grid, the Punjab-Haryana
         box and the 400 km sector, south-west to north of Delhi, of the fire predictors; cards for the three data sources
Learn    predictors, LightGBM quantile regression and conformal calibration
Warn     the LightGBM-log forecast issued at the end of 13 November 2024 with IFS meteorology for 14 to 16 November
         (CQR + ACI, results/main), the observed daily means, P(PM2.5 > 250) against the warning levels p*
Design   rolling origin, validation and test years
Values drawn are written to results/fig_schematic_stats.json; the script fails if a text leaves its box or two
texts overlap.

Usage: python -I src/fig_schematic.py
"""
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import (Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Patch, Polygon,  # noqa: E402
                                Rectangle, Wedge)
from matplotlib.transforms import Affine2D  # noqa: E402

from analyze_main import exceed_prob  # noqa: E402
from common import RESULTS, ROOT, load_city  # noqa: E402

MAIN_DIR = RESULTS / "main"
from exp_main import TAUS  # noqa: E402
from figstyle import apply_style  # noqa: E402

W, H = 6.02, 6.15                    # inches; 153 mm is the text width of the iopjournal class
RAW = ROOT / "data" / "raw"
ISSUE = pd.Timestamp("2024-11-13")
FIRE_DAYS = ("2024-11-04", "2024-11-13")
HIST_DAYS = 7
EXT = (70.0, 84.0, 24.0, 34.0)       # lon0, lon1, lat0, lat1 of the map
DELHI = (28.61, 77.21)               # reference point of the fire predictors (src/fetch_firms.py)
BOX = dict(lat_min=29.5, lat_max=32.6, lon_min=73.8, lon_max=77.6)
# house style of the schematics (paper-schematics, gh-schematic.sty): all text black, grey strokes and frames,
# one accent colour (blue) for the forecast chain the paper adds; light illustration colours for the data sources
COL = dict(fire="#BC4C00", fire_dark="#8A3A00", met="#57606A", ground="#2DA44E", cal="#8C959F",
           model="#0969DA", tint="#DDF4FF", head="#EAEEF2", head_edge="#D0D7DE", line="#57606A",
           muted="#8C959F", panel="#F6F8FA", sev="#57606A", vp="#57606A", ink="#000000", soft="#000000",
           edge="#D0D7DE", lamp="#E3B341")
T9, T8, T7 = 10, 9, 8
CHECK = []                           # (text artist, container box in inches or None) for the layout check


# ----------------------------------------------------------------------------- data
def edgar_grid():
    """EDGAR v8.1 total PM2.5 emissions of 2022 on the 0.1 degree grid of the map, t km-2 yr-1."""
    with zipfile.ZipFile(RAW / "edgar" / "v8.1_FT2022_AP_PM2.5_2022_TOTALS.zip") as z, \
            z.open("v8.1_FT2022_AP_PM2.5_2022_TOTALS.txt") as f:
        d = pd.read_csv(f, sep=";", skiprows=2)
    lon0, lon1, lat0, lat1 = EXT
    d = d[d["lat"].between(lat0 - 0.1, lat1) & d["lon"].between(lon0 - 0.1, lon1)]
    nlat, nlon = int(round((lat1 - lat0) / 0.1)), int(round((lon1 - lon0) / 0.1))
    i = np.floor((d["lat"].to_numpy() + 0.05 - lat0) / 0.1).astype(int)   # lower-left corners -> cells
    j = np.floor((d["lon"].to_numpy() + 0.05 - lon0) / 0.1).astype(int)
    ok = (i >= 0) & (i < nlat) & (j >= 0) & (j < nlon)
    g = np.zeros((nlat, nlon))
    np.add.at(g, (i[ok], j[ok]), d["emission"].to_numpy(float)[ok])
    lat_c = lat0 + 0.05 + 0.1 * np.arange(nlat)
    return g / ((0.1 * 111.2) ** 2 * np.cos(np.deg2rad(lat_c))[:, None])


def fire_points():
    d = pd.read_csv(RAW / "firms" / "modis_2024_India.csv",
                    usecols=["latitude", "longitude", "acq_date", "confidence", "frp", "type"])
    return d[(d["confidence"] >= 30) & (d["type"] == 0) & d["acq_date"].between(*FIRE_DAYS)]


def wind_mean():
    """ERA5 100 m wind (u, v) averaged over the IST day of ISSUE; the grid files are in UTC."""
    t0, t1 = ISSUE - pd.Timedelta(hours=5), ISSUE + pd.Timedelta(hours=18)
    cols = ["time", "wind_speed_100m", "wind_direction_100m", "lat", "lon"]
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted((RAW / "wind_grid").glob("era5_s2024_b*.parquet"))])
    d = d[(d["time"] >= t0) & (d["time"] <= t1)]
    rad = np.deg2rad(d["wind_direction_100m"].to_numpy())
    d = d.assign(u=-d["wind_speed_100m"].to_numpy() * np.sin(rad), v=-d["wind_speed_100m"].to_numpy() * np.cos(rad))
    return d.groupby(["lat", "lon"]).agg(u=("u", "mean"), v=("v", "mean"), n=("u", "size")).reset_index()


def forecast_rows():
    pstar = json.loads((MAIN_DIR / "warning_levels.json").read_text())
    rows = []
    for h in (1, 2, 3):
        d = pd.read_parquet(MAIN_DIR / f"cal_log_h{h}_nwp_cqr_aci.parquet")
        r = d[d["issue"] == ISSUE]
        q = r[[f"q{k}" for k in range(len(TAUS))]].to_numpy()[0]
        rows.append(dict(h=h, target=str(r["target"].iloc[0].date()), y=float(r["y"].iloc[0]), q=q,
                         p250=float(exceed_prob(q[None, :], TAUS, 250.0)[0]),
                         p120=float(exceed_prob(q[None, :], TAUS, 120.0)[0]), pstar=pstar[f"log_h{h}"]["250"]))
    return rows


def destination(lat, lon, az_deg, dist_km):
    p1, l1, th, dd = np.deg2rad(lat), np.deg2rad(lon), np.deg2rad(az_deg), dist_km / 6371.0
    p2 = np.arcsin(np.sin(p1) * np.cos(dd) + np.cos(p1) * np.sin(dd) * np.cos(th))
    l2 = l1 + np.arctan2(np.sin(th) * np.sin(dd) * np.cos(p1), np.cos(dd) - np.sin(p1) * np.sin(p2))
    return np.rad2deg(p2), np.rad2deg(l2)


# ----------------------------------------------------------------------------- drawing helpers (canvas in inches)
def rbox(ax, x, y, w, h, fc, ec="none", lw=0.8, r=0.06, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z))
    return (x, y, x + w, y + h)


def chevron(ax, x, y, w, h, tip, fc, notch=True):
    pts = [(x, y), (x + w - tip, y), (x + w, y + h / 2), (x + w - tip, y + h), (x, y + h)]
    if notch:
        pts.append((x + tip, y + h / 2))
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=COL["head_edge"], lw=0.8, zorder=2))


def down_arrow(ax, x, y0, y1, c):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=8, lw=1.0, color=c, zorder=4,
                                 shrinkA=0, shrinkB=0))


def text(ax, x, y, s, size=T7, box=None, **kw):
    kw.setdefault("va", "top")
    kw.setdefault("ha", "left")
    kw.setdefault("color", COL["ink"])
    kw.setdefault("linespacing", 1.18)
    t = ax.text(x, y, s, fontsize=size, zorder=8, **kw)
    CHECK.append((t, box))
    return t


def seq_text(fig, ax, x, y, parts, size=T7, box=None):
    """Coloured text segments side by side on the canvas (x in inches)."""
    r = fig.canvas.get_renderer()
    for s, c in parts:
        t = text(ax, x, y, s, size=size, color=c, box=box)
        x += t.get_window_extent(r).width / fig.dpi


def icon_satellite(ax, cx, cy, s, c):
    tr = Affine2D().rotate_deg_around(cx, cy, 30) + ax.transData
    bw, bh = 0.20 * s, 0.30 * s
    ax.add_patch(Rectangle((cx - bw / 2, cy - bh / 2), bw, bh, fc=c, ec="none", transform=tr, zorder=5))
    pw, ph, gap = 0.34 * s, 0.20 * s, 0.06 * s
    for sgn in (-1, 1):
        x0 = cx + bw / 2 + gap if sgn > 0 else cx - bw / 2 - gap - pw
        ax.add_patch(Rectangle((x0, cy - ph / 2), pw, ph, fc="white", ec=c, lw=0.8, transform=tr, zorder=5))
        for k in (1, 2):
            xx = x0 + k * pw / 3
            ax.add_line(Line2D([xx, xx], [cy - ph / 2, cy + ph / 2], color=c, lw=0.5, transform=tr, zorder=6))
        xa, xb = (cx + bw / 2, x0) if sgn > 0 else (x0 + pw, cx - bw / 2)
        ax.add_line(Line2D([xa, xb], [cy, cy], color=c, lw=0.8, transform=tr, zorder=5))
    ax.add_line(Line2D([cx, cx], [cy - bh / 2, cy - bh / 2 - 0.07 * s], color=c, lw=0.8, transform=tr, zorder=5))
    ax.add_patch(Wedge((cx, cy - bh / 2 - 0.13 * s), 0.08 * s, 25, 155, fc=c, ec="none", transform=tr, zorder=5))
    for dx in (-0.16, 0.0, 0.16):   # viewing cone towards the ground
        ax.add_line(Line2D([cx - 0.10 * s, cx - 0.10 * s + dx * s], [cy - 0.30 * s, cy - 0.52 * s], color=c,
                           lw=0.5, ls=(0, (1.5, 1.5)), zorder=5))


def icon_globe(ax, cx, cy, r, c):
    ax.add_patch(Circle((cx, cy), r, fc="white", ec=c, lw=0.9, zorder=5))
    for w in (0.40, 0.80):
        ax.add_patch(Ellipse((cx, cy), 2 * r * w, 2 * r, fc="none", ec=c, lw=0.5, zorder=6))
    for yy in (-0.5, 0.0, 0.5):
        half = r * np.sqrt(1 - yy ** 2)
        ax.add_line(Line2D([cx - half, cx + half], [cy + yy * r, cy + yy * r], color=c, lw=0.5, zorder=6))
    ax.add_patch(FancyArrowPatch((cx - 1.15 * r, cy + 0.55 * r), (cx + 1.20 * r, cy + 0.95 * r),
                                 connectionstyle="arc3,rad=-0.35", arrowstyle="-|>", mutation_scale=5, lw=0.8,
                                 color=c, zorder=7))


def icon_station(ax, cx, cy, s, c):
    w, h, yb = 0.42 * s, 0.24 * s, cy - 0.36 * s
    ax.add_patch(Rectangle((cx - w / 2, yb), w, h, fc=c, ec="none", zorder=5))
    ax.add_patch(Polygon([(cx - w / 2 - 0.04 * s, yb + h), (cx + w / 2 + 0.04 * s, yb + h),
                          (cx, yb + h + 0.12 * s)], fc=c, ec="none", zorder=5))
    ax.add_patch(Rectangle((cx - 0.13 * s, yb), 0.08 * s, 0.13 * s, fc="white", ec="none", zorder=6))
    ax.add_patch(Rectangle((cx + 0.04 * s, yb + 0.09 * s), 0.09 * s, 0.07 * s, fc="white", ec="none", zorder=6))
    mx, top = cx + 0.12 * s, cy + 0.36 * s
    ax.add_line(Line2D([mx, mx], [yb + h + 0.05 * s, top], color=c, lw=1.0, zorder=5))
    ax.add_patch(Polygon([(mx - 0.08 * s, top), (mx + 0.08 * s, top), (mx + 0.03 * s, top - 0.07 * s),
                          (mx - 0.03 * s, top - 0.07 * s)], fc=c, ec="none", zorder=5))
    for dx, dy in [(-0.30, 0.22), (-0.17, 0.33), (-0.33, 0.02), (0.33, 0.28), (-0.05, 0.40)]:
        ax.add_patch(Circle((cx + dx * s, cy + dy * s), 0.025 * s, fc="#7A7A7A", ec="none", zorder=5))


def icon_computer(ax, cx, cy, s, c):
    w, h = 0.74 * s, 0.48 * s
    x0, y0 = cx - w / 2, cy - h / 2 + 0.08 * s
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.025", fc=c, ec="none",
                                zorder=5))
    ax.add_patch(Rectangle((x0 + 0.05 * s, y0 + 0.05 * s), w - 0.10 * s, h - 0.10 * s, fc="white", ec="none",
                           zorder=6))
    ax.add_patch(Polygon([(cx - 0.06 * s, y0), (cx + 0.06 * s, y0), (cx + 0.10 * s, y0 - 0.11 * s),
                          (cx - 0.10 * s, y0 - 0.11 * s)], fc=c, ec="none", zorder=5))
    ax.add_line(Line2D([cx - 0.20 * s, cx + 0.20 * s], [y0 - 0.11 * s, y0 - 0.11 * s], color=c, lw=1.2, zorder=5))
    for dx in (-0.20, 0.0, 0.20):            # an ensemble of small trees on the screen
        tx, ty = cx + dx * s, y0 + h - 0.11 * s
        for kx, ky in ((tx - 0.06 * s, ty - 0.12 * s), (tx + 0.06 * s, ty - 0.12 * s)):
            ax.add_line(Line2D([tx, kx], [ty, ky], color=c, lw=0.6, zorder=7))
            ax.add_patch(Circle((kx, ky), 0.022 * s, fc=c, ec="none", zorder=7))
        ax.add_patch(Circle((tx, ty), 0.026 * s, fc=c, ec="none", zorder=7))


# ----------------------------------------------------------------------------- data panels
def draw_map(fig, rect, stats):
    lon0, lon1, lat0, lat1 = EXT
    ax = fig.add_axes(rect)
    e = edgar_grid()
    lg = np.where(e > 0, np.log10(np.maximum(e, 1e-12)), np.nan)
    vmin, vmax = np.nanpercentile(lg, [5, 99.7])
    ax.pcolormesh(np.linspace(lon0, lon1, e.shape[1] + 1), np.linspace(lat0, lat1, e.shape[0] + 1), lg,
                  cmap="Greys", vmin=vmin, vmax=vmax + 1.6, shading="flat", rasterized=True, zorder=1)
    f = fire_points()
    inmap = f["longitude"].between(lon0, lon1) & f["latitude"].between(lat0, lat1)
    ax.scatter(f["longitude"][inmap], f["latitude"][inmap], s=1.6, c=COL["fire"], alpha=0.6, lw=0, zorder=3,
               rasterized=True)
    ax.add_patch(Rectangle((BOX["lon_min"], BOX["lat_min"]), BOX["lon_max"] - BOX["lon_min"],
                           BOX["lat_max"] - BOX["lat_min"], fill=False, ec=COL["fire_dark"], lw=0.9,
                           ls=(0, (3, 1.5)), zorder=4))
    az = np.linspace(225, 360, 60)
    la, lo = destination(DELHI[0], DELHI[1], az, 400.0)
    ax.plot(np.r_[DELHI[1], lo, DELHI[1]], np.r_[DELHI[0], la, DELHI[0]], color=COL["fire_dark"], lw=0.9,
            ls=(0, (1, 1.3)), zorder=4)
    g = wind_mean()
    g = g[g["lon"].between(lon0 + 0.5, lon1 - 0.5) & g["lat"].between(lat0 + 0.5, lat1 - 0.5)]
    qv = ax.quiver(g["lon"], g["lat"], g["u"], g["v"], color=COL["met"], scale=22, scale_units="inches",
                   width=0.007, headwidth=4, headlength=4.5, headaxislength=4, zorder=5)
    ax.quiverkey(qv, 0.14, 0.06, 5, r"5 m s$^{-1}$", labelpos="N", coordinates="axes", color=COL["met"],
                 labelcolor="black", fontproperties={"size": T7}, labelsep=0.03)
    ax.scatter([DELHI[1]], [DELHI[0]], marker="*", s=80, c="black", ec="white", lw=0.6, zorder=6)
    halo = dict(fc="white", ec="none", pad=0.5, alpha=0.85)
    t1 = ax.text(DELHI[1] + 0.40, DELHI[0] - 0.30, "Delhi", fontsize=T7, ha="left", va="top", zorder=7, bbox=halo)
    t2 = ax.text(BOX["lon_min"] - 0.4, BOX["lat_max"] + 0.22, "Punjab–Haryana box", fontsize=T7,
                 color="black", ha="left", va="bottom", zorder=7, bbox=halo)
    la_k, lo_k = destination(DELHI[0], DELHI[1], 255.0, 400.0)
    t3 = ax.text(71.75, la_k - 0.55, "400 km", fontsize=T7, color="black", ha="center", va="center",
                 zorder=7, bbox=halo)
    CHECK.extend([(t1, None), (t2, None), (t3, None)])
    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.set_aspect(1 / np.cos(np.deg2rad(0.5 * (lat0 + lat1))))
    ax.set_xticks([72, 76, 80])
    ax.set_xticklabels(["72°E", "76°E", "80°E"])
    ax.set_yticks([26, 30])
    ax.set_yticklabels(["26°N", "30°N"])
    ax.tick_params(labelsize=T7, length=2, pad=1.5)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.6)
    inbox = (f["longitude"].between(BOX["lon_min"], BOX["lon_max"])
             & f["latitude"].between(BOX["lat_min"], BOX["lat_max"]))
    stats["map"] = {"fires_in_map": int(inmap.sum()), "fires_in_box": int(inbox.sum()),
                    "wind_hours_per_point": int(g["n"].min()),
                    "wind_speed_max": round(float(np.hypot(g["u"], g["v"]).max()), 2),
                    "wind_28N_76E": g.loc[(g["lat"] == 28) & (g["lon"] == 76), ["u", "v"]].round(2).to_dict("records")}
    return ax


def draw_fan(fig, rect, rows, stats):
    ax = fig.add_axes(rect)
    pm = load_city()["pm25"]
    hist = pm.loc[ISSUE - pd.Timedelta(days=HIST_DAYS - 1):ISSUE]
    x_hist = hist.index.day.to_numpy()
    ax.axhline(120, color=COL["vp"], lw=0.8, ls=(0, (1, 1.5)), zorder=1)
    ax.axhline(250, color=COL["sev"], lw=0.8, ls=(0, (4, 2)), zorder=1)
    CHECK.append((ax.text(x_hist[0] - 0.45, 116, "very poor", fontsize=T7, va="top", ha="left"), None))
    CHECK.append((ax.text(x_hist[0] - 0.45, 254, "severe", fontsize=T7, va="bottom", ha="left"), None))
    xi = ISSUE.day + 0.5
    ax.axvline(xi, color=COL["muted"], lw=0.7, zorder=1)
    CHECK.append((ax.text(xi + 0.12, 650, "issue", fontsize=T7, ha="left", va="top"), None))
    ax.plot(x_hist, hist.to_numpy(), color="black", lw=1.1, marker="o", ms=2.4, zorder=5)
    obs = []
    for r in rows:
        x = ISSUE.day + r["h"]
        q = r["q"]
        for (a, b), alpha in (((0, 18), 0.25), ((1, 17), 0.45), ((4, 14), 0.80)):
            ax.add_patch(Rectangle((x - 0.32, q[a]), 0.64, q[b] - q[a], fc=COL["model"], alpha=alpha, ec="none",
                                   zorder=3))
        ax.plot([x - 0.32, x + 0.32], [q[9], q[9]], color="white", lw=1.3, zorder=4)
        obs.append(r["y"])
    xo = ISSUE.day + np.arange(1, 4)
    ax.plot(np.r_[x_hist[-1], xo], np.r_[hist.iloc[-1], obs], color="black", lw=0.8, ls=(0, (1.5, 1.5)), zorder=5)
    ax.plot(xo, obs, ls="none", marker="o", ms=3.2, mfc="white", mec="black", mew=0.9, zorder=6)
    ax.set_xlim(x_hist[0] - 0.6, xo[-1] + 0.6)
    ax.set_ylim(0, 660)
    ax.set_xticks([7, 10, 13, 16])
    ax.set_yticks([0, 200, 400, 600])
    ax.tick_params(labelsize=T7, length=2.5, pad=1.5)
    ax.set_xlabel("November 2024", fontsize=T7, labelpad=1.5)
    ax.set_ylabel(r"PM$_{2.5}$ (µg m$^{-3}$)", fontsize=T7, labelpad=2)
    hdl = [Line2D([], [], color="black", lw=1.1, marker="o", ms=2.4, label="observed"),
           Patch(fc=COL["model"], alpha=0.55, ec="none", label="forecast")]
    lg = ax.legend(handles=hdl, loc="upper left", fontsize=T7, handlelength=1.3, borderaxespad=0.1,
                   labelspacing=0.25, handletextpad=0.4, bbox_to_anchor=(0.0, 1.03))
    CHECK.append((lg, None))
    stats["fan"] = {"history": {str(k.date()): round(float(v), 1) for k, v in hist.items()},
                    "rows": [{k: (np.round(v, 1).tolist() if k == "q" else v) for k, v in r.items()} for r in rows]}
    return ax


def draw_bars(fig, rect, rows):
    ax = fig.add_axes(rect)
    x = np.arange(1, 4)
    p = [r["p250"] for r in rows]
    ps = [r["pstar"] for r in rows]
    ax.bar(x, p, width=0.55, color=COL["model"], alpha=0.85, zorder=2)
    for xi, pi, si in zip(x, p, ps):
        ax.plot([xi - 0.38, xi + 0.38], [si, si], color="black", lw=1.2, zorder=3)
        CHECK.append((ax.text(xi, max(pi, si) + 0.05, f"{pi:.2f}", fontsize=T7, ha="center", va="bottom"), None))
    CHECK.append((ax.text(3.45, ps[-1], r"$p^*$", fontsize=T7, ha="left", va="center"), None))
    ax.set_xlim(0.45, 3.75)
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"D+{h}" for h in x])
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.tick_params(labelsize=T7, length=2.5, pad=1.5)
    ax.set_ylabel("P(severe)", fontsize=T7, labelpad=2)
    return ax


# ----------------------------------------------------------------------------- layout check
def check_layout(fig):
    """Fail if a registered text leaves its container box, or two texts of the canvas and panels overlap."""
    r = fig.canvas.get_renderer()
    boxes, problems = [], []
    inch = fig.dpi
    for t, box in CHECK:
        bb = t.get_window_extent(r)
        x0, y0, x1, y1 = bb.x0 / inch, bb.y0 / inch, bb.x1 / inch, bb.y1 / inch
        label = t.get_text() if hasattr(t, "get_text") else "legend"
        if box is not None:
            bx0, by0, bx1, by1 = box
            if x0 < bx0 - 0.005 or x1 > bx1 + 0.005 or y0 < by0 - 0.005 or y1 > by1 + 0.005:
                problems.append(f"outside its box: {label[:40]!r} {np.round([x0, y0, x1, y1], 2)} in {box}")
        if x0 < 0 or y0 < 0 or x1 > W + 1e-3 or y1 > H + 1e-3:
            problems.append(f"outside the figure: {label[:40]!r}")
        boxes.append((label[:30], (x0, y0, x1, y1)))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (a, (ax0, ay0, ax1, ay1)), (b, (bx0, by0, bx1, by1)) = boxes[i], boxes[j]
            if min(ax1, bx1) - max(ax0, bx0) > 0.01 and min(ay1, by1) - max(ay0, by0) > 0.01:
                problems.append(f"overlap: {a!r} / {b!r}")
    return problems



def warning_text(rows):
    """Describe, from the drawn forecasts, which target days were warned (P(C > 250) >= p*) and which were severe."""
    warned = [f"D+{r['h']}" for r in rows if r["p250"] >= r["pstar"]]
    missed = [f"D+{r['h']}" for r in rows if r["p250"] < r["pstar"]]
    severe = sum(r["y"] > 250 for r in rows)
    sev = {3: "all three days\nwere severe", 0: "none was severe"}.get(severe, f"{severe} of 3 days\nwere severe")
    if not missed:
        return "issued for all three\ndays; " + sev
    if not warned:
        return "issued for none of the\nthree days; " + sev
    return ("issued for " + " and\n".join(warned) + " but not " + " and ".join(missed) + ";\n" + sev)

def main():
    apply_style()
    stats = {"issue": str(ISSUE.date()), "fire_days": FIRE_DAYS}
    fig = plt.figure(figsize=(W, H))
    cv = fig.add_axes([0, 0, 1, 1])
    cv.set_xlim(0, W)
    cv.set_ylim(0, H)
    cv.axis("off")

    def rect(x, y, w, h):
        return [x / W, y / H, w / W, h / H]

    xO, wO, xL, wL, xR, wR = 0.02, 2.08, 2.22, 1.78, 4.12, 1.88
    yP0, yH, hH = 0.74, H - 0.30, 0.28
    pan_top = yH - 0.05
    for x, w in ((xO, wO), (xL, wL), (xR, wR)):
        rbox(cv, x, yP0, w, pan_top - yP0, COL["panel"], r=0.08, z=0)
    for x0, x1 in ((xO + wO, xL), (xL + wL, xR)):     # flow marks between the panels
        xm, ym = 0.5 * (x0 + x1), 0.5 * (yP0 + pan_top)
        cv.add_patch(Polygon([(xm - 0.04, ym - 0.11), (xm + 0.045, ym), (xm - 0.04, ym + 0.11)], fc=COL["line"],
                             ec="none", zorder=3))
    for k, (x, w, lab) in enumerate(((xO, wO, "Observe"), (xL, wL, "Learn"), (xR, wR, "Warn"))):
        chevron(cv, x, yH, w + (0.10 if k < 2 else 0), hH, 0.10, COL["head"], notch=k > 0)
        xc = x + 0.20 + (0.06 if k else 0)
        cv.add_patch(Circle((xc, yH + hH / 2), 0.095, fc="white", ec=COL["line"], lw=0.8, zorder=3))
        text(cv, xc, yH + hH / 2, str(k + 1), size=T8, ha="center", va="center", fontweight="bold")
        text(cv, xc + 0.15, yH + hH / 2, lab, size=T9, va="center", fontweight="bold")

    # ---------------------------------------------------------------- 1 Observe
    obs_box = (xO, yP0, xO + wO, pan_top)
    seq_text(fig, cv, xO + 0.08, pan_top - 0.06,
             [("● ", COL["fire"]), ("fires 4–13 Nov, ", COL["ink"]), ("➝ ", COL["met"]),
              ("wind 13 Nov,", COL["ink"])], box=obs_box)
    seq_text(fig, cv, xO + 0.08, pan_top - 0.20, [("■ ", "#9A9A9A"), ("emissions", COL["ink"])], box=obs_box)
    map_w = 1.60
    map_h = map_w / ((EXT[1] - EXT[0]) * np.cos(np.deg2rad(29.0)) / (EXT[3] - EXT[2]))
    map_top = pan_top - 0.44
    draw_map(fig, rect(xO + 0.38, map_top - map_h, map_w, map_h), stats)
    cards = (("Satellite fires", COL["fire"], "MODIS fires, NASA\nFIRMS: counts in box\nand sector, radiative\npower in the box"),
             ("Weather model", COL["met"], "ECMWF ERA5 for training,\nIFS forecasts in\noperation: wind, mixing\nheight, humidity"),
             ("Ground stations", COL["ground"], "37 stations (CPCB),\nhourly PM$_{2.5}$, seven\nco-pollutants, weather;\ndaily city means"))
    card_h, gap = 0.80, 0.05
    y_top = map_top - map_h - 0.24
    for i, (title, c, body) in enumerate(cards):
        yt = y_top - i * (card_h + gap)
        cb = rbox(cv, xO + 0.06, yt - card_h, wO - 0.12, card_h, "white", ec=COL["edge"], lw=0.6, r=0.05, z=1)
        cx, cy = xO + 0.29, yt - card_h / 2
        if i == 0:
            icon_satellite(cv, cx, cy + 0.07, 0.40, c)
        elif i == 1:
            icon_globe(cv, cx, cy - 0.02, 0.14, c)
        else:
            icon_station(cv, cx, cy, 0.40, c)
        text(cv, xO + 0.53, yt - 0.04, title, size=T8, fontweight="bold", box=cb)
        text(cv, xO + 0.53, yt - 0.21, body, size=T7, box=cb)
    stats["layout"] = {"observe_cards_bottom": round(y_top - 3 * card_h - 2 * gap, 3), "panel_bottom": yP0}

    # ---------------------------------------------------------------- 2 Learn
    xi, wi = xL + 0.07, wL - 0.14
    a_top, a_h = pan_top - 0.07, 2.30
    ab = rbox(cv, xi, a_top - a_h, wi, a_h, "white", ec=COL["edge"], lw=0.6, r=0.05, z=1)
    text(cv, xi + 0.08, a_top - 0.05, "Predictors,\nend of day D", size=T8, fontweight="bold", box=ab)
    items = ((COL["ground"], "PM$_{2.5}$ of the past\n7 days, spread and\nmaximum"),
             (COL["ground"], "other pollutants,\nweather"),
             (COL["met"], "log ventilation\n$V = U_{10}\,$BLH, humidity\nfactor, rain"),
             (COL["fire"], "fire counts and power"),
             (COL["cal"], "season, weekday,\nDiwali"))
    yy = a_top - 0.42
    for c, s in items:
        cv.add_patch(Rectangle((xi + 0.09, yy - 0.085), 0.065, 0.065, fc=c, ec="none", zorder=8))
        text(cv, xi + 0.20, yy, s, size=T7, box=ab)
        yy -= 0.142 * (s.count("\n") + 1) + 0.03
    text(cv, xi + wi - 0.08, a_top - a_h + 0.05, "83 to 87 predictors", size=T7, ha="right", va="bottom",
         style="italic", box=ab)
    b_top = a_top - a_h - 0.14
    down_arrow(cv, xL + wL / 2, a_top - a_h, b_top, COL["line"])
    b_h = 1.30
    bb = rbox(cv, xi, b_top - b_h, wi, b_h, COL["tint"], ec=COL["model"], lw=1.2, r=0.05, z=1)
    icon_computer(cv, xi + wi - 0.29, b_top - 0.24, 0.46, COL["model"])
    text(cv, xi + 0.08, b_top - 0.05, "LightGBM-log", size=T8, fontweight="bold", box=bb)
    text(cv, xi + 0.08, b_top - 0.22, "quantile\nregression", size=T7, box=bb)
    text(cv, xi + 0.08, b_top - 0.55, "19 quantiles of log PM$_{2.5}$,\npinball loss, 600 trees,\n"
         "two seeds, refit every\nyear; 1.4–2.0 min per\nyear and lead on a\nlaptop CPU", size=T7, box=bb)
    c_top = b_top - b_h - 0.14
    down_arrow(cv, xL + wL / 2, b_top - b_h, c_top, COL["model"])
    c_h = c_top - (yP0 + 0.07)
    cb = rbox(cv, xi, c_top - c_h, wi, c_h, COL["tint"], ec=COL["model"], lw=1.2, r=0.05, z=1)
    text(cv, xi + 0.08, c_top - 0.05, "Conformal\ncalibration", size=T8, fontweight="bold", box=cb)
    text(cv, xi + 0.08, c_top - 0.40, "offsets from last year's\nerrors, updated daily:", size=T7, box=cb)
    text(cv, xi + 0.08, c_top - 0.70, "$d_k \\leftarrow d_k$\n$\\quad+\\,\\eta\\,(\\mathbf{1}\\{y > q_k\\} - 1 + \\tau_k)$",
         size=T7, box=cb)

    # ---------------------------------------------------------------- 3 Warn
    warn_box = (xR, yP0, xR + wR, pan_top)
    text(cv, xR + 0.08, pan_top - 0.06, "Issued 13 Nov 2024,\nIFS weather", size=T7, box=warn_box)
    fan_l, fan_w = xR + 0.42, wR - 0.49
    fan_top, fan_h = pan_top - 0.52, 1.42
    rows = forecast_rows()
    draw_fan(fig, rect(fan_l, fan_top - fan_h, fan_w, fan_h), rows, stats)
    bar_top, bar_h = fan_top - fan_h - 0.42, 0.90
    draw_bars(fig, rect(fan_l, bar_top - bar_h, fan_w, bar_h), rows)
    k_top = bar_top - bar_h - 0.30
    k_h = k_top - (yP0 + 0.07)
    kb = rbox(cv, xR + 0.07, k_top - k_h, wR - 0.14, k_h, "white", ec=COL["edge"], lw=0.6, r=0.05, z=1)
    ty = k_top - k_h / 2
    cv.add_patch(Polygon([(xR + 0.15, ty - 0.10), (xR + 0.39, ty - 0.10), (xR + 0.27, ty + 0.12)], fc=COL["lamp"],
                         ec=COL["line"], lw=0.7, joinstyle="round", zorder=8))
    text(cv, xR + 0.27, ty + 0.06, "!", size=T7, ha="center", fontweight="bold")
    text(cv, xR + 0.45, ty, "Warning when P ≥ $p^*$:\n" + warning_text(rows), size=T7, va="center", box=kb)

    # ---------------------------------------------------------------- design strip
    t0, t1 = pd.Timestamp("2018-01-01"), pd.Timestamp("2026-10-01")
    xa, xb, yb, hb = 0.90, 5.62, 0.22, 0.11

    def tx(t):
        return xa + (xb - xa) * (pd.Timestamp(t) - t0) / (t1 - t0)
    segs = (("2018-01-01", "2021-01-01", COL["edge"], "rolling-origin training\nfrom 2018"),
            ("2021-01-01", "2024-01-01", COL["muted"], "validation:\nselection only"),
            ("2024-01-01", "2026-10-01", COL["line"], "test: 999 days ERA5,\n919 days IFS"))
    for a, b, c, lab in segs:
        cv.add_patch(Rectangle((tx(a), yb), tx(b) - tx(a), hb, fc=c, ec="white", lw=0.8, zorder=3))
        text(cv, 0.5 * (tx(a) + tx(b)), yb + hb + 0.04, lab, size=T7, ha="center", va="bottom")
    for t, lab in (("2018-01-01", "2018"), ("2021-01-01", "2021"), ("2024-01-01", "2024"),
                   ("2026-10-01", "Sep 2026")):
        text(cv, tx(t), yb - 0.03, lab, size=T7, ha="center", va="top")
    text(cv, 0.06, yb + hb / 2, "Design", size=T8, va="center", fontweight="bold")

    out = ROOT / "manuscript" / "figures" / "fig0_schematic.png"
    fig.savefig(out, dpi=400)
    problems = check_layout(fig)
    stats["layout"]["problems"] = problems
    (MAIN_DIR / "fig_schematic_stats.json" if MAIN_DIR != RESULTS / "main" else RESULTS / "fig_schematic_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps({k: v for k, v in stats.items() if k != "fan"}, indent=1, default=str))
    print("p250", [round(r["p250"], 3) for r in rows], "pstar", [r["pstar"] for r in rows],
          "y", [round(r["y"], 1) for r in rows])
    print("saved", out)
    if problems:
        print("LAYOUT PROBLEMS:\n  " + "\n  ".join(problems).encode("ascii", "backslashreplace").decode())
        sys.exit(1)


if __name__ == "__main__":
    # optional argument: a results directory laid out like results/main (e.g. results/revision/hw)
    if len(sys.argv) > 1:
        MAIN_DIR = Path(sys.argv[1])
    main()
