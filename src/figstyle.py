"""Shared matplotlib style for the figures: open frame, three text sizes (9, 8, 7 pt), 400 dpi, Type 42 fonts."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE, MID, SMALL = 9, 8, 7
PAGE_W, COL_W = 7.2, 3.5
# colour-blind safe hues (Okabe-Ito); VentBox is the focal series
# house style (paper-schematics palette, 2026-12-14): text black, strokes grey, the accent blue #0969DA only for
# the chain the paper proposes (fig_results maps the focal hue C["vbox"] to LightGBM-log); no other series is blue
C = {"vbox": "#0969DA", "log": "#BC4C00", "qrf": "#009E73", "cnnbilstm": "#CC79A7", "tide": "#8C6BB1",
     "l2": "#999999", "persistence": "#000000", "climatology": "#E69F00"}
NAMES = {"vbox": "VentBox-CQR", "log": "LightGBM-log", "qrf": "QRF", "cnnbilstm": "CNN-BiLSTM-Att",
         "tide": "TiDE", "l2": "LightGBM-L2", "persistence": "Persistence", "climatology": "Climatology"}
GREY = "#57606A"          # strokes only; text is always black


def apply_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": BASE, "axes.titlesize": BASE, "axes.labelsize": BASE,
        "legend.fontsize": MID, "xtick.labelsize": SMALL, "ytick.labelsize": SMALL,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
        "axes.titleweight": "regular", "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "text.color": "black", "axes.labelcolor": "black", "axes.edgecolor": "#57606A",
        "xtick.color": "#57606A", "ytick.color": "#57606A", "xtick.labelcolor": "black", "ytick.labelcolor": "black",
        "axes.titlecolor": "black", "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.8, "lines.linewidth": 1.2,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3, "ytick.major.size": 3,
    })


def panel_letter(ax, letter, dx=-0.10, dy=1.03):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=BASE + 1, fontweight="bold", va="bottom", ha="right")
