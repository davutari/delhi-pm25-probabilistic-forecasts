"""Shared matplotlib style for the figures: open frame, three text sizes (9, 8, 7 pt), 400 dpi, Type 42 fonts."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE, MID, SMALL = 9, 8, 7
PAGE_W, COL_W = 7.2, 3.5
# colour-blind safe hues (Okabe-Ito); VentBox is the focal series
C = {"vbox": "#D55E00", "log": "#0072B2", "qrf": "#009E73", "cnnbilstm": "#CC79A7", "tide": "#56B4E9",
     "l2": "#999999", "persistence": "#000000", "climatology": "#E69F00"}
NAMES = {"vbox": "VentBox-CQR", "log": "LightGBM-log", "qrf": "QRF", "cnnbilstm": "CNN-BiLSTM-Att",
         "tide": "TiDE", "l2": "LightGBM-L2", "persistence": "Persistence", "climatology": "Climatology"}
GREY = "#555555"


def apply_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": BASE, "axes.titlesize": BASE, "axes.labelsize": BASE,
        "legend.fontsize": MID, "xtick.labelsize": SMALL, "ytick.labelsize": SMALL,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
        "axes.titleweight": "regular", "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.8, "lines.linewidth": 1.2,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3, "ytick.major.size": 3,
    })


def panel_letter(ax, letter, dx=-0.10, dy=1.03):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=BASE + 1, fontweight="bold", va="bottom", ha="right")
