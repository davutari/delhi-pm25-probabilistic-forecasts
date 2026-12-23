"""Winter slope of log PM2.5 on log effective ventilation for several p, including V(1).

Same data, days and least-squares fit as src/fig_data.py (October to February 2018 to 2023, 10 m wind, floor
100 m2 s-1). Writes results/revision2/misc/slope_v1.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from fig_data import ventilation, load_hourly_matrices, WINTER  # noqa: E402
from common import load_city  # noqa: E402

city = load_city()
pm = city["pm25"]
vc = load_hourly_matrices()["vc10"]
idx = pm.index
train = (idx >= "2018-01-01") & (idx <= "2023-12-31")
win = idx.month.isin(WINTER)
logc = np.log(pm.to_numpy())
out = {}
for p in (-1.0, -0.1, 0.0, 0.5, 1.0):
    V = ventilation(vc, p).to_numpy()
    sel = train & win & np.isfinite(V) & np.isfinite(logc)
    slope, icpt = np.polyfit(np.log(V[sel]), logc[sel], 1)
    out[str(p)] = {"slope": round(float(slope), 3), "n": int(sel.sum())}
print(out)
dst = SRC.parent / "results" / "revision2" / "misc" / "slope_v1.json"
dst.write_text(json.dumps(out, indent=1))
