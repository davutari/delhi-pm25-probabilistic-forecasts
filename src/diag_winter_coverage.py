"""Seasonal coverage of the upper quantile of the chain (LightGBM-log, CQR with ACI): share of days on which the
observed daily mean lay at or below the 0.95 quantile, and the mean forecast probability of exceeding 250 ug/m3
against the observed frequency, for October to February and March to September of the validation years 2021-2023
(ERA5) and of the test period (ERA5 from January 2024, IFS from 15 March 2024). Supplementary section on the
calibration (table S3). Writes results/main/seasonal_coverage.json.  Usage: python src/diag_winter_coverage.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import END, NWP_START, TEST_START, VAL_YEARS, exceed_prob  # noqa: E402
from common import RESULTS  # noqa: E402

WINTER = (10, 11, 12, 1, 2)


def main(main_dir=None):
    main_dir = Path(main_dir) if main_dir else RESULTS / "main"
    taus = np.array(json.loads((main_dir / "meta.json").read_text())["taus"])
    k95 = int(np.argmin(np.abs(taus - 0.95)))
    out = {"learner": "log", "variant": "cqr_aci", "quantile": float(taus[k95]), "rows": []}
    for h in (1, 2, 3):
        for mode, a, b in (("pp", "2021-01-01", "2023-12-31"), ("pp", TEST_START, END), ("nwp", NWP_START, END)):
            cal = pd.read_parquet(main_dir / f"cal_log_h{h}_{mode}_cqr_aci.parquet")
            cal = cal[(cal["target"] >= a) & (cal["target"] <= b)]
            if mode == "pp" and a.startswith("2021"):
                cal = cal[cal["year"].isin(VAL_YEARS)]
            q = cal[[f"q{k}" for k in range(len(taus))]].to_numpy()
            y = cal["y"].to_numpy()
            p250 = exceed_prob(q, taus, 250.0)
            for season, mask in (("Oct-Feb", cal["target"].dt.month.isin(WINTER).to_numpy()),
                                 ("Mar-Sep", ~cal["target"].dt.month.isin(WINTER).to_numpy())):
                out["rows"].append({"h": h, "mode": mode, "period": f"{a[:4]}-{b[:4]}", "season": season,
                                    "n": int(mask.sum()),
                                    "cover_q95": round(float(np.mean(y[mask] <= q[mask, k95])), 4),
                                    "mean_p250": round(float(np.mean(p250[mask])), 4),
                                    "obs_freq_250": round(float(np.mean(y[mask] > 250.0)), 4)})
    (main_dir / "seasonal_coverage.json").write_text(json.dumps(out, indent=1))
    print(pd.DataFrame(out["rows"]).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:2])
