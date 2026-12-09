"""Scores of the main run in the evaluation windows and event definitions of published Delhi forecast systems.

Published references (values in literature/notes/benchmarks_external.csv, with PDF page and table):
  govardhan_pm2021  Govardhan et al. 2024 GMD, WRF-Chem DSS, 2021-10-01..2021-11-30, AQI > 300 (PM2.5 > 120),
                    accuracy, FAR, POD, CSI in %, day 1-3 (Table 4)
  govardhan_w2122   same, 2021-12-01..2022-02-28 (Table 5)
  jayakumar_jan23   Jayakumar et al. 2025 BAMS, DM-Chem, 2023-01-01..2023-01-31, daily mean of all Delhi stations;
                    category severe (PM2.5 > 250) and category very poor (120 < PM2.5 <= 250): accuracy, FAR, CSI;
                    RMSE of the daily mean (Tables 1-2)
  yadav_2324        Yadav et al. 2025 JGR, operational systems, 2023-10-01..2024-01-31, AQI > 300 and > 400,
                    CSI and FAR in %, day 1-3 (Table 3); scored on hourly or 3-hourly values
All windows lie before the archive of IFS forecasts, so the forecasts here use ERA5 for the target days
(perfect prognosis); the years 2021-2023 also served to select theta and eta. Both points favour this study and are
stated with the comparison.

Usage: python -I src/compare_external.py [main_dir]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import crps_from_quantiles  # noqa: E402
from common import RESULTS  # noqa: E402

WINDOWS = {"govardhan_pm2021": ("2021-10-01", "2021-11-30"), "govardhan_w2122": ("2021-12-01", "2022-02-28"),
           "jayakumar_jan23": ("2023-01-01", "2023-01-31"), "yadav_2324": ("2023-10-01", "2024-01-31")}
LEARNERS = ("vbox", "log", "qrf", "cnnbilstm", "tide")


def contingency(obs, fc):
    H = int(np.sum(obs & fc)); M = int(np.sum(obs & ~fc)); F = int(np.sum(~obs & fc)); N = int(np.sum(~obs & ~fc))
    nan = float("nan")
    return {"events": H + M, "forecast_events": H + F,
            "acc": 100.0 * (H + N) / (H + M + F + N),
            "pod": 100.0 * H / (H + M) if H + M else nan,
            "far": 100.0 * F / (H + F) if H + F else nan,
            "csi": 100.0 * H / (H + M + F) if H + M + F else nan}


def main(main_dir=None):
    main_dir = Path(main_dir) if main_dir else RESULTS / "main"
    taus = np.round(np.array(json.loads((main_dir / "meta.json").read_text())["taus"]), 3)
    i50 = list(taus).index(0.5)
    rows = []
    for name in LEARNERS:
        for h in (1, 2, 3):
            f = main_dir / f"cal_{name}_h{h}_pp_cqr_aci.parquet"
            if not f.exists():
                continue
            cal = pd.read_parquet(f)
            for win, (a, b) in WINDOWS.items():
                sel = cal[(cal["target"] >= a) & (cal["target"] <= b)]
                if sel.empty:
                    continue
                y = sel["y"].to_numpy()
                q = sel[[f"q{k}" for k in range(len(taus))]].to_numpy()
                med = q[:, i50]
                base = {"learner": name, "h": h, "window": win, "n": len(y),
                        "rmse": float(np.sqrt(np.mean((med - y) ** 2))), "mae": float(np.mean(np.abs(med - y))),
                        "crps": float(crps_from_quantiles(y, q, taus).mean())}
                for ev, (lo, hi) in {"gt120": (120, np.inf), "gt250": (250, np.inf),
                                     "band120_250": (120, 250)}.items():
                    obs = (y > lo) & (y <= hi)
                    fc = (med > lo) & (med <= hi)
                    rows.append(dict(base, event=ev, **contingency(obs, fc)))
    out = pd.DataFrame(rows)
    out.to_csv(main_dir / "external_windows.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 400, "display.precision", 2):
        for win in WINDOWS:
            sub = out[(out["window"] == win) & (out["learner"].isin(["vbox", "log"]))]
            print("=====", win)
            print(sub[["learner", "h", "event", "n", "events", "acc", "pod", "far", "csi", "rmse"]].to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
