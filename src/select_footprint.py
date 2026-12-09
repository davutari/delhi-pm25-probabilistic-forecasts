"""Apply the stage-2 rule, fixed before the screening, and write the selected footprint variant.

A variant qualifies if, in winter 2021-2023 (pp, CQR+ACI), it lowers the CRPS of LightGBM-log by at least 2 % at
h = 2 and at h = 3; of the qualifying variants the one with the lowest mean winter CRPS over h = 2 and 3 is chosen.
Writes results/footprint_val/selected.json ({"variant": null} if none qualifies).

Usage: python -I src/select_footprint.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "results" / "footprint_val"


def main():
    t = pd.read_csv(VAL / "tests.csv")
    t = t[(t["calibration"] == "cqr_aci") & (t["season"] == "winter") & (t["mode"] == "pp")]
    rows = []
    for v, g in t.groupby("variant"):
        rel = g.set_index("h")["rel_change"]
        rows.append({"variant": v, **{f"rel_h{h}": float(rel.get(h, float("nan"))) for h in (1, 2, 3)},
                     "qualifies": bool(rel.get(2, 0.0) <= -0.02 and rel.get(3, 0.0) <= -0.02),
                     "mean_crps_h23": float(g[g["h"].isin([2, 3])]["crps_fp"].mean())})
    df = pd.DataFrame(rows).sort_values("mean_crps_h23")
    ok = df[df["qualifies"]]
    sel = None if ok.empty else str(ok.iloc[0]["variant"])
    (VAL / "selected.json").write_text(json.dumps({"variant": sel, "table": df.to_dict("records")}, indent=2))
    print(df.round(4).to_string(index=False))
    print("selected:", sel)


if __name__ == "__main__":
    main()
