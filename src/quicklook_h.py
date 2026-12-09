"""Interim scores for one lead time as soon as its main run has finished, with the calibration of analyze_main.

Prints the test scores of the calibrated learners (CRPS, MAE, interval coverage, Brier skill) for ERA5 and IFS
meteorology, and Diebold-Mariano tests of VentBox-CQR against each learner. The final numbers come from
analyze_main; this script only gives an early look and writes nothing into results/main.

Usage: python -I src/quicklook_h.py <h> [main_dir]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import (calibrate, choose_pstar, clim_prob, crps_from_quantiles, dm_test, evaluate,  # noqa: E402
                          exceed_prob, select_eta)
from common import RESULTS, THRESHOLDS, load_city  # noqa: E402


def main(h, main_dir=None):
    h = int(h)
    main_dir = Path(main_dir) if main_dir else RESULTS / "main"
    meta = json.loads((main_dir / "meta.json").read_text())
    taus = np.array(meta["taus"])
    theta = meta["theta"][str(h)]
    allobs = load_city()["pm25"]
    allobs = allobs[allobs.index >= pd.Timestamp("2018-01-01")].dropna()
    names = [n for n in ("log", "qrf", "vbox", "cnnbilstm", "tide") if (main_dir / f"raw_{n}_h{h}.parquet").exists()]
    tables, pstars = {}, {}
    for name in names:
        r = pd.read_parquet(main_dir / f"raw_{name}_h{h}.parquet")

        def source(Y, mode, r=r):
            prev = r[(r["year"] == Y - 1) & (r["mode"] == mode)]
            if mode == "nwp" and len(prev) < 100:
                prev = r[(r["year"] == Y - 1) & (r["mode"] == "pp")]
            return prev

        best = select_eta(r, name, theta, taus, source)
        vq = best[2][[f"q{k}" for k in range(len(taus))]].to_numpy()
        pstars[name] = {int(c): choose_pstar(best[2]["y"].to_numpy(), exceed_prob(vq, taus, c), c) for c in THRESHOLDS}
        print(f"{name}: eta {best[0]} (grid up to {max(best[3])}) validation CRPS {best[1]:.3f} "
              f"warning levels {pstars[name]}")
        for mode in ("pp", "nwp"):
            rm = r[r["mode"] == mode]
            if mode == "nwp":
                rm = pd.concat([r[(r["mode"] == "pp") & (r["year"] == 2023)], rm])
            cal = calibrate(rm, name, theta, taus, best[0], lambda Y, mode=mode: source(Y, mode))
            cal = cal[cal["year"] >= 2024]
            if mode == "nwp":
                cal = cal[cal["target"] >= pd.Timestamp(meta["nwp_start"])]
            tables[(name, mode)] = cal.sort_values("issue").reset_index(drop=True)
    rows = []
    for (name, mode), sel in tables.items():
        train = allobs[allobs.index < pd.Timestamp("2024-01-01")]
        tdoy = sel["target"].dt.dayofyear.to_numpy()
        clim_ref = {int(c): clim_prob(train.to_numpy(), train.index.dayofyear.to_numpy(), tdoy, c) for c in THRESHOLDS}
        pers = allobs.reindex(sel["issue"]).to_numpy()
        r, _, _, _ = evaluate(sel, taus, clim_ref, pers, pstars[name])
        r.update({"learner": name, "mode": mode})
        rows.append(r)
    res = pd.DataFrame(rows)
    cols = ["learner", "mode", "n", "mae", "crps", "picp80", "picp90", "bss_120", "bss_250", "auc_250", "csi_250",
            "w_csi_120", "w_csi_250", "w_pod_250", "w_far_250", "w_hits_250", "w_misses_250", "w_false_alarms_250"]
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(res[[c for c in cols if c in res]].sort_values(["mode", "crps"]).to_string(index=False))
    for mode in ("pp", "nwp"):
        A = tables.get(("vbox", mode))
        for other in names:
            B = tables.get((other, mode))
            if other == "vbox" or A is None or B is None:
                continue
            m = A.merge(B, on=["issue", "target", "y"], suffixes=("_a", "_b")).sort_values("issue")
            yv = m["y"].to_numpy()
            qa = m[[f"q{k}_a" for k in range(len(taus))]].to_numpy()
            qb = m[[f"q{k}_b" for k in range(len(taus))]].to_numpy()
            ca, cb = crps_from_quantiles(yv, qa, taus), crps_from_quantiles(yv, qb, taus)
            d, _, p = dm_test(ca, cb, h)
            out = f"{mode} vbox-{other}: n {len(yv)} dCRPS {d:.3f} ({100 * d / cb.mean():.1f} %) p {p:.4f}"
            for c in THRESHOLDS:
                o = yv > c
                la, lb = (exceed_prob(qa, taus, c) - o) ** 2, (exceed_prob(qb, taus, c) - o) ** 2
                db, _, pb = dm_test(la, lb, h)
                out += f" | dBS{int(c)} {db:.4f} p {pb:.3f}"
            print(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
