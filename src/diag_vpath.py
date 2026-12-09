"""Diagnostic: how much of the loss of VentBox-CQR from ERA5 to IFS meteorology passes through the transform.

On the target days with IFS forecasts, three versions of VentBox-CQR are scored on the same days:
  pp      ERA5 meteorology of the target day in the features and in the transform (perfect prognosis)
  hybrid  IFS forecasts in the features, ERA5 ventilation V and humidity factor G in the transform
  nwp     IFS forecasts in the features and in the transform (operational)
LightGBM-log has only the feature path and is scored with ERA5 and with IFS meteorology. The hybrid is a
diagnostic and not a forecast, because it uses the ERA5 meteorology of the target day. The calibration, the step
eta and theta are those of analyze_main (results/main/etas.json and meta.json). Also reports the error of the
forecast log ventilation against ERA5 on the same days.

Usage: python -I src/diag_vpath.py [main_dir]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import calibrate, crps_from_quantiles, exceed_prob  # noqa: E402
from common import RESULTS  # noqa: E402


def calibrated(r, name, theta, taus, eta, nwp_start):
    """Calibrated test-period tables of one learner for ERA5 ('pp') and IFS ('nwp') rows, as in analyze_main."""
    def source(Y, mode):
        prev = r[(r["year"] == Y - 1) & (r["mode"] == mode)]
        if mode == "nwp" and len(prev) < 100:
            prev = r[(r["year"] == Y - 1) & (r["mode"] == "pp")]
        return prev

    out = {}
    for mode in ("pp", "nwp"):
        rm = r[r["mode"] == mode]
        if mode == "nwp":
            rm = pd.concat([r[(r["mode"] == "pp") & (r["year"] == 2023)], rm])
        cal = calibrate(rm, name, theta, taus, eta, lambda Y, mode=mode: source(Y, mode))
        cal = cal[(cal["year"] >= 2024) & (cal["target"] >= pd.Timestamp(nwp_start))]
        out[mode] = cal.set_index(["issue", "target"]).sort_index()
    return out


def scores(cal, taus, days):
    c = cal.loc[days]
    y = c["y"].to_numpy()
    q = c[[f"q{k}" for k in range(len(taus))]].to_numpy()
    res = {"crps": float(crps_from_quantiles(y, q, taus).mean())}
    for thr in (120, 250):
        res[f"bs{thr}"] = float(np.mean((exceed_prob(q, taus, thr) - (y > thr)) ** 2))
    return res


def main(main_dir=None):
    main_dir = Path(main_dir) if main_dir else RESULTS / "main"
    meta = json.loads((main_dir / "meta.json").read_text())
    etas = json.loads((main_dir / "etas.json").read_text())
    taus = np.array(meta["taus"])
    rows, verr = [], []
    for h in (1, 2, 3):
        theta = meta["theta"][str(h)]
        rv = pd.read_parquet(main_dir / f"raw_vbox_h{h}.parquet")
        rl = pd.read_parquet(main_dir / f"raw_log_h{h}.parquet")
        # hybrid: the IFS rows keep their learner quantiles but take V and G of the ERA5 row of the same issue day
        pp = rv[rv["mode"] == "pp"].set_index(["issue", "target"])[["V", "G"]]
        hy = rv.copy()
        nw = hy["mode"] == "nwp"
        key = pd.MultiIndex.from_frame(hy.loc[nw, ["issue", "target"]])
        hy.loc[nw, "V"] = pp["V"].reindex(key).to_numpy()
        hy.loc[nw, "G"] = pp["G"].reindex(key).to_numpy()
        hy = hy[~(nw & hy["V"].isna())]
        lv = np.log(rv.loc[nw, "V"].to_numpy()) - np.log(pp["V"].reindex(key).to_numpy())
        lv = lv[np.isfinite(lv)]
        verr.append({"h": h, "n": len(lv), "bias_lnV": float(lv.mean()), "sd_lnV": float(lv.std(ddof=1)),
                     "alpha": theta["alpha"], "kappa": theta["kappa"]})
        cv = calibrated(rv, "vbox", theta, taus, etas[f"vbox_h{h}"], meta["nwp_start"])
        ch = calibrated(hy, "vbox", theta, taus, etas[f"vbox_h{h}"], meta["nwp_start"])
        cl = calibrated(rl, "log", theta, taus, etas[f"log_h{h}"], meta["nwp_start"])
        days = cv["pp"].index.intersection(cv["nwp"].index).intersection(ch["nwp"].index)
        days = days.intersection(cl["pp"].index).intersection(cl["nwp"].index)
        for name, cal in (("vbox_pp", cv["pp"]), ("vbox_hybrid", ch["nwp"]), ("vbox_nwp", cv["nwp"]),
                          ("log_pp", cl["pp"]), ("log_nwp", cl["nwp"])):
            rows.append({"h": h, "version": name, "n": len(days), **scores(cal, taus, days)})
    res = pd.DataFrame(rows)
    out = main_dir / "diag_vpath.csv"
    res.to_csv(out, index=False)
    with pd.option_context("display.width", 160, "display.precision", 4):
        print(res.to_string(index=False))
        print(pd.DataFrame(verr).to_string(index=False))
    for h in (1, 2, 3):
        s = res[res["h"] == h].set_index("version")["crps"]
        gap = s["vbox_nwp"] - s["vbox_pp"]
        via_v = s["vbox_nwp"] - s["vbox_hybrid"]
        print(f"h={h}: vbox loses {gap:.3f} from ERA5 to IFS, {via_v:.3f} of it through V and G in the transform "
              f"({100 * via_v / gap:.0f} %); log loses {s['log_nwp'] - s['log_pp']:.3f}")
    json.dump(verr, open(main_dir / "diag_vpath_verr.json", "w"), indent=1)
    print("written", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
