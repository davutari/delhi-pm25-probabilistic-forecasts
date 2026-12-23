"""The fire-feature ablation retested on issue days with observed fires.

After the MODIS archive ended on 31 December 2025 the fire features of later issue days are the climatological fill
of section 2.1, so the ablation contrasts "nofire - full" and "log_nofire - log" of exp_clean_ablation.py are
recomputed on the issue days up to 31 December 2025, over all months and over October to February. The forecasts
are the stored raw forecasts of results/revision/<setting>/ablation, calibrated exactly as in exp_ablation.analyse
(CQR with ACI, step eta of the learner from results/revision/<setting>/etas.json, offsets from the previous year).
The comparison is exploratory: one seed, chosen after the test results; Holm adjustment within each meteorology and
subset over the six tests (two pairs, three lead times).

Usage: python -I src/revision/fire_retest.py [setting, default hw]
Writes results/revision/<setting>/ablation/fire_retest.csv
"""
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "revision"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import exp_ablation as A  # noqa: E402
from analyze_main import calibrate, crps_from_quantiles, dm_test  # noqa: E402
from common import RESULTS  # noqa: E402
from exp_main import NWP_START, TAUS, load_thetas  # noqa: E402
from resample import month_bootstrap  # noqa: E402

PAIRS = (("nofire", "full"), ("log_nofire", "log"))
OBS_END = pd.Timestamp("2025-12-31")
WINTER = (10, 11, 12, 1, 2)


def cal_forecasts(raw, learner, theta_d, eta, mode):
    rm = raw[raw["mode"] == mode]
    if mode == "nwp":
        rm = pd.concat([raw[(raw["mode"] == "pp") & (raw["year"] == 2023)], rm])

    def source(Y):
        prev = raw[(raw["year"] == Y - 1) & (raw["mode"] == mode)]
        if mode == "nwp" and len(prev) < 100:
            prev = raw[(raw["year"] == Y - 1) & (raw["mode"] == "pp")]
        return prev
    cal = calibrate(rm, learner, theta_d, TAUS, eta, source)
    cal = cal[cal["year"] >= 2024]
    if mode == "nwp":
        cal = cal[cal["target"] >= pd.Timestamp(NWP_START)]
    return cal.sort_values("issue").reset_index(drop=True)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main(setting="hw"):
    d = RESULTS / "revision" / setting / "ablation"
    thetas = load_thetas("level", True, "")
    eta_file = RESULTS / "revision" / setting / "etas.json"
    etas = json.loads((eta_file if eta_file.exists() else RESULTS / "main" / "etas.json").read_text())
    store = {}
    for v in sorted({x for pair in PAIRS for x in pair}):
        for h in (1, 2, 3):
            learner, theta_d, _ = A.variant_setup(v, thetas[h])
            raw = pd.read_parquet(d / f"raw_{v}_h{h}.parquet")
            for mode in ("pp", "nwp"):
                store[(v, h, mode)] = cal_forecasts(raw, learner, theta_d, etas.get(f"{learner}_h{h}", 0.0), mode)
    rows = []
    for subset in ("observed fires", "observed fires, Oct-Feb", "all test days"):
        for mode in ("pp", "nwp"):
            for variant, ref in PAIRS:
                for h in (1, 2, 3):
                    a, b = store[(variant, h, mode)], store[(ref, h, mode)]
                    m = a.merge(b, on=["issue", "target", "y"], suffixes=("_a", "_b")).sort_values("issue")
                    if subset != "all test days":
                        m = m[m["issue"] <= OBS_END]
                    if subset.endswith("Oct-Feb"):
                        m = m[m["target"].dt.month.isin(WINTER)]
                    m = m.reset_index(drop=True)
                    y = m["y"].to_numpy()
                    ca = crps_from_quantiles(y, m[[f"q{k}_a" for k in range(len(TAUS))]].to_numpy(), TAUS)
                    cb = crps_from_quantiles(y, m[[f"q{k}_b" for k in range(len(TAUS))]].to_numpy(), TAUS)
                    dd = ca - cb
                    rep = month_bootstrap(lambda i: 100 * dd[i].mean() / cb[i].mean(), m["target"])
                    lo, hi = np.percentile(rep, [2.5, 97.5])
                    rows.append({"subset": subset, "mode": mode, "variant": variant, "ref": ref, "h": h,
                                 "n": int(len(y)), "first_issue": str(m["issue"].min().date()),
                                 "last_issue": str(m["issue"].max().date()),
                                 "dcrps_pct": 100 * dd.mean() / cb.mean(), "lo": lo, "hi": hi,
                                 "mde_pct": 2.8 * np.std(rep), "dm_p": dm_test(ca, cb, h)[2]})
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for (subset, mode), g in out.groupby(["subset", "mode"]):
        out.loc[g.index, "p_holm"] = holm(g["dm_p"].to_numpy())
    out.to_csv(d / "fire_retest.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:2])
