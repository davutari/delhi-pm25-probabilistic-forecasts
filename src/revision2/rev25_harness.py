"""Delayed station feed, step 3, the harness: the unchanged configuration (L0) run through the rev25 code path must reproduce the
stored chain before any variant is forecast.

For each lead h the refitted L0 forecasts (rev25_refit.py harness) are calibrated with analyze_main.calibrate as
analyze_main.main calibrates the nwp rows of the chain: CQR offsets of year Y from the scores of the forecasts of
year Y-1 (the IFS forecasts of Y-1 when there are at least 100, otherwise the ERA5-driven forecasts of Y-1, i.e.
2023 for 2024), ACI with the stored step (results/revision/hw/etas.json, 0.01). Checks, tolerance 1e-6:
  the calibrated quantiles q0..q18 (and r0..r18) against results/revision/hw/cal_log_h<h>_nwp_cqr_aci.parquet,
  same issue days, targets and observations;
  the mean CRPS on the 919 test days against results/revision/hw/metrics.csv (log, cqr_aci, nwp, test_nwp).
Stage 'harness' of results/revision2/latency/checks.parquet; exits with status 1 on any failure.

Usage: python -I -X utf8 src/revision2/rev25_harness.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rev25_lib import END, HW, LEADS, NWP_START, OUT, add_checks, low_priority, max_abs  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import calibrate, crps_from_quantiles, in_period  # noqa: E402

TOL = 1e-6


def calibrate_chain(raw, h):
    """Calibrated nwp rows (years 2024-2026) of one set of raw forecasts that holds the nwp rows of 2024-2026 and the
    pp rows of 2023, exactly as analyze_main.main does for the nwp mode."""
    meta = json.loads((HW / "meta.json").read_text())
    taus = np.array(meta["taus"])
    eta = json.loads((HW / "etas.json").read_text())[f"log_h{h}"]
    theta = meta["theta"][str(h)]

    def source(Y):
        prev = raw[(raw["year"] == Y - 1) & (raw["mode"] == "nwp")]
        if len(prev) < 100:
            prev = raw[(raw["year"] == Y - 1) & (raw["mode"] == "pp")]
        return prev

    nwp = raw[raw["mode"] == "nwp"]
    cal = calibrate(nwp, "log", theta, taus, eta, source)
    return cal[cal["year"] >= 2024].reset_index(drop=True), taus, eta


def main():
    print("priority:", low_priority(), flush=True)
    metrics = pd.read_csv(HW / "metrics.csv")
    checks, rows = [], []
    for h in LEADS:
        raw = pd.read_parquet(OUT / f"raw_log_L0_h{h}.parquet")
        cal, taus, eta = calibrate_chain(raw, h)
        st = pd.read_parquet(HW / f"cal_log_h{h}_nwp_cqr_aci.parquet")
        m = st.merge(cal, on="issue", how="outer", suffixes=("_s", "_m"), indicator=True)
        both = bool((m["_merge"] == "both").all())
        checks.append(dict(group=f"h{h}", check=f"same issue days as the stored table (n = {len(st)})",
                           value=float(len(m)), tol=0.0, ok=both and len(m) == len(st)))
        for c in ("target", "y"):
            ok = both and bool((m[f"{c}_s"] == m[f"{c}_m"]).all())
            checks.append(dict(group=f"h{h}", check=f"{c} equal", value=float(ok), tol=0.0, ok=ok))
        for p in ("q", "r"):
            dev = max_abs(m[[f"{p}{k}_s" for k in range(len(taus))]].to_numpy(),
                          m[[f"{p}{k}_m" for k in range(len(taus))]].to_numpy()) if both else float("inf")
            checks.append(dict(group=f"h{h}", check=f"{p}0..{p}18 max abs dev (ug m-3)", value=dev, tol=TOL,
                               ok=dev <= TOL))
        sel = cal[in_period(cal["target"], NWP_START, END, None)].sort_values("issue")
        crps = float(crps_from_quantiles(sel["y"].to_numpy(), sel[[f"q{k}" for k in range(len(taus))]].to_numpy(),
                                         taus).mean())
        ref = metrics[(metrics["learner"] == "log") & (metrics["variant"] == "cqr_aci") & (metrics["mode"] == "nwp")
                      & (metrics["period"] == "test_nwp") & (metrics["h"] == h)]
        stored = float(ref["crps"].iloc[0])
        checks.append(dict(group=f"h{h}", check=f"mean CRPS {crps:.6f} against stored {stored:.6f} (n = {len(sel)})",
                           value=abs(crps - stored), tol=TOL, ok=abs(crps - stored) <= TOL and len(sel) == 919))
        rows.append(dict(h=h, n=len(sel), crps_rebuilt=crps, crps_stored=stored, eta=eta))
        print(f"h={h}: n {len(sel)}, CRPS {crps:.6f} stored {stored:.6f}", flush=True)
    ck = add_checks(checks, "harness")
    bad = ck[(ck["stage"] == "harness") & ~ck["ok"]]
    with pd.option_context("display.width", 200, "display.max_colwidth", 90):
        print(ck[ck["stage"] == "harness"][["group", "check", "value", "tol", "ok"]].to_string(index=False))
    if len(bad):
        print(f"HARNESS FAILED: {len(bad)} checks")
        sys.exit(1)
    print("harness passed", flush=True)


if __name__ == "__main__":
    main()
