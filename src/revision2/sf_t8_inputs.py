"""Inputs of the chain in the operational setting of the letter (hw), from code and data.

A  Which ECMWF IFS run supplies each IST hour of the issue day D (lead 0) and of the target days D+1..D+3 in the
   hour-wise scheme, from the rule verified by src/revision/check_run_provenance.py (node_run, support) and the
   scheme of build_ifs_clean_leads.py (series n for IST 0-11, series n+1 for IST 12-23); runs are given in hours
   after 00 UTC of D (-24 = 00 UTC of D-1).
B  Missing inputs of the IFS test forecasts: the hw features are rebuilt exactly as src/revision/exp_clean.py builds
   them (clean_inputs, load_fut('hw'), experiment.assemble; no model is fitted) for the issue days of the stored
   calibrated tables, and the forecasts with a missing issue-day city mean or other missing inputs are counted.
C  Wind: which predictors describe the wind of the target day (names and how they are formed).
D  Predictor groups with their counts, per lead, for LightGBM-log (and the extra group of VentBox-CQR).
Writes results/revision2/details/parts/t8_inputs.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sf_lib  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from check_run_provenance import SCHEMES, node_run, support  # noqa: E402
from common import load_city, load_hourly_matrices  # noqa: E402
from exp_clean import clean_inputs, load_fut  # noqa: E402
from experiment import Theta, assemble, load_fires, load_nwp_fut, target_met  # noqa: E402
from sf_lib import END, HW, NWP_START, P, cal, write_part  # noqa: E402

IST = pd.Timedelta(hours=5)  # the series value stamped IST H:00 is that of UTC H-5:00
D0 = pd.Timestamp("2026-01-10")


def part_a():
    rows = []
    for n in range(4):
        for H in range(24):
            s = SCHEMES["hw"](n, H)
            u = D0 + n * pd.Timedelta(days=1) + pd.Timedelta(hours=H) - IST
            nodes = support(u)
            runs = sorted({(node_run(t, s) - D0) / pd.Timedelta(hours=1) for t in nodes})
            rows.append({"lead": n, "ist_hour": H, "series": s,
                         "utc_value_time_h_after_D00": (u - D0) / pd.Timedelta(hours=1),
                         "nodes_utc_h_after_D00": [(t - D0) / pd.Timedelta(hours=1) for t in nodes],
                         "runs_h_after_D00": runs})
    df = pd.DataFrame(rows)
    blocks = []
    for (n, s), g in df.groupby(["lead", "series"]):
        allruns = sorted({r for rr in g["runs_h_after_D00"] for r in rr})
        blocks.append({"lead": int(n), "series": int(s), "ist_hours": [int(g["ist_hour"].min()), int(g["ist_hour"].max())],
                       "runs_h_after_D00": allruns, "earliest_run": min(allruns), "latest_run": max(allruns)})
    prov = json.loads((P / "results" / "revision" / "run_provenance.json").read_text())
    return {"hourly": rows, "blocks": blocks, "latest_run_per_lead_stored": prov["schemes"],
            "issue_time": "18:30 UTC of D (end of IST day D)"}


def groups(cols):
    g = {}
    for c in cols:
        if c.startswith("pm25_"):
            k = "PM2.5 city mean, issue day and lags"
        elif c.startswith("e_"):
            k = "box-model emission series (VentBox-CQR only)"
        elif c.startswith("era_") and c.endswith("_l0"):
            k = "meteorology of the issue day, daily (IFS lead 0 in hw)"
        elif c.startswith("f_era_"):
            k = "meteorology of the target day, daily (IFS lead h)"
        elif "logV" in c:
            k = "ventilation indices (issue day, target day, path)"
        elif c in ("rhg_l0", "f_rhg"):
            k = "hygroscopic growth factor (issue and target day)"
        elif c == "f_precip_path":
            k = "precipitation over the lead (h > 1)"
        elif c in ("f_doy_sin", "f_doy_cos", "f_dow", "f_diwali"):
            k = "calendar of the target day"
        elif "fire" in c or "frp" in c:
            k = "fires (FIRMS), issue day and lags"
        elif c.endswith("_l0"):
            k = "other pollutants and station weather, issue day"
        else:
            k = "other"
        g.setdefault(k, []).append(c)
    return g


def main():
    out = {"A_runs": part_a()}
    city = load_city()
    mats = load_hourly_matrices()
    fires = load_fires(city.index)
    fut = load_fut("hw")
    cc, mc = clean_inputs(city, mats, fut[0])
    fl = {n: fut[n] for n in (1, 2, 3)}
    meta = json.loads((HW / "meta.json").read_text())
    fm = load_nwp_fut()  # the operational fields used first, which fix the common sample (exp_clean.run_horizon)
    miss, grp, wind, nofc = {}, {}, {}, {}
    for h in (1, 2, 3):
        X = assemble(cc, mc, h, None, fires, fut=fl)[0]
        th = meta["theta"][str(h)]
        Xv = assemble(cc, mc, h, Theta(**th), fires, fut=fl)[0]
        c = cal("log", h, "nwp")
        iss = pd.DatetimeIndex(c["issue"])
        Xi = X.reindex(iss)
        assert np.allclose(Xi["pm25_l0"].to_numpy(), city["pm25"].reindex(iss).to_numpy(), equal_nan=True)
        g = groups(X.columns)
        gv = groups([k for k in Xv.columns if k not in X.columns])
        grp[f"h{h}"] = {"log_total": int(X.shape[1]), "vbox_total": int(Xv.shape[1]),
                        "log_groups": {k: len(v) for k, v in g.items()},
                        "vbox_extra": {k: len(v) for k, v in gv.items()},
                        "names": {k: v for k, v in g.items()}}
        nan_any = Xi.isna()
        no_pm = Xi["pm25_l0"].isna()
        st_cols = [k for k in g.get("other pollutants and station weather, issue day", [])]
        fi = fires["fires_imputed"].reindex(iss).to_numpy() == 1
        miss[f"h{h}"] = {
            "forecasts": int(len(iss)),
            "issue_day_city_mean_missing": int(no_pm.sum()),
            "issue_days_city_mean_missing": [str(d.date()) for d in iss[no_pm.to_numpy()]],
            "pm25_last6h_missing": int(Xi["pm25_last6h_l0"].isna().sum()),
            "any_station_input_missing": int(nan_any[st_cols].any(axis=1).sum()),
            "forecasts_with_any_missing_feature": int(nan_any.any(axis=1).sum()),
            "missing_by_group": {k: int(nan_any[v].any(axis=1).sum()) for k, v in g.items()},
            "fires_imputed_climatology": int(fi.sum()),
            "first_fire_imputed_issue_day": str(iss[fi].min().date()) if fi.any() else None,
            "scored_in_warn_scores_and_table1": int((~no_pm).sum())}
        # observed IFS-period targets without a forecast, and which input of the sample rule is missing
        th_ = Theta(**th)
        Xm = assemble(city, mats, h, None, fires, fut=fm)[0]
        Vm, _ = target_met(city, mats, h, th_, fut=fm)
        Vn, _ = target_met(cc, mc, h, th_, fut=fl)
        obs_t = city.index[(city.index >= pd.Timestamp(NWP_START)) & (city.index <= pd.Timestamp(END))
                           & city["pm25"].notna().to_numpy()]
        lost = obs_t.difference(pd.DatetimeIndex(c["target"]))
        why = {}
        for tday in lost:
            iday = tday - pd.Timedelta(days=h)
            r = [name for name, val in (("first-sample target ventilation f_logVha", Xm["f_logVha"].get(iday)),
                                        ("first-sample V", Vm.get(iday)),
                                        ("hw target ventilation f_logVha", X["f_logVha"].get(iday)),
                                        ("hw V", Vn.get(iday))) if val is None or not np.isfinite(val)]
            why[str(tday.date())] = r or ["none of the sample inputs missing"]
        nofc[f"h{h}"] = {"observed_targets": int(len(obs_t)), "forecasts": int(len(c)), "without_forecast": why}
        wind[f"h{h}"] = [k for k in X.columns if k.endswith(("_u", "_v", "_u_l0", "_v_l0")) or "wd" in k
                         or "dir" in k]
    out["B_missing"] = miss
    out["B_targets_without_forecast"] = nofc
    out["B_handling"] = {
        "LightGBM": ("lgb.LGBMRegressor with default missing-value handling (exp_main.lgb_quantiles): a NaN feature "
                     "follows the default branch learned at each split; no imputation, the forecast is still issued"),
        "QRF": "NaN features filled with the training medians (exp_main.qrf_quantiles)",
        "training": "rows with a missing target are dropped (exp_clean.run_horizon: y.notna()); rows with missing "
                    "features are kept",
        "forecast_sample": ("exp_clean.run_horizon issues a forecast when the target-day ventilation (f_logVha, V) "
                            "exists; the issue-day city mean is not required"),
        "scoring": ("table 1, figure 2 and the warnings (warn_scores.py, references.py) use the days with an issue-day "
                    "city mean; table S1(a) and metrics.csv use all forecast days"),
        "fires": "FIRMS days after 2025-12-31 get the day-of-year median of 2017-2023 (experiment.load_fires)"}
    out["C_wind"] = {"names": wind,
                     "formed": ("build_daily.era5_daily: hourly u = -ws10 sin(wd10), v = -ws10 cos(wd10) from the 10 m "
                                "wind, averaged over the four cells and the IST day; common.base_features adds "
                                "era_u_l0, era_v_l0 (issue day) and f_era_u, f_era_v (target day, from IFS lead h in hw, "
                                "ERA5 in pp); no wind-direction angle is a predictor")}
    out["D_groups"] = grp
    write_part("t8_inputs", out, "sf_t8_inputs.py")
    for h in (1, 2, 3):
        print(h, grp[f"h{h}"]["log_total"], grp[f"h{h}"]["vbox_total"], grp[f"h{h}"]["log_groups"], flush=True)
        print("  missing", {k: v for k, v in miss[f"h{h}"].items() if k != "missing_by_group"}, flush=True)
        print("  by group", miss[f"h{h}"]["missing_by_group"], flush=True)
        print("  wind", wind[f"h{h}"], flush=True)
    for b in out["A_runs"]["blocks"]:
        print(b, flush=True)


if __name__ == "__main__":
    main()
