"""Delayed station feed, step 5: scores of the chain when the station feed of the issue day stops L hours before the issue.

Runs only when every check of the stages inputs, refit_L0, harness and variants passed (checks.parquet).
For each lead h and variant (L3, L6, MISS of rev25_lib.py) the reissued forecasts are calibrated exactly as the chain
(rev25_harness.calibrate_chain: CQR offsets from the previous year's forecasts of the same variant, i.e. the
ERA5-driven 2023 forecasts for 2024 and the IFS forecasts of 2024 and 2025 for 2025 and 2026; ACI with the stored
eta 0.01) and compared with the chain on the 919 IFS test days (targets 15 March 2024 to 30 September 2026):
  CRPS      d_t = CRPS_t(variant) - CRPS_t(chain); change = 100 mean(d) / mean(CRPS_chain) in %; 95 % interval from
            the calendar-month cluster bootstrap of the change (resample.py, 2000 resamples, seed 0, percentiles 2.5
            and 97.5 as warn_scores.contrasts); largest compatible loss = the upper bound, the largest CRPS increase
            the interval admits; MDE = 2.8 SD of the replicates; DM p: analyze_main.dm_test (Bartlett at lag h + 6,
            Harvey et al correction).
  warnings  P(C > c) >= p*_c with the stored levels (results/revision/hw/warning_levels.json), c = 120 and 250;
            hits, misses, false alarms, POD, FAR, CSI of chain and variant, CSI difference (variant - chain) with
            its month-cluster interval (resample.month_ci), and the days on which the decision changes.
  inputs    issue days on which the truncated city mean of day D exists; median number of valid stations.
Writes numbers.json, numbers.md and cal_log_latency.parquet into results/revision2/latency.

Usage: python -I -X utf8 src/revision2/rev25_score.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rev25_lib import END, HW, LEADS, NWP_START, OUT, load_dayd, low_priority, max_abs, write_json  # noqa: E402
from rev25_harness import calibrate_chain  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import crps_from_quantiles, dm_test, exceed_prob, in_period  # noqa: E402
from resample import month_bootstrap, month_ci  # noqa: E402
from warn_scores import csi, far, pod  # noqa: E402

VARS = ("L3", "L6", "MISS")
LABEL = {"L3": "feed stops 3 h before issue (stamps 21-23 missing)",
         "L6": "feed stops 6 h before issue (stamps 18-23 missing)",
         "MISS": "no record of the issue day (all day-D station inputs missing)"}
THR = (120, 250)


def hmf(o, w):
    return int(np.sum(o & w)), int(np.sum(o & ~w)), int(np.sum(~o & w))


def main():
    print("priority:", low_priority(), flush=True)
    t00 = time.time()
    ck = pd.read_parquet(OUT / "checks.parquet")
    need = ("inputs", "refit_L0", "harness", "variants")
    if not all((ck["stage"] == s).any() for s in need) or not ck[ck["stage"].isin(need)]["ok"].all():
        sys.exit("checks incomplete or failed: no variant is scored")
    levels = json.loads((HW / "warning_levels.json").read_text())
    dayd = load_dayd()
    rawv = pd.read_parquet(OUT / "raw_log_variants.parquet")
    res, cal_out = {}, []
    for h in LEADS:
        cal0, taus, eta = calibrate_chain(pd.read_parquet(OUT / f"raw_log_L0_h{h}.parquet"), h)
        st = pd.read_parquet(HW / f"cal_log_h{h}_nwp_cqr_aci.parquet").set_index("issue").loc[cal0["issue"]]
        dev_stored = max_abs(st[[f"q{k}" for k in range(len(taus))]].to_numpy(),
                             cal0[[f"q{k}" for k in range(len(taus))]].to_numpy())
        base = cal0[in_period(cal0["target"], NWP_START, END, None)].sort_values("issue").reset_index(drop=True)
        y, tg = base["y"].to_numpy(), base["target"]
        qcols = [f"q{k}" for k in range(len(taus))]
        qc = base[qcols].to_numpy()
        crps_c = crps_from_quantiles(y, qc, taus)
        pst = {int(k): float(v) for k, v in levels[f"log_h{h}"].items()}
        issue = pd.DatetimeIndex(base["issue"])
        t0 = dayd["L0"].reindex(issue)
        lead = {"n": len(y), "first_target": tg.min(), "last_target": tg.max(), "crps_chain": float(crps_c.mean()),
                "max_abs_dev_chain_vs_stored_q": dev_stored, "eta": eta, "pstar": pst,
                "inputs_L0": {"days_city_mean": int(t0["pm25_l0"].notna().sum()),
                              "median_stations": float(t0["n_stations"].median())},
                "chain_warnings": {}, "variants": {}}
        f = base[["issue", "target", "year", "y"] + qcols].copy()
        f.insert(0, "variant", "L0")
        f.insert(1, "h", h)
        cal_out.append(f)
        wc_all = {}
        for c in THR:
            o = y > c
            wc = exceed_prob(qc, taus, c) >= pst[c]
            wc_all[c] = (o, wc)
            H, M, F = hmf(o, wc)
            lead["chain_warnings"][str(c)] = {"events": int(o.sum()), "hits": H, "misses": M, "false_alarms": F,
                                              "pod": pod(o, wc), "far": far(o, wc), "csi": csi(o, wc)}
        for v in VARS:
            raw = rawv[(rawv["variant"] == v) & (rawv["h"] == h)].drop(columns="variant")
            calv, _, _ = calibrate_chain(raw, h)
            t = calv.set_index("issue").loc[base["issue"]]
            assert (t["target"].to_numpy() == base["target"].to_numpy()).all() and np.array_equal(t["y"].to_numpy(), y)
            qv = t[qcols].to_numpy()
            cr = crps_from_quantiles(y, qv, taus)
            d = cr - crps_c
            rep = month_bootstrap(lambda i: 100 * d[i].mean() / crps_c[i].mean(), tg)
            lo, hi = np.percentile(rep, [2.5, 97.5])
            r = {"label": LABEL[v], "crps": float(cr.mean()), "dcrps_pct": float(100 * d.mean() / crps_c.mean()),
                 "dcrps_lo": float(lo), "dcrps_hi": float(hi), "largest_compatible_loss_pct": float(hi),
                 "mde_pct": float(2.8 * np.std(rep)), "dm_p": float(dm_test(cr, crps_c, h)[2]),
                 "share_days_crps_worse": float(np.mean(d > 0)), "warnings": {}}
            for c in THR:
                o, wc = wc_all[c]
                wv = exceed_prob(qv, taus, c) >= pst[c]
                H, M, F = hmf(o, wv)
                dl, dh = month_ci(lambda i, wv=wv, wc=wc, o=o: csi(o[i], wv[i]) - csi(o[i], wc[i]), tg)
                r["warnings"][str(c)] = {"hits": H, "misses": M, "false_alarms": F, "pod": pod(o, wv),
                                         "far": far(o, wv), "csi": csi(o, wv), "d_csi": csi(o, wv) - csi(o, wc),
                                         "d_csi_lo": dl, "d_csi_hi": dh, "days_decision_changed": int(np.sum(wv != wc))}
            tv = dayd[v].reindex(issue)
            rel = (tv["pm25_l0"] / t0["pm25_l0"] - 1).abs()
            r["inputs"] = {"days_city_mean": int(tv["pm25_l0"].notna().sum()),
                           "median_stations": float(tv["n_stations"].median()),
                           "median_stations_when_city_mean": float(tv.loc[tv["pm25_l0"].notna(), "n_stations"].median())
                           if tv["pm25_l0"].notna().any() else None,
                           "median_abs_rel_change_city_mean_pct": float(100 * rel.median()) if rel.notna().any()
                           else None}
            lead["variants"][v] = r
            f = t.reset_index()[["issue", "target", "year", "y"] + qcols]
            f.insert(0, "variant", v)
            f.insert(1, "h", h)
            cal_out.append(f)
            print(f"h={h} {v}: dCRPS {r['dcrps_pct']:+.2f} % [{lo:+.2f}, {hi:+.2f}] DM p {r['dm_p']:.3f}; "
                  f"dCSI250 {r['warnings']['250']['d_csi']:+.3f} dCSI120 {r['warnings']['120']['d_csi']:+.3f}; "
                  f"city mean on {r['inputs']['days_city_mean']} of {len(y)} days", flush=True)
        res[str(h)] = lead
    pd.concat(cal_out, ignore_index=True).to_parquet(OUT / "cal_log_latency.parquet", index=False)
    diag = pd.read_parquet(OUT / "stamp_diagnostics.parquet")
    harness = ck[ck["stage"].isin(need)][["stage", "group", "check", "value", "tol", "ok"]]
    out = {"item": "delayed station feed", "what": "scores of the chain (LightGBM-log, CQR + ACI eta 0.01, IFS at issue, setting hw) "
                                     "when the station feed of the issue day stops L hours before the issue",
           "days": "919 IFS test days per lead, targets 2024-03-15 to 2026-09-30",
           "stamp_convention": {"sr_centroid_stamp": float(diag["sr_centroid_stamp"].iloc[0]),
                                "sr_centroid_station_median": float(diag["sr_centroid_station_median"].iloc[0]),
                                "sr_centroid_station_iqr": [float(diag["sr_centroid_station_q25"].iloc[0]),
                                                            float(diag["sr_centroid_station_q75"].iloc[0])],
                                "stamps_per_day": int(diag["stamps_per_day"].iloc[0]),
                                "minutes_nonzero": int(diag["minutes_nonzero"].iloc[0]),
                                "panel_columns": diag["panel_columns"].iloc[0].split(",")},
           "checks": {"n": int(len(harness)), "failed": int((~harness["ok"]).sum()),
                      "items": harness.to_dict(orient="records")},
           "by_lead": res, "seconds_scoring": round(time.time() - t00)}
    write_json(OUT / "numbers.json", out)
    (OUT / "numbers.md").write_text(markdown(out), encoding="utf-8")
    print(f"written, {time.time() - t00:.0f} s", flush=True)


def fm(x, nd=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def pv(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def markdown(o):
    L = ["# Latency of the issue-day station feed", "",
         "Chain: LightGBM-log with CQR + ACI (eta 0.01) and IFS meteorology at issue (setting hw). Days: the 919 IFS "
         "test days per lead, targets 15 March 2024 to 30 September 2026. Variants change only the station inputs of "
         "the issue day D; models are trained on the complete archive. See README.md for the definitions and choices.",
         "", "## Harness", ""]
    hv = [c for c in o["checks"]["items"] if c["stage"] == "harness"]
    L += ["| Lead | check | value | tol | ok |", "|---|---|---|---|---|"]
    L += [f"| {c['group']} | {c['check']} | {c['value']:.3g} | {c['tol']:.0e} | {c['ok']} |" for c in hv]
    L += ["", f"All checks (inputs, refit, harness, booster round trip): {o['checks']['n']}, failed "
              f"{o['checks']['failed']}. The refitted L0 forecasts equal the stored ones bit for bit.", "",
          "## CRPS against the chain", "",
          "Change = 100 (mean CRPS variant - mean CRPS chain) / mean CRPS chain; positive is worse. 95 % interval: "
          "calendar-month cluster bootstrap, 2000 resamples, seed 0. Largest compatible loss = upper bound. "
          "DM p: lag h + 6 with the HLN correction.", "",
          "| Variant | lead | CRPS chain | CRPS variant | change % [95 % CI] | largest compatible loss % | MDE % | DM p |",
          "|---|---|---|---|---|---|---|---|"]
    for v in VARS:
        for h in ("1", "2", "3"):
            b, r = o["by_lead"][h], o["by_lead"][h]["variants"][v]
            L.append(f"| {v} | {h} | {fm(b['crps_chain'], 3)} | {fm(r['crps'], 3)} | {fm(r['dcrps_pct'], 2, True)} "
                     f"[{fm(r['dcrps_lo'], 2, True)}, {fm(r['dcrps_hi'], 2, True)}] | "
                     f"{fm(r['largest_compatible_loss_pct'], 2, True)} | {fm(r['mde_pct'], 2)} | {pv(r['dm_p'])} |")
    L += ["", "## Warnings at the stored levels", "",
          "Warning: P(C > c) >= p*_c. CSI difference = variant - chain, 95 % month-cluster interval. "
          "'changed' = issue days on which the warning decision differs from the chain's.", "",
          "| Lead | c | events | p* | chain CSI / POD / FAR | variant | CSI / POD / FAR | dCSI [95 % CI] | changed |",
          "|---|---|---|---|---|---|---|---|---|"]
    for h in ("1", "2", "3"):
        b = o["by_lead"][h]
        for c in ("250", "120"):
            cw = b["chain_warnings"][c]
            for v in VARS:
                w = b["variants"][v]["warnings"][c]
                L.append(f"| {h} | {c} | {cw['events']} | {b['pstar'][int(c)] if int(c) in b['pstar'] else b['pstar'][c]} | "
                         f"{fm(cw['csi'], 3)} / {fm(cw['pod'], 3)} / {fm(cw['far'], 3)} | {v} | "
                         f"{fm(w['csi'], 3)} / {fm(w['pod'], 3)} / {fm(w['far'], 3)} | {fm(w['d_csi'], 3, True)} "
                         f"[{fm(w['d_csi_lo'], 3, True)}, {fm(w['d_csi_hi'], 3, True)}] | {w['days_decision_changed']} |")
    L += ["", "## Day-D inputs on the issue days", "",
          "| Lead | variant | issue days with a city mean of day D | median valid stations | "
          "median abs change of the city mean vs complete day, % |", "|---|---|---|---|---|"]
    for h in ("1", "2", "3"):
        b = o["by_lead"][h]
        L.append(f"| {h} | L0 (complete) | {b['inputs_L0']['days_city_mean']} of {b['n']} | "
                 f"{fm(b['inputs_L0']['median_stations'], 1)} | 0 |")
        for v in VARS:
            i = b["variants"][v]["inputs"]
            L.append(f"| {h} | {v} | {i['days_city_mean']} of {b['n']} | {fm(i['median_stations'], 1)} | "
                     f"{fm(i['median_abs_rel_change_city_mean_pct'], 2)} |")
    s = o["stamp_convention"]
    L += ["", "## Hour stamps", "",
          f"Stamps per day: {s['stamps_per_day']} (00:00 to 23:00), stamps off the full hour: {s['minutes_nonzero']}. "
          f"Solar-radiation centroid of the mean diurnal cycle (2018-2026, night level removed): stamp "
          f"{s['sr_centroid_stamp']:.2f}; per station median {s['sr_centroid_station_median']:.2f} (IQR "
          f"{s['sr_centroid_station_iqr'][0]:.2f}-{s['sr_centroid_station_iqr'][1]:.2f}). Start-labelled hours give "
          "11.85 for solar noon at 12:21 IST, end-labelled hours 12.85. Panel columns: "
          + ", ".join(s["panel_columns"]) + "; no column records when a value arrived.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
