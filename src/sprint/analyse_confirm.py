"""Scoring of the confirmations of the hybrid with CAMS forecasts, supplementary section S2; its rules were fixed
before the first result.

Inputs: raw forecasts of exp_cams.py confirm (results/sprint/cams_confirm), mode 'nwp' = issue-time-clean IFS.
Calibration exactly as exp_footprint.analyse: CQR + ACI with the step of the main run, static offsets from the
previous year (the first clean year from the previous pp year). Windows by target day:
  (b) exploratory second look at the spent test period, 2024-03-15 .. 2026-09-30: HLN-DM at h = 2, 3 with Holm
      over the two looks at this period (the online combination, C1: p 0.57 at h = 2 and 0.41 at h = 3, IFS) and the
      winner of this screen; pass if adjusted p < 0.05 at h = 2 and 3 and no lead has a BS250 worse with p < 0.05.
  (a) partial-winter check on fresh days, 2026-10-01 .. 2026-12-15: pass if the mean CRPS over h = 1-3 is lower
      and lower at h = 2 and 3 (sign only).
Also reported for both models and windows: warnings 'P(C > c) >= p*' with p* chosen on validation 2021-2023
(results/sprint/cams_val, as in analyze_main), persistence ('observed day D > c') and climatological
(day-of-year exceedance probability >= its own p* on validation) reference warnings at 120 and 250 ug m-3 (POD,
FAR, CSI, events), 95 % block-bootstrap intervals of the relative CRPS change (10-day blocks, 2000 resamples),
coverage of the 80 and 90 % intervals in October-February.
Output: results/sprint/confirm/{scores.csv,warnings.csv,decision.json}.
Usage: python -I src/sprint/analyse_confirm.py [winner]
"""
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import (THRESHOLDS, calibrate, choose_pstar, clim_prob, crps_from_quantiles, dm_test,  # noqa: E402
                          event_metrics, exceed_prob)
from common import RESULTS  # noqa: E402
from exp_main import NWP_START, TAUS  # noqa: E402

SPRINT_RES = RESULTS / "sprint"
WIN = {"b": ("2024-03-15", "2026-09-30"), "a": ("2026-10-01", "2026-12-15")}
C1_P = {2: 0.57, 3: 0.41}
WINTER = (10, 11, 12, 1, 2)
K = len(TAUS)
QC = [f"q{k}" for k in range(K)]
I10, I90 = int(np.argmin(np.abs(np.asarray(TAUS) - 0.1))), int(np.argmin(np.abs(np.asarray(TAUS) - 0.9)))


def load_obs():
    c = pd.read_parquet(SRC.parent / "data" / "interim_sprint" / "daily_city_ext.parquet")["pm25"]
    c.index = pd.to_datetime(c.index)
    return c[c.index >= pd.Timestamp("2018-01-01")]


def cal_table(raw, h, mode, etas, first):
    rm = raw[raw["mode"] == mode]
    if mode == "nwp":
        rm = pd.concat([raw[(raw["mode"] == "pp") & (raw["year"] == first - 1)], rm])

    def source(Y):
        prev = raw[(raw["year"] == Y - 1) & (raw["mode"] == mode)]
        if mode == "nwp" and len(prev) < 100:
            prev = raw[(raw["year"] == Y - 1) & (raw["mode"] == "pp")]
        return prev
    cal = calibrate(rm, "log", None, TAUS, etas.get(f"log_h{h}", 0.0), source)
    if mode == "nwp":
        cal = cal[cal["target"] >= pd.Timestamp(NWP_START)]
    return cal.sort_values("issue").reset_index(drop=True)


def holm(p_w, p_c1):
    ps = sorted([p_w, p_c1])
    a1 = min(1.0, 2 * ps[0])
    a2 = max(a1, ps[1])
    return a1 if p_w <= p_c1 else a2


def boot_rel(ca, cb, block=10, reps=2000, seed=0):
    n = len(ca)
    if n < block:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    v = []
    for _ in range(reps):
        st = rng.integers(0, n - block + 1, nb)
        i = (st[:, None] + np.arange(block)[None, :]).ravel()[:n]
        v.append(ca[i].mean() / cb[i].mean() - 1)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main(winner="log_camsr_fp"):
    out = SPRINT_RES / "confirm"
    out.mkdir(parents=True, exist_ok=True)
    etas = json.loads((RESULTS / "main" / "etas.json").read_text())
    obs = load_obs()
    train = obs[obs.index < pd.Timestamp("2024-01-01")].dropna()
    # warning levels chosen on validation (pp, 2021-2023), as analyze_main does
    pstar, pclim = {}, {}
    for v in ("log", winner):
        for h in (1, 2, 3):
            raw = pd.read_parquet(SPRINT_RES / "cams_val" / f"raw_{v}_h{h}.parquet")
            c = cal_table(raw, h, "pp", etas, 2021)
            c = c[c["year"].isin((2021, 2022, 2023))]
            q = c[QC].to_numpy()
            pstar[(v, h)] = {int(t): choose_pstar(c["y"].to_numpy(), exceed_prob(q, TAUS, t), t) for t in THRESHOLDS}
            if v == "log":
                tr = obs[obs.index < pd.Timestamp("2021-01-01")].dropna()
                doy = c["target"].dt.dayofyear.to_numpy()
                pclim[h] = {int(t): choose_pstar(c["y"].to_numpy(), clim_prob(tr.to_numpy(), tr.index.dayofyear.to_numpy(),
                                                                                 doy, t), t) for t in THRESHOLDS}
    cal = {}
    for v in ("log", winner):
        for h in (1, 2, 3):
            raw = pd.read_parquet(SPRINT_RES / "cams_confirm" / f"raw_{v}_h{h}.parquet")
            cal[(v, h)] = cal_table(raw, h, "nwp", etas, 2024)
    scores, warns, dec = [], [], {"winner": winner, "pstar": {f"{v}_h{h}": p for (v, h), p in pstar.items()},
                                  "pclim": {f"h{h}": p for h, p in pclim.items()}}
    for w, (a, b) in WIN.items():
        rel = {}
        for h in (1, 2, 3):
            A, B = cal[(winner, h)], cal[("log", h)]
            sel = lambda d: d[(d["target"] >= pd.Timestamp(a)) & (d["target"] <= pd.Timestamp(b))]  # noqa: E731
            m = sel(A).merge(sel(B), on=["issue", "target", "y"], suffixes=("_a", "_b")).dropna(subset=["y"])
            m = m.sort_values("issue").reset_index(drop=True)
            y = m["y"].to_numpy()
            qa = m[[f"q{k}_a" for k in range(K)]].to_numpy()
            qb = m[[f"q{k}_b" for k in range(K)]].to_numpy()
            ca, cb = crps_from_quantiles(y, qa, TAUS), crps_from_quantiles(y, qb, TAUS)
            r = {"window": w, "h": h, "n": len(y), "crps_winner": ca.mean(), "crps_log": cb.mean(),
                 "rel_change": ca.mean() / cb.mean() - 1}
            rel[h] = r["rel_change"]
            r["dcrps"], r["dm_stat"], r["dm_p"] = dm_test(ca, cb, h)
            r["boot_lo"], r["boot_hi"] = boot_rel(ca, cb)
            for t in THRESHOLDS:
                o = y > t
                la, lb = (exceed_prob(qa, TAUS, t) - o) ** 2, (exceed_prob(qb, TAUS, t) - o) ** 2
                r[f"bs{int(t)}_winner"], r[f"bs{int(t)}_log"] = la.mean(), lb.mean()
                r[f"dbs_{int(t)}"], _, r[f"dm_bs_{int(t)}_p"] = dm_test(la, lb, h)
            wint = m["target"].dt.month.isin(WINTER).to_numpy()
            for tag, q in (("winner", qa), ("log", qb)):
                r[f"picp80_ONDJF_{tag}"] = np.mean((y[wint] >= q[wint, I10]) & (y[wint] <= q[wint, I90])) if wint.any() else np.nan
                r[f"picp90_ONDJF_{tag}"] = np.mean((y[wint] >= q[wint, 0]) & (y[wint] <= q[wint, K - 1])) if wint.any() else np.nan
            if w == "b" and h in (2, 3):
                r["p_holm"] = holm(r["dm_p"], C1_P[h])
            scores.append(r)
            pers = obs.reindex(m["issue"]).to_numpy()
            doy = m["target"].dt.dayofyear.to_numpy()
            for t in THRESHOLDS:
                ti = int(t)
                pc = clim_prob(train.to_numpy(), train.index.dayofyear.to_numpy(), doy, t)
                cands = {"winner": exceed_prob(qa, TAUS, t) >= pstar[(winner, h)][ti],
                         "log": exceed_prob(qb, TAUS, t) >= pstar[("log", h)][ti],
                         "persistence": np.nan_to_num(pers, nan=-1) > t,
                         "climatology": pc >= pclim[h][ti]}
                for name, flag in cands.items():
                    em = event_metrics(y, np.where(flag, t + 1, t - 1), t)
                    warns.append({"window": w, "h": h, "threshold": ti, "warning": name, "events": int((y > t).sum()),
                                  **{k: em[k] for k in ("hits", "misses", "false_alarms", "pod", "far", "csi")}})
        S = pd.DataFrame([s for s in scores if s["window"] == w])
        if w == "a":
            mean_rel = S["crps_winner"].mean() / S["crps_log"].mean() - 1
            dec["a"] = {"mean_rel_change": mean_rel, "rel_h": rel,
                        "pass": bool(mean_rel < 0 and rel[2] < 0 and rel[3] < 0)}
        else:
            ok_p = all(S.loc[S["h"] == h, "p_holm"].iloc[0] < 0.05 and rel[h] < 0 for h in (2, 3))
            bs_bad = any((S["dbs_250"] > 0) & (S["dm_bs_250_p"] < 0.05))
            dec["b"] = {"rel_h": rel, "p_holm": {int(h): float(S.loc[S["h"] == h, "p_holm"].iloc[0]) for h in (2, 3)},
                        "bs250_worse_significant": bool(bs_bad), "pass": bool(ok_p and not bs_bad)}
    dec["accept"] = bool(dec["a"]["pass"] and dec["b"]["pass"])
    pd.DataFrame(scores).to_csv(out / "scores.csv", index=False)
    pd.DataFrame(warns).to_csv(out / "warnings.csv", index=False)
    (out / "decision.json").write_text(json.dumps(dec, indent=2, default=float))
    with pd.option_context("display.width", 250, "display.precision", 4, "display.max_columns", 40):
        print(pd.DataFrame(scores)[["window", "h", "n", "crps_winner", "crps_log", "rel_change", "dm_p", "boot_lo",
                                    "boot_hi", "dbs_250", "dm_bs_250_p"] + ["p_holm"]]
              .to_string(index=False))
        W = pd.DataFrame(warns)
        print(W[W["threshold"] == 250].to_string(index=False))
    print(json.dumps(dec, indent=2, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:2])
