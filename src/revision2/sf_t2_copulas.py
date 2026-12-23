"""Run-event values of every stored copula, and an exploratory decomposition of the shortfall.

Run event: all three target days D+1, D+2, D+3 of an issue day D above 250 ug m-3; P3, mean forecast probability of the
event; BS3, its Brier score. Test issue days 2024-2026 (912 with IFS, 994 with ERA5), stored results of
src/exp_episodes.py in results/revision/hw/episodes.

A  For LightGBM-log, QRF and VentBox-CQR and both meteorologies: P3 of independence, the Gaussian copula
   (gauss), the Gaussian copula with separate October-February and March-September correlations (gauss_s) and the
   empirical copula of the observed three-day sequences of earlier years (emp), the observed frequency, P3 over the
   observed frequency with its calendar-month interval (issue months, as extra_checks.joint), BS3 and its change against
   independence in per cent with the Diebold-Mariano p of the stored tests and a calendar-month interval.
B  (exploratory, post hoc) LightGBM-log with IFS forecasts: P3 without Monte Carlo error under
     ind          independence, the product of the three marginal exceedance probabilities;
     gauss        the Gaussian copula of the letter (trivariate normal orthant, per-year correlation of exp_episodes.py);
     pit_rank     the empirical copula of the ranks of the stored normal scores of the earlier years (the pool from which
                  exp_episodes.py estimates the Gaussian correlation), with the forecast marginals: the share of the pool
                  rows whose rank levels all exceed the forecast levels F_h(250);
     pit_raw      the same with the PIT values Phi(z) of the pool in place of their ranks, which carries the marginal
                  miscalibration of the earlier years as well;
     upper bound  the Frechet-Hoeffding bound min_h P(X_h > 250), the largest P3 any copula can give these marginals;
   and the same after rescaling the marginals: for each test year Y and lead h the quantiles of the forecasts whose
   target day falls in October-February are multiplied by one factor chosen so that their mean P(X_h > 250) equals
     ex ante      the observed October-February frequency of days above 250 in 2018 to Y-1;
     oracle       the observed frequency of the same target days (post hoc, uses the test outcomes).
   Multiplying all 19 quantiles by a scales the whole distribution, so P(aX > 250) = P(X > 250/a).
Writes results/revision2/details/parts/t2_copulas.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sf_lib  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import sf_episodes as SE  # noqa: E402
from sf_lib import HW, WINTER, allobs, month_ci, write_part  # noqa: E402

EP = HW / "episodes"
COPS = ("ind", "gauss", "gauss_s", "emp")
LEARNERS = (("log", "LightGBM-log"), ("qrf", "QRF"), ("vbox", "VentBox-CQR"))


def ratio_ci(p, o, issue):
    return list(month_ci(lambda i: p[i].mean() / o[i].mean() if o[i].sum() > 0 else np.nan, issue))


def part_a():
    out = {}
    for key, name in LEARNERS:
        m = pd.read_csv(EP / f"metrics_{key}_cqr_aci.csv")
        t = pd.read_csv(EP / f"tests_{key}_cqr_aci.csv")
        d = pd.read_parquet(EP / f"daily_{key}_cqr_aci.parquet")
        for mode in ("nwp", "pp"):
            dm = d[d["mode"] == mode].sort_values("issue").reset_index(drop=True)
            issue = pd.Series(pd.DatetimeIndex(dm["issue"]))
            o = dm["o_all3_250.0"].to_numpy(float)
            bi = (dm["p_ind_all3_250.0"].to_numpy() - o) ** 2
            rec = {"learner": name, "n": int(len(dm)), "events": int(o.sum()), "obs_pct": 100 * o.mean()}
            for cop in COPS:
                p = dm[f"p_{cop}_all3_250.0"].to_numpy()
                mm = m[(m["mode"] == mode) & (m["season"] == "all") & (m["copula"] == cop)].iloc[0]
                assert abs(mm["p_all3_250"] - p.mean()) < 1e-12 and int(mm["n"]) == len(dm)
                b = (p - o) ** 2
                r = {"p3_pct": 100 * p.mean(), "ratio_to_obs": p.mean() / o.mean(),
                     "ratio_ci": ratio_ci(p, o, issue), "bs3": float(mm["bs_all3_250"])}
                assert abs(r["bs3"] - b.mean()) < 1e-12
                if cop != "ind":
                    tt = t[(t["mode"] == mode) & (t["season"] == "all") & (t["copula"] == cop)].iloc[0]
                    r["bs3_change_pct"] = -100 * tt["bss_vs_ind_all3_250"]
                    r["bs3_change_ci"] = [100 * v for v in month_ci(lambda i: b[i].mean() / bi[i].mean() - 1, issue)]
                    r["bs3_dm_p"] = float(tt["p_bs_all3_250"])
                    r["vs_change_pct"] = 100 * tt["rel_vs"]
                    r["vs_dm_p"] = float(tt["p_vs"])
                rec[cop] = r
            out[f"{key}_{mode}"] = rec
            print(key, mode, {c: round(rec[c]["ratio_to_obs"], 3) for c in COPS}, flush=True)
    return out


def scale_factors(J, ao, target_freq):
    """Factor a[i, h] multiplying the quantiles of lead h: one value per test year and lead for forecasts whose target
    falls in October-February, 1 elsewhere; chosen so that the mean P(X_h > 250) of those forecasts equals
    target_freq(Y, h, rows)."""
    from analyze_main import exceed_prob
    a = np.ones((len(J["q"]), 3))
    info = []
    for Y in SE.TEST:
        for h in range(3):
            tgt = pd.DatetimeIndex(J["issue"]) + pd.Timedelta(days=h + 1)
            s = (J["year"] == Y) & np.isin(tgt.month, WINTER)
            if not s.any():
                continue
            f = target_freq(Y, h, s)
            q = J["q"][s, h]

            def mean_p(la):
                return exceed_prob(q, SE.EE.TAUS, 250.0 / np.exp(la)).mean()
            lo, hi = -2.0, 2.0
            for _ in range(80):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if mean_p(mid) < f else (lo, mid)
            la = (lo + hi) / 2
            a[s, h] = np.exp(la)
            info.append({"year": Y, "lead": h + 1, "n_winter": int(s.sum()), "target_freq": f,
                         "mean_p_before": mean_p(0.0), "mean_p_after": mean_p(la), "factor": float(np.exp(la))})
    return a, info


def pit_copula(J, P, raw=False):
    """P3 from the empirical copula of the earlier years' normal scores (ranks, or raw PIT values)."""
    out = np.empty(len(P))
    for Y in SE.TEST:
        s = J["year"] == Y
        zz, _, _ = SE.pool(J, Y)
        U = stats.norm.cdf(zz) if raw else (stats.rankdata(zz, axis=0) - 0.5) / len(zz)
        thr = 1 - P[s]  # level F_h(250) of each forecast
        out[s] = (U[None, :, :] > thr[:, None, :]).all(axis=2).mean(axis=1)
    return out


def part_b(ao):
    J = SE.load("log", "nwp")
    issue = pd.Series(pd.DatetimeIndex(J["issue"]))
    o = (J["y"] > 250).all(axis=1).astype(float)
    win_obs = ao[ao.index.month.isin(WINTER)]

    def ex_ante(Y, h, s):
        w = win_obs[(win_obs.index >= "2018-01-01") & (win_obs.index < f"{Y}-01-01")]
        return float((w > 250).mean())

    def oracle(Y, h, s):
        return float((J["y"][s, h] > 250).mean())

    P0 = SE.marginal_exceed(J, 250.0)
    variants, scales = {}, {}
    for tag, fn in (("forecast", None), ("ex_ante", ex_ante), ("oracle", oracle)):
        if fn is None:
            P = P0
        else:
            a, info = scale_factors(J, ao, fn)
            scales[tag] = info
            P = SE.marginal_exceed(J, 250.0, scale=a)
        variants[f"ind|{tag}"] = SE.exact_event(J, P, (0, 1, 2), "ind")
        variants[f"gauss|{tag}"] = SE.exact_event(J, P, (0, 1, 2), "gauss")
        variants[f"pit_rank|{tag}"] = pit_copula(J, P, raw=False)
        variants[f"pit_raw|{tag}"] = pit_copula(J, P, raw=True)
        variants[f"upper_bound|{tag}"] = P.min(axis=1)
    stored = pd.read_parquet(EP / "daily_log_cqr_aci.parquet")
    stored = stored[stored["mode"] == "nwp"].sort_values("issue")
    res = {"n": int(len(o)), "events": int(o.sum()), "obs_pct": 100 * o.mean(),
           "stored_mc": {c: 100 * stored[f"p_{c}_all3_250.0"].mean() for c in ("ind", "gauss")}}
    base_bs = ((variants["gauss|forecast"] - o) ** 2).mean()
    for k, p in variants.items():
        b = (p - o) ** 2
        res[k] = {"p3_pct": 100 * p.mean(), "ratio_to_obs": p.mean() / o.mean(), "ratio_ci": ratio_ci(p, o, issue),
                  "bs3": b.mean(), "bs3_change_vs_gauss_pct": 100 * (b.mean() / base_bs - 1),
                  "mean_p_on_event_days": float(p[o > 0].mean())}
        print(f"{k:24s} P3 {100 * p.mean():.3f}%  ratio {p.mean() / o.mean():.3f}  BS3 {b.mean():.5f}", flush=True)
    res["scale_factors"] = scales
    # marginal probabilities on the 14 event days, the root of the upper bound
    ev = o > 0
    res["marginals_on_event_days"] = {f"lead{h + 1}": {"mean": float(P0[ev, h].mean()), "min": float(P0[ev, h].min()),
                                                        "max": float(P0[ev, h].max())} for h in range(3)}
    res["marginal_winter_mean_vs_obs"] = {}
    for h in range(3):
        tgt_w = np.isin((pd.DatetimeIndex(J["issue"]) + pd.Timedelta(days=h + 1)).month, WINTER)
        res["marginal_winter_mean_vs_obs"][f"lead{h + 1}"] = {
            "mean_p": float(P0[tgt_w, h].mean()), "obs": float((J["y"][tgt_w, h] > 250).mean()),
            "n": int(tgt_w.sum())}
    res["correlations"] = {str(Y): R.round(4).tolist() for Y, R in SE.year_corr(J).items()}
    res["pools"] = {str(Y): {"n": int(len(SE.pool(J, Y)[0])), "source": SE.pool(J, Y)[2]} for Y in SE.TEST}
    res["label"] = "exploratory, post hoc"
    return res


def main():
    ao = allobs()
    a = part_a()
    b = part_b(ao)
    write_part("t2_copulas", {"A_stored_copulas": a, "B_decomposition_log_ifs": b}, "sf_t2_copulas.py")


if __name__ == "__main__":
    main()
