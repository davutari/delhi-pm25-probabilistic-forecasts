"""Optimisation layer of candidate C1 (online quantile combination), run after C1 passed the screen.
TPE (optuna, 60 trials, seed 0) on 2021-2022; check on 2023 against the fixed best arm (supplementary section S2). Writes results/smoke/c1_tune.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import optuna  # noqa: E402

from smoke_lib import MEMBERS, OUT, TAUS, baseline_scores, calib, members, score  # noqa: E402
from smoke_post import feats, frame  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)
DATA = {}
BASE = {}


def regimes(h, keys, n):
    city, X = feats(h)
    lv = X["f_logVge"].reindex(keys["issue"]).to_numpy()
    if n == 1:
        return None
    ref = X["f_logVge"].loc["2018-01-01":"2019-12-31"].dropna()
    cuts = np.quantile(ref, np.arange(1, n) / n)
    return np.searchsorted(cuts, np.nan_to_num(lv, nan=float(np.median(ref))))


def ewa_general(keys, zs, names, reg, eta, rho, bw):
    k = np.arange(len(TAUS))
    if bw < 1e-6:
        S = np.eye(len(TAUS))
    else:
        S = np.exp(-0.5 * ((k[:, None] - k[None, :]) / bw) ** 2)
        S = S / S.sum(axis=1, keepdims=True)
    # smoothing of regrets across levels: combine the members' level-wise forecasts after smoothing the
    # cumulative regrets; implemented by running ewa on regret-smoothed weights
    Z = np.stack([zs[n] for n in names], axis=0)
    ly = np.log(keys["y"].to_numpy())
    issue, target = keys["issue"].to_numpy(), keys["target"].to_numpy()
    order, by_target = np.argsort(issue, kind="stable"), np.argsort(target, kind="stable")
    nreg = 1 if reg is None else int(reg.max()) + 1
    rg = np.zeros(len(keys), dtype=int) if reg is None else reg
    R = np.zeros((nreg, len(names), len(TAUS)))
    out = np.zeros((len(keys), len(TAUS)))
    used = np.zeros((len(keys), len(names), len(TAUS)))
    done = np.zeros(len(keys), dtype=bool)
    ptr = 0
    for i in order:
        while ptr < len(by_target) and target[by_target[ptr]] <= issue[i]:
            j = by_target[ptr]
            if done[j]:
                xhat = (used[j] * Z[:, j, :]).sum(axis=0)
                g = (ly[j] < xhat).astype(float) - TAUS
                R[rg[j]] = rho * R[rg[j]] + g[None, :] * (xhat[None, :] - Z[:, j, :])
            ptr += 1
        a = eta * (R[rg[i]] @ S.T)
        w = np.exp(a - a.max(axis=0, keepdims=True))
        w = w / w.sum(axis=0, keepdims=True)
        used[i] = w
        out[i] = (w * Z[:, i, :]).sum(axis=0)
        done[i] = True
    return out


def evaluate(p, years):
    names = ("log",) + tuple(m for m in MEMBERS[1:] if p[f"use_{m}"])
    rels = []
    for h in (1, 2, 3):
        if h not in DATA:
            DATA[h] = members(h, MEMBERS)
        keys, zs = DATA[h]
        reg = regimes(h, keys, p["regimes"])
        z = ewa_general(keys, zs, names, reg, p["eta"], p["rho"], p["bw"])
        cs = score(calib(frame(keys, z), h), years)
        if (h, years) not in BASE:
            BASE[(h, years)] = baseline_scores("stored", h, years)
        bs = BASE[(h, years)]
        m = cs.merge(bs, on=["issue", "target", "year", "y"], suffixes=("_c", "_b"))
        rels.append(m["crps_c"].mean() / m["crps_b"].mean() - 1)
    return float(np.mean(rels)), rels


def main():
    def objective(trial):
        p = {"eta": trial.suggest_float("eta", 0.05, 5.0, log=True), "rho": trial.suggest_float("rho", 0.95, 0.999),
             "regimes": trial.suggest_int("regimes", 1, 3), "bw": trial.suggest_float("bw", 0.0, 3.0)}
        for m in MEMBERS[1:]:
            p[f"use_{m}"] = trial.suggest_categorical(f"use_{m}", [True, False])
        return evaluate(p, (2021, 2022))[0]
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=60)
    best = study.best_params
    fixed = {"eta": 0.60, "rho": 0.99, "regimes": 2, "bw": 0.0, **{f"use_{m}": True for m in MEMBERS[1:]}}
    t_val, t_rels = evaluate(best, (2021, 2022))
    f_val, f_rels = evaluate(fixed, (2021, 2022))
    t_chk, t_chk_rels = evaluate(best, (2023,))
    f_chk, f_chk_rels = evaluate(fixed, (2023,))
    out = {"best": best, "tuned_2021_22": t_val, "fixed_2021_22": f_val, "tuned_2023": t_chk, "tuned_2023_h": t_chk_rels,
           "fixed_2023": f_chk, "fixed_2023_h": f_chk_rels, "chosen": "tuned" if t_chk < f_chk else "fixed",
           "trials": [{"value": t.value, **t.params} for t in study.trials]}
    (OUT / "c1_tune.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "trials"}, indent=1, default=float))


if __name__ == "__main__":
    main()
