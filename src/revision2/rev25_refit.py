"""Delayed station feed, step 2: refit of the chain's learner and reissue of its forecasts.

The learner of the chain (quantile LightGBM on log PM2.5, 19 levels x seeds 0 and 1, PARAMS with n_jobs = 2) is
refitted fold by fold exactly as src/exp_main.py and src/revision/exp_clean.py fit it, on the complete archive
(target days 2018-01-01 to the end of year Y-1, perfect-prognosis features). Folds and forecasts:
  Y = 2023            ERA5-driven ('pp') forecasts of the 2023 target days, whose scores set the CQR offsets of 2024
                      (analyze_main.py falls back to them because the IFS rows start on 15 March 2024)
  Y = 2024, 2025, 2026  IFS-at-issue ('nwp', setting hw of exp_clean.py) forecasts of the operational issue days
Only the day-D station inputs of these forecasts change between the variants (rev25_lib.py); the training rows never do.

Stages
  harness   fit every fold, forecast with complete day-D inputs (L0), keep the fitted boosters (model strings,
            gzip) in --models, and check the L0 forecasts bit for bit against results/main (pp 2023) and
            results/revision/hw (nwp 2024-2026). Writes raw_log_L0_h<h>.parquet. Run rev25_harness.py next.
            Resumable: a fold whose boosters are already in <models dir> (an interrupted run) is not refitted.
  variants  only when every check of the stages inputs, refit_L0 and harness passed: reload the boosters, check
            that they reproduce the L0 forecasts bit for bit, and forecast with the L3, L6 and MISS inputs.
            Writes raw_log_variants.parquet.

Usage: python -I -X utf8 src/revision2/rev25_refit.py <harness|variants> <models dir>
       [leads, default 1,2,3]
"""
import gzip
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rev25_lib import (DAYD_COLS, HW, MAIN, NWP_START, OUT, VARIANTS, YEARS, add_checks, load_dayd,  # noqa: E402
                       low_priority, max_abs, override, same)

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import load_city, load_hourly_matrices, target_mask  # noqa: E402
from exp_clean import clean_inputs, load_fut  # noqa: E402
from exp_main import SEEDS, TAUS  # noqa: E402
from experiment import PARAMS, Theta, assemble, load_fires, load_nwp_fut, target_met, transformed_target  # noqa: E402

N_JOBS = 2   # threads of every LightGBM fit, as exp_main.py and exp_clean.py
TOL = 1e-6   # harness tolerance (the deviation found is reported; a different tree would exceed it by far)


def design(h, theta_d):
    """Training and test matrices of lead h, as exp_clean.run_horizon builds them (log learner only)."""
    theta = Theta(**theta_d)
    city = load_city()
    mats = load_hourly_matrices()
    fires = load_fires(city.index)
    idx = city.index
    y = city["pm25"].shift(-h)
    Xl_pp = assemble(city, mats, h, None, fires)[0]
    zl, _ = transformed_target(city, h, None, None, "level")
    tdate = idx + pd.Timedelta(days=h)
    fm = load_nwp_fut()
    Xm = assemble(city, mats, h, None, fires, fut=fm)[0]
    Vm, _ = target_met(city, mats, h, theta, fut=fm)
    okm = (tdate >= pd.Timestamp(NWP_START)) & Xm["f_logVha"].notna().to_numpy() & Vm.notna().to_numpy()
    fut = load_fut("hw")
    cc, mc = clean_inputs(city, mats, fut[0])
    fl = {n: fut[n] for n in (1, 2, 3)}
    Xl_hw = assemble(cc, mc, h, None, fires, fut=fl)[0]
    Vn, _ = target_met(cc, mc, h, theta, fut=fl)
    ok = okm & Xl_hw["f_logVha"].notna().to_numpy() & Vn.notna().to_numpy()
    return dict(idx=idx, y=y, zl=zl, tdate=tdate, Xl_pp=Xl_pp, Xl_hw=Xl_hw, ok=ok)


def fold(D, h, Y):
    """Training rows, test rows, test matrix and mode of fold Y (exp_main.run_horizon, exp_clean.run_horizon)."""
    idx, y, zl = D["idx"], D["y"], D["zl"]
    tr = target_mask(idx, h, "2018-01-01", f"{Y - 1}-12-31") & y.notna().to_numpy()
    te = target_mask(idx, h, f"{Y}-01-01", f"{Y}-12-31") & y.notna().to_numpy()
    okl = tr & zl.notna().to_numpy()
    if Y == 2023:
        return okl, te, D["Xl_pp"], "pp"
    return okl, te & D["ok"], D["Xl_hw"], "nwp"


def rows(D, h, Y, sel, mode, z):
    df = pd.DataFrame({"issue": D["idx"][sel], "target": D["tdate"][sel], "year": Y, "mode": mode, "h": h,
                       "y": D["y"][sel].to_numpy()})
    for k in range(len(TAUS)):
        df[f"z{k}"] = z[:, k]
    return df


def stored_rows(h, Y, mode):
    f = (MAIN if mode == "pp" else HW) / f"raw_log_h{h}.parquet"
    r = pd.read_parquet(f)
    return r[(r["mode"] == mode) & (r["year"] == Y)].reset_index(drop=True)


def model_file(models, h, Y):
    return Path(models) / f"boosters_log_h{h}_Y{Y}.pkl.gz"


def run_harness(models, leads):
    meta = json.loads((HW / "meta.json").read_text())
    params = dict(PARAMS, n_jobs=N_JOBS)
    dayd = load_dayd()
    checks = []
    t00 = time.time()
    for h in leads:
        D = design(h, meta["theta"][str(h)])
        for name, X in (("pp", D["Xl_pp"]), ("hw", D["Xl_hw"])):
            ok = same(override(X, dayd["L0"])[DAYD_COLS].to_numpy(dtype=float), X[DAYD_COLS].to_numpy(dtype=float))
            checks.append(dict(group=f"h{h}", check=f"L0 override leaves the {name} features unchanged",
                               value=float(ok), tol=0.0, ok=bool(ok)))
        out = []
        for Y in YEARS:
            t0 = time.time()
            okl, sel, X, mode = fold(D, h, Y)
            Xtr, ztr = D["Xl_pp"][okl], D["zl"][okl]
            Xte = override(X[sel], dayd["L0"])
            q = np.zeros((len(Xte), len(TAUS)))
            mf = model_file(models, h, Y)
            if mf.exists():   # resume: boosters of a fold fitted by an earlier, interrupted run of this stage
                for k, s, m in pickle.loads(gzip.decompress(mf.read_bytes())):
                    q[:, k] += lgb.Booster(model_str=m).predict(Xte, num_threads=N_JOBS) / len(SEEDS)
                mode_fit = "boosters reused"
            else:
                strs = []
                for k, t in enumerate(TAUS):
                    for s in SEEDS:
                        m = lgb.LGBMRegressor(objective="quantile", alpha=float(t), random_state=s,
                                              **params).fit(Xtr, ztr)
                        q[:, k] += m.predict(Xte) / len(SEEDS)
                        strs.append((k, s, m.booster_.model_to_string()))
                tmp = mf.with_suffix(".tmp")
                tmp.write_bytes(gzip.compress(pickle.dumps(strs), compresslevel=6))
                tmp.replace(mf)
                mode_fit = "fitted"
            z = np.sort(q, axis=1)
            df = rows(D, h, Y, sel, mode, z)
            out.append(df)
            st = stored_rows(h, Y, mode)
            same_days = len(st) == len(df) and bool((st["issue"].to_numpy() == df["issue"].to_numpy()).all())
            dev = max_abs(st[[f"z{k}" for k in range(len(TAUS))]].to_numpy(), z) if same_days else float("inf")
            checks.append(dict(group=f"h{h}", check=f"raw z of {mode} {Y} against the stored run, max abs dev",
                               value=dev, tol=TOL, ok=bool(same_days and dev <= TOL)))
            checks.append(dict(group=f"h{h}", check=f"days of {mode} {Y} as stored (n = {len(df)})",
                               value=float(len(df)), tol=0.0, ok=bool(same_days)))
            print(f"h={h} Y={Y} {mode}: train {int(okl.sum())} test {int(sel.sum())} max dev {dev:.3g} "
                  f"({mode_fit}) fold {time.time() - t0:.0f} s, total {time.time() - t00:.0f} s", flush=True)
            if not (same_days and dev <= TOL):
                add_checks(checks, "refit_L0")
                sys.exit(f"h={h} Y={Y}: the refitted forecasts do not reproduce the stored run (max dev {dev:.3g}); "
                         "stopped before any variant")
        pd.concat(out, ignore_index=True).to_parquet(OUT / f"raw_log_L0_h{h}.parquet", index=False)
    ck = add_checks(checks, "refit_L0")
    bad = ck[(ck["stage"] == "refit_L0") & ~ck["ok"]]
    print(f"refit_L0 checks {len(checks)}, failed {len(bad)}, {time.time() - t00:.0f} s", flush=True)
    if len(bad):
        print(bad.to_string(index=False))
        sys.exit(1)


def run_variants(models, leads):
    ck = pd.read_parquet(OUT / "checks.parquet")
    need = ("inputs", "refit_L0", "harness")
    if not all((ck["stage"] == s).any() for s in need) or not ck[ck["stage"].isin(need)]["ok"].all():
        sys.exit("the harness has not passed: no variant is forecast")
    meta = json.loads((HW / "meta.json").read_text())
    dayd = load_dayd()
    checks, out = [], []
    t00 = time.time()
    for h in leads:
        D = design(h, meta["theta"][str(h)])
        L0 = pd.read_parquet(OUT / f"raw_log_L0_h{h}.parquet")
        for Y in YEARS:
            okl, sel, X, mode = fold(D, h, Y)
            strs = pickle.loads(gzip.decompress(model_file(models, h, Y).read_bytes()))
            boosters = [(k, s, lgb.Booster(model_str=m)) for k, s, m in strs]
            Xs = {v: override(X[sel], dayd[v]) for v in VARIANTS}
            for v, Xte in Xs.items():
                q = np.zeros((len(Xte), len(TAUS)))
                for k, s, b in boosters:
                    q[:, k] += b.predict(Xte, num_threads=N_JOBS) / len(SEEDS)
                z = np.sort(q, axis=1)
                df = rows(D, h, Y, sel, mode, z)
                if v == "L0":
                    ref = L0[(L0["year"] == Y) & (L0["mode"] == mode)]
                    ok = same(ref[[f"z{k}" for k in range(len(TAUS))]].to_numpy(), z) and \
                        bool((ref["issue"].to_numpy() == df["issue"].to_numpy()).all())
                    checks.append(dict(group=f"h{h}", check=f"reloaded boosters reproduce L0 {mode} {Y}",
                                       value=float(ok), tol=0.0, ok=bool(ok)))
                    if not ok:
                        add_checks(checks, "variants")
                        sys.exit(f"reloaded boosters do not reproduce L0 at h={h} Y={Y}")
                    continue
                df.insert(0, "variant", v)
                out.append(df)
            print(f"h={h} Y={Y}: variants forecast, {time.time() - t00:.0f} s", flush=True)
    pd.concat(out, ignore_index=True).to_parquet(OUT / "raw_log_variants.parquet", index=False)
    add_checks(checks, "variants")
    print(f"variants done, {len(checks)} round-trip checks passed, {time.time() - t00:.0f} s", flush=True)


def main(stage, models, leads="1,2,3"):
    print("priority:", low_priority(), flush=True)
    Path(models).mkdir(parents=True, exist_ok=True)
    hs = [int(v) for v in leads.split(",") if v]
    if stage == "harness":
        run_harness(models, hs)
    elif stage == "variants":
        run_variants(models, hs)
    else:
        sys.exit(f"unknown stage {stage}")


if __name__ == "__main__":
    main(*sys.argv[1:])
