"""The deep-learning baselines of exp_dl.py applied to issue-time-clean meteorology.

Same networks, inputs, training sets, seeds and early stopping as exp_dl.py; only the inputs of the operational test
forecasts change, with the settings and issue days of exp_clean.py. The test forecasts of ERA5 meteorology are
predicted again from the same networks and compared with results/main, as a check that the refitted networks are
those of the main run. Writes results/revision/<setting>/raw_{cnnbilstm,tide}_h<h>.parquet (pp rows of results/main, nwp rows
replaced).

Usage: python -I src/revision/exp_clean_dl.py [settings, default hw,cons,hw_era5d,la_era5d] [horizons, default 1,2,3]
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "revision"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import RESULTS, load_city, load_hourly_matrices, target_mask  # noqa: E402
from exp_clean import OUT, SETTINGS, YEARS, clean_inputs, load_fut  # noqa: E402
from exp_dl import SEEDS, prep, split_columns, train_predict  # noqa: E402
from exp_main import NWP_START, TAUS  # noqa: E402
from experiment import assemble, load_fires, load_nwp_fut  # noqa: E402

KINDS = ("cnnbilstm", "tide")


def run_horizon(args):
    h, settings = args
    torch.set_num_threads(2)
    city = load_city()
    mats = load_hourly_matrices()
    fires = load_fires(city.index)
    idx = city.index
    y = city["pm25"].shift(-h)
    X_pp = assemble(city, mats, h, None, fires)[0]
    Xm = assemble(city, mats, h, None, fires, fut=load_nwp_fut())[0]
    seq_cols, fut_cols = split_columns(X_pp)
    tdate = idx + pd.Timedelta(days=h)
    okm = (tdate >= pd.Timestamp(NWP_START)) & Xm["f_logVha"].notna().to_numpy()
    Xs, oks, futs = {}, {}, {}
    for s in settings:
        scheme, dayd = SETTINGS[s]
        if scheme not in futs:
            futs[scheme] = load_fut(scheme)
        fut = futs[scheme]
        cc, mc = clean_inputs(city, mats, fut[0]) if dayd == "clean" else (city, mats)
        Xs[s] = assemble(cc, mc, h, None, fires, fut={n: fut[n] for n in (1, 2, 3)})[0]
        oks[s] = okm & Xs[s]["f_logVha"].notna().to_numpy()
    logc = np.log(city["pm25"]).ffill(limit=3).fillna(np.log(80.0)).to_numpy(dtype=np.float32)
    z = np.log(y).to_numpy(dtype=np.float32)
    rows = {(s, k): [] for s in ["pp"] + list(settings) for k in KINDS}
    t0 = time.time()
    for Y in YEARS:
        tr = target_mask(idx, h, "2018-01-01", f"{Y - 1}-12-31") & np.isfinite(z)
        te = target_mask(idx, h, f"{Y}-01-01", f"{Y}-12-31") & np.isfinite(z)
        _, _, stats = prep(X_pp[tr], seq_cols, fut_cols)
        Wpp, Fpp, _ = prep(X_pp, seq_cols, fut_cols, stats)
        sets = [("pp", te, Wpp, Fpp)]
        for s in settings:
            if (te & oks[s]).any():
                W, F, _ = prep(Xs[s], seq_cols, fut_cols, stats)
                sets.append((s, te & oks[s], W, F))
        tests = [(W[sel], F[sel], logc[sel]) for _, sel, W, F in sets]
        for kind in KINDS:
            acc = [np.zeros((sel.sum(), len(TAUS))) for _, sel, _, _ in sets]
            for seed in SEEDS:
                o = train_predict(kind, Wpp[tr], Fpp[tr], logc[tr], z[tr], tests, seed)
                for a, b in zip(acc, o):
                    a += b / len(SEEDS)
            for (s, sel, _, _), q in zip(sets, acc):
                df = pd.DataFrame({"issue": idx[sel], "target": tdate[sel], "year": Y, "mode": "pp" if s == "pp" else "nwp",
                                   "h": h, "y": y[sel].to_numpy()})
                q = np.sort(q, axis=1)
                for k in range(len(TAUS)):
                    df[f"z{k}"] = q[:, k]
                rows[(s, kind)].append(df)
        print(f"h={h} Y={Y} {time.time() - t0:.0f} s", flush=True)
    return h, {k: pd.concat(v, ignore_index=True) for k, v in rows.items() if v}


def main(settings="hw,cons,hw_era5d,la_era5d", horizons="1,2,3"):
    settings = [s for s in settings.split(",") if s]
    hs = [int(v) for v in horizons.split(",") if v]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(3, len(hs))) as pool:
        for h, res in pool.map(run_horizon, [(h, settings) for h in hs]):
            for kind in KINDS:
                main_raw = pd.read_parquet(RESULTS / "main" / f"raw_{kind}_h{h}.parquet")
                zc = [f"z{k}" for k in range(len(TAUS))]
                chk = main_raw[main_raw["mode"] == "pp"].merge(res[("pp", kind)], on=["issue", "target"], suffixes=("_m", "_r"))
                d = np.abs(chk[[c + "_m" for c in zc]].to_numpy() - chk[[c + "_r" for c in zc]].to_numpy())
                print(f"h={h} {kind}: refit check on {len(chk)} ERA5 test forecasts, largest difference {d.max():.2e}",
                      flush=True)
                for s in settings:
                    new = res[(s, kind)]
                    out = pd.concat([main_raw[main_raw["mode"] == "pp"], new[main_raw.columns]], ignore_index=True)
                    (OUT / s).mkdir(parents=True, exist_ok=True)
                    out.to_parquet(OUT / s / f"raw_{kind}_h{h}.parquet", index=False)
                    print(f"h={h} {s} {kind}: nwp rows {len(new)} (main {int((main_raw['mode'] == 'nwp').sum())})",
                          flush=True)
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
