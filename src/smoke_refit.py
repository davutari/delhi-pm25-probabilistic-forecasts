"""Refit candidates of the hybrid screen (supplementary section S2, table S7) and the seed-0 baseline 'base0'.

  base0  LightGBM-log as in the main run, seed 0
  c7a/b  J-Pinball: pinball weights (C_D V_D / V_D+h)^gamma, gamma 0.5 / 1 (geometric-mean ventilation)
  c8     DLNM-Path: log PM of lags 0-2 minus the sum of V/kappa + lambda P over the following days up to D+h;
         kappa = median daily V of 2018-2019, lambda = 0.1 per mm
  c9     hourly box propagation: column mass M with dM/dt = q - (U/L) M, C = M / H, U = 10 m wind, L = 30 km, q such that day D
         is in steady state, started from the last-6-h PM of day D; feature log of the target-day mean of C
  c10    ilr balances of the co-pollutants of day D (fixed sequential binary partition) and their log centre
  c11    ammonium nitrate equilibrium (Mozurkewich 1993 constant, deliquescence correction above the DRH) from
         NH3, NO2 (20 % as HNO3) and SO2 (half as sulphate) of day D with the target-day temperature and humidity
  c12    critical slowing: lag-1 autocorrelation, variance and OU time of detrended hourly log PM over 48 h to D
  c13    augmentation: training days above the 0.9 quantile copied with primary pollutants and target scaled by
         lambda ~ U(1, 1.5)
  c14    E-SINDy box reference: sparse (STLSQ) linear model of the change of log PM on a mass-balance library,
         LightGBM-log on the residual
Writes results/smoke/raw_<name>_h<h>.parquet. Usage: python -I src/smoke_refit.py name[,name...]
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import INTERIM, ventilation  # noqa: E402
from smoke_lib import CACHE, OUT, refit  # noqa: E402


# ----------------------------------------------------------------------------- weights (C7)
def weight_jpinball(gamma):
    def w(city, mats, h, X):
        chat = city["pm25"] * np.exp(X["logVge_l0"] - X["f_logVge"])
        return chat.clip(lower=1.0) ** gamma
    return w


# ----------------------------------------------------------------------------- features
def feat_dlnm(city, mats, h, X):
    V = ventilation(mats["vc10"], 0.0)
    P = city["era_precip"].fillna(0.0)
    kappa = V.loc["2018-01-01":"2019-12-31"].median()
    loss = V / kappa + 0.1 * P
    lpm = np.log(city["pm25"])
    out = {}
    for lag in (0, 1, 2):
        s = sum(loss.shift(-j) for j in range(1 - lag, h + 1))
        out[f"dl_mem_l{lag}"] = lpm.shift(lag) - s
    return pd.DataFrame(out, index=city.index)


def hourly_met():
    f = CACHE / "era5_hourly_u_blh.parquet"
    if f.exists():
        return pd.read_parquet(f)
    e = pd.read_parquet(INTERIM / "era5_delhi_hourly_filled.parquet",
                        columns=["time", "wind_speed_10m", "boundary_layer_height"])
    m = e.groupby("time")[["wind_speed_10m", "boundary_layer_height"]].mean()
    CACHE.mkdir(parents=True, exist_ok=True)
    m.to_parquet(f)
    return m


def feat_box(city, mats, h, X, L=30.0):
    m = hourly_met()
    m["date"], m["hour"] = m.index.floor("D"), m.index.hour
    U = m.pivot(index="date", columns="hour", values="wind_speed_10m").reindex(city.index).clip(lower=0.5)
    H = m.pivot(index="date", columns="hour", values="boundary_layer_height").reindex(city.index).clip(lower=50.0)
    k = (U * 3.6 / L).to_numpy()  # per hour: wind in m/s, L in km
    Hn = H.to_numpy()
    n = len(city)
    # emission flux q of day D: day D in steady state, mean over hours of q L / (U H) equals C_D
    qD = city["pm25"].to_numpy() / np.nanmean(1.0 / (k * Hn), axis=1)
    M = city["pm25_last6h"].to_numpy() * Hn[:, 23]
    feats = np.full(n, np.nan)
    for j in range(1, h + 1):
        kj = np.vstack([k[j:], np.full((j, 24), np.nan)])  # hours of day D+j aligned with D
        Hj = np.vstack([Hn[j:], np.full((j, 24), np.nan)])
        C = np.zeros((n, 24))
        for t in range(24):
            Minf = qD / kj[:, t]
            M = Minf + (M - Minf) * np.exp(-kj[:, t])
            C[:, t] = M / Hj[:, t]
        if j == h:
            feats = np.log(np.clip(np.nanmean(C, axis=1), 1.0, None))
    return pd.DataFrame({"box_lnC": feats}, index=city.index)


def feat_ilr(city, mats, h, X):
    parts = {"pm25": city["pm25"], "coarse": (city["pm10"] - city["pm25"]).clip(lower=1.0),
             "co": 1000.0 * city["co"], "no": city["no"], "no2": city["no2"], "so2": city["so2"],
             "nh3": city["nh3"]}
    L = {k: np.log(v.clip(lower=0.1)) for k, v in parts.items()}

    def bal(A, B):
        a, b = len(A), len(B)
        return np.sqrt(a * b / (a + b)) * (sum(L[x] for x in A) / a - sum(L[x] for x in B) / b)
    out = {"ilr_part_gas": bal(["pm25", "coarse"], ["co", "no", "no2", "so2", "nh3"]),
           "ilr_fine_coarse": bal(["pm25"], ["coarse"]),
           "ilr_comb_other": bal(["co", "no", "no2"], ["so2", "nh3"]),
           "ilr_co_nox": bal(["co"], ["no", "no2"]),
           "ilr_no_no2": bal(["no"], ["no2"]),
           "ilr_so2_nh3": bal(["so2"], ["nh3"]),
           "ilr_centre": sum(L.values()) / len(L)}
    return pd.DataFrame(out, index=city.index)


def feat_nitrate(city, mats, h, X):
    T = city["era_t2m"].shift(-h) + 273.15
    aw = (city["era_rh"].shift(-h).clip(upper=95.0) / 100.0)
    nh3 = city["nh3"] * 24.45 / 17.03
    no2 = city["no2"] * 24.45 / 46.01
    so2 = city["so2"] * 24.45 / 64.07
    a = (nh3 - so2).clip(lower=0.0)  # free ammonia after (NH4)2SO4 from half of SO2
    b = 0.2 * no2
    Kp = np.exp(118.87 - 24084.0 / T - 6.025 * np.log(T))
    drh = np.exp(723.7 / T + 1.6954) / 100.0
    P1 = np.exp(-135.94 + 8763.0 / T + 19.12 * np.log(T))
    P2 = np.exp(-122.65 + 9969.0 / T + 16.22 * np.log(T))
    P3 = np.exp(-182.61 + 13875.0 / T + 24.46 * np.log(T))
    Kaq = (P1 - P2 * (1 - aw) + P3 * (1 - aw) ** 2) * (1 - aw) ** 1.75 * Kp
    Kx = np.where(aw >= drh, Kaq, Kp)
    x = ((a + b) - np.sqrt((a - b) ** 2 + 4 * Kx)) / 2
    an = np.clip(x, 0.0, None) * 80.04 / 24.45
    return pd.DataFrame({"an_eq": np.log1p(an), "an_logK": np.log(np.clip(Kx, 1e-12, None))}, index=city.index)


def hourly_city_pm():
    f = CACHE / "city_hourly_pm25.parquet"
    if f.exists():
        return pd.read_parquet(f)["pm25"]
    d = pd.read_parquet(INTERIM / "delhi_hourly_long.parquet", columns=["time", "pm25"])
    g = d.dropna().groupby("time")["pm25"].agg(["mean", "count"])
    s = g["mean"].where(g["count"] >= 10)
    CACHE.mkdir(parents=True, exist_ok=True)
    s.rename("pm25").to_frame().to_parquet(f)
    return s


def feat_slowing(city, mats, h, X):
    s = hourly_city_pm()
    s = s.reindex(pd.date_range(city.index[0], city.index[-1] + pd.Timedelta(hours=23), freq="h"))
    v = np.log(s.clip(lower=1.0)).to_numpy().reshape(len(city), 24)
    w = np.hstack([np.vstack([np.full((1, 24), np.nan), v[:-1]]), v])  # 48 h: D-1 and D
    t = np.arange(48) - 23.5
    ac1, var, tau = (np.full(len(city), np.nan) for _ in range(3))
    for i in range(len(city)):
        x = w[i]
        ok = np.isfinite(x)
        if ok.sum() < 36:
            continue
        b = np.polyfit(t[ok], x[ok], 1)
        r = np.where(ok, x - np.polyval(b, t), np.nan)
        a, c = r[:-1], r[1:]
        m = np.isfinite(a) & np.isfinite(c)
        rho = np.corrcoef(a[m], c[m])[0, 1]
        ac1[i], var[i] = rho, np.nanvar(r)
        tau[i] = -1.0 / np.log(np.clip(rho, 0.01, 0.995))
    return pd.DataFrame({"cs_ac1": ac1, "cs_var": var, "cs_tau": tau}, index=city.index)


# ----------------------------------------------------------------------------- augmentation (C13)
SCALE = [f"pm25_l{k}" for k in range(7)] + ["pm25_last6h_l0", "pm25_ma3", "pm25_ma7", "pm25_std_l0", "pm25_max_l0",
                                            "pm10_l0", "no2_l0", "co_l0", "so2_l0", "nh3_l0", "no_l0"]


def aug_emission(Xtr, ztr, w, rng):
    sel = (ztr > ztr.quantile(0.9)).to_numpy()
    lam = rng.uniform(1.0, 1.5, sel.sum())
    Xa = Xtr[sel].copy()
    for c in SCALE:
        Xa[c] = Xa[c] * lam
    za = ztr[sel] + np.log(lam)
    w2 = None if w is None else np.concatenate([w, w[sel]])
    return pd.concat([Xtr, Xa]), pd.concat([ztr, za]), w2


# ----------------------------------------------------------------------------- E-SINDy reference (C14)
def ref_sindy(X, z, tr, thr=0.02, ridge=1e-3):
    base = np.log(X["pm25_l0"])
    lib = {"lpm0": base, "lpm_ma3": np.log(X["pm25_ma3"]), "lpm_ma7": np.log(X["pm25_ma7"]),
           "lV_t": X["f_logVge"], "lV_0": X["logVge_l0"], "rhg_t": X["f_rhg"], "rhg_0": X["rhg_l0"],
           "prec_t": np.log1p(X["f_era_precip"]), "fires3": X["logfires_sum3"], "s": X["f_doy_sin"],
           "c": X["f_doy_cos"]}
    if "f_logVge_path" in X:
        lib["lV_path"] = X["f_logVge_path"]
        lib["prec_path"] = np.log1p(X["f_precip_path"])
    A = pd.DataFrame(lib)
    d = z - base
    ok = tr & A.notna().all(axis=1).to_numpy() & d.notna().to_numpy()
    mu, sd = A[ok].mean(), A[ok].std().replace(0, 1.0)
    As = ((A - mu) / sd).to_numpy()
    Atr, dtr = As[ok], d[ok].to_numpy()
    c0 = dtr.mean()
    active = np.ones(As.shape[1], dtype=bool)
    beta = np.zeros(As.shape[1])
    for _ in range(10):
        Aa = Atr[:, active]
        beta_a = np.linalg.solve(Aa.T @ Aa + ridge * len(dtr) * np.eye(active.sum()), Aa.T @ (dtr - c0))
        beta[:] = 0.0
        beta[active] = beta_a
        new = np.abs(beta) >= thr
        if (new == active).all():
            break
        active = new
    pred = c0 + np.nan_to_num(As) @ beta
    return pd.Series(np.where(A.notna().all(axis=1), base + pred, np.nan), index=X.index)


CANDS = {
    "base0": {},
    "c7a": {"weight": weight_jpinball(0.5)},
    "c7b": {"weight": weight_jpinball(1.0)},
    "c8": {"extra": feat_dlnm},
    "c9": {"extra": feat_box},
    "c10": {"extra": feat_ilr},
    "c11": {"extra": feat_nitrate},
    "c12": {"extra": feat_slowing},
    "c13": {"augment": aug_emission},
    "c14": {"ref": ref_sindy},
}


def job(args):
    name, h = args
    t0 = time.time()
    df = refit(h, **CANDS[name])
    df.to_parquet(OUT / f"raw_{name}_h{h}.parquet", index=False)
    return name, h, round(time.time() - t0)


def main(names="base0"):
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    hourly_met()
    hourly_city_pm()
    jobs = [(n, h) for n in names.split(",") if n for h in (1, 2, 3)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name, h, secs in pool.map(job, jobs):
            print(f"{name} h={h} {secs} s (elapsed {time.time() - t0:.0f} s)", flush=True)
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:2])
