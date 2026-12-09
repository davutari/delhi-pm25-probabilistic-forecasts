"""Back-trajectory footprints of the target day: transport features for the PM2.5 forecasts of Delhi.

For target IST day T and lead h (issue at the end of IST day D = T - h), 24 hourly releases at Delhi during day
T are traced back 72 h through the 100 m wind on the regional grid of fetch_wind_grid.py (two-dimensional
kinematic trajectories, Heun steps of one hour, bilinear interpolation in space). Winds: ERA5 for every hour in
perfect-prognosis mode ('pp'); in forecast mode ('nwp') ERA5 for hours up to the end of day D and the archived
IFS forecast at lead day k for the hours of day D+k, so nothing after the issue time is used.
Along each path the source fields are sampled with a Gaussian kernel whose width grows with travel time a,
sigma(a) = sigma0 + sqrt(2 K a), weighted by exp(-a / tau) for removal and dilution, and divided by the
climatological boundary-layer height at the parcel position, since fresh emissions mix through that layer:
  fp_fire     MODIS fire radiative power of India and Pakistan (confidence >= 30, vegetation fires) with a
              diurnal burning profile; fires are known up to day D only, so later days use the mean field of
              D-2..D (persistence) in both modes; days after the last released FIRMS file use a day-of-year
              climatology of 2017-2023
  fp_anth     EDGAR v8.1 total PM2.5 emissions of 2022 (static), from a travel time of anth_min_age hours on, so
              that the local emissions are left to the persistence features
  fp_rain24, fp_rain72   precipitation met along the last 24 and 72 hours of the path (wet removal)
  fp_d24, fp_d48, fp_d72 mean distance of the parcels from Delhi 24, 48 and 72 hours before arrival (km)
  fp_brg_sin, fp_brg_cos, fp_brg_R   mean direction of the parcels 24 hours before arrival and its consistency
  fp_alive    share of path points with valid winds inside the grid
  fp_sig_*    depth-2 log-signature (Levy areas) of the path in the channels x, y (km east and north of Delhi),
              cumulative fire and cumulative anthropogenic exposure, taken from arrival backwards: xy measures the
              turning of the path, xf, yf, xa, ya where along the path the exposure is met, fa the order of fire
              and anthropogenic exposure (not used by the first screening)
Each feature is the mean over the 24 releases of day T; days with fp_alive below 0.5 get missing values.

Usage: python -I src/footprint.py build [modis|viirs-snpp]
  writes data/interim/footprint_<mode>_h<h>.parquet (MODIS) or footprint_viirs_<mode>_h<h>.parquet
"""
from __future__ import annotations

import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"

LAT0, LON0, DG, NLAT, NLON = 22.0, 68.0, 2.0, 7, 11          # wind grid
FLAT0, FLON0, FG, FNLAT, FNLON = 22.0, 68.0, 0.25, 49, 81    # source grid
DELHI = (28.61, 77.21)
IST_NS = np.int64(19800 * 10**9)
DAY_NS = np.int64(86400 * 10**9)
HOUR_NS = np.int64(3600 * 10**9)
SIG_LEVELS = np.array([25.0, 50.0, 100.0, 150.0, 200.0, 300.0])
KM_PER_DEG = 111.195
AGE = 72
SIG = ["fp_sig_xy", "fp_sig_xf", "fp_sig_yf", "fp_sig_xa", "fp_sig_ya", "fp_sig_fa"]
FEATURES = ["fp_fire", "fp_anth", "fp_rain24", "fp_rain72", "fp_d24", "fp_d48", "fp_d72", "fp_brg_sin",
            "fp_brg_cos", "fp_brg_R"] + SIG + ["fp_alive"]


@dataclass(frozen=True)
class FPParams:
    tau: float = 48.0         # h, e-folding time of removal and dilution along the path
    sigma0: float = 25.0      # km, kernel width at arrival
    K: float = 2.0e4          # m2 s-1, growth of the kernel with travel time
    fire_peak: float = 14.0   # IST hour of the diurnal burning maximum
    fire_width: float = 3.0   # h
    anth_min_age: int = 6     # h


# ----------------------------------------------------------------------------- inputs
def _grid_frame(kind):
    files = sorted((RAW / "wind_grid").glob(f"{kind}_*.parquet"))
    if not files:
        return None
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.drop_duplicates(["time", "lat", "lon"])


class Winds:
    """Hourly u, v (m/s) and precipitation (mm/h) on the wind grid; source 0 = ERA5, 1..3 = IFS lead days."""

    def __init__(self):
        era, ifs = _grid_frame("era5"), _grid_frame("ifs")
        t1 = era["time"].max() if ifs is None else max(era["time"].max(), ifs["time"].max())
        self.axis = pd.date_range(era["time"].min(), t1, freq="h")
        self.t0_ns = np.int64(self.axis[0].value)
        shape = (4, len(self.axis), NLAT, NLON)
        self.U = np.full(shape, np.nan, np.float32)
        self.V = np.full(shape, np.nan, np.float32)
        self.P = np.full(shape, np.nan, np.float32)
        self._put(era, 0, "wind_speed_100m", "wind_direction_100m", "precipitation")
        if ifs is not None:
            for k in (1, 2, 3):
                self._put(ifs, k, f"wind_speed_100m_previous_day{k}", f"wind_direction_100m_previous_day{k}",
                          f"precipitation_previous_day{k}")
        self.blh_clim = self._blh_climatology(era)

    def _index(self, df):
        ti = self.axis.get_indexer(df["time"])
        ii = np.rint((df["lat"].to_numpy() - LAT0) / DG).astype(int)
        jj = np.rint((df["lon"].to_numpy() - LON0) / DG).astype(int)
        return ti, ii, jj

    def _put(self, df, src, ws, wd, pr):
        ti, ii, jj = self._index(df)
        ok = ti >= 0
        w = df[ws].to_numpy(np.float32)
        d = np.deg2rad(df[wd].to_numpy(np.float32))
        self.U[src, ti[ok], ii[ok], jj[ok]] = (-w * np.sin(d))[ok]
        self.V[src, ti[ok], ii[ok], jj[ok]] = (-w * np.cos(d))[ok]
        self.P[src, ti[ok], ii[ok], jj[ok]] = df[pr].to_numpy(np.float32)[ok]

    def _blh_climatology(self, era):
        """Mean ERA5 boundary-layer height by month and UTC hour (2017-2023), floor 50 m."""
        e = era[era["time"] < pd.Timestamp("2024-01-01")]
        ii = np.rint((e["lat"].to_numpy() - LAT0) / DG).astype(int)
        jj = np.rint((e["lon"].to_numpy() - LON0) / DG).astype(int)
        mo, hr = e["time"].dt.month.to_numpy() - 1, e["time"].dt.hour.to_numpy()
        s = np.zeros((12, 24, NLAT, NLON))
        n = np.zeros((12, 24, NLAT, NLON))
        b = e["boundary_layer_height"].to_numpy(float)
        ok = np.isfinite(b)
        np.add.at(s, (mo[ok], hr[ok], ii[ok], jj[ok]), b[ok])
        np.add.at(n, (mo[ok], hr[ok], ii[ok], jj[ok]), 1)
        with np.errstate(invalid="ignore"):
            c = s / n
        allm = np.nansum(s, axis=0) / np.maximum(n.sum(axis=0), 1)
        c = np.where(np.isfinite(c), c, allm[None])
        return np.maximum(c, 50.0).astype(np.float32)


def fine_area():
    lat = FLAT0 + FG * np.arange(FNLAT)
    return ((FG * KM_PER_DEG) ** 2 * np.cos(np.deg2rad(lat)))[:, None] * np.ones((1, FNLON))


def smooth_levels(field):
    out = np.empty((len(SIG_LEVELS), FNLAT, FNLON), np.float32)
    for k, s in enumerate(SIG_LEVELS):
        sy = s / (FG * KM_PER_DEG)
        sx = s / (FG * KM_PER_DEG * np.cos(np.deg2rad(28.0)))
        out[k] = gaussian_filter(field.astype(np.float64), sigma=(sy, sx), mode="constant", truncate=3.0)
    return out


def _fine_index(lat, lon):
    i = np.rint((lat - FLAT0) / FG).astype(int)
    j = np.rint((lon - FLON0) / FG).astype(int)
    ok = (i >= 0) & (i < FNLAT) & (j >= 0) & (j < FNLON)
    return i, j, ok


def load_edgar():
    """EDGAR v8.1 total PM2.5 emissions of 2022 on the source grid (t km-2 yr-1), smoothed at every level."""
    with zipfile.ZipFile(RAW / "edgar" / "v8.1_FT2022_AP_PM2.5_2022_TOTALS.zip") as z, \
            z.open("v8.1_FT2022_AP_PM2.5_2022_TOTALS.txt") as f:
        d = pd.read_csv(f, sep=";", skiprows=2)
    d = d[d["lat"].between(FLAT0 - 1, FLAT0 + FG * FNLAT + 1) & d["lon"].between(FLON0 - 1, FLON0 + FG * FNLON + 1)]
    i, j, ok = _fine_index(d["lat"].to_numpy() + 0.05, d["lon"].to_numpy() + 0.05)  # lower-left corners -> centres
    g = np.zeros((FNLAT, FNLON))
    np.add.at(g, (i[ok], j[ok]), d["emission"].to_numpy(float)[ok])
    return smooth_levels(g / fine_area())


def load_fires(first="2017-09-01", last="2026-10-05", instrument="modis"):
    """Daily fire radiative power on the source grid (MW km-2), smoothed at every level; MODIS detections with
    confidence >= 30 or VIIRS S-NPP detections of nominal or high confidence, vegetation fires only.

    Returns (days, fields[n_days, n_levels, FNLAT, FNLON], last observed day, imputed flags)."""
    folder = RAW / ("firms" if instrument == "modis" else "firms_viirs")
    frames = []
    for c in ("India", "Pakistan"):
        for f in sorted(folder.glob(f"{instrument}_*_{c}.csv")):
            frames.append(pd.read_csv(f, usecols=["latitude", "longitude", "acq_date", "acq_time", "confidence",
                                                  "frp", "type"], dtype={"confidence": str}))
    d = pd.concat(frames, ignore_index=True)
    if instrument == "modis":
        keep = pd.to_numeric(d["confidence"], errors="coerce") >= 30
    else:
        keep = d["confidence"].str.lower().str[0].isin(["n", "h"])
    d = d[keep & (pd.to_numeric(d["type"], errors="coerce") == 0)]
    hhmm = d["acq_time"].astype(int)
    t = (pd.to_datetime(d["acq_date"]) + pd.to_timedelta(hhmm // 100, unit="h")
         + pd.to_timedelta(hhmm % 100, unit="m") + pd.Timedelta(seconds=19800))
    day = t.dt.normalize()
    i, j, ok = _fine_index(d["latitude"].to_numpy(), d["longitude"].to_numpy())
    days = pd.date_range(first, last, freq="D")
    di = days.get_indexer(day)
    ok &= di >= 0
    raw = np.zeros((len(days), FNLAT, FNLON), np.float32)
    np.add.at(raw, (di[ok], i[ok], j[ok]), d["frp"].to_numpy(np.float32)[ok])
    raw /= fine_area().astype(np.float32)
    last_obs = day.max()
    imputed = np.asarray(days > last_obs)
    if imputed.any():
        hist = (days >= pd.Timestamp("2017-01-01")) & (days <= pd.Timestamp("2023-12-31"))
        doy = days.dayofyear.to_numpy()
        for k in np.flatnonzero(imputed):
            dd = np.abs(doy - doy[k])
            sel = hist & (np.minimum(dd, 366 - dd) <= 7)
            raw[k] = raw[sel].mean(axis=0)
    fields = np.stack([smooth_levels(raw[k]) for k in range(len(days))])
    return days, fields, last_obs, imputed


# ----------------------------------------------------------------------------- trajectories
def _bilin_coarse(F, s, ti, lat, lon):
    """Bilinear value of F[s, ti] at the positions; missing positions (a step from a missing wind) give NaN."""
    bad = ~(np.isfinite(lat) & np.isfinite(lon))
    fi = np.clip((np.where(bad, LAT0, lat) - LAT0) / DG, 0, NLAT - 1 - 1e-6)
    fj = np.clip((np.where(bad, LON0, lon) - LON0) / DG, 0, NLON - 1 - 1e-6)
    i0, j0 = fi.astype(int), fj.astype(int)
    di, dj = fi - i0, fj - j0
    val = ((1 - di) * (1 - dj) * F[s, ti, i0, j0] + (1 - di) * dj * F[s, ti, i0, j0 + 1]
           + di * (1 - dj) * F[s, ti, i0 + 1, j0] + di * dj * F[s, ti, i0 + 1, j0 + 1])
    return np.where(bad, np.nan, val)


def _fine_weights(lat, lon):
    """Lower-left indices and bilinear weights of the parcel positions on the source grid."""
    fi = np.clip((lat - FLAT0) / FG, 0, FNLAT - 1 - 1e-6)
    fj = np.clip((lon - FLON0) / FG, 0, FNLON - 1 - 1e-6)
    i0, j0 = fi.astype(int), fj.astype(int)
    di, dj = fi - i0, fj - j0
    return i0, j0, di, dj


def _gather_fine(G, lead_idx, i0, j0, di, dj):
    """Bilinear sample of G[lead_idx, i, j] (lead_idx may be an array or a tuple of index arrays)."""
    a = G[lead_idx + (i0, j0)] if isinstance(lead_idx, tuple) else G[lead_idx, i0, j0]
    b = G[lead_idx + (i0, j0 + 1)] if isinstance(lead_idx, tuple) else G[lead_idx, i0, j0 + 1]
    c = G[lead_idx + (i0 + 1, j0)] if isinstance(lead_idx, tuple) else G[lead_idx, i0 + 1, j0]
    d = G[lead_idx + (i0 + 1, j0 + 1)] if isinstance(lead_idx, tuple) else G[lead_idx, i0 + 1, j0 + 1]
    return (1 - di) * (1 - dj) * a + (1 - di) * dj * b + di * (1 - dj) * c + di * dj * d


def _inside(lat, lon):
    return (lat >= LAT0) & (lat <= LAT0 + DG * (NLAT - 1)) & (lon >= LON0) & (lon <= LON0 + DG * (NLON - 1))


def haversine_bearing(lat, lon):
    la1, lo1 = np.deg2rad(DELHI[0]), np.deg2rad(DELHI[1])
    la2, lo2 = np.deg2rad(lat), np.deg2rad(lon)
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    dist = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    brg = np.arctan2(np.sin(lo2 - lo1) * np.cos(la2),
                     np.cos(la1) * np.sin(la2) - np.sin(la1) * np.cos(la2) * np.cos(lo2 - lo1))
    return dist, brg


def build(mode, h, targets, W: Winds, fires, edgar, prm: FPParams = FPParams(), return_paths=False):
    """Footprint features for target IST days `targets` at lead h; DataFrame indexed by target day.

    With return_paths the parcel positions are returned too, as float32 arrays (days, 24 releases, AGE + 1) of
    latitude and longitude from arrival backwards, with the alive flag of the last step."""
    fdays, ffields, _, _ = fires
    targets = pd.DatetimeIndex(targets)
    nd = len(targets)
    # releases at UTC hh:00 inside IST day T: from T-1 19:00 to T 18:00 UTC
    rel = (targets.values.astype("datetime64[ns]").astype(np.int64)[:, None] - IST_NS + 30 * 60 * 10**9
           + HOUR_NS * np.arange(24)[None, :]).ravel()
    n = rel.size
    D = np.repeat(targets.values.astype("datetime64[ns]").astype(np.int64) // DAY_NS - h, 24)  # issue IST day number
    ti0 = (rel - W.t0_ns) // HOUR_NS
    lat = np.full(n, DELHI[0])
    lon = np.full(n, DELHI[1])
    alive = (ti0 >= AGE + 1) & (ti0 < len(W.axis))
    ti0 = np.clip(ti0, 0, len(W.axis) - 1)
    lat_hist = np.empty((AGE + 1, n), np.float32)
    lon_hist = np.empty((AGE + 1, n), np.float32)
    lat_hist[0], lon_hist[0] = lat, lon
    acc_fire = np.zeros(n)
    acc_anth = np.zeros(n)
    coslat = np.cos(np.deg2rad(DELHI[0]))
    cur = np.zeros((4, n))   # x, y, cumulative fire, cumulative anthropogenic exposure, from arrival backwards
    area = np.zeros((6, n))  # Levy areas of the channel pairs xy, xf, yf, xa, ya, fa
    pairs = ((0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3))
    rain24 = np.zeros(n)
    rain72 = np.zeros(n)
    alive_steps = np.zeros(n)
    fday0 = np.int64(fdays[0].value) // DAY_NS
    diurnal_norm = np.mean(np.exp(-0.5 * ((np.arange(24) + 0.5 - prm.fire_peak) / prm.fire_width) ** 2))

    def source(t_ns):
        if mode == "pp":
            return np.zeros(n, int)
        lead = (t_ns + IST_NS) // DAY_NS - D
        return np.clip(lead, 0, 3).astype(int)

    for k in range(AGE):
        t1 = rel - k * HOUR_NS
        t2 = t1 - HOUR_NS
        ti1 = np.clip(ti0 - k, 0, None)
        ti2 = np.clip(ti0 - k - 1, 0, None)
        s1, s2 = source(t1), source(t2)
        u1 = _bilin_coarse(W.U, s1, ti1, lat, lon)
        v1 = _bilin_coarse(W.V, s1, ti1, lat, lon)
        latp = lat - v1 * 3600 / (KM_PER_DEG * 1000)
        lonp = lon - u1 * 3600 / (KM_PER_DEG * 1000 * np.cos(np.deg2rad(lat)))
        u2 = _bilin_coarse(W.U, s2, ti2, latp, lonp)
        v2 = _bilin_coarse(W.V, s2, ti2, latp, lonp)
        um, vm = 0.5 * (u1 + u2), 0.5 * (v1 + v2)
        nlat = lat - vm * 3600 / (KM_PER_DEG * 1000)
        nlon = lon - um * 3600 / (KM_PER_DEG * 1000 * np.cos(np.deg2rad(lat)))
        ok = alive & np.isfinite(nlat) & np.isfinite(nlon) & _inside(nlat, nlon)
        lat = np.where(ok, nlat, lat)
        lon = np.where(ok, nlon, lon)
        alive = ok
        lat_hist[k + 1], lon_hist[k + 1] = lat, lon
        age = k + 1
        alive_steps += alive
        # precipitation at the new position and time t2
        p = _bilin_coarse(W.P, s2, ti2, lat, lon)
        p = np.where(alive & np.isfinite(p), p, 0.0)
        rain72 += p
        if age <= 24:
            rain24 += p
        # kernel width and level interpolation (same for every particle at this age)
        sig = prm.sigma0 + np.sqrt(2 * prm.K * age * 3600) / 1000.0
        lf = np.interp(sig, SIG_LEVELS, np.arange(len(SIG_LEVELS)))
        l0 = int(min(np.floor(lf), len(SIG_LEVELS) - 2))
        wl = lf - l0
        i0, j0, di, dj = _fine_weights(lat, lon)
        # boundary-layer height (climatology by month and UTC hour) at the parcel
        tt = pd.to_datetime(t2)
        mo, hr = tt.month.to_numpy() - 1, tt.hour.to_numpy()
        fi = np.clip((lat - LAT0) / DG, 0, NLAT - 1 - 1e-6)
        fj = np.clip((lon - LON0) / DG, 0, NLON - 1 - 1e-6)
        a0, b0 = fi.astype(int), fj.astype(int)
        da, db = fi - a0, fj - b0
        B = W.blh_clim
        blh = ((1 - da) * (1 - db) * B[mo, hr, a0, b0] + (1 - da) * db * B[mo, hr, a0, b0 + 1]
               + da * (1 - db) * B[mo, hr, a0 + 1, b0] + da * db * B[mo, hr, a0 + 1, b0 + 1])
        w_age = np.exp(-age / prm.tau)
        # anthropogenic emissions (static field)
        d_anth = np.zeros(n)
        if age >= prm.anth_min_age:
            ea = ((1 - wl) * _gather_fine(edgar[l0], (), i0, j0, di, dj)
                  + wl * _gather_fine(edgar[l0 + 1], (), i0, j0, di, dj))
            d_anth = np.where(alive, w_age * ea / blh, 0.0)
            acc_anth += d_anth
        # fires: observed day if not after D, else the mean of D-2..D
        tday = (t2 + IST_NS) // DAY_NS
        fut = tday > D
        dobs = np.clip(np.where(fut, D, tday) - fday0, 0, len(fdays) - 1)
        fv = np.zeros(n)
        for back in (0, 1, 2):
            dd = np.clip(dobs - back, 0, len(fdays) - 1)
            g = ((1 - wl) * _gather_fine(ffields, (dd, np.full(n, l0)), i0, j0, di, dj)
                 + wl * _gather_fine(ffields, (dd, np.full(n, l0 + 1)), i0, j0, di, dj))
            if back == 0:
                fv += np.where(fut, g / 3.0, g)
            else:
                fv += np.where(fut, g / 3.0, 0.0)
        ist_hour = ((t2 + IST_NS) % DAY_NS) / HOUR_NS
        w_d = np.exp(-0.5 * ((ist_hour - prm.fire_peak) / prm.fire_width) ** 2) / diurnal_norm
        d_fire = np.where(alive, w_age * w_d * fv / blh, 0.0)
        acc_fire += d_fire
        new = np.stack([(lon - DELHI[1]) * KM_PER_DEG * coslat, (lat - DELHI[0]) * KM_PER_DEG,
                        cur[2] + d_fire, cur[3] + d_anth])
        inc = new - cur
        for k2, (a, b) in enumerate(pairs):
            area[k2] += 0.5 * (cur[a] * inc[b] - cur[b] * inc[a])
        cur = new

    dist, brg = {}, None
    for a in (24, 48, 72):
        dist[a], b = haversine_bearing(lat_hist[a].astype(float), lon_hist[a].astype(float))
        if a == 24:
            brg = b
    out = pd.DataFrame(index=targets)
    r = lambda x: np.asarray(x, float).reshape(nd, 24).mean(axis=1)  # noqa: E731
    out["fp_fire"] = r(acc_fire)
    out["fp_anth"] = r(acc_anth)
    out["fp_rain24"] = r(rain24)
    out["fp_rain72"] = r(rain72)
    for a in (24, 48, 72):
        out[f"fp_d{a}"] = r(dist[a])
    sx, cx = r(np.sin(brg)), r(np.cos(brg))
    R = np.hypot(sx, cx)
    out["fp_brg_sin"] = sx / np.maximum(R, 1e-9)
    out["fp_brg_cos"] = cx / np.maximum(R, 1e-9)
    out["fp_brg_R"] = R
    for k2, name in enumerate(SIG):
        out[name] = r(area[k2])
    out["fp_alive"] = r(alive_steps / AGE)
    bad = out["fp_alive"] < 0.5
    out.loc[bad, FEATURES[:-1]] = np.nan
    out.index.name = "target"
    if return_paths:
        shape = (nd, 24, AGE + 1)
        return out, lat_hist.T.reshape(shape), lon_hist.T.reshape(shape)
    return out


def available_targets(W: Winds, mode, h):
    """IST target days whose release hours and 72 h history have winds of the needed sources."""
    days = pd.date_range(W.axis[0].normalize() + pd.Timedelta(days=4), W.axis[-1].normalize() - pd.Timedelta(days=1))
    have0 = np.isfinite(W.U[0]).all(axis=(1, 2))
    idx = (days.values.astype("datetime64[ns]").astype(np.int64)[:, None] - IST_NS + 30 * 60 * 10**9
           + HOUR_NS * np.arange(24)[None, :] - W.t0_ns) // HOUR_NS
    ok = have0[np.clip(idx, 0, len(have0) - 1)].all(axis=1) & (idx[:, 0] >= 0) & (idx[:, -1] < len(have0))
    if mode == "nwp":
        haveh = np.isfinite(W.U[h]).all(axis=(1, 2))
        ok &= haveh[np.clip(idx, 0, len(haveh) - 1)].all(axis=1)
    return days[ok]


def main(cmd="build", instrument="modis"):
    if cmd != "build":
        raise SystemExit(__doc__)
    t0 = time.time()
    W = Winds()
    print(f"winds {W.axis[0]} .. {W.axis[-1]}, {time.time() - t0:.0f} s", flush=True)
    fires = load_fires(instrument=instrument)
    tag = "" if instrument == "modis" else "viirs_"
    edgar = load_edgar()
    print(f"sources ready, last FIRMS day {fires[2].date()}, {time.time() - t0:.0f} s", flush=True)
    for mode in ("pp", "nwp"):
        for h in (1, 2, 3):
            targets = available_targets(W, mode, h)
            if len(targets) == 0:
                print(mode, h, "no target days", flush=True)
                continue
            out = build(mode, h, targets, W, fires, edgar)
            out.to_parquet(INTERIM / f"footprint_{tag}{mode}_h{h}.parquet")
            print(f"{mode} h={h}: {len(out)} days {targets[0].date()}..{targets[-1].date()}, "
                  f"valid {out['fp_fire'].notna().mean():.3f}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
