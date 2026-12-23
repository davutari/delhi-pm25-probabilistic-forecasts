"""The one-shot test of the screen winner C1 (supplementary section S2) repeated on a clean setting.

Protocol and setting exactly as src/smoke_test_c1.py (results/smoke/c1_tune.json, chosen on the validation years);
only the operational inputs change: the members' raw forecasts and the calibrated LightGBM-log base come from
results/revision/<setting> (pp rows identical to results/main), and the ventilation regime of the nwp rows is taken
from the target-day ventilation of the setting's leads. The ACI steps are those of results/main (selected on the
validation years, unchanged by the rerun). Needs raw_<member>_h<h>.parquet of all five members and the calibrated
LightGBM-log tables (analyze_main.py) in the setting directory.

Usage: python -I src/revision/exp_clean_c1.py [setting, default hw]
Writes results/revision/<setting>/smoke/{test_c1.csv, test_raw_c1_*, test_cal_c1_*}
"""
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "revision"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import smoke_lib as L  # noqa: E402
import smoke_test_c1 as T  # noqa: E402
from common import RESULTS, load_hourly_matrices  # noqa: E402
from exp_clean import SETTINGS, clean_inputs, load_fut  # noqa: E402
from experiment import assemble, load_fires  # noqa: E402
from smoke_c1_tune import ewa_general  # noqa: E402
from smoke_post import feats, frame  # noqa: E402

_stored = L.stored


def main(setting="hw"):
    d = RESULTS / "revision" / setting
    out = d / "smoke"
    out.mkdir(parents=True, exist_ok=True)

    def stored(member, h, years=L.YEARS, mode="pp"):
        keep = L.RESULTS
        try:  # the loader reads RESULTS / "main"; point it at the setting directory for this call
            L.RESULTS = _Redirect(d)
            return _stored(member, h, years, mode)
        finally:
            L.RESULTS = keep

    L.stored = stored
    scheme, dayd = SETTINGS[setting]
    fut = load_fut(scheme)

    def regimes(h, keys, n):
        if n == 1:
            return None
        city, Xpp = feats(h)
        ref = Xpp["f_logVge"].loc["2018-01-01":"2019-12-31"].dropna()
        cuts = np.quantile(ref, np.arange(1, n) / n)
        lv = Xpp["f_logVge"].reindex(keys["issue"]).to_numpy()
        nwp = (keys["mode"] == "nwp").to_numpy()
        if nwp.any():
            mats = load_hourly_matrices()
            cc, mc = clean_inputs(city, mats, fut[0]) if dayd == "clean" else (city, mats)
            Xn = assemble(cc, mc, h, None, load_fires(city.index), fut={k: fut[k] for k in (1, 2, 3)})[0]
            lv[nwp] = Xn["f_logVge"].reindex(keys["issue"][nwp]).to_numpy()
        return np.searchsorted(cuts, np.nan_to_num(lv, nan=float(np.median(ref))))

    tune = json.loads((L.OUT / "c1_tune.json").read_text())
    fixed = {"eta": 0.60, "rho": 0.99, "regimes": 2, "bw": 0.0, **{f"use_{m}": True for m in L.MEMBERS[1:]}}
    p = tune["best"] if tune["chosen"] == "tuned" else fixed
    names = ("log",) + tuple(m for m in L.MEMBERS[1:] if p[f"use_{m}"])
    print("setting:", setting, tune["chosen"], p, names, flush=True)
    rows = []
    for h in (1, 2, 3):
        for mode in ("pp", "nwp"):
            keys, zs = T.sequence(h, mode)
            keys = keys.copy()
            keys["mode"] = np.where(keys["target"] >= T.NWP_START, mode, "pp") if mode == "nwp" else "pp"
            z = ewa_general(keys, zs, names, regimes(h, keys, p["regimes"]), p["eta"], p["rho"], p["bw"])
            raw = frame(keys, z)
            raw.to_parquet(out / f"test_raw_c1_h{h}_{mode}.parquet", index=False)
            cal = T.calibrate_mode(raw, h, mode)
            start = T.TEST[0] if mode == "pp" else T.NWP_START
            cal = cal[(cal["target"] >= start) & (cal["target"] <= T.TEST[1]) & (cal["mode"] == mode)]
            base = pd.read_parquet(d / f"cal_log_h{h}_{mode}_cqr_aci.parquet")
            base = base[(base["target"] >= start) & (base["target"] <= T.TEST[1])]
            m = cal.merge(base[["issue", "target", "y"] + L.QC], on=["issue", "target", "y"], suffixes=("_c", "_b"))
            m = m.sort_values("issue").reset_index(drop=True)
            m[["issue", "target", "y"] + [f"{c}_c" for c in L.QC]].to_parquet(
                out / f"test_cal_c1_h{h}_{mode}.parquet", index=False)
            for season, months in (("all", tuple(range(1, 13))), ("winter", T.WINTER)):
                s = m[m["target"].dt.month.isin(months)]
                rec = T.metrics(s, h)
                rec.update({"h": h, "mode": mode, "season": season})
                rows.append(rec)
                print(f"h={h} {mode} {season}: n {rec['n']} CRPS {rec['crps_c']:.2f} vs {rec['crps_b']:.2f} "
                      f"({100 * rec['rel_crps']:+.2f}%, p {rec['dm_p_crps']:.3f}) BS250 {100 * rec['rel_bs250']:+.1f}% "
                      f"(p {rec['dm_p_bs250']:.3f}) BS120 {100 * rec['rel_bs120']:+.1f}% PICP90 {rec['picp90_c']:.3f}"
                      f"/{rec['picp90_b']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "test_c1.csv", index=False)


class _Redirect:
    """Stands in for RESULTS so that RESULTS / "main" / name resolves to <setting dir> / name."""

    def __init__(self, d):
        self.d = Path(d)

    def __truediv__(self, part):
        return self.d if part == "main" else self.d / part


if __name__ == "__main__":
    main(*sys.argv[1:2])
