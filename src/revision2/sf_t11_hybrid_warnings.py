"""Warning indices of the two hybrids that reached the test years (supplementary section S2).

Table S4(a) sets the critical success indices of the meteorologies, the learners, the transform and the warning level
beside those of the chain. The abstract and section 3.3 also speak of the hybrids, whose warning indices had not been
contrasted: the online combination of the five learners and the hybrid with CAMS forecasts.

Warning rule of both: P(C > c) >= p*, p* of highest CSI on the validation years 2021 to 2023 with ERA5, ties to the
higher level (mf_core.choose_level). Combination: p* chosen here from its stored raw forecasts, calibrated as in
smoke_test_c1.calibrate_mode. CAMS hybrid: p* stored by analyse_confirm in results/sprint/confirm/decision.json.
Days: the 919 days per lead of table S4(a) with IFS forecasts. Contrast: CSI minus that of the chain, 95 % intervals
from 2000 resamples of calendar months (seed 0), as in table S4(a).

Checks: the rule gives back the levels of the chain; the calibrated ERA5 and IFS forecasts of the combination equal the
stored ones; the row of VentBox-CQR of table S4(a) is reproduced with the same code.
Writes results/revision2/details/parts/t11_hybrid_warnings.json.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mf_cams import cams_cal  # noqa: E402
from mf_contrasts import c1_data, contrast_data  # noqa: E402
from mf_core import (HW, ROOT, SRC, TAUS, boot, choose_level, csi, exceed_p, hmf, low_priority,  # noqa: E402
                     month_sets, pct_ci, pstar)

sys.path.insert(0, str(SRC))
import smoke_test_c1 as stc  # noqa: E402

OUT = ROOT / "results" / "revision2" / "details" / "parts" / "t11_hybrid_warnings.json"
C = (120, 250)
QC = [f"q{k}" for k in range(19)]


def validation(cal):
    v = cal[(cal["target"].dt.year >= 2021) & (cal["target"].dt.year <= 2023)].dropna(subset=["y"])
    q = v[QC].to_numpy()
    return {c: choose_level(v["y"].to_numpy(), exceed_p(q, TAUS, float(c)), float(c)) for c in C}


def row(y, w, w0, c, sets):
    o = y > c
    rep = boot(lambda i: csi(o[i], w[i]) - csi(o[i], w0[i]), sets)
    lo, hi, bad = pct_ci(rep, "direct")
    H, M, F = hmf(o, w)
    return {"H": int(H), "M": int(M), "F": int(F), "csi": float(csi(o, w)), "dcsi": float(csi(o, w) - csi(o, w0)),
            "ci": [lo, hi], "undefined": bad}


def main():
    t0 = time.time()
    low_priority()
    out = {"script": "src/revision2/sf_t11_hybrid_warnings.py", "checks": {}, "levels": {}, "rows": {}}
    etas = json.loads((ROOT / "results" / "main" / "etas.json").read_text())
    dec = json.loads((ROOT / "results" / "sprint" / "confirm" / "decision.json").read_text())["pstar"]
    for h in (1, 2, 3):
        # levels: the rule on the chain's own validation forecasts, then on the combination
        lv = pd.read_parquet(HW / f"cal_log_h{h}_pp_cqr_aci.parquet")
        mine = {c: v[0] for c, v in validation(lv).items()}
        out["checks"][f"levels of the chain h{h}"] = bool(mine == pstar("log", h))
        raw = pd.read_parquet(HW / "smoke" / f"test_raw_c1_h{h}_pp.parquet")
        cp = stc.calibrate_mode(raw, h, "pp")
        st = pd.read_parquet(HW / "smoke" / f"test_cal_c1_h{h}_pp.parquet")
        pos = cp.set_index("issue").index.get_indexer(st["issue"])
        dev = np.abs(cp[QC].to_numpy()[pos] - st[[f"{c}_c" for c in QC]].to_numpy()).max()
        out["checks"][f"ERA5 forecasts of the combination h{h}, largest deviation"] = float(dev)
        lc = {c: v[0] for c, v in validation(cp).items()}
        lh = {c: float(dec[f"log_camsr_fp_h{h}"][str(c)]) for c in C}
        out["levels"][h] = {"chain": mine, "online combination": lc, "CAMS hybrid": lh}
        # test days of table S4(a)
        m, y, fc = contrast_data(h)
        q0 = fc["chain"][0]
        mc, _, qc = c1_data(h)
        qc = qc[mc.set_index("issue").index.get_indexer(m["issue"])]
        mh = cams_cal(h, etas)
        ph = mh.set_index("issue").index.get_indexer(m["issue"])
        keep = ph >= 0
        qh = mh[[f"q{k}_a" for k in range(19)]].to_numpy()[ph[keep]]
        sets = month_sets(m["target"])
        setsk = month_sets(m["target"][keep])
        ps = pstar("log", h)
        R = {}
        for c in C:
            w0 = exceed_p(q0, TAUS, float(c)) >= ps[c]
            qv, _, pv = fc["learner: vbox"]
            R[c] = {"n": int(len(y)), "n_cams": int(keep.sum()), "events": int((y > c).sum()),
                    "chain": row(y, w0, w0, c, sets[:1]),
                    "VentBox-CQR, check": row(y, exceed_p(qv, TAUS, float(c)) >= pv[c], w0, c, sets),
                    "online combination": row(y, exceed_p(qc, TAUS, float(c)) >= lc[c], w0, c, sets),
                    "CAMS hybrid": row(y[keep], exceed_p(qh, TAUS, float(c)) >= lh[c], w0[keep], c, setsk)}
        out["rows"][h] = R
        for c in C:
            for k, r in R[c].items():
                if isinstance(r, dict):
                    print(f"h{h} >{c} {k:22s} {r['H']:3d}/{r['M']:3d}/{r['F']:3d}  CSI {r['csi']:.3f}  "
                          f"d {r['dcsi']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]", flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["checks"], indent=1))
    print(json.dumps(out["levels"]))
    print("written", OUT, out["seconds"], "s")


if __name__ == "__main__":
    main()
