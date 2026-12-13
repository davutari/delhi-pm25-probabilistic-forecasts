"""Run time of the online combination (candidate c1, section S2) on this machine: loading the member forecasts,
building the regimes and running the weight update for 2020-2026, per lead time and meteorology, three repeats.
Same setting and members as smoke_test_c1.py; no scoring.  Writes results/smoke/timing_c1.json.
Usage: python src/time_c1.py"""
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import smoke_test_c1 as st  # noqa: E402
from smoke_c1_tune import ewa_general  # noqa: E402

REPEATS = 3


def main():
    tune = json.loads((st.OUT / "c1_tune.json").read_text())
    fixed = {"eta": 0.60, "rho": 0.99, "regimes": 2, "bw": 0.0, **{f"use_{m}": True for m in st.MEMBERS[1:]}}
    p = tune["best"] if tune["chosen"] == "tuned" else fixed
    names = ("log",) + tuple(m for m in st.MEMBERS[1:] if p[f"use_{m}"])
    out = {"setting": tune["chosen"], "members": list(names), "repeats": REPEATS,
           "machine": {"processor": platform.processor(), "python": platform.python_version()}, "runs": []}
    for rep in range(REPEATS):
        for h in (1, 2, 3):
            for mode in ("pp", "nwp"):
                t0 = time.perf_counter()
                keys, zs = st.sequence(h, mode)
                keys = keys.copy()
                keys["mode"] = np.where(keys["target"] >= st.NWP_START, mode, "pp") if mode == "nwp" else "pp"
                t1 = time.perf_counter()
                reg = st.regimes_mode(h, keys, p["regimes"])
                t2 = time.perf_counter()
                ewa_general(keys, zs, names, reg, p["eta"], p["rho"], p["bw"])
                t3 = time.perf_counter()
                out["runs"].append({"repeat": rep, "h": h, "mode": mode, "rows": int(len(keys)),
                                    "first_year": int(keys["target"].dt.year.min()),
                                    "last_year": int(keys["target"].dt.year.max()),
                                    "load_s": round(t1 - t0, 3), "regimes_s": round(t2 - t1, 3),
                                    "update_s": round(t3 - t2, 3), "total_s": round(t3 - t0, 3)})
                print(out["runs"][-1], flush=True)
    upd = [r["update_s"] for r in out["runs"]]
    tot = [r["total_s"] for r in out["runs"]]
    out["summary"] = {"update_s_min": min(upd), "update_s_max": max(upd), "total_s_min": min(tot), "total_s_max": max(tot)}
    (st.OUT / "timing_c1.json").write_text(json.dumps(out, indent=1))
    print(out["summary"])


if __name__ == "__main__":
    main()
