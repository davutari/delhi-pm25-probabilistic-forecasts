"""Score refit candidates of the hybrid screen against the seed-0 baseline (supplementary section S2).
Usage: python -I src/smoke_score.py c7a,c8,...   (names of results/smoke/raw_<name>_h<h>.parquet)
       'base0' scores the seed-0 baseline against the stored two-seed LightGBM-log (information only)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from smoke_lib import OUT, record  # noqa: E402


def main(names):
    for n in names.split(","):
        raws = {h: pd.read_parquet(OUT / f"raw_{n}_h{h}.parquet") for h in (1, 2, 3)}
        cand, arm = (n[:-1], n[-1]) if n[-1] in "abc" and n[:-1] != "" else (n, "")
        record(cand, arm, raws, "stored" if n == "base0" else "base0", note="refit, seed 0")


if __name__ == "__main__":
    main(sys.argv[1])
