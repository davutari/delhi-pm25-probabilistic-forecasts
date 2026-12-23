"""Issue-time-clean IFS winds on the footprint grid, for the confirmations of exp_cams.py.

Same grid, variables, pacing and cache logic as src/fetch_wind_grid.py, but with previous_day1..4 (so that valid
day D+k can use previous_day(k+1), latest run 18 UTC of D-1) and the October-February windows the footprints use:
2024-09-25..2025-02-28, 2025-09-25..2026-02-28 and 2026-09-25..2026-12-16 (the late-September days feed the 72 h
back trajectories of early October). Output: data/raw/sprint_wind_grid/ifs_*.parquet.
Usage: python -I src/sprint/fetch_wind_grid_clean.py
"""
import sys
from datetime import date
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import fetch_wind_grid as fwg  # noqa: E402

fwg.IFS_VARS = [f"{v}_previous_day{n}" for n in (1, 2, 3, 4) for v in fwg.IFS_BASE]
fwg.periods = lambda kind, which: [("c2024", date(2024, 9, 25), date(2025, 2, 28)),
                                   ("c2025", date(2025, 9, 25), date(2026, 2, 28)),
                                   ("c2026", date(2026, 9, 25), date(2026, 12, 16))]

if __name__ == "__main__":
    fwg.main("ifs", SRC.parent / "data" / "raw" / "sprint_wind_grid", "all")
