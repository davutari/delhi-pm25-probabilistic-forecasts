"""Tables S6, S7 and S10 of the supplement: final captions and marks around the cells that other scripts write.

tableS6_footprint_r2.tex  cells of tableS6_footprint.tex (make_tables.py); the caption says which inputs the IFS row has.
tableS7_screen_r2.tex     cells of tableS7_screen.tex (smoke_table.py); the same mark, and the conformal PID control by name.
tableS10_aqi_r2.tex       cells of results/revision2/aqi/table_s_aqi.tex (aqi_reconstruct.py) with caption, label and the
                          number S10, so that tables S1 to S9 keep their numbers.
No cell is typed or changed here; the script stops if a text to be replaced is not found once.

Usage: python -I -X utf8 src/revision2/captions_r2.py [out dir, default manuscript/tables]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "manuscript" / "tables"
MARK = r"$^{\ddagger}$"
NOTE = (r" IFS" + MARK + r": ERA5 of the issue day and, for the later days, IFS runs disseminated up to 6\,h after the issue, "
        r"section~S1, not the inputs available at issue of the letter.}")
CAPTION_S10 = (
    r"\caption{Agreement of the \pmt\ warning events with the categories of the national air quality index rebuilt from the "
    r"station records with the conventions stated in the text. Both: days on which the city-mean \pmt\ and the city index both "
    r"exceed their thresholds; proxy only and index only: one of them; hit rate, share of the index events that the \pmt\ event "
    r"flags; FAR, share of the \pmt\ events without an index event; $\kappa$, Cohen's kappa. The table is numbered S10 to keep "
    r"the numbers of the tables that follow.}")


def swap(text, pairs):
    for old, new in pairs:
        if text.count(old) != 1:
            sys.exit(f"found {text.count(old)} times, not once: {old[:60]}")
        text = text.replace(old, new)
    return text


def body(path):
    """The table without its comment lines."""
    return "\n".join(line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("%")) + "\n"


def main(out=TAB):
    out = Path(out)
    s6 = swap(body(TAB / "tableS6_footprint.tex"), [
        ("by the rule of section~S1 before the test was run.}", "by the rule of section~S1 before the test was run." + NOTE),
        ("\nIFS & 297 &", "\nIFS" + MARK + " & 297 &")])
    s7 = swap(body(TAB / "tableS7_screen.tex"), [
        ("All rules were written down before the results they decided.}", "All rules were written down before the results they decided." + NOTE),
        ("Conformal control in place of ACI", "Conformal PID control in place of ACI"),
        ("\nIFS, all days", "\nIFS" + MARK + ", all days"),
        ("\nIFS, October to February", "\nIFS" + MARK + ", October to February")])
    s10 = swap(body(ROOT / "results" / "revision2" / "aqi" / "table_s_aqi.tex"), [
        ("\\begin{table}[t]\n\\centering\n",
         "\\begin{table}[t]\n\\renewcommand{\\thetable}{S10}\\renewcommand{\\theHtable}{S10}\n\\centering\n" + CAPTION_S10
         + "\n\\label{tab:s10}\n\\addtocounter{table}{-1}\n")])
    for name, text in (("tableS6_footprint_r2", s6), ("tableS7_screen_r2", s7), ("tableS10_aqi_r2", s10)):
        (out / f"{name}.tex").write_text("% Written by src/revision2/captions_r2.py.\n" + text, encoding="utf-8")
        print("written", out / f"{name}.tex")


if __name__ == "__main__":
    main(*sys.argv[1:2])
