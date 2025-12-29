from __future__ import annotations
from pathlib import Path
import re

def bake_scaled_cell(scaled_cell_path: Path, sn: float, sp: float, out_path: Path) -> None:
    txt = scaled_cell_path.read_text(errors="ignore")

    # Replace occurrences of { (SN)*(...) } and { (SP)*(...) } safely
    txt = txt.replace("SN", f"{sn:.10g}")
    txt = txt.replace("SP", f"{sp:.10g}")

    # also replace "{(x)*(y)}" patterns that may remain ok for ngspice
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(txt)
