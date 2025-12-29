from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import subprocess
import re

@dataclass
class Meas:
    ok: bool
    tplh: float | None = None
    tphl: float | None = None
    pstatic: float | None = None
    log_path: Path | None = None
    err: str | None = None

_MEAS_RE = re.compile(r"^\s*(tplh|tphl|pstatic)\s*=\s*([-+0-9.eE]+)", re.M | re.I)

def run_ngspice(netlist_text: str, workdir: Path) -> Meas:
    workdir.mkdir(parents=True, exist_ok=True)
    cir = workdir / "tb.cir"
    log = workdir / "ngspice.log"
    cir.write_text(netlist_text)

    cp = subprocess.run(
        ["ngspice", "-b", cir.name, "-o", log.name],
        cwd=str(workdir),
        capture_output=True,
        text=True,
        check=False,
    )

    if cp.returncode != 0:
        tail = ""
        if log.exists():
            try:
                tail = "\n".join(log.read_text(errors="ignore").splitlines()[-40:])
            except Exception:
                tail = ""
        err = (cp.stderr or "").strip()
        msg = (err[-800:] if err else "ngspice failed")
        if tail:
            msg += "\n--- ngspice.log tail ---\n" + tail
        return Meas(ok=False, log_path=log, err=msg)

    txt = log.read_text(errors="ignore")
    vals = {}
    for m in _MEAS_RE.finditer(txt):
        vals[m.group(1).lower()] = float(m.group(2))

    tplh = vals.get("tplh")
    tphl = vals.get("tphl")
    pstatic = vals.get("pstatic")
    ok = (tplh is not None) and (tphl is not None) and (pstatic is not None)
    return Meas(ok=ok, tplh=tplh, tphl=tphl, pstatic=pstatic, log_path=log)
