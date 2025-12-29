from __future__ import annotations
from pathlib import Path
import os
import subprocess

def _find_one(root: Path, name: str) -> Path:
    cmd = f'find "{root}" -type f -name "{name}" | head -n 1'
    out = subprocess.check_output(["bash", "-lc", cmd], text=True).strip()
    if not out:
        raise FileNotFoundError(f"Not found: {name} under {root}")
    return Path(out)

def get_pdk_root() -> Path:
    env = os.environ.get("PDK_ROOT")
    if env:
        return Path(env)
    return Path.cwd() / "pdks"

def resolve_sky130_paths() -> dict[str, Path]:
    pdk_root = get_pdk_root()
    sky_lib = _find_one(pdk_root, "sky130.lib.spice")
    scell_raw = _find_one(pdk_root, "sky130_fd_sc_hd.spice")

    patched = Path.cwd() / "build" / "sky130_fd_sc_hd.ngspice.spice"
    scaled  = Path.cwd() / "build" / "cells" / "sky130_fd_sc_hd__inv_1__scaled.spice"

    if not patched.exists():
        raise FileNotFoundError(f"Missing patched stdcell: {patched}")
    if not scaled.exists():
        raise FileNotFoundError(f"Missing scaled cell: {scaled}")

    return {
        "PDK_ROOT": pdk_root,
        "SKY130_LIB": sky_lib,
        "SCELL_RAW": scell_raw,
        "SCELL_PATCHED": patched,
        "INV_SCALED": scaled,
    }
