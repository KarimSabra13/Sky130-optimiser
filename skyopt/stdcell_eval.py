from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import re
import hashlib
import subprocess
from typing import Optional

from skyopt.analyze_wave import analyze_wave_csv

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # repo root


@dataclass
class StdCellEval:
    ok: bool
    sn: float
    sp: float
    tp_max: float
    pstatic: float
    area: float
    score: float
    workdir: Path
    log_path: Path
    wave_path: Path


_re_num = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _parse_meas(log_text: str, name: str) -> Optional[float]:
    m = re.search(
        rf"^\s*{re.escape(name)}\s*=\s*({_re_num.pattern})",
        log_text,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if not m:
        return None
    return float(m.group(1))


def _patch_tb_for_run(tb_src: Path, tb_out: Path, sn: float, sp: float) -> dict:
    """
    - keep original includes as-is (relative to PROJECT_ROOT)
    - patch SN/SP
    - force wrdata to absolute wave path in tb_out's directory
    - write meta.json into tb_out.parent for debugging
    """
    meta = json.loads((tb_src.parent / "meta.json").read_text())
    txt = tb_src.read_text()

    # patch params
    txt = re.sub(r"^\s*\.param\s+SN\s*=.*$", f".param SN={sn}", txt, flags=re.IGNORECASE | re.MULTILINE)
    txt = re.sub(r"^\s*\.param\s+SP\s*=.*$", f".param SP={sp}", txt, flags=re.IGNORECASE | re.MULTILINE)

    wave_path = tb_out.parent / "wave.csv"

    # IMPORTANT: on ne force pas à 4 signaux "A,B,C,X" si le TB original veut plus.
    # Mais on force au minimum que A,B,C,X soient présents, et on capture l'ordre réel ensuite.
    min_sigs = [f"v({p.lower()})" for p in meta["inputs"]] + [f"v({o.lower()})" for o in meta["outputs"]]

    # replace the FIRST wrdata line (the TB generator always has one)
    def _wr_sub(m):
        return "wrdata " + str(wave_path) + " " + " ".join(min_sigs)

    txt2, nrep = re.subn(
        r"(?im)^\s*wrdata\s+.*$",
        _wr_sub,
        txt,
        count=1,
    )
    if nrep == 0:
        raise RuntimeError("No wrdata line found in tb.cir, cannot export wave.csv")

    tb_out.write_text(txt2)

    # read back the wrdata vectors from the patched tb (order matters)
    wr_m = re.search(r"(?im)^\s*wrdata\s+(\S+)\s+(.*)$", txt2)
    wave_names = min_sigs
    if wr_m:
        # tokens after filepath
        wave_names = wr_m.group(2).split()

    meta2 = dict(meta)
    meta2["wave_csv"] = str(wave_path)
    meta2["wave_names"] = wave_names  # exact vectors order for no-header CSV

    # write meta.json into workdir (so "meta exists?" becomes True)
    (tb_out.parent / "meta.json").write_text(json.dumps(meta2, indent=2))
    return meta2


def eval_stdcell_point(
    cell: str,
    sn: float,
    sp: float,
    wt: float,
    wp: float,
    wa: float,
    base_tp: float,
    base_p: float,
    base_area: float,
    cache_dir: Path = Path("runs/stdcell_cache"),
) -> StdCellEval:
    cache_dir.mkdir(parents=True, exist_ok=True)

    key = f"{cell}|sn={sn:.6g}|sp={sp:.6g}|wt={wt:.6g}|wp={wp:.6g}|wa={wa:.6g}"
    h = hashlib.sha1(key.encode()).hexdigest()[:12]
    wdir = cache_dir / h
    wdir.mkdir(parents=True, exist_ok=True)

    src_dir = PROJECT_ROOT / "build/stdcell_auto" / cell
    tb_src = src_dir / "tb.cir"
    if not tb_src.exists():
        raise RuntimeError(f"Missing tb.cir for {cell}. Run scripts/prepare_comb_cell.py first.")

    tb = wdir / "tb.cir"
    meta = _patch_tb_for_run(tb_src, tb, sn, sp)

    logp = wdir / "ngspice.log"
    cmd = ["ngspice", "-b", str(tb), "-o", str(logp)]

    # CRITICAL: run from PROJECT_ROOT so relative includes (build/...) work
    p = subprocess.run(cmd, cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    wave = Path(meta["wave_csv"])

    if p.returncode != 0:
        return StdCellEval(False, sn, sp, 0.0, 0.0, 0.0, 1e9, wdir, logp, wave)

    log_text = logp.read_text(errors="ignore") if logp.exists() else ""
    pstatic = _parse_meas(log_text, "pstatic")
    if pstatic is None:
        pstatic = 0.0

    if not wave.exists():
        return StdCellEval(False, sn, sp, 0.0, pstatic, 0.0, 1e9, wdir, logp, wave)

    wm = analyze_wave_csv(wave, meta)
    if not wm.ok:
        return StdCellEval(False, sn, sp, 0.0, pstatic, 0.0, 1e9, wdir, logp, wave)

    tp = wm.tp_max
    area = 0.5 * (sn + sp)

    tp_n = tp / max(base_tp, 1e-30)
    p_n  = pstatic / max(base_p, 1e-30)
    a_n  = area / max(base_area, 1e-30)
    score = wt * tp_n + wp * p_n + wa * a_n

    return StdCellEval(True, sn, sp, tp, pstatic, area, score, wdir, logp, wave)
