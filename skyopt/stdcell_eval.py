from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import re
import hashlib
import subprocess
from typing import Optional

from skyopt.analyze_wave import analyze_wave_csv


# Racine du repo (utile pour lancer ngspice avec les bons chemins relatifs)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class StdCellEval:
    """
    Résultat complet d'une évaluation de cellule (un point (SN,SP)).

    - ok : True si tout s'est bien passé
    - sn/sp : facteurs de scaling appliqués
    - tp_max : pire délai mesuré sur la séquence
    - pstatic : puissance statique (ou métrique associée)
    - area : proxy d’aire (approximation simple)
    - score : coût final (pondéré par wt/wp/wa)
    - workdir : dossier de run (cache)
    - log_path : log ngspice
    - wave_path : fichier des waveforms exportées (wrdata)
    """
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


# Regex nombre (float simple, support e/E)
_re_num = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _parse_meas(log_text: str, name: str) -> Optional[float]:
    """
    Extrait une mesure du log ngspice, sur des lignes du type :
      pstatic = 1.23e-6
    Retourne None si la mesure n'existe pas.
    """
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
    Prépare un testbench prêt à simuler :
    - remplace les valeurs .param SN et .param SP
    - force wrdata vers un wave.csv dans le workdir
    - écrit un meta.json local (pratique pour debug)
    """
    meta = json.loads((tb_src.parent / "meta.json").read_text())
    txt = tb_src.read_text()

    # Patch des paramètres SN/SP dans le TB
    txt = re.sub(r"^\s*\.param\s+SN\s*=.*$", f".param SN={sn}", txt, flags=re.IGNORECASE | re.MULTILINE)
    txt = re.sub(r"^\s*\.param\s+SP\s*=.*$", f".param SP={sp}", txt, flags=re.IGNORECASE | re.MULTILINE)

    # Fichier wave exporté dans le workdir
    wave_path = tb_out.parent / "wave.csv"

    # Signaux minimum à exporter (entrées + sorties)
    min_sigs = [f"v({p.lower()})" for p in meta["inputs"]] + [f"v({o.lower()})" for o in meta["outputs"]]

    # Remplace la première ligne wrdata pour écrire au bon endroit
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

    # Relit l’ordre réel des signaux exportés (important si le CSV n’a pas d’header)
    wr_m = re.search(r"(?im)^\s*wrdata\s+(\S+)\s+(.*)$", txt2)
    wave_names = min_sigs
    if wr_m:
        wave_names = wr_m.group(2).split()

    # Met à jour meta et l’écrit dans le workdir
    meta2 = dict(meta)
    meta2["wave_csv"] = str(wave_path)
    meta2["wave_names"] = wave_names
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
    """
    Évalue un point (SN,SP) :
    - prépare un workdir (cache) unique
    - lance ngspice sur le TB patché
    - lit pstatic dans le log
    - lit tp_max via analyze_wave_csv (à partir de wave.csv)
    - calcule area et score normalisés par une baseline
    """
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Hash pour avoir un dossier stable pour ce point
    key = f"{cell}|sn={sn:.6g}|sp={sp:.6g}|wt={wt:.6g}|wp={wp:.6g}|wa={wa:.6g}"
    h = hashlib.sha1(key.encode()).hexdigest()[:12]
    wdir = cache_dir / h
    wdir.mkdir(parents=True, exist_ok=True)

    # TB source généré par le script de préparation
    src_dir = PROJECT_ROOT / "build/stdcell_auto" / cell
    tb_src = src_dir / "tb.cir"
    if not tb_src.exists():
        raise RuntimeError(f"Missing tb.cir for {cell}. Run scripts/prepare_comb_cell.py first.")

    # TB patché dans le workdir
    tb = wdir / "tb.cir"
    meta = _patch_tb_for_run(tb_src, tb, sn, sp)

    # Lancement ngspice
    logp = wdir / "ngspice.log"
    cmd = ["ngspice", "-b", str(tb), "-o", str(logp)]

    # Important : on lance depuis PROJECT_ROOT pour que les includes relatifs marchent
    p = subprocess.run(cmd, cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    wave = Path(meta["wave_csv"])

    # Si ngspice plante : on renvoie un résultat "fail"
    if p.returncode != 0:
        return StdCellEval(False, sn, sp, 0.0, 0.0, 0.0, 1e9, wdir, logp, wave)

    # Extraction pstatic depuis le log (si absent, on met 0)
    log_text = logp.read_text(errors="ignore") if logp.exists() else ""
    pstatic = _parse_meas(log_text, "pstatic")
    if pstatic is None:
        pstatic = 0.0

    # Si pas de wave.csv : on ne peut pas mesurer tp
    if not wave.exists():
        return StdCellEval(False, sn, sp, 0.0, pstatic, 0.0, 1e9, wdir, logp, wave)

    # Analyse des waveforms pour obtenir tp_max
    wm = analyze_wave_csv(wave, meta)
    if not wm.ok:
        return StdCellEval(False, sn, sp, 0.0, pstatic, 0.0, 1e9, wdir, logp, wave)

    tp = wm.tp_max

    # Proxy d’aire très simple (ex: moyenne de SN et SP)
    area = 0.5 * (sn + sp)

    # Normalisation par baseline
    tp_n = tp / max(base_tp, 1e-30)
    p_n = pstatic / max(base_p, 1e-30)
    a_n = area / max(base_area, 1e-30)

    # Score pondéré
    score = wt * tp_n + wp * p_n + wa * a_n

    return StdCellEval(True, sn, sp, tp, pstatic, area, score, wdir, logp, wave)
