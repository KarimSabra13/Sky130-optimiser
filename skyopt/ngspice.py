from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import re


@dataclass
class Meas:
    """
    Petit conteneur pour les résultats de simulation.
    - ok : True si on a bien récupéré toutes les mesures attendues
    - tplh / tphl : délais de propagation (low->high / high->low)
    - pstatic : puissance statique (ou une métrique équivalente)
    - log_path : chemin du log ngspice (utile pour debug)
    - err : message d’erreur lisible en cas d’échec
    """
    ok: bool
    tplh: float | None = None
    tphl: float | None = None
    pstatic: float | None = None
    log_path: Path | None = None
    err: str | None = None


# Regex pour extraire des lignes du type :
# tplh = 1.23e-10
# tphl = ...
# pstatic = ...
_MEAS_RE = re.compile(r"^\s*(tplh|tphl|pstatic)\s*=\s*([-+0-9.eE]+)", re.M | re.I)


def run_ngspice(netlist_text: str, workdir: Path) -> Meas:
    """
    Lance ngspice en batch sur une netlist fournie en texte,
    puis extrait tplh/tphl/pstatic depuis le log.

    Retourne un objet Meas avec ok=False si ngspice échoue
    ou si une mesure manque.
    """
    # Prépare le dossier de travail et les fichiers
    workdir.mkdir(parents=True, exist_ok=True)
    cir = workdir / "tb.cir"
    log = workdir / "ngspice.log"
    cir.write_text(netlist_text)

    # Lance ngspice en mode batch (-b), en produisant un log (-o)
    cp = subprocess.run(
        ["ngspice", "-b", cir.name, "-o", log.name],
        cwd=str(workdir),
        capture_output=True,
        text=True,
        check=False,
    )

    # Si ngspice a échoué, on renvoie une erreur avec un extrait du log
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

    # Lecture du log et extraction des valeurs mesurées
    txt = log.read_text(errors="ignore")
    vals = {}
    for m in _MEAS_RE.finditer(txt):
        vals[m.group(1).lower()] = float(m.group(2))

    tplh = vals.get("tplh")
    tphl = vals.get("tphl")
    pstatic = vals.get("pstatic")

    # ok = True seulement si on a tout trouvé
    ok = (tplh is not None) and (tphl is not None) and (pstatic is not None)

    # On renvoie les résultats (même si ok=False, ça aide pour debug)
    return Meas(ok=ok, tplh=tplh, tphl=tphl, pstatic=pstatic, log_path=log)
