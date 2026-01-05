from __future__ import annotations

from pathlib import Path
import os
import subprocess


def _find_one(root: Path, name: str) -> Path:
    """
    Cherche un fichier par son nom sous 'root' (récursif) et renvoie le 1er match.
    On s’appuie sur la commande Linux 'find' + 'head -n 1'.
    """
    cmd = f'find "{root}" -type f -name "{name}" | head -n 1'
    out = subprocess.check_output(["bash", "-lc", cmd], text=True).strip()

    if not out:
        # Rien trouvé => on lève une erreur claire
        raise FileNotFoundError(f"Not found: {name} under {root}")

    return Path(out)


def get_pdk_root() -> Path:
    """
    Donne la racine du PDK.
    - Si la variable d’environnement PDK_ROOT est définie, on l’utilise.
    - Sinon, on prend ./pdks dans le dossier courant.
    """
    env = os.environ.get("PDK_ROOT")
    if env:
        return Path(env)
    return Path.cwd() / "pdks"


def resolve_sky130_paths() -> dict[str, Path]:
    """
    Regroupe et vérifie tous les chemins importants du flow SKY130.
    - Fichiers trouvés dans le PDK (lib, stdcell brute)
    - Fichiers générés par le projet (stdcell patchée, cellule inv_1 scaled)
    """
    pdk_root = get_pdk_root()

    # Fichiers qu’on va chercher dans le PDK
    sky_lib = _find_one(pdk_root, "sky130.lib.spice")
    scell_raw = _find_one(pdk_root, "sky130_fd_sc_hd.spice")

    # Fichiers attendus dans le build du projet
    patched = Path.cwd() / "build" / "sky130_fd_sc_hd.ngspice.spice"
    scaled = Path.cwd() / "build" / "cells" / "sky130_fd_sc_hd__inv_1__scaled.spice"

    # Vérifs simples : si ces fichiers n’existent pas, le flow n’est pas prêt
    if not patched.exists():
        raise FileNotFoundError(f"Missing patched stdcell: {patched}")
    if not scaled.exists():
        raise FileNotFoundError(f"Missing scaled cell: {scaled}")

    # On renvoie tout au même endroit, pratique pour le reste du code
    return {
        "PDK_ROOT": pdk_root,
        "SKY130_LIB": sky_lib,
        "SCELL_RAW": scell_raw,
        "SCELL_PATCHED": patched,
        "INV_SCALED": scaled,
    }
