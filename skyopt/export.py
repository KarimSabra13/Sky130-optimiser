from __future__ import annotations

from pathlib import Path


def bake_scaled_cell(scaled_cell_path: Path, sn: float, sp: float, out_path: Path) -> None:
    """
    Remplace les placeholders SN/SP dans une netlist template par des valeurs numériques,
    puis écrit la netlist finale sur disque (prête pour ngspice).

    - SN : facteur de scaling (souvent NMOS)
    - SP : facteur de scaling (souvent PMOS)
    """
    # Lit le fichier template (on ignore les soucis d'encodage éventuels)
    txt = scaled_cell_path.read_text(errors="ignore")

    # Remplace SN et SP par les valeurs demandées
    txt = txt.replace("SN", f"{sn:.10g}")
    txt = txt.replace("SP", f"{sp:.10g}")

    # Crée le dossier de sortie si besoin
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Écrit la netlist modifiée
    out_path.write_text(txt)
