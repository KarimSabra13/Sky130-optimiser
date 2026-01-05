import os
import json
from pathlib import Path

from skyopt.stdcell_eval import eval_stdcell_point


def norm3(a, b, c):
    """
    Normalise 3 poids pour que a+b+c = 1.
    Si la somme est <= 0, on met tout sur le timing par défaut.
    """
    s = a + b + c
    if s <= 0:
        return (1.0, 0.0, 0.0)
    return (a / s, b / s, c / s)


def main():
    """
    Petit script "one-shot" :
    - lit les paramètres dans les variables d'environnement
    - calcule une baseline (SN=SP=1)
    - évalue un point (SN,SP) demandé
    - écrit un JSON avec le dernier résultat si tout est OK
    """
    cell = os.environ.get("CELL", "").strip()
    if not cell:
        raise SystemExit("CELL not set")

    # Paramètres de scaling
    sn = float(os.environ.get("SN", "1.0"))
    sp = float(os.environ.get("SP", "1.0"))

    # Poids du score (timing / power / area)
    wt = float(os.environ.get("WT", "1.0"))
    wp = float(os.environ.get("WP", "0.5"))
    wa = float(os.environ.get("WA", "0.2"))
    wt, wp, wa = norm3(wt, wp, wa)

    # ------------------------------------------------------------
    # Baseline (SN=SP=1)
    # ------------------------------------------------------------
    # Ici on lance une évaluation "référence".
    # Le but : récupérer des valeurs de base pour normaliser le score ensuite.
    base = eval_stdcell_point(
        cell=cell,
        sn=1.0,
        sp=1.0,
        wt=1.0,
        wp=0.0,
        wa=0.0,
        base_tp=1.0,
        base_p=1.0,
        base_area=1.0,
        cache_dir=Path("runs/stdcell_baseline"),
    )
    if not base.ok:
        raise SystemExit(f"Baseline failed. Check {base.log_path}")

    # ------------------------------------------------------------
    # Évaluation du point demandé (SN,SP)
    # ------------------------------------------------------------
    r = eval_stdcell_point(
        cell=cell,
        sn=sn,
        sp=sp,
        wt=wt,
        wp=wp,
        wa=wa,
        base_tp=base.tp_max,
        base_p=max(base.pstatic, 1e-30),   # évite une division par 0
        base_area=0.5 * (1.0 + 1.0),       # aire baseline correspondant à SN=SP=1
        cache_dir=Path("runs/stdcell_points"),
    )

    # Affiche les résultats brut (utile pour debug)
    print("BASE:", base)
    print("RUN :", r)

    # Si l’éval a réussi, on écrit un petit résumé dans out/
    if r.ok:
        out = {
            "cell": cell,
            "sn": sn,
            "sp": sp,
            "tp_max": r.tp_max,
            "pstatic": r.pstatic,
            "area": r.area,
            "score": r.score,
            "workdir": str(r.workdir),
        }
        Path("out").mkdir(exist_ok=True)
        Path("out/stdcell_last.json").write_text(json.dumps(out, indent=2))
        print("Wrote out/stdcell_last.json")


if __name__ == "__main__":
    main()
