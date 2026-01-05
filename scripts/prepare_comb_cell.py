from __future__ import annotations

import os
import re
import json
from pathlib import Path
from typing import List


# Pins d’alimentation qu’on veut ignorer quand on cherche les IO logiques
SUPPLY_PINS = {"VGND", "VSS", "GND", "VPWR", "VDD", "VNB", "VPB"}


def _find_one(root: Path, name: str) -> Path:
    """Trouve le premier fichier qui matche 'name' sous root (récursif)."""
    hits = list(root.rglob(name))
    if not hits:
        raise RuntimeError(f"Cannot find {name} under {root}")
    return hits[0]


def resolve_paths() -> tuple[Path, Path]:
    """
    Récupère les chemins du PDK.
    - PDK_ROOT doit exister
    - FAMILY permet de choisir la lib stdcell (par défaut sky130_fd_sc_hd)
    """
    pdk_root = Path(os.environ.get("PDK_ROOT", "")).expanduser()
    if not pdk_root.exists():
        raise RuntimeError("PDK_ROOT is not set or does not exist")

    family = os.environ.get("FAMILY", "sky130_fd_sc_hd")
    sky_lib = _find_one(pdk_root, "sky130.lib.spice")
    scell_lib = _find_one(pdk_root, f"{family}.spice")
    return sky_lib, scell_lib


def parse_subckt_pins(scell_lib: Path, cell: str) -> List[str]:
    """
    Récupère la liste des pins d’une cellule depuis la ligne .subckt.
    Gère aussi les lignes de continuation qui commencent par '+'.
    """
    lines = scell_lib.read_text(errors="ignore").splitlines()
    pat = re.compile(r"^\s*\.subckt\s+" + re.escape(cell) + r"\b(.*)$", re.IGNORECASE)

    for i, line in enumerate(lines):
        m = pat.match(line)
        if not m:
            continue

        # Tout ce qui suit ".subckt <cell>" contient les pins
        tail = m.group(1).strip()

        # Si la déclaration continue sur des lignes "+ ..."
        j = i + 1
        while j < len(lines) and lines[j].lstrip().startswith("+"):
            tail += " " + lines[j].lstrip()[1:].strip()
            j += 1

        pins = tail.split()
        if not pins:
            raise RuntimeError(f"Found {cell} but pinlist empty")
        return pins

    raise RuntimeError(f"Cell {cell} not found in {scell_lib}")


def extract_subckt_block(scell_lib: Path, cell: str) -> List[str]:
    """
    Extrait le bloc complet :
      .subckt <cell> ...
      ...
      .ends
    """
    lines = scell_lib.read_text(errors="ignore").splitlines()
    pat_start = re.compile(r"^\s*\.subckt\s+" + re.escape(cell) + r"\b", re.IGNORECASE)
    pat_ends = re.compile(r"^\s*\.ends\b", re.IGNORECASE)

    start = None
    for i, l in enumerate(lines):
        if pat_start.match(l):
            start = i
            break
    if start is None:
        raise RuntimeError(f"Cannot find .subckt for {cell}")

    end = None
    for j in range(start + 1, len(lines)):
        if pat_ends.match(lines[j]):
            end = j
            break
    if end is None:
        raise RuntimeError(f"Cannot find .ends for {cell} (after .subckt)")

    return lines[start : end + 1]


def guess_io(pins: List[str]) -> tuple[List[str], List[str]]:
    """
    Essaie de deviner quelles pins sont des sorties et lesquelles sont des entrées.
    Heuristique :
    - X/Y/Z/Q/QN ressemblent souvent à des outputs
    - sinon on prend la dernière pin non-supply comme output
    """
    outs = []
    for p in pins:
        if p in SUPPLY_PINS:
            continue
        if re.match(r"^(X|Y|Z|Q|QN|Q_N)$", p):
            outs.append(p)

    ins = [p for p in pins if p not in SUPPLY_PINS and p not in outs]

    if not outs:
        nons = [p for p in pins if p not in SUPPLY_PINS]
        if nons:
            outs = [nons[-1]]
            ins = [p for p in nons[:-1]]

    if not ins or not outs:
        raise RuntimeError(f"Cannot guess IO from pins={pins}")

    return ins, outs


def _scale_param_token(line: str, key: str, factor: str) -> str:
    """
    Multiplie un paramètre (w/ad/as/pd/ps) par SN ou SP.
    Exemple : w=0.42 -> w={SN*(0.42)}
    """
    rx = re.compile(rf"(\b{key}\s*=\s*)(\{{[^}}]+\}}|[^\s]+)", re.IGNORECASE)

    def repl(m):
        v = m.group(2).strip()
        if v.startswith("{") and v.endswith("}"):
            v = v[1:-1].strip()
        return f"{m.group(1)}{{{factor}*({v})}}"

    return rx.sub(repl, line)


def make_scaled_cell(cell_block: List[str], scaled_name: str) -> List[str]:
    """
    Crée une version "scaled" de la cellule :
    - même pinout
    - ajoute SN et SP en paramètres
    - multiplie certains paramètres MOS (w, ad, as, pd, ps) par SN ou SP
    """
    out = []
    first = cell_block[0].strip().split()
    pins = first[2:]

    # Nouvelle signature .subckt avec SN/SP
    out.append(f".subckt {scaled_name} " + " ".join(pins) + " SN=1.0 SP=1.0 swx_nrds=1")

    for l in cell_block[1:-1]:
        s = l.strip()
        if not s or s.startswith("*"):
            out.append(l)
            continue

        low = s.lower()
        is_p = ("pfet" in low)
        is_n = ("nfet" in low)

        # On ne scale que les lignes MOS (souvent X... ou M...) avec pfet/nfet
        if (s[0] in ("x", "X", "m", "M")) and (is_p or is_n):
            f = "SP" if is_p else "SN"
            for k in ("w", "ad", "as", "pd", "ps"):
                l = _scale_param_token(l, k, f)
            out.append(l)
        else:
            out.append(l)

    out.append(".ends")
    return out


def gray_vectors(n_in: int, n_vec: int) -> List[List[int]]:
    """Génère des vecteurs en Gray code (un seul bit change entre 2 vecteurs)."""
    vecs = []
    for i in range(n_vec):
        g = i ^ (i >> 1)
        bits = [(g >> b) & 1 for b in range(n_in)]
        vecs.append(bits)
    return vecs


def pwl_points(vecs: List[List[int]], idx: int, vdd: float, tstep_s: float, tr_s: float) -> List[tuple[float, float]]:
    """
    Construit les points PWL pour une entrée.
    On applique un changement de niveau à chaque pas, avec un temps de montée tr_s.
    """
    pts = []
    v0 = vdd if vecs[0][idx] else 0.0
    pts.append((0.0, v0))
    pts.append((tr_s, v0))

    for k in range(1, len(vecs)):
        t0 = k * tstep_s
        t1 = t0 + tr_s
        prev = vdd if vecs[k - 1][idx] else 0.0
        cur = vdd if vecs[k][idx] else 0.0

        # Petites protections pour éviter des temps égaux
        if pts and t0 <= pts[-1][0]:
            t0 = pts[-1][0] + 1e-15
        if t1 <= t0:
            t1 = t0 + 1e-15

        pts.append((t0, prev))
        pts.append((t1, cur))

    return pts


def pin_to_node(pin: str, ins: List[str], outs: List[str]) -> str:
    """Mappe les pins d’alim vers 0 ou vdd, et met les autres en minuscules."""
    if pin in ("VGND", "VSS", "GND", "VNB"):
        return "0"
    if pin in ("VPWR", "VDD", "VPB"):
        return "vdd"
    if pin in ins or pin in outs:
        return pin.lower()
    return pin.lower()


def main():
    """
    Script de préparation :
    - trouve les fichiers du PDK
    - extrait la cellule demandée
    - génère une version scaled (SN/SP)
    - génère un testbench tran avec vecteurs Gray + wrdata
    - écrit meta.json pour le reste du flow
    """
    sky_lib, scell_lib = resolve_paths()

    cell = os.environ.get("CELL", "").strip()
    if not cell:
        raise RuntimeError("CELL is not set")

    corner = os.environ.get("CORNER", "tt")
    n_vectors_env = int(os.environ.get("N_VECTORS", "0"))
    tstep_ns = float(os.environ.get("TSTEP_NS", "1.0"))
    tr_ps = float(os.environ.get("TR_PS", "50"))
    tf_ps = float(os.environ.get("TF_PS", "50"))
    cl_ff = float(os.environ.get("CL_FF", "10"))
    vdd = float(os.environ.get("VDD", "1.8"))

    # Conversions unités
    tstep_s = tstep_ns * 1e-9
    tr_s = tr_ps * 1e-12
    tf_s = tf_ps * 1e-12
    cl_f = cl_ff * 1e-15

    # Pins + IO
    pins = parse_subckt_pins(scell_lib, cell)
    ins, outs = guess_io(pins)

    # Choix du nombre de vecteurs
    n_in = len(ins)
    if n_vectors_env > 0:
        n_vec = n_vectors_env
    else:
        n_vec = (2**n_in) if n_in <= 6 else 64

    vecs = gray_vectors(n_in, n_vec)

    # Durée de sim
    tstop = n_vec * tstep_s + 5 * tr_s
    if tstop <= 0:
        raise RuntimeError("TSTOP <= 0 (check N_VECTORS / TSTEP_NS)")

    out_dir = Path("build/stdcell_auto") / cell
    out_dir.mkdir(parents=True, exist_ok=True)

    wave_path = out_dir / "wave.csv"

    # --------- Génération cellule scaled ----------
    cell_block = extract_subckt_block(scell_lib, cell)
    scaled_name = cell + "__scaled"
    scaled_lines = make_scaled_cell(cell_block, scaled_name)
    scaled_path = out_dir / f"{scaled_name}.spice"
    scaled_path.write_text("\n".join(scaled_lines) + "\n")

    # --------- Génération testbench ----------
    tb: List[str] = []
    tb.append(f"* auto tb for {cell} (gray vectors)")
    tb.append(f".param VDD={vdd}")
    tb.append(f".param CL={cl_f}")
    tb.append(f".param TR={tr_s}")
    tb.append(f".param TF={tf_s}")
    tb.append(f".param TSTEP={tstep_s}")
    tb.append(f".param TSTOP={tstop}")
    tb.append(f".param SN=1.0")
    tb.append(f".param SP=1.0")
    tb.append("")
    tb.append(f'.lib "{sky_lib}" {corner}')
    tb.append(f'.include "{scell_lib}"')
    tb.append(f'.include "{scaled_path}"')
    tb.append("")
    tb.append("V_SUP vdd 0 {VDD}")

    # Sources PWL sur les entrées
    for i, pin in enumerate(ins):
        pts = pwl_points(vecs, i, vdd, tstep_s, tr_s)
        pwl = " ".join([f"{t:.6e} {v:.6e}" for t, v in pts])
        tb.append(f"V_{pin.lower()} {pin.lower()} 0 PWL({pwl})")

    # Instance cellule
    inst_nodes = " ".join([pin_to_node(p, ins, outs) for p in pins])
    tb.append("")
    tb.append(f"XU {inst_nodes} {scaled_name} SN={{SN}} SP={{SP}} swx_nrds=1")

    # Charge sur les sorties
    for o in outs:
        tb.append(f"Cload_{o.lower()} {o.lower()} 0 {{CL}}")

    # Mesure puissance statique (courant moyen d'alim)
    tb.append("")
    tb.append(".meas tran Idd_avg AVG i(V_SUP) FROM={TSTOP-0.2*TSTEP} TO={TSTOP}")
    tb.append(".meas tran pstatic PARAM='abs(VDD*Idd_avg)'")
    tb.append("")

    # Simulation + export des signaux
    sigs = [f"v({p.lower()})" for p in ins] + [f"v({o.lower()})" for o in outs]
    tb.append(".tran 1p {TSTOP}")

    tb.append(".control")
    tb.append("set filetype=ascii")
    tb.append("set wr_vecnames")
    tb.append("set wr_singlescale")
    tb.append("run")
    tb.append("wrdata " + str(wave_path) + " " + " ".join(sigs))
    tb.append("quit")
    tb.append(".endc")
    tb.append(".end")

    tb_path = out_dir / "tb.cir"
    tb_path.write_text("\n".join(tb) + "\n")

    # --------- meta.json (utilisé par l’analyse ensuite) ----------
    meta = {
        "cell": cell,
        "inputs": ins,
        "outputs": outs,
        "pins": pins,
        "corner": corner,
        "vdd": vdd,
        "tstep_s": tstep_s,
        "tr_s": tr_s,
        "tf_s": tf_s,
        "cl_ff": cl_ff,
        "n_vec": n_vec,
        "tstop_s": tstop,
        "scaled_spice": str(scaled_path),
        "tb_cir": str(tb_path),
        "wave_csv": str(wave_path),
        "wave_names": sigs,  # ordre des colonnes attendu par l’analyse
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    # Affichage simple
    print("OK")
    print("CELL:", cell)
    print("SCELL_LIB:", scell_lib)
    print("SCALED:", scaled_path)
    print("TB:", tb_path)
    print("Inputs:", ins)
    print("Outputs:", outs)
    print(f"N_in: {n_in} Vectors: {n_vec}")


if __name__ == "__main__":
    main()
