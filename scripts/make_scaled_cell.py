from pathlib import Path
import re
import argparse


def extract_subckt(text: str, name: str) -> str:
    """
    Extrait le bloc SPICE complet d’un subckt :
      .subckt <name> ...
      ...
      .ends

    Si on ne le trouve pas, on arrête le script.
    """
    m = re.search(rf"(?ims)^\s*\.subckt\s+{re.escape(name)}\b.*?^\s*\.ends\b", text)
    if not m:
        raise SystemExit(f"Subckt not found: {name}")
    return m.group(0)


def scale_line(line: str) -> str:
    """
    Applique un scaling sur une ligne qui décrit un transistor.
    - Si on détecte "pfet" -> on multiplie par SP
    - Si on détecte "nfet" -> on multiplie par SN
    - Sinon on laisse la ligne telle quelle

    On scale quelques paramètres géométriques classiques :
    w, ad, as, pd, ps
    """
    lo = line.lower()
    if "pfet" in lo:
        s = "SP"
    elif "nfet" in lo:
        s = "SN"
    else:
        return line

    # Remplacement du style : w=0.42  ->  w={(SP)*(0.42)}
    def repl(param: str, m):
        val = m.group(1)
        return f"{param}={{({s})*({val})}}"

    for p in ["w", "ad", "as", "pd", "ps"]:
        line = re.sub(
            rf"\b{p}\s*=\s*([^\s]+)",
            lambda m, pp=p: repl(pp, m),
            line,
            flags=re.I,
        )
    return line


def main():
    """
    Script CLI :
    - lit un gros fichier SPICE (--in)
    - extrait le subckt demandé (--cell)
    - renomme le subckt en <cell>__scaled
    - ajoute le scaling SN/SP sur les lignes MOS
    - écrit le résultat dans --out
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--out", dest="outp", required=True)
    args = ap.parse_args()

    src = Path(args.inp)
    text = src.read_text(errors="ignore")

    # Récupère uniquement le subckt de la cellule
    sub = extract_subckt(text, args.cell)

    # Renomme le subckt pour éviter de remplacer l’original
    scaled_name = args.cell + "__scaled"
    sub = re.sub(
        rf"(?im)^\s*\.subckt\s+{re.escape(args.cell)}\b",
        f".subckt {scaled_name}",
        sub,
        count=1,
    )

    # Applique le scaling ligne par ligne (sauf .subckt et .ends)
    lines = sub.splitlines()
    out_lines = []
    for ln in lines:
        low = ln.strip().lower()
        if low.startswith(".subckt") or low.startswith(".ends"):
            out_lines.append(ln)
        else:
            out_lines.append(scale_line(ln))

    # Écriture du fichier final
    Path(args.outp).write_text("\n".join(out_lines) + "\n")

    print("Wrote:", args.outp)
    print("Scaled subckt name:", scaled_name)


if __name__ == "__main__":
    main()
