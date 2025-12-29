from pathlib import Path
import re
import argparse

def extract_subckt(text: str, name: str) -> str:
    m = re.search(rf'(?ims)^\s*\.subckt\s+{re.escape(name)}\b.*?^\s*\.ends\b', text)
    if not m:
        raise SystemExit(f"Subckt not found: {name}")
    return m.group(0)

def scale_line(line: str) -> str:
    # Decide scale factor based on pfet/nfet token presence
    lo = line.lower()
    if "pfet" in lo:
        s = "SP"
    elif "nfet" in lo:
        s = "SN"
    else:
        return line

    # Scale common geometry params if present
    def repl(param: str, m):
        val = m.group(1)
        return f"{param}={{({s})*({val})}}"

    for p in ["w", "ad", "as", "pd", "ps"]:
        line = re.sub(rf'\b{p}\s*=\s*([^\s]+)', lambda m, pp=p: repl(pp, m), line, flags=re.I)
    return line

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--out", dest="outp", required=True)
    args = ap.parse_args()

    src = Path(args.inp)
    text = src.read_text(errors="ignore")

    sub = extract_subckt(text, args.cell)

    # rename subckt to avoid collision
    scaled_name = args.cell + "__scaled"
    sub = re.sub(rf'(?im)^\s*\.subckt\s+{re.escape(args.cell)}\b',
                 f".subckt {scaled_name}", sub, count=1)

    lines = sub.splitlines()
    out_lines = []
    for ln in lines:
        if ln.strip().lower().startswith(".subckt") or ln.strip().lower().startswith(".ends"):
            out_lines.append(ln)
        else:
            out_lines.append(scale_line(ln))

    Path(args.outp).write_text("\n".join(out_lines) + "\n")
    print("Wrote:", args.outp)
    print("Scaled subckt name:", scaled_name)

if __name__ == "__main__":
    main()
