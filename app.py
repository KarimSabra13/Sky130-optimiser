from __future__ import annotations

import os
import json
import time
import shlex
import zipfile
import io
import glob
import re
from pathlib import Path
from collections import deque

import streamlit as st

# Optionnel: pandas pour afficher des tables facilement
try:
    import pandas as pd
    HAS_PANDAS = True
except Exception:
    HAS_PANDAS = False

# Optionnel: altair pour faire un scatter plot propre
try:
    import altair as alt
    HAS_ALTAIR = True
except Exception:
    HAS_ALTAIR = False

# Optionnel: auto-refresh pendant un run
try:
    from streamlit_autorefresh import st_autorefresh
    HAS_AUTOREFRESH = True
except Exception:
    HAS_AUTOREFRESH = False


# ============================================================
# But de ce fichier
# ============================================================
# GUI Streamlit pour piloter le flow :
# - choisir une cellule (gate type, nb d’inputs, drive)
# - régler les poids (wt/wp/wa) + paramètres de simu
# - générer le testbench (Prepare TB)
# - lancer / arrêter un entraînement RL (SAC)
# - suivre le log en live
# - afficher le “best” + télécharger les artefacts
# ============================================================


PROJECT_ROOT = Path(__file__).resolve().parent
LOG_DIR = PROJECT_ROOT / "logs"
OUT_DIR = PROJECT_ROOT / "out"
MODEL_DIR = PROJECT_ROOT / "models"
HISTORY_PATH = OUT_DIR / "gui_run_history.jsonl"

LOG_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# ---------- UI / style ----------
st.set_page_config(page_title="SKY130 RL StdCell Optimizer", layout="wide")

st.markdown(
    """
<style>
section[data-testid="stSidebar"] .stMarkdown p { font-size: 0.95rem; }
section[data-testid="stSidebar"] .stCaption { opacity: 0.8; }
.small-muted { opacity: 0.75; font-size: 0.92rem; }
.badge {
  display:inline-block; padding: 0.20rem 0.55rem; border-radius: 999px;
  border: 1px solid rgba(255,255,255,0.15); font-size:0.85rem; opacity:0.9;
}
</style>
""",
    unsafe_allow_html=True,
)

st.title("SKY130 RL StdCell Optimizer")
st.caption("StdCell SN/SP optimization. Pick gate type + #inputs + drive. Train, resume preset models, export artifacts.")


# ============================================================
# Helpers
# ============================================================

def load_stdcell_list(family: str) -> list[str]:
    """
    Charge la liste des cellules depuis out/hd_comb_cells.txt (prioritaire),
    sinon out/hd_all_cells.txt.
    On filtre par préfixe: f"{family}__".
    """
    candidates: list[str] = []
    for rel in [Path("out/hd_comb_cells.txt"), Path("out/hd_all_cells.txt")]:
        if rel.exists():
            for line in rel.read_text().splitlines():
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                candidates.append(s)
            if candidates:
                break

    prefix = f"{family}__"
    candidates = [c for c in candidates if c.startswith(prefix)]
    return sorted(set(candidates))


_ALLOWED_GATES_ORDER = ["inv", "and", "nand", "or", "nor", "xor", "xnor", "mux"]


def parse_cell(family: str, full: str):
    """
    Parse un nom de cellule de type:
      sky130_fd_sc_hd__and3_1
    Renvoie un dict (gate/nin/drive), ou None si non supporté.
    """
    prefix = f"{family}__"
    if not full.startswith(prefix):
        return None
    base = full[len(prefix):]

    m = re.match(r"^(inv)_(\d+)$", base)
    if m:
        return {"full": full, "base": base, "gate": "inv", "nin": 1, "drive": int(m.group(2))}

    m = re.match(r"^(and|nand|or|nor|xor|xnor)(\d+)_(\d+)$", base)
    if m:
        return {"full": full, "base": base, "gate": m.group(1), "nin": int(m.group(2)), "drive": int(m.group(3))}

    m = re.match(r"^(mux)(\d+)_(\d+)$", base)
    if m:
        return {"full": full, "base": base, "gate": "mux", "nin": int(m.group(2)), "drive": int(m.group(3))}

    return None


def build_catalog(family: str, cells: list[str]):
    """
    Construit un catalogue:
      catalog[gate][nin] -> liste de variants triés par drive
    """
    cat: dict[str, dict[int, list[dict]]] = {}
    for c in cells:
        info = parse_cell(family, c)
        if not info:
            continue
        g = info["gate"]
        nin = int(info["nin"])
        cat.setdefault(g, {}).setdefault(nin, []).append(info)

    for g in cat:
        for nin in cat[g]:
            cat[g][nin] = sorted(cat[g][nin], key=lambda x: int(x["drive"]))
    return cat


def tail_file(path: Path, n: int = 220) -> str:
    """Retourne les n dernières lignes d’un fichier (pratique pour log live)."""
    if not path.exists():
        return ""
    dq = deque(maxlen=n)
    with path.open("r", errors="ignore") as f:
        for line in f:
            dq.append(line.rstrip("\n"))
    return "\n".join(dq)


def is_running(proc) -> bool:
    """True si le process Popen est vivant."""
    return proc is not None and proc.poll() is None


def append_history(rec: dict) -> None:
    """Ajoute un event dans un fichier JSONL (START/STOP/DONE)."""
    try:
        with HISTORY_PATH.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass


def read_history(limit: int = 400) -> list[dict]:
    """Lit les derniers events JSONL."""
    if not HISTORY_PATH.exists():
        return []
    rows = []
    for line in HISTORY_PATH.read_text().splitlines()[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def run_cmd(args: list[str], env: dict, log_path: Path) -> int:
    """
    Lance une commande bash et redirige stdout/stderr dans le log.
    On exporte les variables d’environnement pour les scripts Python.
    """
    export_lines = "\n".join([f'export {k}="{v}"' for k, v in env.items()])
    cmd_line = " ".join([shlex.quote(a) for a in args])
    cmd = f"""
set -euo pipefail
cd "{PROJECT_ROOT}"
export PDK_ROOT="{env.get('PDK_ROOT', str(PROJECT_ROOT / 'pdks'))}"
{export_lines}
{cmd_line}
"""
    with log_path.open("a") as lf:
        lf.write(f"\n\n===== CMD {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        lf.write(cmd_line + "\n")
        lf.flush()
        import subprocess
        r = subprocess.run(
            ["bash", "-lc", cmd],
            cwd=str(PROJECT_ROOT),
            stdout=lf,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return int(r.returncode)


def start_training(env: dict, log_path: Path):
    """
    Démarre l’entraînement RL en arrière-plan (Popen),
    et écrit tout dans le log.
    """
    import subprocess
    exports = " ".join([f'{k}="{v}"' for k, v in env.items()])
    train_script = env.get("TRAIN_SCRIPT", "scripts/train_stdcell_sac.py")
    cmd = f"""
set -euo pipefail
cd "{PROJECT_ROOT}"
export PDK_ROOT="{env.get('PDK_ROOT', str(PROJECT_ROOT / 'pdks'))}"
{exports} scripts/run.sh {train_script}
"""
    with log_path.open("a") as lf:
        lf.write(f"\n\n===== START {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        lf.flush()

    lf = log_path.open("a")
    proc = subprocess.Popen(
        ["bash", "-lc", cmd],
        cwd=str(PROJECT_ROOT),
        stdout=lf,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc


def stop_training(proc):
    """Arrête le process d’entraînement proprement (terminate puis kill si besoin)."""
    import subprocess
    if proc is None:
        return
    try:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    except Exception:
        pass


def read_jsonl(path: Path, limit: int = 8000) -> list[dict]:
    """Lit un fichier JSONL (les dernières lignes)."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines()[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def collect_points_for_run(run_id: str) -> list[dict]:
    """
    Rassemble tous les points.jsonl des workers (SubprocVecEnv).
    Le pattern vise runs/stdcell_cache_rl_<runid>_<pid>/points.jsonl
    """
    pts = []
    pat = str(PROJECT_ROOT / "runs" / f"stdcell_cache_rl_{run_id}_*/points.jsonl")
    for fp in glob.glob(pat):
        pts.extend(read_jsonl(Path(fp), limit=20000))

    # Petit “dedup” simple
    uniq = []
    seen = set()
    for r in pts:
        k = (r.get("t"), r.get("sn"), r.get("sp"), r.get("score"), r.get("ok"))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    return uniq


def make_artifact_zip(files: list[tuple[str, Path]]) -> bytes:
    """Crée un zip en mémoire (pour st.download_button)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for arcname, p in files:
            if p and p.exists():
                z.write(str(p), arcname=arcname)
    return buf.getvalue()


def preset_short(preset: str) -> str:
    """Nom court du preset (utile pour resume)."""
    if preset == "Timing-focused":
        return "timing"
    if preset == "Power-focused":
        return "power"
    if preset == "Area-focused":
        return "area"
    return "custom"


def almost_equal(a: float, b: float, tol: float = 1e-9) -> bool:
    """Comparaison flottante simple."""
    return abs(float(a) - float(b)) <= tol


# ============================================================
# Session state (pour garder proc/log/run_id entre refreshs)
# ============================================================

if "proc" not in st.session_state:
    st.session_state.proc = None
if "log_path" not in st.session_state:
    st.session_state.log_path = None
if "run_id" not in st.session_state:
    st.session_state.run_id = None
if "tag" not in st.session_state:
    st.session_state.tag = None
if "done_recorded" not in st.session_state:
    st.session_state.done_recorded = False


# ============================================================
# Sidebar: configuration + boutons de contrôle
# ============================================================

with st.sidebar:
    st.header("Configuration")

    family = st.text_input("FAMILY", value=os.environ.get("FAMILY", "sky130_fd_sc_hd"))

    cells = load_stdcell_list(family)
    catalog = build_catalog(family, cells)

    st.subheader("Cell picker")

    gate_options = [g for g in _ALLOWED_GATES_ORDER if g in catalog]
    if not gate_options:
        st.error("No supported cells found in out/hd_comb_cells.txt (or hd_all_cells.txt).")
        gate_options = ["and"]

    gate = st.selectbox("Gate type", gate_options, index=0)

    if gate == "inv":
        nin = 1
        st.selectbox("#inputs", [1], index=0, disabled=True)
    else:
        nin_opts = sorted(catalog.get(gate, {}).keys())
        if not nin_opts:
            st.error(f"No variants for gate={gate}.")
            nin_opts = [2]
        nin = st.selectbox("#inputs", nin_opts, index=0)

    variants = catalog.get(gate, {}).get(int(nin), [])
    if not variants:
        st.error("No matching cell variant available.")
        cell = f"{family}__and2_1"
        drive = 1
    else:
        # Choix forcé: drive max (pas de UI pour ça)
        vsel = max(variants, key=lambda x: int(x["drive"]))
        drive = int(vsel["drive"])
        cell = vsel["full"]
        st.caption(f"Drive forced to max: {drive}")

    st.markdown(
        f'<div class="small-muted">Selected: <span class="badge">{cell}</span></div>',
        unsafe_allow_html=True,
    )

    st.divider()

    # ---------- poids ----------
    st.subheader("Weights")
    preset = st.selectbox(
        "Preset",
        ["Balanced", "Timing-focused", "Power-focused", "Area-focused", "Custom"],
        index=0,
    )

    if preset == "Timing-focused":
        wt, wp = 0.75, 0.20
    elif preset == "Power-focused":
        wt, wp = 0.20, 0.75
    elif preset == "Area-focused":
        wt, wp = 0.15, 0.15
    elif preset == "Balanced":
        wt, wp = 0.50, 0.30
    else:
        wt = st.session_state.get("wt", 0.50)
        wp = st.session_state.get("wp", 0.30)

    wt = st.slider("Timing (wt)", 0.0, 1.0, float(wt), 0.01)
    max_wp = max(0.0, 1.0 - wt)
    wp = st.slider("Power (wp)", 0.0, max_wp, float(min(wp, max_wp)), 0.01)
    wa = 1.0 - wt - wp

    st.session_state.wt = wt
    st.session_state.wp = wp
    st.caption(f"Area (wa) = {wa:.2f}")

    st.divider()

    # ---------- simu ----------
    st.subheader("Simulation (fixed load)")
    corner = st.selectbox("Corner", ["tt", "ff", "ss", "sf", "fs"], index=0)
    vdd = st.number_input("VDD (V)", 0.8, 3.3, 1.8, 0.05)

    # Choix forcé: cl_ff fixe
    cl_ff = 50.0
    st.caption("Cload fixed to 50 fF")

    slew_profile = st.selectbox("Input slew", ["Fast (20 ps)", "Nominal (50 ps)", "Slow (100 ps)"], index=1)
    tr_ps = 20.0 if slew_profile.startswith("Fast") else 50.0 if slew_profile.startswith("Nominal") else 100.0
    tf_ps = tr_ps

    tstep_ns = st.number_input("TSTEP_NS", 0.05, 10.0, 1.0, 0.05)
    n_vectors = st.number_input("N_VECTORS (0=all)", 0, 4096, 0, 1)

    st.divider()

    # ---------- bornes SN/SP ----------
    st.subheader("SN/SP bounds + ratio")
    c1, c2 = st.columns(2)
    with c1:
        sn_min = st.number_input("SN_MIN", 0.1, 20.0, 0.5, 0.1)
        sn_max = st.number_input("SN_MAX", 0.1, 50.0, 7.0, 0.1)
    with c2:
        sp_min = st.number_input("SP_MIN", 0.1, 20.0, 0.5, 0.1)
        sp_max = st.number_input("SP_MAX", 0.1, 50.0, 7.0, 0.1)

    ratio_min = st.number_input("RATIO_MIN", 0.1, 10.0, 1.5, 0.1)
    ratio_max = st.number_input("RATIO_MAX", 0.1, 10.0, 3.0, 0.1)
    if ratio_min > ratio_max:
        st.error("RATIO_MIN must be <= RATIO_MAX")

    st.divider()

    # ---------- RL ----------
    st.subheader("RL")
    n_envs = st.selectbox("Parallel envs", [1, 2, 4, 6, 8, 12], index=5)
    rl_steps = st.number_input("RL_STEPS", 50, 500000, 1500, 50)
    print_every = st.number_input("PRINT_EVERY", 1, 1000, 10, 1)
    tick_s = st.number_input("TICK_S (sec)", 1.0, 60.0, 5.0, 1.0)

    st.divider()
    st.subheader("Model resume (warm-start)")
    allow_resume = st.checkbox("Resume preset models (timing/power/area only)", value=True)
    st.caption("Resumes only if preset ∈ {timing,power,area} and settings match defaults.")

    st.divider()
    st.subheader("Run control")
    pdk_root = st.text_input("PDK_ROOT", value=os.environ.get("PDK_ROOT", str(PROJECT_ROOT / "pdks")))

    cA, cB = st.columns(2)
    with cA:
        prep_tb = st.button("Prepare TB", use_container_width=True)
    with cB:
        eval_point = st.button("Eval point", use_container_width=True)

    start = st.button("Start training", type="primary", use_container_width=True)
    stop = st.button("Stop training", type="secondary", use_container_width=True)
    refresh = st.button("Refresh", use_container_width=True)

    st.divider()
    st.subheader("Auto refresh")
    st.session_state.auto_refresh = st.checkbox("Auto refresh during run", value=True)
    st.session_state.auto_refresh_s = st.number_input("Interval (s)", 0.5, 30.0, 2.0, 0.5)


# ============================================================
# Env “de base” passé aux scripts (prepare/eval/train)
# ============================================================

# Sécurité si le code sidebar change un jour
if "pdk_root" not in globals():
    pdk_root = os.environ.get("PDK_ROOT", str(PROJECT_ROOT / "pdks"))

env_base = {
    "PDK_ROOT": pdk_root,
    "FAMILY": family,
    "CELL": cell,
    "CORNER": corner,
    "WT": wt,
    "WP": wp,
    "WA": wa,
    "RATIO_MIN": ratio_min,
    "RATIO_MAX": ratio_max,
    "SN_MIN": sn_min,
    "SN_MAX": sn_max,
    "SP_MIN": sp_min,
    "SP_MAX": sp_max,
    "VDD": vdd,
    "CL_FF": cl_ff,
    "TR_PS": tr_ps,
    "TF_PS": tf_ps,
    "TSTEP_NS": tstep_ns,
    "N_VECTORS": n_vectors,
}


# ============================================================
# Actions: Prepare TB / Eval point
# ============================================================

if prep_tb:
    run_id_cmd = time.strftime("%Y%m%d_%H%M%S")
    log_path = st.session_state.log_path or (LOG_DIR / f"gui_cmd_{run_id_cmd}.log")
    rc = run_cmd(["scripts/run.sh", "scripts/prepare_comb_cell.py"], env_base, log_path)
    st.session_state.log_path = log_path
    st.success("Prepare TB OK" if rc == 0 else "Prepare TB FAILED (see log)")

if eval_point:
    run_id_cmd = time.strftime("%Y%m%d_%H%M%S")
    log_path = st.session_state.log_path or (LOG_DIR / f"gui_cmd_{run_id_cmd}.log")

    # Valeurs SN/SP d’éval (si tu ajoutes un UI plus tard, ça sera ici)
    sn_eval = st.session_state.get("sn_eval", 1.0)
    sp_eval = st.session_state.get("sp_eval", 1.0)

    env_cmd = dict(env_base)
    env_cmd["SN"] = sn_eval
    env_cmd["SP"] = sp_eval

    rc = run_cmd(["scripts/run.sh", "scripts/eval_stdcell_point.py"], env_cmd, log_path)
    st.session_state.log_path = log_path
    st.success("Eval point OK (out/stdcell_last.json)" if rc == 0 else "Eval point FAILED (see log)")


# ============================================================
# Start / Stop training
# ============================================================

if start:
    if is_running(st.session_state.proc):
        st.warning("A run is already active. Stop it before starting a new one.")
    elif ratio_min > ratio_max:
        st.error("Fix RATIO_MIN/RATIO_MAX first.")
    else:
        run_id = time.strftime("%Y%m%d_%H%M%S")
        log_path = LOG_DIR / f"gui_run_{run_id}.log"

        # Warm-start uniquement pour presets connus + settings par défaut
        ps = preset_short(
            "Timing-focused" if preset == "Timing-focused" else
            "Power-focused" if preset == "Power-focused" else
            "Area-focused" if preset == "Area-focused" else
            "Custom"
        )

        defaults_ok = (
            ps in ("timing", "power", "area")
            and corner == "tt"
            and almost_equal(vdd, 1.8)
            and almost_equal(tstep_ns, 1.0)
            and int(n_vectors) == 0
            and almost_equal(ratio_min, 1.2)
            and almost_equal(ratio_max, 3.0)
            and almost_equal(sn_min, 0.5)
            and almost_equal(sn_max, 4.0)
            and almost_equal(sp_min, 0.5)
            and almost_equal(sp_max, 4.0)
            and almost_equal(tr_ps, 50.0)
            and almost_equal(tf_ps, 50.0)
            and almost_equal(cl_ff, 50.0)
        )

        if allow_resume and defaults_ok:
            tag = f"{cell}__{ps}"
            resume = True
        else:
            tag = f"{cell}__run_{run_id}"
            resume = False

        env = dict(env_base)
        env.update({
            "N_ENVS": n_envs,
            "RL_STEPS": rl_steps,
            "PRINT_EVERY": print_every,
            "TICK_S": tick_s,
            "PYTHONUNBUFFERED": "1",
            "TRAIN_SCRIPT": "scripts/train_stdcell_sac.py",
            "MODEL_TAG": tag,
            "RL_RUN_ID": run_id,
        })

        if resume:
            env["RESUME_MODEL"] = "1"
            env["LOAD_MODEL"] = str(MODEL_DIR / f"{tag}__sac")

        # Prépare TB avant de lancer les workers RL (plus robuste)
        run_cmd(["scripts/run.sh", "scripts/prepare_comb_cell.py"], env, log_path)

        # On garde une config du run (utile pour reproduire)
        cfg_path = OUT_DIR / f"{tag}__config.json"
        cfg = {
            "run_id": run_id,
            "tag": tag,
            "cell": cell,
            "gate": gate,
            "nin": int(nin),
            "drive": int(drive),
            "preset": preset,
            "resume": resume,
            "corner": corner,
            "vdd": vdd,
            "cl_ff": cl_ff,
            "tr_ps": tr_ps,
            "tf_ps": tf_ps,
            "tstep_ns": tstep_ns,
            "n_vectors": int(n_vectors),
            "weights": {"wt": wt, "wp": wp, "wa": wa},
            "ratio": {"min": ratio_min, "max": ratio_max},
            "bounds": {"sn_min": sn_min, "sn_max": sn_max, "sp_min": sp_min, "sp_max": sp_max},
            "rl": {"n_envs": int(n_envs), "rl_steps": int(rl_steps), "print_every": int(print_every)},
            "paths": {"log_path": str(log_path), "cfg_path": str(cfg_path)},
            "ts": time.time(),
        }
        cfg_path.write_text(json.dumps(cfg, indent=2))

        append_history({"event": "START", "run_id": run_id, "tag": tag, "cell": cell, "preset": preset, "resume": resume, "ts": time.time()})

        proc = start_training(env, log_path)
        st.session_state.proc = proc
        st.session_state.log_path = log_path
        st.session_state.run_id = run_id
        st.session_state.tag = tag
        st.session_state.done_recorded = False
        st.success(f"Started run {run_id} (pid={proc.pid}) tag={tag}")

if stop:
    stop_training(st.session_state.proc)
    if st.session_state.run_id and st.session_state.tag:
        append_history({"event": "STOP", "run_id": st.session_state.run_id, "tag": st.session_state.tag, "ts": time.time()})
    st.session_state.proc = None
    st.warning("Stopped.")


# ============================================================
# Auto refresh pendant un run
# ============================================================

if is_running(st.session_state.proc) and st.session_state.get("auto_refresh", False):
    if HAS_AUTOREFRESH:
        st_autorefresh(
            interval=int(st.session_state.get("auto_refresh_s", 2.0) * 1000),
            key=f"ar_{st.session_state.get('run_id','na')}",
        )


# ============================================================
# Main UI: Live / Charts / History
# ============================================================

tab_live, tab_charts, tab_history = st.tabs(["Live", "Charts", "History"])

run_id = st.session_state.run_id
tag = st.session_state.tag
log_path = st.session_state.log_path

best_json = (OUT_DIR / f"{tag}__best.json") if tag else None
model_zip = (MODEL_DIR / f"{tag}__sac.zip") if tag else None
cfg_path = (OUT_DIR / f"{tag}__config.json") if tag else None
progress_path = (OUT_DIR / f"{tag}__progress.jsonl") if tag else None


with tab_live:
    colA, colB = st.columns([1.2, 1.0], gap="large")

    with colA:
        st.subheader("Live log")
        if log_path:
            st.code(tail_file(Path(log_path), n=260), language="text")
            st.caption(f"Log: {log_path}")
            st.markdown('<span class="badge">RUNNING</span>' if is_running(st.session_state.proc) else '<span class="badge">IDLE</span>', unsafe_allow_html=True)
        else:
            st.info("No run yet.")

    with colB:
        st.subheader("Run summary")
        st.write({
            "cell": cell,
            "gate": gate,
            "inputs": int(nin),
            "drive": int(drive),
            "preset": preset,
            "corner": corner,
            "vdd": vdd,
            "cl_ff": cl_ff,
            "slew_ps": tr_ps,
            "vectors": int(n_vectors),
        })

        st.divider()
        st.subheader("Best result")

        if best_json and best_json.exists():
            best = json.loads(best_json.read_text())
            sc = best.get("score", None)
            st.metric("Best score", f"{float(sc):.6f}" if isinstance(sc, (int, float)) else str(sc))

            c1, c2, c3 = st.columns(3)
            c1.metric("tp_max (s)", f"{best.get('tp_max','NA')}")
            c2.metric("pstatic (W)", f"{best.get('pstatic','NA')}")
            c3.metric("area (arb)", f"{best.get('area','NA')}")

            st.write({"sn": best.get("sn"), "sp": best.get("sp"), "ratio": best.get("ratio", None)})
            st.caption(f"Best log: {best.get('log_path')}")
        else:
            st.info("No best JSON yet.")

        st.divider()
        st.subheader("Artifacts")

        files = []
        if cfg_path and cfg_path.exists():
            files.append((cfg_path.name, cfg_path))
        if log_path and Path(log_path).exists():
            p = Path(log_path)
            files.append((p.name, p))
        if best_json and best_json.exists():
            files.append((best_json.name, best_json))
        if model_zip and model_zip.exists():
            files.append((model_zip.name, model_zip))
        if progress_path and progress_path.exists():
            files.append((progress_path.name, progress_path))

        if files:
            zbytes = make_artifact_zip(files)
            st.download_button("Download artifacts (.zip)", data=zbytes, file_name=f"{tag or 'run'}__artifacts.zip")


with tab_charts:
    st.subheader("Point distribution (timing vs power)")

    if not tag:
        st.info("Start a run to see points.")
    else:
        pts = collect_points_for_run(run_id) if run_id else []
        ok_pts = [p for p in pts if p.get("ok")]

        if HAS_PANDAS and HAS_ALTAIR and ok_pts:
            d = pd.DataFrame(ok_pts)
            chart = alt.Chart(d).mark_circle(size=55).encode(
                x=alt.X("tp_max:Q", title="tp_max (s)", scale=alt.Scale(type="log")),
                y=alt.Y("pstatic:Q", title="pstatic (W)", scale=alt.Scale(type="log")),
                color=alt.Color("area:Q", title="area"),
                tooltip=["sn:Q", "sp:Q", "tp_max:Q", "pstatic:Q", "area:Q", "score:Q", "corner:N"],
            ).properties(height=520)
            st.altair_chart(chart, use_container_width=True)

        elif ok_pts:
            st.write(ok_pts[-20:])
        else:
            st.info("No points collected yet (points.jsonl).")


with tab_history:
    st.subheader("Run history")
    rows = read_history(limit=500)
    if HAS_PANDAS and rows:
        dfh = pd.DataFrame(rows).sort_values("ts", ascending=False)
        st.dataframe(dfh, use_container_width=True, height=350)
    elif rows:
        st.write(rows[-50:])
    else:
        st.info("No history yet.")

    st.divider()
    st.subheader("Download past artifacts by tag")
    bests = sorted([p.name for p in OUT_DIR.glob("*__best.json")])
    if bests:
        sel = st.selectbox("Select best.json", bests, index=0)
        pbest = OUT_DIR / sel
        tag2 = sel.replace("__best.json", "")
        pmodel = MODEL_DIR / f"{tag2}__sac.zip"
        pcfg = OUT_DIR / f"{tag2}__config.json"
        pprog = OUT_DIR / f"{tag2}__progress.jsonl"

        files = []
        for p in [pcfg, pbest, pmodel, pprog]:
            if p.exists():
                files.append((p.name, p))

        if files:
            zbytes = make_artifact_zip(files)
            st.download_button("Download selected artifacts (.zip)", data=zbytes, file_name=f"{tag2}__artifacts.zip")
    else:
        st.info("No __best.json found yet.")


# ============================================================
# DONE event: on enregistre une fois quand le process se termine
# ============================================================

if st.session_state.proc is not None and (not is_running(st.session_state.proc)) and (not st.session_state.done_recorded):
    rc = st.session_state.proc.returncode
    append_history({
        "event": "DONE",
        "run_id": st.session_state.run_id,
        "tag": st.session_state.tag,
        "returncode": rc,
        "ts": time.time(),
    })
    st.session_state.done_recorded = True
