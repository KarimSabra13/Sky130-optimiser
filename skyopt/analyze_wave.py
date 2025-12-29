from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np


@dataclass
class WaveMetrics:
    ok: bool
    tp_max: float
    n_toggles: int
    details: str = ""


def _load_wrdata_ascii(path: Path, wave_names: List[str]) -> tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    ngspice wrdata ASCII:
    - sometimes NO header (your case)
    - columns are: time + N vectors (in the order passed to wrdata)
    We map them using meta["wave_names"].
    If file has more vectors than wave_names, we keep the first ones mapped and name the rest colX.
    """
    with path.open("r", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if not lines:
        raise RuntimeError(f"Empty wave file: {path}")

    first = lines[0].split()
    has_header = True
    try:
        float(first[0])
        has_header = False
    except ValueError:
        has_header = True

    if has_header:
        names = first
        data = np.loadtxt(path, skiprows=1)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        t = data[:, 0].astype(float)
        sigs = {names[i]: data[:, i].astype(float) for i in range(1, len(names))}
        return t, sigs

    # no header
    data = np.loadtxt(path, skiprows=0)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    # Robustesse: si wr_singlescale n'a pas été appliqué, ngspice peut écrire:
    # time val time val time val ...
    # On compresse vers: time val1 val2 ...
    if data.shape[1] % 2 == 0 and data.shape[1] >= 4:
        try:
            if np.allclose(data[:, 0], data[:, 2], rtol=0.0, atol=1e-18):
                n_pairs = data.shape[1] // 2
                t0 = data[:, 0]
                vals = [data[:, 2*i + 1] for i in range(n_pairs)]
                data = np.column_stack([t0] + vals)
        except Exception:
            pass

    n_sig = data.shape[1] - 1
    names = ["time"]

    # pad/truncate wave_names to n_sig
    mapped = list(wave_names[:n_sig])
    if len(mapped) < n_sig:
        mapped += [f"col{i}" for i in range(len(mapped) + 1, n_sig + 1)]
    names += mapped

    t = data[:, 0].astype(float)
    sigs: Dict[str, np.ndarray] = {}
    for i in range(1, n_sig + 1):
        sigs[names[i]] = data[:, i].astype(float)
    return t, sigs


def gray_vectors(n_in: int, n_vec: int) -> List[List[int]]:
    vecs = []
    for i in range(n_vec):
        g = i ^ (i >> 1)
        bits = [(g >> b) & 1 for b in range(n_in)]
        vecs.append(bits)
    return vecs


def _first_crossing(
    t: np.ndarray,
    y: np.ndarray,
    thr: float,
    t0: float,
    t1: float,
    direction: str,
) -> Optional[float]:
    m = (t >= t0) & (t <= t1)
    idx = np.where(m)[0]
    if idx.size < 2:
        return None
    tt = t[idx]
    yy = y[idx]

    if direction == "rise":
        cond = (yy[:-1] < thr) & (yy[1:] >= thr)
    else:
        cond = (yy[:-1] > thr) & (yy[1:] <= thr)

    k = np.where(cond)[0]
    if k.size == 0:
        return None
    i = int(k[0])
    tA, tB = float(tt[i]), float(tt[i + 1])
    yA, yB = float(yy[i]), float(yy[i + 1])
    if yB == yA:
        return tA
    return tA + (thr - yA) * (tB - tA) / (yB - yA)


def analyze_wave_csv(wave_csv: Path, meta: dict) -> WaveMetrics:
    vdd = float(meta["vdd"])
    tstep = float(meta["tstep_s"])
    tr = float(meta["tr_s"])
    n_vec = int(meta["n_vec"])
    ins = meta["inputs"]
    outs = meta["outputs"]

    wave_names = meta.get("wave_names")
    if not wave_names:
        # fallback: minimum expected order
        wave_names = [f"v({p.lower()})" for p in ins] + [f"v({o.lower()})" for o in outs]

    t, sigs = _load_wrdata_ascii(wave_csv, wave_names)

    thr = 0.5 * vdd
    vecs = gray_vectors(len(ins), n_vec)

    margin = max(3.0 * tr, 0.05 * tstep)
    stable_times = []
    for k in range(n_vec):
        ts = (k + 1) * tstep - margin
        if ts <= 0:
            ts = 0.5 * tstep
        stable_times.append(ts)

    def get_sig(node: str) -> np.ndarray:
        node_l = node.lower()
        candidates = [
            f"v({node_l})",
            f"V({node_l})",
            node_l,
            node,
        ]
        for c in candidates:
            if c in sigs:
                return sigs[c]
        # heuristic: search substring
        for k in sigs.keys():
            if node_l in k.lower():
                return sigs[k]
        raise RuntimeError(f"Signal {node} not found. Available: {list(sigs.keys())[:12]} ...")

    y_in = [get_sig(pin.lower()) for pin in ins]
    y_out = [get_sig(pin.lower()) for pin in outs]

    def sample_logic(y: np.ndarray, ts: float) -> int:
        i = int(np.searchsorted(t, ts))
        i = min(max(i, 0), len(t) - 1)
        return 1 if float(y[i]) >= thr else 0

    out_logic = []
    in_logic = []
    for ts in stable_times:
        in_logic.append([sample_logic(y, ts) for y in y_in])
        out_logic.append([sample_logic(y, ts) for y in y_out])

    delays: List[float] = []
    toggles = 0

    for k in range(1, n_vec):
        prev_in = in_logic[k - 1]
        cur_in = in_logic[k]
        changed = [i for i in range(len(ins)) if prev_in[i] != cur_in[i]]
        if len(changed) != 1:
            continue
        ci = changed[0]

        prev_out = out_logic[k - 1]
        cur_out = out_logic[k]
        changed_out = [j for j in range(len(outs)) if prev_out[j] != cur_out[j]]
        if not changed_out:
            continue

        t0 = k * tstep
        t1 = (k + 1) * tstep

        dir_in = "rise" if (prev_in[ci] == 0 and cur_in[ci] == 1) else "fall"
        tin = _first_crossing(t, y_in[ci], thr, t0, t1, dir_in)
        if tin is None:
            return WaveMetrics(False, 0.0, toggles, f"no input crossing for {ins[ci]} at step {k}")

        for oj in changed_out:
            dir_out = "rise" if (prev_out[oj] == 0 and cur_out[oj] == 1) else "fall"
            tout = _first_crossing(t, y_out[oj], thr, t0, t1, dir_out)
            if tout is None:
                return WaveMetrics(False, 0.0, toggles, f"no output crossing for {outs[oj]} at step {k}")

            dly = float(tout - tin)
            if dly < 0:
                return WaveMetrics(False, 0.0, toggles, f"negative delay at step {k}: {dly}")
            delays.append(dly)
            toggles += 1

    if not delays:
        return WaveMetrics(False, 0.0, 0, "no output toggles detected (check vectors/thresholds)")
    return WaveMetrics(True, float(max(delays)), toggles, "")
