from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


# ============================================================
# But de ce module
# ============================================================
# Ce fichier sert à analyser un fichier "wave.csv" généré par ngspice (commande wrdata).
# On veut extraire une métrique de timing simple et robuste :
#   - tp_max = le plus grand délai (entrée -> sortie) observé sur une séquence de vecteurs.
#
# Principe :
# 1) On exporte les signaux (entrées + sorties) avec wrdata.
# 2) On rejoue une séquence de vecteurs en Gray code.
#    Le Gray code garantit qu’entre 2 vecteurs, un seul bit change.
#    Donc on peut associer proprement une transition d’entrée à une transition de sortie.
# 3) On détecte les instants de franchissement au seuil 0.5*VDD.
# 4) On calcule les délais, puis on renvoie le maximum.
#
# Ce module renvoie aussi des infos de debug si l’analyse échoue.
# ============================================================


@dataclass
class WaveMetrics:
    # ok indique si l’analyse s’est bien passée
    ok: bool

    # tp_max est le délai maximum détecté (en secondes)
    tp_max: float

    # n_toggles = nombre de transitions (sorties) réellement mesurées
    n_toggles: int

    # details donne une explication lisible en cas d’échec
    details: str = ""


def _load_wrdata_ascii(path: Path, wave_names: List[str]) -> tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Lit un fichier wrdata ASCII produit par ngspice.

    Cas possibles avec ngspice :
    - Parfois il y a un header (ligne avec les noms des colonnes)
    - Parfois il n’y a pas de header (cas fréquent selon la commande wrdata)

    Convention attendue :
    - colonnes = time + N signaux
    - ordre des signaux = ordre dans la commande wrdata

    Paramètres :
    - path : chemin vers le fichier wave (souvent wave.csv, mais format ASCII)
    - wave_names : noms attendus pour les colonnes signaux (hors time)
      Si le fichier a plus de colonnes que wave_names, on garde les premières et
      on nomme le reste colX.

    Retour :
    - t : vecteur temps (numpy array)
    - sigs : dictionnaire {nom_signal: valeurs}
    """
    # Lecture "simple" ligne par ligne, en ignorant les lignes vides
    with path.open("r", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    if not lines:
        raise RuntimeError(f"Empty wave file: {path}")

    # Détection header :
    # Si le 1er token de la 1ère ligne est un float, on considère qu'il n'y a pas de header.
    first = lines[0].split()
    has_header = True
    try:
        float(first[0])
        has_header = False
    except ValueError:
        has_header = True

    if has_header:
        # Exemple header :
        # time v(a) v(b) v(y)
        names = first

        # On charge le reste des lignes en float
        data = np.loadtxt(path, skiprows=1)

        # Cas particulier : un seul échantillon => np.loadtxt renvoie un vecteur 1D
        if data.ndim == 1:
            data = data.reshape(1, -1)

        # Colonne 0 = temps
        t = data[:, 0].astype(float)

        # Colonnes 1.. = signaux
        sigs = {names[i]: data[:, i].astype(float) for i in range(1, len(names))}
        return t, sigs

    # ============================================================
    # Cas sans header
    # ============================================================
    data = np.loadtxt(path, skiprows=0)
    if data.ndim == 1:
        data = data.reshape(1, -1)

    # Robustesse :
    # Selon certains réglages, ngspice peut écrire un format du type :
    #   time val time val time val ...
    # donc des paires répétées.
    #
    # Ici, on détecte ce cas en vérifiant que colonne 0 et colonne 2 sont identiques.
    # Puis on compresse vers :
    #   time val1 val2 val3 ...
    if data.shape[1] % 2 == 0 and data.shape[1] >= 4:
        try:
            if np.allclose(data[:, 0], data[:, 2], rtol=0.0, atol=1e-18):
                n_pairs = data.shape[1] // 2
                t0 = data[:, 0]
                vals = [data[:, 2 * i + 1] for i in range(n_pairs)]
                data = np.column_stack([t0] + vals)
        except Exception:
            # Si la détection échoue, on laisse data tel quel
            pass

    # Nombre de signaux = nb colonnes - 1 (car colonne 0 = time)
    n_sig = data.shape[1] - 1

    # On construit une liste de noms de colonnes
    names = ["time"]

    # On mappe wave_names sur le nombre réel de signaux.
    # Si wave_names est trop court, on complète avec col1, col2, ...
    mapped = list(wave_names[:n_sig])
    if len(mapped) < n_sig:
        mapped += [f"col{i}" for i in range(len(mapped) + 1, n_sig + 1)]
    names += mapped

    # Extraction temps + dictionnaire signaux
    t = data[:, 0].astype(float)
    sigs: Dict[str, np.ndarray] = {}
    for i in range(1, n_sig + 1):
        sigs[names[i]] = data[:, i].astype(float)

    return t, sigs


def gray_vectors(n_in: int, n_vec: int) -> List[List[int]]:
    """
    Génère une liste de vecteurs d'entrée en Gray code.

    Propriété du Gray code :
    - Entre deux codes successifs, un seul bit change.
    C'est très utile pour mesurer des délais, car on évite les transitions multiples
    qui créent des ambiguïtés (glitches, plusieurs entrées qui bougent, etc.).

    Paramètres :
    - n_in : nombre d'entrées
    - n_vec : nombre de vecteurs à produire (on prend les n_vec premiers codes)

    Retour :
    - vecs : liste de vecteurs, chaque vecteur est une liste de bits [b0, b1, ...]
    """
    vecs = []
    for i in range(n_vec):
        # Conversion binaire -> Gray
        g = i ^ (i >> 1)

        # Extraction des bits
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
    """
    Cherche le premier franchissement d'un seuil thr entre t0 et t1.

    - direction = "rise" : on cherche (y passe de <thr à >=thr)
    - direction != "rise" : on cherche (y passe de >thr à <=thr)

    Méthode :
    - On isole la fenêtre temporelle [t0, t1]
    - On détecte le premier index où il y a un changement de côté par rapport au seuil
    - On interpole linéairement entre les deux points pour estimer le temps exact

    Retour :
    - temps du crossing (float) si trouvé
    - None si aucun crossing dans la fenêtre
    """
    # Masque de la fenêtre temporelle
    m = (t >= t0) & (t <= t1)
    idx = np.where(m)[0]
    if idx.size < 2:
        return None

    tt = t[idx]
    yy = y[idx]

    # Détection du type de crossing
    if direction == "rise":
        cond = (yy[:-1] < thr) & (yy[1:] >= thr)
    else:
        cond = (yy[:-1] > thr) & (yy[1:] <= thr)

    k = np.where(cond)[0]
    if k.size == 0:
        return None

    # Premier crossing
    i = int(k[0])

    # Deux points qui encadrent le seuil
    tA, tB = float(tt[i]), float(tt[i + 1])
    yA, yB = float(yy[i]), float(yy[i + 1])

    # Cas plat (pas d'interpolation possible)
    if yB == yA:
        return tA

    # Interpolation linéaire pour estimer l'instant exact du franchissement
    return tA + (thr - yA) * (tB - tA) / (yB - yA)


def analyze_wave_csv(wave_csv: Path, meta: dict) -> WaveMetrics:
    """
    Analyse un fichier wave exporté par ngspice et calcule tp_max.

    Entrées :
    - wave_csv : fichier wrdata ASCII
    - meta : dictionnaire (souvent issu de meta.json) qui contient au minimum :
      * vdd
      * tstep_s
      * tr_s
      * n_vec
      * inputs (liste des pins d’entrée)
      * outputs (liste des pins de sortie)
      * wave_names (optionnel) : ordre exact attendu dans wave_csv

    Sortie :
    - WaveMetrics(ok, tp_max, n_toggles, details)
    """
    # Paramètres de simulation
    vdd = float(meta["vdd"])
    tstep = float(meta["tstep_s"])  # durée d'un "pas" de vecteur, en secondes
    tr = float(meta["tr_s"])        # slew (temps de montée) en secondes
    n_vec = int(meta["n_vec"])      # nombre de vecteurs joués
    ins = meta["inputs"]            # noms des entrées
    outs = meta["outputs"]          # noms des sorties

    # Nom des colonnes attendues dans wrdata
    wave_names = meta.get("wave_names")
    if not wave_names:
        # Fallback minimal :
        # on suppose qu'on exporte d'abord toutes les entrées, puis toutes les sorties
        wave_names = [f"v({p.lower()})" for p in ins] + [f"v({o.lower()})" for o in outs]

    # Lecture du fichier wave
    t, sigs = _load_wrdata_ascii(wave_csv, wave_names)

    # Seuil logique utilisé pour décider 0/1
    thr = 0.5 * vdd

    # Vecteurs Gray code attendus (utile si on veut debug, même si ici on ne les réutilise pas)
    vecs = gray_vectors(len(ins), n_vec)

    # ============================================================
    # Définition des instants où on "échantillonne" l'état logique
    # ============================================================
    # On évite de sampler trop près du front, sinon on prend une valeur instable.
    # margin : petite marge avant la fin du pas.
    margin = max(3.0 * tr, 0.05 * tstep)

    stable_times = []
    for k in range(n_vec):
        # On vise la fin de chaque pas (k+1)*tstep, moins une marge
        ts = (k + 1) * tstep - margin
        if ts <= 0:
            # Cas pathologique : si margin > tstep au début
            ts = 0.5 * tstep
        stable_times.append(ts)

    def get_sig(node: str) -> np.ndarray:
        """
        Retrouve un signal dans 'sigs' même si la casse ou le format change.

        On tente plusieurs formats typiques :
        - v(a) ou V(a)
        - "a" tout court
        - puis une recherche par sous-chaîne (heuristique)

        Si rien n’est trouvé, on lève une erreur explicite.
        """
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

        # Heuristique : si un nom contient la pin (ex: "v(xin)" contient "in")
        for k in sigs.keys():
            if node_l in k.lower():
                return sigs[k]

        raise RuntimeError(f"Signal {node} not found. Available: {list(sigs.keys())[:12]} ...")

    # Récupération des waveforms entrées et sorties
    # Remarque : on force en lower() pour être cohérent avec les heuristiques
    y_in = [get_sig(pin.lower()) for pin in ins]
    y_out = [get_sig(pin.lower()) for pin in outs]

    def sample_logic(y: np.ndarray, ts: float) -> int:
        """
        Échantillonne un signal analogique y au temps ts et renvoie 0/1.

        Méthode :
        - on cherche l'index le plus proche à droite (searchsorted)
        - on borne dans [0, len(t)-1]
        - comparaison au seuil thr
        """
        i = int(np.searchsorted(t, ts))
        i = min(max(i, 0), len(t) - 1)
        return 1 if float(y[i]) >= thr else 0

    # ============================================================
    # Construction des états logiques entrée/sortie à chaque pas
    # ============================================================
    out_logic = []
    in_logic = []
    for ts in stable_times:
        in_logic.append([sample_logic(y, ts) for y in y_in])
        out_logic.append([sample_logic(y, ts) for y in y_out])

    delays: List[float] = []
    toggles = 0

    # ============================================================
    # Mesure des délais
    # ============================================================
    # Pour chaque transition k (entre k-1 et k) :
    # - on vérifie qu'une seule entrée a changé (propriété Gray code)
    # - on cherche quelles sorties ont changé
    # - pour chaque sortie qui a changé, on calcule delay = tout - tin
    for k in range(1, n_vec):
        prev_in = in_logic[k - 1]
        cur_in = in_logic[k]

        # Quelles entrées ont changé ?
        changed = [i for i in range(len(ins)) if prev_in[i] != cur_in[i]]
        if len(changed) != 1:
            # Si 0 ou >1 entrées changent, on saute.
            # Normalement avec Gray code, c'est toujours 1.
            continue
        ci = changed[0]

        prev_out = out_logic[k - 1]
        cur_out = out_logic[k]

        # Quelles sorties ont changé ?
        changed_out = [j for j in range(len(outs)) if prev_out[j] != cur_out[j]]
        if not changed_out:
            # Pas de toggle en sortie sur ce pas.
            # Exemple : entrée non-sensibilisée, ou cellule particulière.
            continue

        # Fenêtre temporelle du pas k
        t0 = k * tstep
        t1 = (k + 1) * tstep

        # Direction du front d'entrée
        dir_in = "rise" if (prev_in[ci] == 0 and cur_in[ci] == 1) else "fall"

        # Recherche du crossing entrée dans la fenêtre
        tin = _first_crossing(t, y_in[ci], thr, t0, t1, dir_in)
        if tin is None:
            return WaveMetrics(False, 0.0, toggles, f"no input crossing for {ins[ci]} at step {k}")

        # Pour chaque sortie qui a changé, on mesure le délai
        for oj in changed_out:
            dir_out = "rise" if (prev_out[oj] == 0 and cur_out[oj] == 1) else "fall"
            tout = _first_crossing(t, y_out[oj], thr, t0, t1, dir_out)
            if tout is None:
                return WaveMetrics(False, 0.0, toggles, f"no output crossing for {outs[oj]} at step {k}")

            dly = float(tout - tin)

            # Un délai négatif signale souvent un problème de fenêtre ou un glitch.
            if dly < 0:
                return WaveMetrics(False, 0.0, toggles, f"negative delay at step {k}: {dly}")

            delays.append(dly)
            toggles += 1

    # Si on n'a rien mesuré, c'est que la sortie n'a jamais commuté.
    # Souvent c'est lié aux vecteurs, au seuil, ou au mapping IO.
    if not delays:
        return WaveMetrics(False, 0.0, 0, "no output toggles detected (check vectors/thresholds)")

    # Métrique finale : pire délai observé
    return WaveMetrics(True, float(max(delays)), toggles, "")
