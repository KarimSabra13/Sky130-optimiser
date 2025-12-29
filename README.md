```markdown
# SKY130 RL StdCell Optimizer

Outil Linux pour optimiser une cellule standard **SKY130** en ajustant deux facteurs de sizing :

- **SN** : facteur d’échelle appliqué aux transistors **NMOS**
- **SP** : facteur d’échelle appliqué aux transistors **PMOS**

Le flow lance des simulations **ngspice** (transistor-level), mesure des métriques (timing, puissance statique, proxy surface), puis utilise du **Reinforcement Learning** (SAC, Stable-Baselines3) pour chercher automatiquement un bon compromis.

---

## Fonctionnalités

- Sélection d’une cellule combinatoire de `sky130_fd_sc_hd` (AND, NAND, NOR, XOR, XNOR, MUX, INV, etc.)
- Génération automatique d’un testbench ngspice par cellule
- Évaluation d’un point `(SN, SP)` avec :
  - `tp_max` (timing worst-case extrait des waveforms)
  - `pstatic` (puissance statique, parsée depuis le log ngspice)
  - `area` (proxy simple basé sur SN/SP)
  - `score` (combinaison pondérée)
- Optimisation RL (SAC) sur un espace continu `(SN, SP)`
- Application **Streamlit** :
  - suivi live des logs
  - visualisation de la distribution des points (tp_max vs pstatic)
  - téléchargement d’artefacts (config, logs, best, modèle, etc.)

---

## Structure du dépôt

```

.
├── app.py
├── pyproject.toml
├── uv.lock
├── scripts/
│   ├── gui.sh
│   ├── run.sh
│   ├── prepare_comb_cell.py
│   ├── eval_stdcell_point.py
│   ├── train_stdcell_sac.py
│   └── make_scaled_cell.py
├── skyopt/
│   ├── **init**.py
│   ├── stdcell_eval.py
│   ├── analyze_wave.py
│   ├── rl_stdcell_env.py
│   ├── export.py
│   ├── ngspice.py
│   └── paths.py
├── out/
│   ├── hd_comb_cells.txt
│   └── hd_all_cells.txt
└── (runtime) build/ logs/ runs/ models/

````

Rôles principaux :
- `app.py` : GUI Streamlit (orchestration, logs, artefacts)
- `scripts/prepare_comb_cell.py` : génère `tb.cir`, cellule `__scaled`, `meta.json`
- `scripts/eval_stdcell_point.py` : évalue un point SN/SP (utile pour debug)
- `scripts/train_stdcell_sac.py` : entraîne SAC et écrit best/progress/modèle
- `skyopt/stdcell_eval.py` : coeur de l’évaluation (ngspice + analyse + score)
- `skyopt/analyze_wave.py` : calcule `tp_max` depuis `wave.csv`
- `skyopt/rl_stdcell_env.py` : env Gym (action -> SN/SP, reward = -score)

---

## Prérequis

- **Linux**
- `ngspice` installé et accessible dans le PATH :
  ```bash
  ngspice -v
````

* Python géré via **uv** (recommandé)
* Un **PDK SKY130** accessible via `PDK_ROOT`

### PDK (important)

Ce projet a besoin, sous `PDK_ROOT`, au minimum de :

* `sky130.lib.spice`
* `sky130_fd_sc_hd.spice` (bibliothèque stdcells)

Ne redistribue pas le PDK dans un repo public si la licence ne le permet pas.

---

## Installation

### 1) Cloner

```bash
git clone <URL_DU_REPO>
cd sky130_rl_opt
```

### 2) Installer les dépendances Python avec uv

```bash
uv venv
uv sync
```

### 3) Configurer le PDK

Option A (recommandé) : PDK externe

```bash
export PDK_ROOT=/chemin/vers/ton/sky130_pdk
```

Option B : PDK local (si tu as déjà un dossier `pdks/`)

```bash
export PDK_ROOT="$(pwd)/pdks"
```

---

## Lancer le GUI (Streamlit)

```bash
bash scripts/gui.sh
```

Puis ouvrir :

* [http://127.0.0.1:8501](http://127.0.0.1:8501)

Remarque : l’ouverture automatique du navigateur dépend de ton environnement (desktop Linux vs SSH/WSL/headless). Si rien ne s’ouvre, copie-colle l’URL.

---

## Utilisation du flow

### Étape 1 : sélectionner une cellule

Dans la sidebar :

* FAMILY : par défaut `sky130_fd_sc_hd`
* choisir le type de porte et le nombre d’entrées
  Dans l’UI actuelle, le **drive est forcé au maximum** disponible pour éviter des variantes multiples.

### Étape 2 : générer le testbench

Clique **Prepare TB**.

Sorties :

* `build/stdcell_auto/<CELL>/tb.cir`
* `build/stdcell_auto/<CELL>/<CELL>__scaled.spice`
* `build/stdcell_auto/<CELL>/meta.json`

### Étape 3 : évaluer un point (debug rapide)

Clique **Eval point**.

Sortie :

* `out/stdcell_last.json`

### Étape 4 : entraîner (RL)

Clique **Start training**.

Sorties typiques :

* `logs/gui_run_<runid>.log`
* `out/<TAG>__config.json`
* `out/<TAG>__progress.jsonl`
* `out/<TAG>__best.json`
* `models/<TAG>__sac.zip`
* `runs/stdcell_cache_rl_<runid>_*/points.jsonl`

### Étape 5 : analyser

Onglet **Charts** :

* nuage de points `tp_max` vs `pstatic` (coloré par `area` si Altair dispo)

Onglet **History** :

* historique des runs, téléchargement d’artefacts par tag

---

## Métriques et score

Pour chaque point `(SN, SP)` :

* `tp_max` : pire délai observé (extrait de `wave.csv`)
* `pstatic` : puissance statique (parsée depuis `ngspice.log`)
* `area` : proxy simple (ex : `0.5*(SN+SP)`)

Score pondéré :

* poids : `WT`, `WP`, `WA` (avec `WA = 1 - WT - WP` dans l’UI)
* le score est normalisé par rapport à une baseline (souvent SN=SP=1)

---

## Paramètres importants

### Simulation

* `CORNER` : `tt`, `ff`, `ss`, `sf`, `fs`
* `VDD` : tension d’alimentation
* `CL_FF` : charge capacitive (dans l’UI actuelle : fixée à 50 fF)
* `TR_PS`, `TF_PS` : slew entrée
* `TSTEP_NS` : durée d’un vecteur
* `N_VECTORS` : nombre de vecteurs (0 = tous)

### Bornes SN/SP + ratio

* `SN_MIN`, `SN_MAX`
* `SP_MIN`, `SP_MAX`
* `RATIO_MIN`, `RATIO_MAX` : contrainte `SP/SN`

Motivation ratio :

* en CMOS, les PMOS sont souvent plus grands que les NMOS (mobilité trous vs électrons)
* imposer une plage de ratio réduit l’exploration inutile et peut accélérer la convergence

### RL

* `N_ENVS` : envs parallèles
* `RL_STEPS` : steps d’entraînement
* `PRINT_EVERY` : fréquence d’écriture de `progress.jsonl`

---

## Troubleshooting

### Le GUI ne s’ouvre pas automatiquement

Le serveur peut être OK. Vérifie :

```bash
ss -ltnp | grep 8501 || true
ps aux | grep -E "streamlit|app.py" | grep -v grep
```

Ouvre manuellement :

* [http://127.0.0.1:8501](http://127.0.0.1:8501)

### “Missing tb.cir”

Tu as lancé Eval/Train sans préparer le TB.

* Clique **Prepare TB** avant.

### Reward / score bouge peu

Souvent normal :

* score normalisé par une baseline
* optimum proche sous contraintes (bounds, ratio, charge, corner, weights)
  Référence utile :
* `out/<TAG>__best.json`
* `runs/.../points.jsonl`

### Debug ngspice

Regarde les logs :

* `logs/gui_run_<id>.log`
* `runs/.../ngspice.log` (dans le workdir du point)

---

## Licence

À compléter (MIT, Apache-2.0, etc.).
Attention : le PDK SKY130 a ses propres licences, ne pas le redistribuer sans vérifier.

```
```
