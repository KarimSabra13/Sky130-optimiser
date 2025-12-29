````markdown
# SKY130 RL StdCell Optimizer

Ce dépôt propose un flow complet pour optimiser automatiquement une cellule standard SKY130 (ex: `sky130_fd_sc_hd__and3_1`) en jouant sur deux facteurs de scaling :

- `SN` : facteur appliqué aux transistors NFET
- `SP` : facteur appliqué aux transistors PFET

L’objectif est de minimiser un score pondéré PPA (Performance, Power, Area) :

- Performance : retard mesuré `tp_max` (le pire délai observé sur une série de vecteurs)
- Power : `pstatic` (puissance statique estimée via mesure dans ngspice)
- Area : métrique simple basée sur les facteurs de taille (approximation)

Le dépôt inclut :
- une interface Streamlit (`app.py`)
- des scripts de génération TB, évaluation et entraînement RL (SAC)
- un package Python `skyopt/` avec le coeur du calcul

Linux uniquement.

---

## 1) Ce que fait le flow, du début à la fin

### Étape A. Choix de la cellule
Vous choisissez une cellule parmi une liste déjà extraite du PDK (fichiers `out/hd_comb_cells.txt` ou `out/hd_all_cells.txt`).
Dans l’UI, vous choisissez :
- la famille (par défaut `sky130_fd_sc_hd`)
- le type de porte (and, nand, nor, xor, mux, etc.)
- le nombre d’entrées
Le drive est forcé automatiquement au plus grand drive disponible pour cette variante.

### Étape B. Préparation automatique du testbench
Le script `scripts/prepare_comb_cell.py` construit un dossier de travail pour la cellule :

`build/stdcell_auto/<CELL>/`

Il fait tout ce qui suit :
1) Cherche dans `PDK_ROOT` les fichiers nécessaires :
   - `sky130.lib.spice`
   - `<FAMILY>.spice` (ex: `sky130_fd_sc_hd.spice`)
2) Extrait le bloc `.subckt <CELL> ... .ends`
3) Déduit quels pins sont des entrées et quelles pins sont des sorties (heuristique)
4) Crée une version “scaled” de la cellule :
   - ajoute des paramètres `SN` et `SP`
   - multiplie `w`, `ad`, `as`, `pd`, `ps` par `SN` ou `SP` selon nfet ou pfet
5) Génère un testbench `tb.cir` :
   - stimulus PWL sur les entrées
   - vecteurs Gray code (changement d’un seul bit à la fois)
   - charge de sortie fixe `CL`
   - export des signaux via `wrdata` dans `wave.csv`
6) Écrit `meta.json` avec tout le contexte (pins, signaux exportés, chemins, etc.)

Sorties typiques :
- `build/stdcell_auto/<CELL>/tb.cir`
- `build/stdcell_auto/<CELL>/<CELL>__scaled.spice`
- `build/stdcell_auto/<CELL>/meta.json`

### Étape C. Évaluation d’un point (SN, SP)
L’évaluation d’un point est faite par `skyopt/stdcell_eval.py` via la fonction :

`eval_stdcell_point(cell, sn, sp, wt, wp, wa, base_tp, base_p, base_area, cache_dir=...)`

Elle fait :
1) Prend le TB préparé dans `build/stdcell_auto/<CELL>/tb.cir`
2) Patch le TB pour ce point :
   - remplace `.param SN=...` et `.param SP=...`
   - force `wrdata` vers un chemin absolu dans le workdir du point
   - recopie un `meta.json` enrichi dans le workdir
3) Lance ngspice :
   - génère `ngspice.log`
   - génère `wave.csv` via `wrdata`
4) Parse `pstatic` dans `ngspice.log`
5) Analyse `wave.csv` avec `skyopt/analyze_wave.py` :
   - détecte les franchissements au seuil `0.5 * VDD`
   - calcule les délais entrée vers sortie
   - retourne le maximum `tp_max`
6) Calcule :
   - `area = 0.5 * (SN + SP)` (approximation)
   - normalisation par rapport à une baseline
   - `score = wt*tp_n + wp*p_n + wa*a_n`

Résultat retourné : un objet `StdCellEval` avec :
- `ok`
- `sn`, `sp`
- `tp_max`
- `pstatic`
- `area`
- `score`
- `workdir`, `log_path`, `wave_path`

### Étape D. Environnement RL
`skyopt/rl_stdcell_env.py` fournit un env Gymnasium `StdCellSnSpEnv`.

- Action : vecteur (2) dans [-1, 1]
- Mapping :
  - `a0` -> `SN` log-scale dans `[SN_MIN, SN_MAX]`
  - `a1` -> `SP` log-scale dans une fenêtre faisable, en respectant le ratio :
    - `SP >= max(SP_MIN, SN * RATIO_MIN)`
    - `SP <= min(SP_MAX, SN * RATIO_MAX)`

Le reward :
- `reward = -score` si ok
- `fail_reward` (par défaut -10) si l’évaluation échoue

Chaque step est une “épisode” de longueur 1.
Donc : action -> une sim ngspice -> reward -> done.

L’env écrit aussi un log de points :
- `runs/stdcell_cache_rl_<RUN_ID>_<PID>/points/points.jsonl`

Chaque ligne est un JSON avec :
- `ok` ou non
- `sn`, `sp`, `ratio`
- `tp_max`, `pstatic`, `area`, `score`
- `log_path`, `wave_path`
- `wt`, `wp`, `wa`

### Étape E. Entraînement SAC
`scripts/train_stdcell_sac.py` lance Stable-Baselines3 SAC sur cet env.

Entrées via variables d’environnement :
- cellule, corner, vdd, cl, slew
- bounds SN/SP + ratio
- poids wt/wp/wa
- paramètres RL : `N_ENVS`, `RL_STEPS`, `PRINT_EVERY`
- gestion modèle : `MODEL_TAG`, `RESUME_MODEL`, `LOAD_MODEL`

Sorties :
- `models/<TAG>__sac.zip` (modèle)
- `out/<TAG>__progress.jsonl` (courbe d’évolution)
- `out/<TAG>__best.json` (meilleur point rencontré)

`progress.jsonl` contient des lignes du type :
- `step`
- `ok` / `n`
- `best_global_score`
- `batch_best_score`

`best.json` contient un sous-ensemble stable :
- `sn`, `sp`, `tp_max`, `pstatic`, `area`, `score`
- `log_path`, `wave_path`
- `wt`, `wp`, `wa`

### Étape F. Interface Streamlit
`app.py` orchestre tout :

- Sidebar : choix cellule, poids, corner, VDD, slew, bounds, RL config
- Boutons :
  - Prepare TB : appelle `scripts/prepare_comb_cell.py`
  - Eval point : appelle `scripts/eval_stdcell_point.py`
  - Start training : appelle `scripts/train_stdcell_sac.py` via `scripts/run.sh`
  - Stop training : tue le process
- Onglets :
  - Live : tail du log + best actuel + zip d’artifacts
  - Charts : courbes (progress) + Pareto (si pandas + altair)
  - History : historique des runs + download d’artifacts par tag

Le GUI écrit aussi :
- `out/gui_run_history.jsonl` (START, STOP, DONE)
- `out/<TAG>__config.json` (config complète du run)

---

## 2) Prérequis

### Outils système
- Linux
- `bash`
- `ngspice` accessible dans le PATH

### PDK
Vous devez avoir un `PDK_ROOT` qui contient, quelque part dessous :
- `sky130.lib.spice`
- `sky130_fd_sc_hd.spice` (ou autre famille si vous changez `FAMILY`)

Dans ce repo, un exemple est déjà présent :
- `pdks/` contient une installation via Ciel et des liens `sky130A`, `sky130B`

### Python
Le repo est basé sur `pyproject.toml` et `uv.lock`.
Le plus simple est d’utiliser `uv`.

---

## 3) Installation

### Option recommandée avec uv
Depuis la racine du repo :

```bash
uv venv
uv sync
````

---

## 4) Démarrage rapide

### Lancer l’UI

```bash
bash scripts/gui.sh
```

Si vous n’avez pas `gui.sh`, lancez Streamlit directement :

```bash
uv run streamlit run app.py
```

### Préparer un testbench depuis l’UI

* Choisir la cellule
* Cliquer `Prepare TB`
  Vous devez voir un dossier :
  `build/stdcell_auto/<CELL>/`

### Évaluer un point depuis l’UI

* Cliquer `Eval point`
  Le résultat est écrit dans :
  `out/stdcell_last.json`

### Entraîner

* Cliquer `Start training`
  Les fichiers apparaissent au fur et à mesure :
* `logs/gui_run_<date>.log`
* `out/<TAG>__progress.jsonl`
* `out/<TAG>__best.json`
* `models/<TAG>__sac.zip`

---

## 5) Structure du dépôt

```text
.
├── app.py                         UI Streamlit
├── build/
│   └── stdcell_auto/              TB et cellules scaled générées par cellule
├── logs/                          logs UI et commandes
├── models/                        modèles SAC sauvegardés
├── out/                           best, progress, config, history
├── pdks/                          PDK local (ex: via Ciel)
├── runs/                          caches RL et workdirs d’évaluation
├── scripts/                       scripts lancés par le GUI
└── skyopt/                        package coeur (eval, env, analyse)
```

---

## 6) Référence détaillée des fichiers

### 6.1 `app.py` (UI Streamlit)

Rôle : piloter le flow sans ligne de commande.

Fonctions importantes :

* `load_stdcell_list(family)`

  * lit `out/hd_comb_cells.txt` puis `out/hd_all_cells.txt`
  * filtre sur le préfixe `"<family>__"`
* `parse_cell(family, full)`

  * parse un nom de cellule :

    * inv : `inv_<drive>`
    * and/nand/or/nor/xor/xnor : `<gate><N>_<drive>`
    * mux : `mux2_<drive>`
  * retourne : gate, nin, drive, base
* `build_catalog(family, cells)`

  * construit `catalog[gate][nin] -> list`
  * tri par drive
* `run_cmd(args, env, log_path)`

  * exécute une commande bash
  * exporte les variables (CELL, CORNER, etc.)
  * écrit stdout/stderr dans un fichier log
* `start_training(env, log_path)`

  * lance l’entraînement en arrière-plan (subprocess Popen)
* `stop_training(proc)`

  * terminate puis kill si besoin

Entrées UI importantes :

* `FAMILY`, `PDK_ROOT`, `CELL`
* preset de poids ou sliders `wt/wp` (avec `wa = 1 - wt - wp`)
* simulation :

  * `corner`, `vdd`, `tstep_ns`, `n_vectors`
  * slew `tr_ps/tf_ps`
  * `CL_FF` forcé à 50 fF dans l’UI
* bounds :

  * `SN_MIN`, `SN_MAX`, `SP_MIN`, `SP_MAX`
  * `RATIO_MIN`, `RATIO_MAX`
* RL :

  * `N_ENVS`, `RL_STEPS`, `PRINT_EVERY`, `TICK_S`

Sorties UI :

* logs : `logs/gui_run_<id>.log` et `logs/gui_cmd_<id>.log`
* config : `out/<TAG>__config.json`
* history : `out/gui_run_history.jsonl`
* artifacts zip : config + log + best + model + progress (si présents)

Warm start (resume) :

* possible uniquement si preset est timing/power/area
* et si les paramètres matchent des defaults stricts (tt, 1.8V, tstep=1ns, etc.)
* tag utilisé :

  * preset : `<CELL>__timing` ou `__power` ou `__area`
  * sinon : `<CELL>__run_<RUN_ID>`

---

### 6.2 `scripts/prepare_comb_cell.py`

Rôle : générer un TB stable et une cellule “scaled” pour une cellule combinatoire.

Entrées via variables d’environnement :

* `PDK_ROOT` : racine PDK
* `FAMILY` : ex `sky130_fd_sc_hd`
* `CELL` : ex `sky130_fd_sc_hd__and3_1`
* `CORNER` : `tt`, `ff`, `ss`, `sf`, `fs`
* `VDD` : tension
* `CL_FF` : capacité de charge en fF
* `TR_PS`, `TF_PS` : slew en ps
* `TSTEP_NS` : pas temporel en ns
* `N_VECTORS` : nombre de vecteurs (0 veut dire “tous” selon la logique interne)

Fonctions clés :

* `resolve_paths()`

  * vérifie `PDK_ROOT`
  * trouve `sky130.lib.spice`
  * trouve `<FAMILY>.spice`
* `parse_subckt_pins(scell_lib, cell)`

  * récupère les pins de la ligne `.subckt`
  * gère les lignes de continuation `+`
* `guess_io(pins)`

  * enlève les pins supply
  * détecte sorties sur noms typiques `X, Y, Z, Q, QN`
  * fallback : dernière pin non supply = sortie
* `make_scaled_cell(cell_block, scaled_name)`

  * produit un `.subckt <scaled_name> ... SN=1.0 SP=1.0`
  * sur les lignes pfet ou nfet, multiplie :

    * `w`, `ad`, `as`, `pd`, `ps`
* Génération TB :

  * vecteurs : Gray code
  * stimuli PWL par entrée
  * `wrdata <wave_path> <liste_signaux>`

Sorties :

* `build/stdcell_auto/<CELL>/<CELL>__scaled.spice`
* `build/stdcell_auto/<CELL>/tb.cir`
* `build/stdcell_auto/<CELL>/meta.json`

`meta.json` contient notamment :

* `cell`, `pins`, `inputs`, `outputs`
* `corner`, `vdd`, `tstep_s`, `tr_s`, `tf_s`, `cl_ff`
* `n_vec`, `tstop_s`
* `scaled_spice`, `tb_cir`, `wave_csv`
* `wave_names` (ordre exact attendu par l’analyse)

---

### 6.3 `scripts/eval_stdcell_point.py`

Rôle : évaluer rapidement un point SN/SP depuis le shell ou via l’UI.

Entrées via variables d’environnement :

* `CELL` obligatoire
* `SN`, `SP` (défaut 1.0)
* `WT`, `WP`, `WA` (normalisés en interne)

Traitement :

* appelle `skyopt.stdcell_eval.eval_stdcell_point`
* écrit `out/stdcell_last.json` si ok

Sortie `out/stdcell_last.json` :

* `cell`, `sn`, `sp`
* `tp_max`, `pstatic`, `area`, `score`
* `workdir`

---

### 6.4 `scripts/train_stdcell_sac.py`

Rôle : entraîner un agent RL (SAC) pour minimiser le score.

Entrées via variables d’environnement :

* Cell et sim :

  * `CELL`, `CORNER`, `VDD`, `CL_FF`, `TR_PS`, `TF_PS`
* Poids :

  * `WT`, `WP`, `WA`
* Bounds :

  * `SN_MIN`, `SN_MAX`, `SP_MIN`, `SP_MAX`
  * `RATIO_MIN`, `RATIO_MAX`
* RL :

  * `N_ENVS` : nombre d’envs parallèles
  * `RL_STEPS` : total_timesteps SB3
  * `PRINT_EVERY` : fréquence de log
* Optim :

  * `LR`, `BUFFER_SIZE`, `BATCH_SIZE`
* Modèle :

  * `MODEL_TAG` : tag de run
  * `RESUME_MODEL` : si "1", charge un modèle existant
  * `LOAD_MODEL` : chemin modèle à charger

Sorties :

* `models/<TAG>__sac.zip`
* `out/<TAG>__progress.jsonl`
* `out/<TAG>__best.json`

Note sur `RL_STEPS` :
SB3 compte en timesteps globaux, donc avec `N_ENVS` envs, vous avez `N_ENVS` simulations par “itération interne”.
Le total de simulations ngspice est proche de `RL_STEPS`.

---

### 6.5 `skyopt/stdcell_eval.py`

Rôle : coeur de l’évaluation d’un point.

Fonction principale :
`eval_stdcell_point(cell, sn, sp, wt, wp, wa, base_tp, base_p, base_area, cache_dir=...)`

Entrées :

* `cell` : nom complet
* `sn`, `sp`
* `wt`, `wp`, `wa`
* `base_tp`, `base_p`, `base_area` : baseline pour normaliser
* `cache_dir` : dossier où créer un workdir de point

Workdir du point :

* nom basé sur un hash SHA1 du couple (cell, sn, sp, wt, wp, wa)
* contient :

  * `tb.cir` patché
  * `ngspice.log`
  * `wave.csv`
  * `meta.json` (copie enrichie)

Sortie : `StdCellEval`

* `ok`
* mesures + chemins

---

### 6.6 `skyopt/analyze_wave.py`

Rôle : analyser `wave.csv` et extraire `tp_max`.

Entrées :

* `wave_csv` : fichier exporté par ngspice `wrdata`
* `meta` : dict issu de `meta.json` (pins, VDD, tstep, etc.)

Méthode :

* seuil : `thr = 0.5 * VDD`
* pour chaque transition attendue :

  * détecte le premier crossing entrée
  * détecte le premier crossing sortie
  * calcule délai
* retourne :

  * `tp_max` (max des délais)
  * `n_toggles`
  * `ok` ou erreur textuelle

Sortie : `WaveMetrics(ok, tp_max, n_toggles, details)`

---

### 6.7 `skyopt/rl_stdcell_env.py`

Rôle : environnement Gymnasium pour RL.

Classe :
`StdCellSnSpEnv`

Paramètres constructeur principaux :

* `cell`, `corner`
* poids `wt/wp/wa` (renormalisés)
* `vdd`, `cl_ff`, `tr_ps`, `tf_ps`
* bounds `sn_min/max`, `sp_min/max`
* ratio `ratio_min/max`
* `fail_reward`
* `cache_dir` optionnel

Cache RL :

* si `cache_dir` est None :

  * lit `RL_RUN_ID`
  * crée `runs/stdcell_cache_rl_<RL_RUN_ID>_<PID>` si défini
  * sinon `runs/stdcell_cache_rl_<PID>`

Mapping action -> SN/SP :

* log-space
* respect strict des ratios via projection

`step()` :

* appelle l’évaluation
* écrit `points.jsonl`
* `reward = -score`
* `done = True`

---

### 6.8 Autres modules `skyopt/`

Ces fichiers sont utiles pour d’autres variantes du flow, ou pour exporter des artefacts.

* `skyopt/export.py`

  * `bake_scaled_cell(scaled_cell_path, sn, sp, out_path)`
  * remplace `SN` et `SP` par des valeurs numériques dans un netlist scaled

* `skyopt/ngspice.py`

  * helper générique `run_ngspice(netlist_text, workdir)`
  * parse `tplh`, `tphl`, `pstatic` dans `ngspice.log`
  * plus adapté aux anciens TB qui mesurent tplh/tphl explicitement

* `skyopt/paths.py`

  * helper de path pour un ancien flow (plutôt inverter)
  * cherche `sky130.lib.spice`, `sky130_fd_sc_hd.spice`
  * vérifie des fichiers dans `build/`
  * pas nécessaire pour le flow stdcell_auto si vous utilisez `prepare_comb_cell.py`

* `scripts/make_scaled_cell.py`

  * script CLI standalone pour extraire un subckt et le scaler
  * le flow principal utilise déjà la logique intégrée dans `prepare_comb_cell.py`

---

## 7) Référence des variables d’environnement

### Variables PDK et cellule

* `PDK_ROOT` : racine PDK
* `FAMILY` : ex `sky130_fd_sc_hd`
* `CELL` : ex `sky130_fd_sc_hd__nor4_4`
* `CORNER` : `tt`, `ff`, `ss`, `sf`, `fs`

### Variables simulation

* `VDD` : volts
* `CL_FF` : fF
* `TR_PS`, `TF_PS` : ps
* `TSTEP_NS` : ns
* `N_VECTORS` : nombre de vecteurs (0 = logique interne)

### Variables score

* `WT`, `WP`, `WA` : poids (renormalisés dans l’env)

### Variables bounds SN/SP

* `SN_MIN`, `SN_MAX`
* `SP_MIN`, `SP_MAX`
* `RATIO_MIN`, `RATIO_MAX`

### Variables RL

* `N_ENVS`
* `RL_STEPS`
* `PRINT_EVERY`
* `TICK_S` (côté UI pour refresh)

### Variables modèle

* `MODEL_TAG` : tag du run
* `RESUME_MODEL` : "1" pour charger
* `LOAD_MODEL` : chemin modèle à charger

---

## 8) Formats de sortie importants

### `out/<TAG>__best.json`

Contient typiquement :

* `sn`, `sp`
* `tp_max`, `pstatic`, `area`, `score`
* `log_path`, `wave_path`
* `wt`, `wp`, `wa`
* `ok`

### `out/<TAG>__progress.jsonl`

Une ligne JSON toutes les `PRINT_EVERY` steps :

* `t` : timestamp
* `step`
* `ok`, `n`
* `best_global_score`
* `batch_best_score`

### `runs/.../points/points.jsonl`

Une ligne par step et par env :

* mesures complètes si ok
* sinon un record d’échec avec `reason`

### `out/stdcell_last.json`

Dernier point évalué via `Eval point`.

### `out/gui_run_history.jsonl`

Historique UI :

* `START`
* `STOP`
* `DONE`

### `build/stdcell_auto/<CELL>/meta.json`

Référence de mapping signaux et paramètres TB.
Très utile si l’analyse de wave échoue.

---

## 9) Debug rapide

### Erreur “Missing tb.cir”

Vous avez lancé une évaluation ou un training sans préparation.
Solution :

* `Prepare TB` dans l’UI
* ou :

```bash
PDK_ROOT=... FAMILY=... CELL=... bash scripts/run.sh scripts/prepare_comb_cell.py
```

### Pas de `wave.csv`

Regarder :

* `ngspice.log` dans le workdir du point
* vérifier la ligne `wrdata` dans `tb.cir`

### Score toujours mauvais ou `eval_failed`

Ca vient souvent de :

* mauvais mapping IO (cellules exotiques)
* vecteurs pas adaptés (peu de toggles)
* corner ou VDD incohérents avec le PDK
* bounds SN/SP trop agressives

---

```
