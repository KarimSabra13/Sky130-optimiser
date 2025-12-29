
---

```markdown
# SKY130 RL StdCell Optimizer

![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python)
![Ngspice](https://img.shields.io/badge/backend-ngspice-red)
![Streamlit](https://img.shields.io/badge/frontend-streamlit-FF4B4B)
![License](https://img.shields.io/badge/license-MIT-green)

**Outil Linux avancé pour l'optimisation de cellules standards SKY130 via Reinforcement Learning.**

Ce projet automatise le dimensionnement des transistors pour trouver le meilleur compromis entre **timing**, **puissance** et **surface**. Il utilise des simulations SPICE (ngspice) pilotées par un agent RL (Soft Actor-Critic) pour ajuster les facteurs d'échelle :
* **SN** : Facteur d’échelle (Width) pour les transistors **NMOS**
* **SP** : Facteur d’échelle (Width) pour les transistors **PMOS**

---

##  Architecture du Flow

Le diagramme ci-dessous illustre la boucle d'optimisation :

```mermaid
graph LR
    A[Agent RL (SAC)] -->|Action: SN, SP| B(Générateur Spice)
    B -->|Netlist .cir| C{Ngspice Simulation}
    C -->|Logs & Waveforms| D[Analyseur de Métriques]
    D -->|Reward: tp_max, pstatic, area| A

```

##  Fonctionnalités

* **Support complet SKY130** : Sélection automatique des cellules combinatoires de `sky130_fd_sc_hd` (AND, NAND, NOR, XOR, MUX, INV, etc.).
* **Auto-Testbench** : Génération automatique des bancs de test SPICE.
* **Métriques Précises** :
* `tp_max` : Extraction du pire cas de délai depuis les waveforms.
* `pstatic` : Parsing de la puissance de fuite depuis les logs.
* `area` : Proxy d'estimation de surface.


* **GUI Moderne** : Interface **Streamlit** pour le suivi en temps réel, la visualisation des nuages de points (Pareto fronts) et la gestion des artefacts.
* **Stack Technique** : `Stable-Baselines3` (RL), `ngspice` (Sim), `uv` (Gestion Python).

---

##  Structure du Dépôt

```text
.
├── app.py                      # Point d'entrée GUI (Streamlit)
├── pyproject.toml              # Configuration du projet & dépendances
├── uv.lock                     # Lockfile (uv)
├── scripts/                    # Scripts utilitaires (Run, Train, Eval)
│   ├── prepare_comb_cell.py    # Génération des fichiers .spice et .json
│   ├── eval_stdcell_point.py   # Debug d'un point unique
│   └── train_stdcell_sac.py    # Entraînement de l'agent RL
├── skyopt/                     # Package Python principal
│   ├── stdcell_eval.py         # Moteur d'évaluation (Parsing & Scoring)
│   ├── analyze_wave.py         # Analyseur de waveforms (tp_max)
│   └── rl_stdcell_env.py       # Environnement Gymnasium
└── out/                        # Artefacts de sortie (Logs, Modèles)

```

---

##  Installation

### 1. Prérequis Système

* **OS** : Linux
* **Simulateur** : `ngspice` doit être accessible dans le PATH.
```bash
ngspice -v

```


* **PDK** : Un PDK SKY130 installé (fichiers `.lib.spice` et bibliothèques standards).

### 2. Clonage et Environnement

Nous recommandons **uv** pour une gestion rapide des dépendances.

```bash
git clone <URL_DU_REPO>
cd sky130_rl_opt

# Installation de l'environnement virtuel
uv venv
uv sync

```

### 3. Configuration du PDK

> [!IMPORTANT]
> Le projet nécessite `sky130.lib.spice` et `sky130_fd_sc_hd.spice` pour fonctionner.

Définissez la variable d'environnement `PDK_ROOT` :

**Option A : PDK Externe (Recommandé)**

```bash
export PDK_ROOT=/chemin/vers/votre/sky130_pdk

```

**Option B : PDK Local**

```bash
export PDK_ROOT="$(pwd)/pdks"

```

---

##  Utilisation (GUI)

Lancer l'interface graphique est la méthode recommandée pour utiliser l'outil.

```bash
bash scripts/gui.sh

```

Puis ouvrez votre navigateur sur : [http://127.0.0.1:8501](http://127.0.0.1:8501)

### Workflow Typique

1. **Sélectionner une cellule** : Dans la sidebar, choisissez la famille (`sky130_fd_sc_hd`) et le type de porte.
2. **Prepare TB** : Cliquez pour générer le `tb.cir` et les définitions de la cellule.
3. **Eval Point** (Optionnel) : Testez un point unique `(SN, SP)` pour vérifier que la simulation fonctionne.
4. **Start Training** : Lancez l'optimisation RL.
5. **Analyse** :
* Onglet **Charts** : Visualisez le compromis *Delay vs Power*.
* Onglet **History** : Téléchargez les configurations optimales (`best.json`).



---

##  Paramètres de Configuration

### Simulation SPICE

| Paramètre | Description | Valeur Typique |
| --- | --- | --- |
| `CORNER` | Corner de simulation process | `tt`, `ff`, `ss` |
| `VDD` | Tension d'alimentation | `1.8` |
| `CL_FF` | Charge capacitive de sortie | `50` (fF) |
| `TR/TF_PS` | Temps de montée/descente | `sim-dependent` |

### Bornes d'Optimisation (Sizing)

| Paramètre | Description | Note |
| --- | --- | --- |
| `SN_MIN` / `MAX` | Plage d'échelle NMOS |  |
| `SP_MIN` / `MAX` | Plage d'échelle PMOS |  |
| `RATIO_MIN` / `MAX` | Contrainte `SP/SN` | Permet de forcer un ratio Beta raisonnable |

> [!TIP]
> Contraindre le **Ratio** (ex: 1.5 à 2.5) permet souvent une convergence plus rapide en évitant les designs physiquement aberrants.

### Fonction de Coût (Score)

Le score est une combinaison pondérée normalisée par une baseline (généralement SN=SP=1).

---

##  Troubleshooting

<details>
<summary><strong>Le GUI ne s'ouvre pas automatiquement</strong></summary>

Vérifiez si le port est écouté :

```bash
ss -ltnp | grep 8501

```

Ouvrez manuellement `http://127.0.0.1:8501` dans votre navigateur.

</details>

<details>
<summary><strong>Erreur "Missing tb.cir"</strong></summary>

Vous avez lancé une évaluation ou un entraînement sans l'étape de préparation.
 Cliquez sur le bouton **Prepare TB** dans la sidebar avant de lancer le run.

</details>

<details>
<summary><strong>Le Reward stagne</strong></summary>

Ceci est souvent normal si l'optimum est proche du point de départ ou si les contraintes (Bounds/Ratio) sont trop strictes. Vérifiez les fichiers logs dans `runs/` pour confirmer que ngspice ne plante pas.

</details>

---
```

```
