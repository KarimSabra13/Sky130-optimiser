from __future__ import annotations

import math
import os
import inspect
import json
import time
from pathlib import Path

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from skyopt.stdcell_eval import eval_stdcell_point


class StdCellSnSpEnv(gym.Env):
    """
    Environnement Gym très simple (bandit en 1 étape).

    Idée :
    - Observation = [wt, wp, wa] (les poids du compromis timing / power / area)
    - Action = 2 valeurs dans [-1, 1] qui pilotent (SN, SP)
    - On transforme l’action en (SN, SP) en log-space, avec une contrainte forte sur le ratio SP/SN
    - Reward = -score (on veut minimiser le score)
    """
    metadata = {"render_modes": []}

    def __init__(
        self,
        cell: str,
        corner: str = "tt",
        wt: float = 1.0,
        wp: float = 0.5,
        wa: float = 0.2,
        vdd: float = 1.8,
        cl_ff: float = 10.0,
        tr_ps: float = 50.0,
        tf_ps: float = 50.0,
        sn_min: float = 0.5,
        sn_max: float = 4.0,
        sp_min: float = 0.5,
        sp_max: float = 4.0,
        ratio_min: float = 0.6,
        ratio_max: float = 3.0,
        cache_dir: Path | None = None,
        fail_reward: float = -10.0,
    ):
        super().__init__()

        # Contexte de la cellule à évaluer
        self.cell = str(cell)
        self.corner = str(corner)

        # Paramètres électriques
        self.vdd = float(vdd)
        self.cl_ff = float(cl_ff)
        self.tr_ps = float(tr_ps)
        self.tf_ps = float(tf_ps)

        # Bornes de scaling
        self.sn_min, self.sn_max = float(sn_min), float(sn_max)
        self.sp_min, self.sp_max = float(sp_min), float(sp_max)

        # Contrainte sur le ratio SP/SN
        self.ratio_min = float(ratio_min)
        self.ratio_max = float(ratio_max)

        # Reward renvoyé quand l’évaluation échoue
        self.fail_reward = float(fail_reward)

        # Vérifs basiques sur les bornes
        if self.sn_min <= 0 or self.sn_max <= 0 or self.sp_min <= 0 or self.sp_max <= 0:
            raise ValueError("SN/SP bounds must be > 0")
        if self.sn_min > self.sn_max:
            raise ValueError("SN_MIN must be <= SN_MAX")
        if self.sp_min > self.sp_max:
            raise ValueError("SP_MIN must be <= SP_MAX")
        if self.ratio_min <= 0 or self.ratio_max <= 0:
            raise ValueError("RATIO bounds must be > 0")
        if self.ratio_min > self.ratio_max:
            raise ValueError("RATIO_MIN must be <= RATIO_MAX")

        # Vérification de faisabilité :
        # on veut qu’il existe au moins un SN tel que SP puisse respecter :
        #   sp_min <= SP <= sp_max
        #   ratio_min <= SP/SN <= ratio_max
        feas_sn_lo = max(self.sn_min, self.sp_min / self.ratio_max)
        feas_sn_hi = min(self.sn_max, self.sp_max / self.ratio_min)
        if feas_sn_lo > feas_sn_hi:
            raise ValueError(
                "Infeasible constraints: no SN can satisfy SP bounds + ratio bounds. "
                f"Computed feasible SN range is empty: [{feas_sn_lo:.4g}, {feas_sn_hi:.4g}]. "
                "Fix SN/SP bounds or ratio bounds."
            )

        # Normalisation des poids pour avoir wt + wp + wa = 1
        s = float(wt + wp + wa)
        if s <= 0:
            self.wt, self.wp, self.wa = 1.0, 0.0, 0.0
        else:
            self.wt, self.wp, self.wa = float(wt / s), float(wp / s), float(wa / s)

        # Dossier de cache (important quand on lance plusieurs process en parallèle)
        if cache_dir is None:
            rid = os.environ.get("RL_RUN_ID", "").strip()
            if rid:
                cache_dir = Path("runs") / f"stdcell_cache_rl_{rid}_{os.getpid()}"
            else:
                cache_dir = Path("runs") / f"stdcell_cache_rl_{os.getpid()}"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Gym API
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(3,), dtype=np.float32)

        # Baseline (SN=1, SP=1) pour normaliser les métriques
        self.base_tp: float | None = None
        self.base_p: float | None = None
        self.base_area: float | None = None
        self._baseline_done = False

        # On récupère la signature de eval_stdcell_point pour filtrer les kwargs proprement
        self._sig_params = set(inspect.signature(eval_stdcell_point).parameters.keys())

    def _append_points_jsonl(self, rec: dict) -> None:
        """Petit log local pour garder une trace des points évalués."""
        p = self.cache_dir / "points.jsonl"
        try:
            with p.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception:
            # On ne veut pas casser l’entraînement à cause d’un problème de log
            pass

    def _call_eval(self, *, sn: float, sp: float, cache_dir: Path):
        """
        Appelle eval_stdcell_point avec toutes les infos utiles.
        On injecte aussi la baseline si elle existe (sinon on met 1.0).
        """
        base_tp = float(self.base_tp) if self.base_tp is not None else 1.0
        base_p = float(self.base_p) if self.base_p is not None else 1.0
        base_area = float(self.base_area) if self.base_area is not None else 1.0

        kwargs = dict(
            cell=self.cell,
            sn=float(sn),
            sp=float(sp),
            wt=self.wt,
            wp=self.wp,
            wa=self.wa,
            base_tp=base_tp,
            base_p=base_p,
            base_area=base_area,
            corner=self.corner,
            vdd=self.vdd,
            cl_ff=self.cl_ff,
            tr_ps=self.tr_ps,
            tf_ps=self.tf_ps,
            cache_dir=cache_dir,
        )

        # Filtre pour éviter d’envoyer des arguments inconnus si la fonction change
        kwargs = {k: v for k, v in kwargs.items() if k in self._sig_params}
        return eval_stdcell_point(**kwargs)

    def _ensure_baseline(self) -> None:
        """Calcule une fois la baseline (SN=1, SP=1)."""
        if self._baseline_done:
            return

        base = self._call_eval(sn=1.0, sp=1.0, cache_dir=self.cache_dir / "baseline")
        if (base is None) or (not base.ok):
            raise RuntimeError(f"Baseline failed for {self.cell} in {self.cache_dir}. Check ngspice.log.")

        self.base_tp = float(base.tp_max)
        self.base_p = float(base.pstatic)
        self.base_area = float(base.area)
        self._baseline_done = True

    def reset(self, seed=None, options=None):
        """
        Reset standard Gym.
        Ici, l’état ne change pas vraiment car c’est un bandit en 1 étape.
        """
        super().reset(seed=seed)
        self._ensure_baseline()
        obs = np.array([self.wt, self.wp, self.wa], dtype=np.float32)
        return obs, {}

    def _map_action_to_snsp(self, a: np.ndarray) -> tuple[float, float]:
        """
        Convertit action -> (SN, SP) avec projection "hard".

        - a0 fixe SN dans [sn_min, sn_max] en log-space
        - a1 fixe SP dans un intervalle dépendant de SN :
          SP doit respecter sp_min/sp_max et ratio_min/ratio_max
        """
        a0 = float(np.clip(a[0], -1.0, 1.0))
        a1 = float(np.clip(a[1], -1.0, 1.0))

        # On passe de [-1,1] vers [0,1] pour interpoler
        u0 = 0.5 * (a0 + 1.0)
        u1 = 0.5 * (a1 + 1.0)

        # SN en log-space (meilleure exploration multiplicative)
        lsn0, lsn1 = math.log(self.sn_min), math.log(self.sn_max)
        sn = math.exp(lsn0 + u0 * (lsn1 - lsn0))

        # Intervalle autorisé pour SP en fonction de SN
        sp_lo = max(self.sp_min, sn * self.ratio_min)
        sp_hi = min(self.sp_max, sn * self.ratio_max)

        # Si on tombe dans une zone impossible, on projette SN dans la zone faisable
        if sp_lo > sp_hi:
            feas_sn_lo = max(self.sn_min, self.sp_min / self.ratio_max)
            feas_sn_hi = min(self.sn_max, self.sp_max / self.ratio_min)
            sn = float(np.clip(sn, feas_sn_lo, feas_sn_hi))
            sp_lo = max(self.sp_min, sn * self.ratio_min)
            sp_hi = min(self.sp_max, sn * self.ratio_max)

        # SP en log-space dans [sp_lo, sp_hi]
        if sp_hi <= 0:
            sp = self.sp_min
        elif sp_lo <= 0:
            sp_lo = min(self.sp_min, sp_hi)
            sp = sp_lo
        elif sp_lo == sp_hi:
            sp = sp_lo
        else:
            lsp0, lsp1 = math.log(sp_lo), math.log(sp_hi)
            sp = math.exp(lsp0 + u1 * (lsp1 - lsp0))

        return float(sn), float(sp)

    def step(self, action):
        """
        Une étape = une seule évaluation.
        terminated=True à chaque fois, car c’est un bandit 1-step.
        """
        sn, sp = self._map_action_to_snsp(np.asarray(action, dtype=np.float32))

        ratio = sp / max(sn, 1e-12)
        obs = np.array([self.wt, self.wp, self.wa], dtype=np.float32)

        # Sécurité : normalement, _map_action_to_snsp respecte déjà le ratio
        if (ratio < self.ratio_min) or (ratio > self.ratio_max):
            info = {"ok": False, "reason": "ratio_out_of_range", "sn": sn, "sp": sp, "ratio": ratio}
            self._append_points_jsonl({"t": time.time(), **info, "cell": self.cell, "corner": self.corner})
            return obs, self.fail_reward, True, False, info

        # Appel simulation + extraction métriques
        r = self._call_eval(sn=sn, sp=sp, cache_dir=self.cache_dir / "points")

        # Gestion des échecs de sim ou score invalide
        if (r is None) or (not r.ok) or (not np.isfinite(float(r.score))):
            info = {"ok": False, "reason": "eval_failed", "sn": sn, "sp": sp, "ratio": ratio}
            self._append_points_jsonl({"t": time.time(), **info, "cell": self.cell, "corner": self.corner})
            return obs, self.fail_reward, True, False, info

        # Reward = -score car on veut minimiser le score
        reward = -float(r.score)

        # Infos utiles pour debug et analyse
        info = {
            "ok": True,
            "cell": self.cell,
            "corner": self.corner,
            "sn": float(r.sn),
            "sp": float(r.sp),
            "ratio": float(r.sp / max(r.sn, 1e-12)),
            "tp_max": float(r.tp_max),
            "pstatic": float(r.pstatic),
            "area": float(r.area),
            "score": float(r.score),
            "log_path": str(r.log_path),
            "wave_path": str(r.wave_path),
            "wt": float(self.wt),
            "wp": float(self.wp),
            "wa": float(self.wa),
        }
        self._append_points_jsonl({"t": time.time(), **info})

        return obs, reward, True, False, info
