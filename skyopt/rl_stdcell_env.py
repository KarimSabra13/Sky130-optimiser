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
    1-step contextual bandit:
      obs = [wt, wp, wa] (fixed for the run)
      action = [-1,1]^2 -> (SN, SP) in log-space, with HARD ratio projection
      reward = -score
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

        self.cell = str(cell)
        self.corner = str(corner)

        self.vdd = float(vdd)
        self.cl_ff = float(cl_ff)
        self.tr_ps = float(tr_ps)
        self.tf_ps = float(tf_ps)

        self.sn_min, self.sn_max = float(sn_min), float(sn_max)
        self.sp_min, self.sp_max = float(sp_min), float(sp_max)

        self.ratio_min = float(ratio_min)
        self.ratio_max = float(ratio_max)
        self.fail_reward = float(fail_reward)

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

        # Feasibility check: need some (sn, sp) that respects both SP bounds and ratio bounds
        feas_sn_lo = max(self.sn_min, self.sp_min / self.ratio_max)
        feas_sn_hi = min(self.sn_max, self.sp_max / self.ratio_min)
        if feas_sn_lo > feas_sn_hi:
            raise ValueError(
                "Infeasible constraints: no SN can satisfy SP bounds + ratio bounds. "
                f"Computed feasible SN range is empty: [{feas_sn_lo:.4g}, {feas_sn_hi:.4g}]. "
                "Fix SN/SP bounds or ratio bounds."
            )

        # Normalize weights
        s = float(wt + wp + wa)
        if s <= 0:
            self.wt, self.wp, self.wa = 1.0, 0.0, 0.0
        else:
            self.wt, self.wp, self.wa = float(wt / s), float(wp / s), float(wa / s)

        # Cache dir, unique per process (SubprocVecEnv)
        if cache_dir is None:
            rid = os.environ.get("RL_RUN_ID", "").strip()
            if rid:
                cache_dir = Path("runs") / f"stdcell_cache_rl_{rid}_{os.getpid()}"
            else:
                cache_dir = Path("runs") / f"stdcell_cache_rl_{os.getpid()}"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(3,), dtype=np.float32)

        self.base_tp: float | None = None
        self.base_p: float | None = None
        self.base_area: float | None = None
        self._baseline_done = False

        self._sig_params = set(inspect.signature(eval_stdcell_point).parameters.keys())

    def _append_points_jsonl(self, rec: dict) -> None:
        p = self.cache_dir / "points.jsonl"
        try:
            with p.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception:
            pass

    def _call_eval(self, *, sn: float, sp: float, cache_dir: Path):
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
        kwargs = {k: v for k, v in kwargs.items() if k in self._sig_params}
        return eval_stdcell_point(**kwargs)

    def _ensure_baseline(self) -> None:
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
        super().reset(seed=seed)
        self._ensure_baseline()
        obs = np.array([self.wt, self.wp, self.wa], dtype=np.float32)
        return obs, {}

    def _map_action_to_snsp(self, a: np.ndarray) -> tuple[float, float]:
        """
        HARD projection:
          a0 -> SN in [sn_min, sn_max] log-space
          a1 -> SP in [max(sp_min, SN*ratio_min), min(sp_max, SN*ratio_max)] log-space
        """
        a0 = float(np.clip(a[0], -1.0, 1.0))
        a1 = float(np.clip(a[1], -1.0, 1.0))
        u0 = 0.5 * (a0 + 1.0)
        u1 = 0.5 * (a1 + 1.0)

        # Map SN in log-space
        lsn0, lsn1 = math.log(self.sn_min), math.log(self.sn_max)
        sn = math.exp(lsn0 + u0 * (lsn1 - lsn0))

        # Compute feasible SP interval given SN
        sp_lo = max(self.sp_min, sn * self.ratio_min)
        sp_hi = min(self.sp_max, sn * self.ratio_max)

        # If infeasible for this SN, project SN into feasible SN range
        if sp_lo > sp_hi:
            feas_sn_lo = max(self.sn_min, self.sp_min / self.ratio_max)
            feas_sn_hi = min(self.sn_max, self.sp_max / self.ratio_min)
            sn = float(np.clip(sn, feas_sn_lo, feas_sn_hi))
            sp_lo = max(self.sp_min, sn * self.ratio_min)
            sp_hi = min(self.sp_max, sn * self.ratio_max)

        # Map SP inside [sp_lo, sp_hi] in log-space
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
        sn, sp = self._map_action_to_snsp(np.asarray(action, dtype=np.float32))

        ratio = sp / max(sn, 1e-12)
        obs = np.array([self.wt, self.wp, self.wa], dtype=np.float32)

        # This should never trigger now, keep it as a safety net
        if (ratio < self.ratio_min) or (ratio > self.ratio_max):
            info = {"ok": False, "reason": "ratio_out_of_range", "sn": sn, "sp": sp, "ratio": ratio}
            self._append_points_jsonl({"t": time.time(), **info, "cell": self.cell, "corner": self.corner})
            return obs, self.fail_reward, True, False, info

        r = self._call_eval(sn=sn, sp=sp, cache_dir=self.cache_dir / "points")

        if (r is None) or (not r.ok) or (not np.isfinite(float(r.score))):
            info = {"ok": False, "reason": "eval_failed", "sn": sn, "sp": sp, "ratio": ratio}
            self._append_points_jsonl({"t": time.time(), **info, "cell": self.cell, "corner": self.corner})
            return obs, self.fail_reward, True, False, info

        reward = -float(r.score)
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
