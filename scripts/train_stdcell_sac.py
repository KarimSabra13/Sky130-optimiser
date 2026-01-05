import json
import os
import time
import subprocess
from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.env_util import make_vec_env

from skyopt.rl_stdcell_env import StdCellSnSpEnv


# ============================================================
# But de ce script
# ============================================================
# Entraîner un agent SAC pour trouver les meilleurs paramètres (SN, SP)
# d’une cellule standard (SKY130) selon un score (timing/power/area).
#
# - Les réglages se font via des variables d’environnement (CELL, WT, WP, etc.)
# - On peut lancer plusieurs environnements en parallèle (SubprocVecEnv)
# - On affiche régulièrement le meilleur score trouvé
# - On sauvegarde le modèle et le meilleur point en JSON
# ============================================================


def fenv():
    """Construit un environnement StdCellSnSpEnv à partir des variables d’environnement."""
    cell = os.environ.get("CELL", "sky130_fd_sc_hd__and3_1")
    corner = os.environ.get("CORNER", "tt")

    wt = float(os.environ.get("WT", "1.0"))
    wp = float(os.environ.get("WP", "0.5"))
    wa = float(os.environ.get("WA", "0.2"))

    vdd = float(os.environ.get("VDD", "1.8"))
    cl_ff = float(os.environ.get("CL_FF", "50.0"))
    tr_ps = float(os.environ.get("TR_PS", "50.0"))
    tf_ps = float(os.environ.get("TF_PS", "50.0"))

    sn_min = float(os.environ.get("SN_MIN", "0.5"))
    sn_max = float(os.environ.get("SN_MAX", "4.0"))
    sp_min = float(os.environ.get("SP_MIN", "0.5"))
    sp_max = float(os.environ.get("SP_MAX", "4.0"))

    ratio_min = float(os.environ.get("RATIO_MIN", "1.2"))
    ratio_max = float(os.environ.get("RATIO_MAX", "3.0"))

    return StdCellSnSpEnv(
        cell=cell,
        corner=corner,
        wt=wt, wp=wp, wa=wa,
        vdd=vdd, cl_ff=cl_ff, tr_ps=tr_ps, tf_ps=tf_ps,
        sn_min=sn_min, sn_max=sn_max, sp_min=sp_min, sp_max=sp_max,
        ratio_min=ratio_min, ratio_max=ratio_max,
    )


def _json_default(o):
    """Aide pour json.dumps : convertit proprement numpy et objets non sérialisables."""
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


class LiveBestCallback(BaseCallback):
    """
    Callback appelé pendant l’entraînement.
    Il suit le meilleur score vu jusqu’ici et affiche un statut régulièrement.
    Il peut aussi écrire un fichier de progression en JSONL.
    """
    def __init__(self, print_every: int = 10, progress_path: Path | None = None):
        super().__init__()
        self.print_every = int(print_every)
        self.best_score = None
        self.best_info = None
        self.progress_path = progress_path

    def _append_progress(self, rec: dict) -> None:
        """Ajoute une ligne JSONL dans un fichier (si activé)."""
        if not self.progress_path:
            return
        try:
            self.progress_path.parent.mkdir(exist_ok=True)
            with self.progress_path.open("a") as f:
                f.write(json.dumps(rec, default=_json_default) + "\n")
        except Exception:
            # On ne casse pas l’entraînement si l’écriture échoue
            pass

    def _on_step(self) -> bool:
        """
        Appelé à chaque step SB3.
        On regarde infos[] (renvoyé par env.step) pour trouver le meilleur score.
        """
        infos = self.locals.get("infos", [])
        if not infos:
            return True

        ok_infos = [i for i in infos if i and i.get("ok")]
        batch_best = None

        # Meilleur du batch courant + mise à jour du meilleur global
        if ok_infos:
            batch_best = min(ok_infos, key=lambda x: float(x["score"]))
            sc = float(batch_best["score"])
            if (self.best_score is None) or (sc < self.best_score):
                self.best_score = sc
                self.best_info = dict(batch_best)

        # Affichage périodique
        if self.n_calls % self.print_every == 0:
            ok = len(ok_infos)
            n = len(infos)

            self._append_progress({
                "t": time.time(),
                "step": int(self.n_calls),
                "ok": int(ok),
                "n": int(n),
                "best_global_score": float(self.best_score) if self.best_score is not None else None,
                "batch_best_score": float(batch_best["score"]) if batch_best is not None else None,
            })

            if self.best_score is None:
                print(f"[{self.n_calls:06d}] ok={ok}/{n} best_global=NA", flush=True)
            else:
                if batch_best is not None:
                    print(
                        f"[{self.n_calls:06d}] ok={ok}/{n} "
                        f"batch_best: sn={float(batch_best['sn']):.3f} sp={float(batch_best['sp']):.3f} "
                        f"score={float(batch_best['score']):.6f} | "
                        f"global_best_score={self.best_score:.6f}",
                        flush=True,
                    )
                else:
                    print(
                        f"[{self.n_calls:06d}] ok={ok}/{n} "
                        f"batch_best=NA | global_best_score={self.best_score:.6f}",
                        flush=True,
                    )

        return True


def _ensure_tb(cell: str) -> None:
    """
    Vérifie que le testbench tb.cir existe pour la cellule.
    Si non, lance le script de préparation qui génère build/stdcell_auto/<cell>/tb.cir
    """
    tb = Path("build/stdcell_auto") / cell / "tb.cir"
    if tb.exists():
        return

    env = os.environ.copy()
    env["CELL"] = cell
    subprocess.run(["bash", "-lc", "scripts/run.sh scripts/prepare_comb_cell.py"], env=env, check=True)


def main():
    """Point d’entrée : configure, entraîne, sauvegarde."""
    cell = os.environ.get("CELL", "sky130_fd_sc_hd__and3_1")
    n_envs = int(os.environ.get("N_ENVS", "12"))
    steps = int(os.environ.get("RL_STEPS", "2000"))
    print_every = int(os.environ.get("PRINT_EVERY", "10"))

    lr = float(os.environ.get("LR", "3e-4"))
    batch_size = int(os.environ.get("BATCH_SIZE", "256"))
    buffer_size = int(os.environ.get("BUFFER_SIZE", "100000"))

    tag = os.environ.get("MODEL_TAG", "").strip() or cell
    resume = os.environ.get("RESUME_MODEL", "0").strip() == "1"
    load_model = os.environ.get("LOAD_MODEL", "").strip()

    # Dossiers de sortie
    Path("models").mkdir(exist_ok=True)
    Path("out").mkdir(exist_ok=True)

    model_base = Path("models") / f"{tag}__sac"
    best_out = Path("out") / f"{tag}__best.json"
    progress_out = Path("out") / f"{tag}__progress.jsonl"

    # Important : générer le TB avant de forker des process (SubprocVecEnv)
    _ensure_tb(cell)

    # Environnements en parallèle si n_envs > 1
    vec_cls = SubprocVecEnv if n_envs > 1 else None
    env = make_vec_env(lambda: fenv(), n_envs=n_envs, vec_env_cls=vec_cls)

    print(
        f"VecEnv={vec_cls.__name__ if vec_cls else 'DummyVecEnv'} "
        f"n_envs={n_envs} cell={cell} tag={tag} resume={resume}",
        flush=True
    )

    # Option : reprendre un modèle existant
    model = None
    if resume:
        if load_model and Path(load_model + ".zip").exists():
            model = SAC.load(load_model, env=env)
            print(f"Loaded model: {load_model}.zip", flush=True)
        elif model_base.with_suffix(".zip").exists():
            model = SAC.load(str(model_base), env=env)
            print(f"Loaded model: {model_base}.zip", flush=True)

    # Sinon, création d’un nouveau modèle SAC
    if model is None:
        model = SAC(
            "MlpPolicy",
            env,
            verbose=0,
            learning_rate=lr,
            buffer_size=buffer_size,
            batch_size=batch_size,
            gamma=0.0,          # bandit 1-step : pas de futur à prendre en compte
            train_freq=1,
            gradient_steps=8,
            ent_coef="auto",
        )

    # Callback pour suivre le meilleur point
    cb = LiveBestCallback(print_every=print_every, progress_path=progress_out)

    # Entraînement
    t0 = time.time()
    model.learn(total_timesteps=steps, callback=cb)
    dt = time.time() - t0

    # Sauvegarde modèle
    model.save(str(model_base))
    print(f"Saved: {model_base.with_suffix('.zip')} (elapsed {dt:.1f}s)", flush=True)

    # Sauvegarde du meilleur point trouvé
    if cb.best_info:
        keep = [
            "ok", "cell", "sn", "sp",
            "tp_max", "pstatic", "area", "score",
            "log_path", "wave_path", "wt", "wp", "wa",
        ]
        safe = {k: cb.best_info.get(k) for k in keep if k in cb.best_info}
        best_out.write_text(json.dumps(safe, indent=2, default=_json_default))
        print(f"Wrote: {best_out}", flush=True)


if __name__ == "__main__":
    main()
