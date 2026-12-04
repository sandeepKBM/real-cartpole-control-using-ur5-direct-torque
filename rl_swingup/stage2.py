"""Stage 2: PPO initialised from the stage-1 policy, with a decaying KL penalty toward it.

IMPLEMENTED AND SMOKE-TESTED ONLY (clean sim, a few thousand steps). Real stage-2 training starts
after ``simulation/real_arm_noise.py`` is merged; the noise spec goes in ``--noise-spec`` and the
curriculum steps it off -> realistic -> worst by training progress (``NoiseCurriculum``).

Design
------
* Algorithm: stable-baselines3 ``PPO`` (sb3_contrib is not installed), actor architecture identical
  to the stage-1 MLP, so the stage-1 checkpoint is loaded verbatim (``policy.load_into_sb3``) with a
  small initial exploration std. The critic is fresh, so for the first ``vf_warmup_iters`` PPO
  iterations the actor is frozen and only the critic trains (otherwise a random critic's advantages
  would wreck a good policy in the first updates).
* KL penalty toward stage 1 (``KLPPO``): after each PPO update, ``aux_epochs`` passes over the same
  rollout observations minimise ``coef * KL(pi_ref || pi)`` (closed form, diagonal Gaussians, pi_ref
  = stage-1 mean with a fixed std) with ``coef = kl_coef0 * progress_remaining`` (linear decay to 0).
  Implemented as an alternating step rather than inside the PPO loss so SB3's own training loop is
  not copied; the effect is the same trust-region-to-the-expert pull and it is logged
  (``train/kl_ref``, ``train/kl_coef``).
* Reward: see ``env.py`` (success dominates; potential-based energy shaping; arrival |s|; guard
  proximity; action-rate; large guard-trip penalty; NO alive bonus -- the old gain-scheduling RL
  collapsed to "never move" with one). ``--gamma`` is passed to BOTH PPO and the reward's shaping.
* Curriculum hook: ``NoiseCurriculum`` calls ``env.set_noise`` on every worker at progress
  thresholds. Levels: off -> realistic -> worst (``noise_hook.NOISE_LEVELS``).
* Checkpointing: ``ckpt_<steps>.zip`` every ``--ckpt-every`` steps + ``latest.zip``; ``--resume``
  continues from a zip (``reset_num_timesteps=False``).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from rl_swingup import worlds as W
from rl_swingup.noise_hook import NOISE_LEVELS


# Curriculum stages: (label, real-arm noise level, extra overrides). "mid" = worst with the per-episode
# stale fraction drawn U(0, 0.10) (``stale_p_range``, resolved by the env) and delay U{3,4} (worst's own
# range, stated explicitly; the real-noise delay never exceeds 4).
CURRICULUM_STAGES = (("off", "off", {}), ("realistic", "realistic", {}),
                     ("mid", "worst", {"stale_p_range": [0.0, 0.10], "delay_range": [3, 4]}),
                     ("worst", "worst", {}))


def env_kwargs(a) -> dict:
    return {"params": a.params, "decimation": a.decimation, "history_k": a.history_k, "hold_s": a.hold_s,
            "duration_s": a.duration_s, "online_rate_guard": True, "online_tip_guard": True,
            "action_scale": a.action_scale if a.action_scale in (None, "kick_peak") else float(a.action_scale),
            "cfg_dir": str(a.cfg_dir), "noise_delay_rule": "override", "sample_ff": a.sample_ff, "reward": {"gamma": a.gamma, "guard": a.guard_penalty},
            "init_noise": json.loads(a.init_noise) if a.init_noise else None}


def _make_env_fn(kw: dict, rank: int, seed: int, noise_spec):
    def _f():
        import os
        os.environ.setdefault("MUJOCO_GL", "egl")
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(k, "1")
        import torch
        torch.set_num_threads(1)
        from rl_swingup.env import Goal1SwingupEnv, RewardConfig
        k2 = dict(kw)
        k2["reward"] = RewardConfig(**k2["reward"])
        k2["noise"] = noise_spec
        env = Goal1SwingupEnv(**k2)
        env.reset(seed=seed + rank)   # seeds this env's np_random stream (later resets draw from it)
        return env
    return _f


def make_vec_env(a, n_envs: int, noise_spec=None, dummy: bool = False):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    kw = env_kwargs(a)
    fns = [_make_env_fn(kw, i, W.TRAIN_SEED_BASE + 1000 * a.seed, noise_spec) for i in range(n_envs)]
    if dummy or n_envs == 1:
        return DummyVecEnv(fns)
    return SubprocVecEnv(fns, start_method="spawn")


def build_kl_ppo():
    """Defined lazily so importing this module does not import torch / sb3."""
    import torch as th
    from stable_baselines3 import PPO

    class KLPPO(PPO):
        def __init__(self, *args, ref_ckpt=None, kl_coef0=0.5, aux_epochs=2, vf_warmup_iters=3,
                     ref_log_std=-2.3, **kw):
            self.ref_ckpt = None if ref_ckpt is None else str(ref_ckpt)
            self.kl_coef0 = float(kl_coef0)
            self.aux_epochs = int(aux_epochs)
            self.vf_warmup_iters = int(vf_warmup_iters)
            self.ref_log_std = float(ref_log_std)
            self._ref_net = None
            self._iters = 0
            super().__init__(*args, **kw)

        def _ref(self):
            if self._ref_net is None:
                from rl_swingup.policy import load_policy
                self._ref_net, _ = load_policy(self.ref_ckpt)
                for p in self._ref_net.parameters():
                    p.requires_grad_(False)
            return self._ref_net

        def _set_actor_grad(self, flag: bool) -> None:
            pol = self.policy
            for p in list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters()):
                p.requires_grad_(flag)
            pol.log_std.requires_grad_(flag)

        def train(self) -> None:
            warm = self._iters < self.vf_warmup_iters
            if warm:
                self._set_actor_grad(False)
            super().train()
            if warm:
                self._set_actor_grad(True)
            self._iters += 1
            if self.ref_ckpt is None or warm:
                return
            coef = self.kl_coef0 * float(self._current_progress_remaining)
            obs_all = th.as_tensor(self.rollout_buffer.observations.reshape(-1, self.rollout_buffer.obs_shape[0]),
                                   dtype=th.float32)
            ref = self._ref()
            with th.no_grad():
                mu_ref = ref(obs_all)
            sig_ref = float(np.exp(self.ref_log_std))
            kls = []
            for _ in range(self.aux_epochs):
                perm = th.randperm(len(obs_all))
                for i in range(0, len(obs_all), self.batch_size):
                    idx = perm[i:i + self.batch_size]
                    dist = self.policy.get_distribution(obs_all[idx])
                    mu = dist.distribution.mean
                    sig = dist.distribution.stddev
                    kl = (th.log(sig / sig_ref) + (sig_ref ** 2 + (mu_ref[idx] - mu) ** 2) / (2 * sig ** 2)
                          - 0.5).mean()
                    self.policy.optimizer.zero_grad()
                    (coef * kl).backward()
                    th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                    self.policy.optimizer.step()
                    kls.append(float(kl))
            self.logger.record("train/kl_ref", float(np.mean(kls)))
            self.logger.record("train/kl_coef", coef)

    return KLPPO


def build_callbacks(a, out: Path, venv):
    from stable_baselines3.common.callbacks import BaseCallback

    class NoiseCurriculum(BaseCallback):
        """off -> realistic -> worst at the fractions of ``total_timesteps`` in ``stages``."""

        def __init__(self, noise_spec, total, stages=(0.0, 0.10, 0.45, 0.75)):
            super().__init__()
            self.spec, self.stages, self.level, self.total = noise_spec, stages, None, float(total)

        def _level_for(self, frac):
            lv = CURRICULUM_STAGES[0][0]
            for (name, _, _), f in zip(CURRICULUM_STAGES, self.stages):
                if frac >= f:
                    lv = name
            return lv

        def _on_step(self) -> bool:
            if self.spec is None:
                return True
            lv = self._level_for(self.num_timesteps / self.total)
            if lv != self.level:
                self.level = lv
                _, level, extra = next(c for c in CURRICULUM_STAGES if c[0] == lv)
                ov = {**dict(self.spec.get("overrides") or {}), **extra}
                self.training_env.env_method("set_noise", {**self.spec, "level": level, "overrides": ov})
                self.logger.record("curriculum/noise_level", [c[0] for c in CURRICULUM_STAGES].index(lv))
            return True

    class Ckpt(BaseCallback):
        def __init__(self, every, out):
            super().__init__()
            self.every, self.out, self.last = int(every), out, 0

        def _on_step(self) -> bool:
            if self.num_timesteps - self.last >= self.every:
                self.last = self.num_timesteps
                self.model.save(self.out / f"ckpt_{self.num_timesteps}.zip")
                self.model.save(self.out / "latest.zip")
            return True

    class EpLog(BaseCallback):
        def __init__(self, path):
            super().__init__()
            self.path = path

        def _on_step(self) -> bool:
            for info, done in zip(self.locals["infos"], self.locals["dones"]):
                if done and "outcome" in info:
                    with Path(self.path).open("a") as fh:
                        fh.write(json.dumps({"steps": self.num_timesteps, "outcome": info["outcome"],
                                             "t_end_s": info.get("t_end_s"), "seed": info.get("seed"),
                                             "level": (info.get("noise") or {}).get("level", "off"),
                                             "stale_frac": (info.get("noise") or {}).get("stale_fraction"),
                                             "abs_s": None if not info.get("switch") else abs(info["switch"]["unstable_mode_s"]),
                                             "act_rate_rms": info.get("action_rate_rms"),
                                             "act_abs": info.get("action_abs_mean"),
                                             "guard": (info.get("guard") or {}).get("reason", "")[:60]}) + "\n")
            return True

    class WallStop(BaseCallback):
        def __init__(self, max_wall_s):
            super().__init__()
            self.max, self.t0 = max_wall_s, time.time()

        def _on_step(self) -> bool:
            return not (self.max and time.time() - self.t0 > self.max)

    noise_spec = json.loads(a.noise_spec) if a.noise_spec else None
    return [NoiseCurriculum(noise_spec, a.total_steps, tuple(a.curriculum)), WallStop(a.max_wall_s), Ckpt(a.ckpt_every, out), EpLog(out / "episodes.jsonl")]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage1", required=True, help="stage-1 policy.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--total-steps", type=int, default=3000)
    ap.add_argument("--n-envs", type=int, default=2)
    ap.add_argument("--n-steps", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--kl-coef0", type=float, default=0.5)
    ap.add_argument("--sample-ff", default="random", choices=["random", "off"])
    ap.add_argument("--log-std-init", type=float, default=-2.3,
                    help="initial policy log-std; the KL reference std is set to the same value")
    ap.add_argument("--guard-penalty", type=float, default=50.0, help="RewardConfig.guard (trip penalty)")
    ap.add_argument("--vf-warmup-iters", type=int, default=3)
    ap.add_argument("--noise-spec", default=None, help="JSON real-arm noise spec; curriculum steps its level")
    ap.add_argument("--curriculum", type=float, nargs=4, default=[0.0, 0.10, 0.45, 0.75],
                    help="progress fractions at which noise level becomes off/realistic/mid/worst")
    ap.add_argument("--max-wall-s", type=float, default=0.0, help="stop (and save) after this wall time")
    ap.add_argument("--hold-s", type=float, default=10.0)
    ap.add_argument("--duration-s", type=float, default=30.0)
    ap.add_argument("--init-noise", default=None, help='JSON {"phi_sw_rad": std, "thetadot": std}')
    ap.add_argument("--params", default=None)
    ap.add_argument("--decimation", type=int, default=None, help="default: from the stage-1 checkpoint")
    ap.add_argument("--history-k", type=int, default=None)
    ap.add_argument("--action-scale", default="__ckpt__")
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cfg-dir", default=str(W.default_cfg_dir()))
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(1)
    from rl_swingup.policy import load_into_sb3, load_policy
    _, ck = load_policy(a.stage1)
    meta = ck["meta"]
    a.decimation = a.decimation or int(meta.get("decimation", 5))
    a.history_k = a.history_k or int(meta.get("history_k", 8))
    if a.action_scale == "__ckpt__":
        a.action_scale = meta.get("action_scale")
    if a.params is None:
        a.params = meta.get("params")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "stage2_config.json").write_text(json.dumps(vars(a), indent=1, default=str))
    KLPPO = build_kl_ppo()
    noise_spec = json.loads(a.noise_spec) if a.noise_spec else None
    start_spec = None if noise_spec is None else {**noise_spec, "level": "off"}
    venv = make_vec_env(a, a.n_envs, start_spec)
    from stable_baselines3.common.logger import configure
    if a.resume:
        model = KLPPO.load(a.resume, env=venv, device="cpu", ref_ckpt=a.stage1)
        model.ref_ckpt = str(a.stage1)
    else:
        model = KLPPO(
            "MlpPolicy", venv, ref_ckpt=a.stage1, kl_coef0=a.kl_coef0, ref_log_std=a.log_std_init, vf_warmup_iters=a.vf_warmup_iters,
            n_steps=a.n_steps, batch_size=a.batch_size, learning_rate=a.lr, gamma=a.gamma, device="cpu",
            seed=a.seed, verbose=0, ent_coef=0.0,
            policy_kwargs=dict(net_arch=dict(pi=list(ck["hidden"]), vf=[128, 128]),
                               activation_fn=torch.nn.Tanh, ortho_init=False))
        load_into_sb3(model, a.stage1, log_std_init=a.log_std_init)
    model.set_logger(configure(str(out / "sb3"), ["stdout", "csv"]))
    t0 = time.time()
    model.learn(a.total_steps, callback=build_callbacks(a, out, venv), reset_num_timesteps=not a.resume,
                progress_bar=False)
    model.save(out / "final.zip")
    steps_s = a.total_steps / (time.time() - t0)
    (out / "result.json").write_text(json.dumps({"total_steps": a.total_steps, "wall_s": time.time() - t0,
                                                 "env_steps_per_s": steps_s}))
    print(f"stage2 done: {a.total_steps} steps, {steps_s:.1f} env steps/s -> {out / 'final.zip'}", flush=True)
    venv.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
