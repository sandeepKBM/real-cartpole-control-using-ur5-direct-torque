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
from rl_swingup.disturbances import disturbance_for_stage, resolve_spec as resolve_disturbance
from rl_swingup.noise_hook import NOISE_LEVELS


# Curriculum stages: (label, real-arm noise level, extra overrides). "mid" = worst with the per-episode
# stale fraction drawn U(0, 0.10) (``stale_p_range``, resolved by the env) and delay U{3,4} (worst's own
# range, stated explicitly; the real-noise delay never exceeds 4).
CURRICULUM_STAGES = (("off", "off", {}), ("realistic", "realistic", {}),
                     ("mid", "worst", {"stale_p_range": [0.0, 0.10], "delay_range": [3, 4]}),
                     ("worst", "worst", {}))


def stage_noise(name: str, delay_max=None) -> tuple[str, dict]:
    """(real-arm noise level, extra overrides) of curriculum stage ``name``. ``delay_max`` widens the mid / worst
    actuation-delay draw to U{3, delay_max} -- a stress range beyond the measured 3-4 steps (None: unchanged)."""
    _, level, extra = next(c for c in CURRICULUM_STAGES if c[0] == name)
    extra = dict(extra)
    if delay_max is not None and name in ("mid", "worst"):
        extra["delay_range"] = [3, int(delay_max)]
    return level, extra


FF_CHOICES = {"world": None, "off": False, "on": True}   # --ff: the env's force_ff
DEFAULT_DISTURB_STAGES = ("mid", "worst")


def add_ff_disturb_args(ap) -> None:
    """``--ff`` / ``--disturb`` / ``--disturb-stages`` (shared by stage2, demos.add_env_args, evaluate)."""
    ap.add_argument("--ff", default="world", choices=list(FF_CHOICES),
                    help="friction-feedforward inner config: world = the world's own draw (default), off / on = force it "
                         "(the real arm runs only the UR firmware friction_comp, i.e. off)")
    ap.add_argument("--disturb", default="off",
                    help="unmeasured disturbances (rl_swingup/disturbances.py, ASSUMED parameters): off (default) | default | "
                         "a JSON spec / path to one")
    ap.add_argument("--disturb-stages", nargs="+", default=list(DEFAULT_DISTURB_STAGES),
                    choices=[c[0] for c in CURRICULUM_STAGES],
                    help="curriculum stages in which --disturb is active (trainers; default: mid worst)")


def force_ff_from(a):
    return FF_CHOICES[getattr(a, "ff", "world")]


def disturbance_from(a):
    """The resolved ``--disturb`` spec (None = off), independent of any stage."""
    return resolve_disturbance(getattr(a, "disturb", "off"))


def disturb_stages_from(a) -> tuple:
    return tuple(getattr(a, "disturb_stages", None) or DEFAULT_DISTURB_STAGES)


def env_kwargs(a) -> dict:
    # trainers: the env starts in the first curriculum stage ("off"); the NoiseCurriculum then switches
    # disturbances on / off per stage (``--disturb-stages``)
    return {"force_ff": force_ff_from(a),
            "disturbance": disturbance_for_stage(disturbance_from(a), CURRICULUM_STAGES[0][0], disturb_stages_from(a)),
            "params": a.params, "decimation": a.decimation, "history_k": a.history_k, "hold_s": a.hold_s,
            "duration_s": a.duration_s, "online_rate_guard": True, "online_tip_guard": True,
            "action_scale": a.action_scale if a.action_scale in (None, "kick_peak") else float(a.action_scale),
            "cfg_dir": str(a.cfg_dir), "noise_delay_rule": "override", "sample_ff": a.sample_ff,
            "reward": {"gamma": a.gamma, "guard": a.guard_penalty,
                       **({"terminal_shaping": True} if getattr(a, "terminal_shaping", False) else {})},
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


def wrap_norm_reward(venv, gamma: float, enabled: bool):
    """SB3 ``VecNormalize(norm_obs=False, norm_reward=True)``: rewards are divided by the running std of the
    discounted return (observations are NOT touched, so the saved policy needs no normalisation stats at
    evaluation). Disabled -> the venv is returned unchanged."""
    if not enabled:
        return venv
    from stable_baselines3.common.vec_env import VecNormalize
    return VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=float(gamma), clip_reward=10.0)


def make_vec_env(a, n_envs: int, noise_spec=None, dummy: bool = False):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    kw = env_kwargs(a)
    fns = [_make_env_fn(kw, i, W.TRAIN_SEED_BASE + 1000 * a.seed, noise_spec) for i in range(n_envs)]
    if dummy or n_envs == 1:
        return DummyVecEnv(fns)
    return SubprocVecEnv(fns, start_method="spawn")


def load_or_build_probe(a, out: Path, n_worlds: int = 6, max_obs: int = 2000):
    """Fixed probe observations: stage-1 policy rollouts (realistic noise, training-range seeds) -- the same set for
    every arm that is given the same ``--probe-obs`` file; built once and saved when absent."""
    path = Path(a.probe_obs) if a.probe_obs else out / "probe_obs.npz"
    if path.exists():
        return np.load(path)["obs"].astype(np.float32)
    from rl_swingup.env import Goal1SwingupEnv
    from rl_swingup.policy import NumpyPolicy
    s1 = NumpyPolicy.from_checkpoint(a.stage1)
    kw = env_kwargs(a)
    kw["reward"] = __import__("rl_swingup.env", fromlist=["RewardConfig"]).RewardConfig(**kw["reward"])
    kw["noise"] = {"model": None, "level": "realistic", "seed": 777, "overrides": {}}
    kw["hold_s"] = 0.0
    env = Goal1SwingupEnv(**kw)
    O = []
    try:
        for k in range(n_worlds):
            obs, info = env.reset(seed=900000 + k)
            for _ in range(600):
                O.append(obs)
                obs, _, term, trunc, info = env.step(np.array([s1.act(obs)], np.float32))
                if term or trunc:
                    break
    finally:
        env.close()
    O = np.asarray(O, np.float32)[:max_obs]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, obs=O)
    return O


def build_kl_ppo():
    """Defined lazily so importing this module does not import torch / sb3."""
    import torch as th
    from stable_baselines3 import PPO

    class KLPPO(PPO):
        def __init__(self, *args, ref_ckpt=None, kl_coef0=0.5, aux_epochs=2, vf_warmup_iters=3,
                     ref_log_std=-2.3, critic_warmup_steps=0, aux_kl="shared", aux_lr=1e-3, probe_obs=None, **kw):
            if aux_kl not in ("shared", "separate", "off"):
                raise ValueError("aux_kl must be shared|separate|off")
            self.critic_warmup_steps = int(critic_warmup_steps)   # >0 replaces the iteration-count warm-up
            self.aux_kl = aux_kl
            self.aux_lr = float(aux_lr)
            self._aux_opt = None
            self.probe_obs = None if probe_obs is None else th.as_tensor(np.asarray(probe_obs), dtype=th.float32)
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

        def _actor_params(self):
            pol = self.policy
            return (list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
                    + [pol.log_std])

        def _kl_to_ref(self, obs, mu_ref):
            dist = self.policy.get_distribution(obs)
            mu, sig = dist.distribution.mean, dist.distribution.stddev
            sig_ref = float(np.exp(self.ref_log_std))
            return (th.log(sig / sig_ref) + (sig_ref ** 2 + (mu_ref - mu) ** 2) / (2 * sig ** 2) - 0.5).mean()

        def probe_act_rms(self):
            """RMS of (policy mean action - stage-1 mean action) on the fixed probe observations."""
            po = getattr(self, "probe_obs", None)
            if po is None:
                return None
            with th.no_grad():
                mu = self.policy.get_distribution(po).distribution.mean
                return float(th.sqrt(((mu - self._ref()(po)) ** 2).mean()))

        def train(self) -> None:
            if self.critic_warmup_steps > 0:   # actor + log_std frozen (critic only) until N env steps
                warm = self.num_timesteps < self.critic_warmup_steps
            else:
                warm = self._iters < self.vf_warmup_iters
            if warm:
                self._set_actor_grad(False)
            super().train()
            if warm:
                self._set_actor_grad(True)
            self._iters += 1
            rms = self.probe_act_rms()
            if rms is not None:
                self.logger.record("train/act_rms_vs_ref", rms)
            if self.ref_ckpt is None or warm:
                return
            # coefficient clamped at >= 0 in every mode (progress_remaining goes negative past total_timesteps)
            coef = max(self.kl_coef0 * float(self._current_progress_remaining), 0.0)
            obs_all = th.as_tensor(self.rollout_buffer.observations.reshape(-1, self.rollout_buffer.obs_shape[0]),
                                   dtype=th.float32)
            ref = self._ref()
            with th.no_grad():
                mu_ref = ref(obs_all)
            kls = []
            if self.aux_kl == "off":
                with th.no_grad():     # diagnostic only: no parameter, optimizer or grad change
                    kls.append(float(self._kl_to_ref(obs_all, mu_ref)))
            else:
                if self.aux_kl == "separate":
                    if self._aux_opt is None:   # own optimizer: policy.optimizer (PPO's Adam) is never touched
                        self._aux_opt = th.optim.SGD(self._actor_params(), lr=self.aux_lr)
                    opt = self._aux_opt
                else:   # "shared": the historical path, steps PPO's own Adam
                    opt = self.policy.optimizer
                for _ in range(self.aux_epochs):
                    perm = th.randperm(len(obs_all))
                    for i in range(0, len(obs_all), self.batch_size):
                        idx = perm[i:i + self.batch_size]
                        kl = self._kl_to_ref(obs_all[idx], mu_ref[idx])
                        opt.zero_grad()
                        (coef * kl).backward()
                        th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                        opt.step()
                        kls.append(float(kl))
            self.logger.record("train/kl_ref", float(np.mean(kls)))
            self.logger.record("train/kl_coef", coef)

    return KLPPO


def build_callbacks(a, out: Path, venv):
    from stable_baselines3.common.callbacks import BaseCallback

    class NoiseCurriculum(BaseCallback):
        """off -> realistic -> worst at the fractions of ``total_timesteps`` in ``stages``."""

        def __init__(self, noise_spec, total, stages=(0.0, 0.10, 0.45, 0.75), delay_max=None,
                     disturbance=None, disturb_stages=DEFAULT_DISTURB_STAGES):
            super().__init__()
            self.spec, self.stages, self.level, self.total = noise_spec, stages, None, float(total)
            self.delay_max = delay_max
            self.dist, self.dist_stages = disturbance, tuple(disturb_stages)

        def _level_for(self, frac):
            lv = CURRICULUM_STAGES[0][0]
            for (name, _, _), f in zip(CURRICULUM_STAGES, self.stages):
                if frac >= f:
                    lv = name
            return lv

        def _on_step(self) -> bool:
            if self.spec is None and self.dist is None:
                return True
            lv = self._level_for(self.num_timesteps / self.total)
            if lv != self.level:
                self.level = lv
                if self.spec is not None:
                    level, extra = stage_noise(lv, self.delay_max)
                    ov = {**dict(self.spec.get("overrides") or {}), **extra}
                    self.training_env.env_method("set_noise", {**self.spec, "level": level, "overrides": ov})
                    self.logger.record("curriculum/noise_level", [c[0] for c in CURRICULUM_STAGES].index(lv))
                if self.dist is not None:
                    self.training_env.env_method("set_disturbance", disturbance_for_stage(self.dist, lv, self.dist_stages))
                    self.logger.record("curriculum/disturbance_on", int(lv in self.dist_stages))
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
    return [NoiseCurriculum(noise_spec, a.total_steps, tuple(a.curriculum), getattr(a, "delay_max", None),
                            disturbance_from(a), disturb_stages_from(a)), WallStop(a.max_wall_s), Ckpt(a.ckpt_every, out), EpLog(out / "episodes.jsonl")]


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
    ap.add_argument("--aux-kl", default="shared", choices=["shared", "separate", "off"],
                    help="stage-1 KL aux step: shared = PPO's own Adam (historical), separate = own SGD optimizer, off = none")
    ap.add_argument("--aux-lr", type=float, default=1e-3, help="SGD lr of the separate aux optimizer")
    ap.add_argument("--probe-obs", default=None, help="npz with 'obs' (fixed probe set); built from stage-1 rollouts if absent")
    ap.add_argument("--sample-ff", default="random", choices=["random", "off"])
    add_ff_disturb_args(ap)
    ap.add_argument("--log-std-init", type=float, default=-2.3,
                    help="initial policy log-std; the KL reference std is set to the same value")
    ap.add_argument("--guard-penalty", type=float, default=50.0, help="RewardConfig.guard (trip penalty)")
    ap.add_argument("--terminal-shaping", action="store_true",
                    help="RewardConfig.terminal_shaping: add the missing final-step energy-shaping term (default off)")
    ap.add_argument("--vf-warmup-iters", type=int, default=3,
                    help="legacy: critic-only for the first N PPO updates (ignored when --critic-warmup-steps > 0)")
    ap.add_argument("--critic-warmup-steps", type=int, default=0,
                    help="actor and log_std frozen (critic only) until this many env steps; replaces --vf-warmup-iters")
    ap.add_argument("--norm-reward", action="store_true",
                    help="SB3 VecNormalize(norm_obs=False, norm_reward=True) return normalisation (default off)")
    ap.add_argument("--noise-spec", default=None, help="JSON real-arm noise spec; curriculum steps its level")
    ap.add_argument("--curriculum", type=float, nargs=4, default=[0.0, 0.10, 0.45, 0.75],
                    help="progress fractions at which noise level becomes off/realistic/mid/worst")
    ap.add_argument("--delay-max", type=int, default=None,
                    help="mid / worst stages draw the actuation delay U{3, delay_max} (default: the stage's own range)")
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
    probe = load_or_build_probe(a, out)
    noise_spec = json.loads(a.noise_spec) if a.noise_spec else None
    start_spec = None if noise_spec is None else {**noise_spec, "level": "off"}
    venv = wrap_norm_reward(make_vec_env(a, a.n_envs, start_spec), a.gamma, a.norm_reward)
    from stable_baselines3.common.logger import configure
    if a.resume:
        model = KLPPO.load(a.resume, env=venv, device="cpu", ref_ckpt=a.stage1)
        model.ref_ckpt = str(a.stage1)
    else:
        model = KLPPO(
            "MlpPolicy", venv, ref_ckpt=a.stage1, kl_coef0=a.kl_coef0, ref_log_std=a.log_std_init,
            aux_kl=a.aux_kl, aux_lr=a.aux_lr, probe_obs=probe, vf_warmup_iters=a.vf_warmup_iters, critic_warmup_steps=a.critic_warmup_steps,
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
    if a.norm_reward:
        venv.save(str(out / "vecnormalize.pkl"))
    steps_s = a.total_steps / (time.time() - t0)
    (out / "result.json").write_text(json.dumps({"total_steps": a.total_steps, "wall_s": time.time() - t0,
                                                 "env_steps_per_s": steps_s}))
    print(f"stage2 done: {a.total_steps} steps, {steps_s:.1f} env steps/s -> {out / 'final.zip'}", flush=True)
    venv.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
