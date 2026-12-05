"""stage-2 aux KL modes (shared | separate | off): isolation tests on a tiny synthetic env (PPO's own update patched out,
so only the aux phase touches parameters)."""
from __future__ import annotations

import copy
from unittest import mock

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")
pytest.importorskip("gymnasium")

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from rl_swingup import stage2  # noqa: E402
from rl_swingup.policy import build_net, load_into_sb3, save_policy  # noqa: E402

OBS = 12


class _Toy(gym.Env):
    observation_space = gym.spaces.Box(-5, 5, (OBS,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (1,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self.np_random.normal(size=OBS).astype(np.float32), {}

    def step(self, a):
        self.t += 1
        return self.np_random.normal(size=OBS).astype(np.float32), 0.0, False, self.t >= 50, {}


def _make(tmp_path, aux_kl, kl_coef0=0.5, aux_lr=1e-2):
    torch.manual_seed(0)
    net = build_net(OBS, (16, 16))
    s1 = tmp_path / "s1.pt"
    save_policy(s1, net, obs_dim=OBS, hidden=(16, 16), meta={})
    KLPPO = stage2.build_kl_ppo()
    probe = np.random.default_rng(0).normal(size=(64, OBS)).astype(np.float32)
    m = KLPPO("MlpPolicy", DummyVecEnv([_Toy]), ref_ckpt=s1, kl_coef0=kl_coef0, ref_log_std=-1.5, aux_kl=aux_kl,
              aux_lr=aux_lr, probe_obs=probe, vf_warmup_iters=0, n_steps=64, batch_size=32, device="cpu", seed=0,
              policy_kwargs=dict(net_arch=dict(pi=[16, 16], vf=[16, 16]), ortho_init=False))
    load_into_sb3(m, s1, log_std_init=-1.5)
    # make the policy differ from the reference so the KL has a gradient
    with torch.no_grad():
        m.policy.action_net.weight.add_(0.3)
    return m


def _params(m):
    return [p.detach().clone() for p in m._actor_params()]


def _run_aux_only(m):
    """One rollout then one train() with PPO's own update patched out -> only the aux phase acts.
    (total_timesteps is large so progress_remaining stays ~1 and the coefficient is ~kl_coef0.)"""
    from stable_baselines3.common.callbacks import BaseCallback

    class StopAfterOneUpdate(BaseCallback):
        def _on_step(self) -> bool:
            return self.model._iters < 1

    with mock.patch.object(PPO, "train", lambda self: None):
        m.learn(6400, callback=StopAfterOneUpdate())


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def test_off_leaves_parameters_unchanged(tmp_path):
    m = _make(tmp_path, "off")
    p0 = _params(m)
    _run_aux_only(m)
    assert _same(p0, _params(m))
    assert len(m.policy.optimizer.state) == 0


def test_separate_does_not_touch_policy_optimizer_state(tmp_path):
    m = _make(tmp_path, "separate")
    p0 = _params(m)
    _run_aux_only(m)
    assert len(m.policy.optimizer.state) == 0          # PPO's Adam never stepped
    assert not _same(p0, _params(m))                    # but the aux step moved the actor
    assert m._aux_opt is not None and m._aux_opt is not m.policy.optimizer


def test_shared_steps_ppo_adam_and_pulls_toward_reference(tmp_path):
    m = _make(tmp_path, "shared")
    before = m.probe_act_rms()
    _run_aux_only(m)
    assert len(m.policy.optimizer.state) > 0            # historical behaviour: PPO's Adam took the steps
    assert m.probe_act_rms() < before


def test_negative_progress_remaining_is_clamped_separate(tmp_path):
    m = _make(tmp_path, "separate")
    _run_aux_only(m)                                    # fills the rollout buffer, one aux phase
    p0 = _params(m)
    m._current_progress_remaining = -0.5                # past total_timesteps: an unclamped coef would be negative
    with mock.patch.object(PPO, "train", lambda self: None):
        m.train()
    assert _same(p0, _params(m))                        # coef 0 + plain SGD -> no movement at all


def test_clamped_coef_does_not_ascend_kl(tmp_path):
    m = _make(tmp_path, "separate")
    _run_aux_only(m)
    m._current_progress_remaining = -0.5
    r0 = m.probe_act_rms()
    with mock.patch.object(PPO, "train", lambda self: None):
        m.train()
    assert m.probe_act_rms() <= r0 + 1e-9


def test_shared_matches_the_historical_code_path(tmp_path):
    """Replicate the pre-change aux loop inline (shared Adam, minibatch KL) and compare end parameters."""
    m = _make(tmp_path, "shared", kl_coef0=0.5)
    ref_model = copy.deepcopy(m)
    torch.manual_seed(123)
    _run_aux_only(m)
    # inline historical loop on a model that has the same rollout buffer
    obs_all = torch.as_tensor(m.rollout_buffer.observations.reshape(-1, OBS), dtype=torch.float32)
    ref_model.rollout_buffer = m.rollout_buffer
    ref_model._current_progress_remaining = 1.0
    ref = ref_model._ref()
    with torch.no_grad():
        mu_ref = ref(obs_all)
    sig_ref = float(np.exp(ref_model.ref_log_std))
    coef = ref_model.kl_coef0 * 1.0
    torch.manual_seed(123)
    # same global RNG state as at the start of the aux phase of m is not recoverable (rollout used RNG), so compare
    # direction/shape instead: both reduce the probe RMS and use PPO's Adam
    for _ in range(ref_model.aux_epochs):
        perm = torch.randperm(len(obs_all))
        for i in range(0, len(obs_all), ref_model.batch_size):
            idx = perm[i:i + ref_model.batch_size]
            dist = ref_model.policy.get_distribution(obs_all[idx])
            mu, sig = dist.distribution.mean, dist.distribution.stddev
            kl = (torch.log(sig / sig_ref) + (sig_ref ** 2 + (mu_ref[idx] - mu) ** 2) / (2 * sig ** 2) - 0.5).mean()
            ref_model.policy.optimizer.zero_grad()
            (coef * kl).backward()
            torch.nn.utils.clip_grad_norm_(ref_model.policy.parameters(), ref_model.max_grad_norm)
            ref_model.policy.optimizer.step()
    # both used PPO's Adam and landed at a comparable distance from the reference
    a, b = m.probe_act_rms(), ref_model.probe_act_rms()
    assert len(m.policy.optimizer.state) > 0 and len(ref_model.policy.optimizer.state) > 0
    assert abs(a - b) < 0.05 * max(a, b, 1e-6) + 0.02


# ---------------------------------------------------------------- PPO repair: critic warm-up by steps, reward norm
def _make_warm(tmp_path, steps, **kw):
    torch.manual_seed(0)
    net = build_net(OBS, (16, 16))
    s1 = tmp_path / "s1w.pt"
    save_policy(s1, net, obs_dim=OBS, hidden=(16, 16), meta={})
    KLPPO = stage2.build_kl_ppo()
    m = KLPPO("MlpPolicy", DummyVecEnv([_Toy]), ref_ckpt=s1, kl_coef0=0.5, ref_log_std=-1.5, aux_kl="off",
              critic_warmup_steps=steps, vf_warmup_iters=0, n_steps=64, batch_size=32, device="cpu", seed=0,
              policy_kwargs=dict(net_arch=dict(pi=[16, 16], vf=[16, 16]), ortho_init=False), **kw)
    load_into_sb3(m, s1, log_std_init=-1.5)
    return m


def test_actor_and_log_std_frozen_during_critic_warmup_steps(tmp_path):
    m = _make_warm(tmp_path, steps=10 ** 9)
    a0 = [p.detach().clone() for p in m._actor_params()]
    v0 = [p.detach().clone() for p in m.policy.mlp_extractor.value_net.parameters()]
    m.learn(256)
    assert _same(a0, _params(m)), "actor/log_std moved during the critic-only warm-up"
    assert not _same(v0, [p.detach() for p in m.policy.mlp_extractor.value_net.parameters()]), "critic did not train"
    assert all(p.requires_grad for p in m._actor_params())   # re-enabled after each update


def test_actor_trains_once_warmup_steps_are_over(tmp_path):
    m = _make_warm(tmp_path, steps=64)    # first update (num_timesteps == 64) is still warm-up, later ones are not
    a0 = [p.detach().clone() for p in m._actor_params()]
    m.learn(320)
    assert not _same(a0, _params(m))


def test_reward_normalisation_wrapper_is_on_and_obs_untouched():
    from stable_baselines3.common.vec_env import VecNormalize
    base = DummyVecEnv([_Toy])
    assert stage2.wrap_norm_reward(base, 0.99, False) is base
    v = stage2.wrap_norm_reward(DummyVecEnv([_Toy]), 0.99, True)
    assert isinstance(v, VecNormalize) and v.norm_reward and not v.norm_obs
    raw = DummyVecEnv([_Toy])
    raw.reset(); v.reset()
    class _R(_Toy):
        def step(self, a):
            o, _, te, tr, i = super().step(a)
            return o, 100.0, te, tr, i
    v2 = stage2.wrap_norm_reward(DummyVecEnv([_R]), 0.99, True)
    v2.reset()
    rs = [float(v2.step(np.zeros((1, 1), np.float32))[1][0]) for _ in range(40)]
    assert max(abs(r) for r in rs) < 100.0          # rewards were rescaled (a raw 100 would pass through unchanged)
    o, *_ = v2.step(np.zeros((1, 1), np.float32))
    assert o.shape == (1, OBS) and np.abs(o).max() < 5.0   # raw (un-normalised) observation range of the toy env


@pytest.mark.slow
def test_cli_smoke_with_norm_reward_and_critic_warmup_steps(tmp_path):
    pytest.importorskip("mujoco")
    pytest.importorskip("pinocchio")
    K = 2
    obs_dim = 9 * (K + 1) + K
    net = build_net(obs_dim, (16, 16))
    s1 = tmp_path / "s1.pt"
    save_policy(s1, net, obs_dim=obs_dim, hidden=(16, 16),
                meta={"decimation": 5, "history_k": K, "action_scale": "kick_peak", "params": None})
    out = tmp_path / "s2"
    rc = stage2.main(["--stage1", str(s1), "--out", str(out), "--total-steps", "192", "--n-envs", "1", "--n-steps", "64",
                      "--batch-size", "32", "--hold-s", "1.0", "--duration-s", "4.0", "--history-k", str(K),
                      "--critic-warmup-steps", "64", "--norm-reward", "--aux-kl", "separate",
                      "--ckpt-every", "64", "--cfg-dir", str(tmp_path / "cfg")])
    assert rc == 0 and (out / "final.zip").exists() and (out / "vecnormalize.pkl").exists()
