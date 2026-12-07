"""Env fixes (2026-12-07): real final observation on a timeout truncation (PPO bootstrap), and the opt-in
terminal energy-shaping term. Short episodes; run in the mujoco_ur5e env."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("pinocchio")
pytest.importorskip("gymnasium")

from rl_swingup import worlds as W  # noqa: E402
from rl_swingup.env import Goal1SwingupEnv, RewardConfig  # noqa: E402

K = 4


def make(**kw):
    base = dict(decimation=5, history_k=K, hold_s=0.0, duration_s=0.4, online_rate_guard=True)
    base.update(kw)
    return Goal1SwingupEnv(**base)


def world():
    return W.validation_worlds("V1_delay3_latU2_8", 50)[2]


def run_to_end(env, action=0.0, tight_guard=False):
    """Returns (rewards, potentials before each step, last obs, terminated, truncated, info)."""
    if tight_guard:
        env._limits = dataclasses.replace(env._limits, max_tcp_speed_mps=0.05)   # force a guard trip
    env.reset(seed=50002, options={"world": world()})
    rews, pots = [], []
    for _ in range(300):
        pots.append(env._ep.prev_phi_potential)
        a = env.last_info["expert_action"] if tight_guard else action   # the expert actually moves the arm
        obs, r, term, trunc, info = env.step(np.array([a], np.float32))
        rews.append(r)
        if term or trunc:
            break
    return np.array(rews), pots, obs, term, trunc, info


def test_timeout_returns_the_real_final_observation_not_zeros():
    e = make()
    try:
        _, _, obs, term, trunc, info = run_to_end(e)
        assert trunc and not term and info["TimeLimit.truncated"]
        assert obs.shape == (e.obs_dim,) and obs.dtype == np.float32 and np.all(np.isfinite(obs))
        assert abs(obs[1]) > 0.5 and np.any(obs != 0.0)      # cos(phi_sw) ~ 1 near the hanging start: not the old zeros
    finally:
        e.close()


def test_guard_termination_still_returns_zero_obs():
    e = make(duration_s=6.0)
    try:
        _, _, obs, term, trunc, _ = run_to_end(e, tight_guard=True)
        assert term and not trunc and np.all(obs == 0.0)
    finally:
        e.close()


def test_default_rewards_unchanged_and_terminal_shaping_adds_exactly_the_missing_term():
    off = make()
    on = make(reward=RewardConfig(terminal_shaping=True))
    try:
        assert RewardConfig().terminal_shaping is False
        r0, pots0, _, _, tr0, _ = run_to_end(off)
        r1, pots1, _, _, tr1, _ = run_to_end(on)
        assert tr0 and tr1 and len(r0) == len(r1)
        np.testing.assert_array_equal(r0[:-1], r1[:-1])        # every non-terminal step bit-identical
        np.testing.assert_array_equal(pots0, pots1)            # same trajectory
        want = on.reward_cfg.gamma * on._potential() - pots1[-1]   # truncation: gamma*Phi(s_T) - Phi(s_{T-1})
        assert r1[-1] - r0[-1] == pytest.approx(want, abs=1e-9)
        assert abs(want) > 1e-6
    finally:
        off.close()
        on.close()


def test_terminal_shaping_on_a_termination_adds_minus_prev_potential():
    outs = []
    for flag in (False, True):
        e = make(duration_s=6.0, reward=RewardConfig(terminal_shaping=flag))
        try:
            r, p, _, term, trunc, _ = run_to_end(e, tight_guard=True)
            assert term and not trunc
            outs.append((r, p))
        finally:
            e.close()
    (r0, _), (r1, p1) = outs
    np.testing.assert_array_equal(r0[:-1], r1[:-1])
    assert r1[-1] - r0[-1] == pytest.approx(-p1[-1], abs=1e-9)    # Phi(terminal) = 0
