"""Semantic tests for ``rl_swingup.env.Goal1SwingupEnv`` (short episodes; run in the mujoco_ur5e env)."""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("pinocchio")
gym = pytest.importorskip("gymnasium")

from rl_swingup import worlds as W  # noqa: E402
from rl_swingup.env import Goal1SwingupEnv  # noqa: E402
from rl_swingup.noise_hook import NoiseHook  # noqa: E402

K = 4


def make(**kw):
    base = dict(decimation=5, history_k=K, hold_s=0.0, duration_s=6.0, online_rate_guard=True)
    base.update(kw)
    return Goal1SwingupEnv(**base)


@pytest.fixture(scope="module")
def env():
    e = make()
    yield e
    e.close()


def world(seed=50002):
    return W.validation_worlds("V1_delay3_latU2_8", 50)[seed - 50000]


def run(env, actions, seed=50002, options=None):
    obs, info = env.reset(seed=seed, options=options or {"world": world(seed)})
    seq = [obs]
    infos = [info]
    for a in actions:
        obs, r, term, trunc, info = env.step(np.array([a], np.float32))
        seq.append(obs)
        infos.append(info)
        if term or trunc:
            break
    return np.asarray(seq), infos


def test_spaces_and_obs_layout(env):
    obs, info = env.reset(seed=1, options={"world": world()})
    assert env.observation_space.shape == (9 * (K + 1) + K,) == obs.shape
    assert env.action_space.shape == (1,)
    assert np.all(np.isfinite(obs))
    # at reset the history is padded: all K history blocks equal the current base block
    base = obs[:9]
    for j in range(K):
        np.testing.assert_allclose(obs[9 * (j + 1):9 * (j + 2)], base)
    assert np.all(obs[9 * (K + 1):] == 0.0)


def test_observation_uses_no_privileged_state(env):
    """Poison every TRUE-state field the env keeps; the observation must not change."""
    obs, _ = env.reset(seed=3, options={"world": world()})
    for _ in range(3):
        obs, *_ = env.step(np.array([0.3], np.float32))
    ep = env._ep
    ref, _ = env._observe()
    ep.tick.theta_true = float("nan")
    ep.tick.thd_true = float("nan")
    got, _ = env._observe()
    np.testing.assert_array_equal(ref, got)
    # and the info dict labels the truth as diagnostic-only, never in the obs vector
    assert "truth" in env.last_info


def test_action_scaling_and_clip(env):
    # step 1 happens inside the seed kick (t < kick_duration): |u| = action_scale * a
    _, infos = run(env, [1.0], seed=50002)
    assert infos[1]["u_exec_mps2"] == pytest.approx(env.action_scale)
    _, infos = run(env, [0.5], seed=50002)
    assert infos[1]["u_exec_mps2"] == pytest.approx(0.5 * env.action_scale)
    _, infos = run(env, [7.0], seed=50002)       # out-of-range action is clipped to +-1
    assert infos[1]["u_exec_mps2"] == pytest.approx(env.action_scale)
    _, infos = run(env, [-9.0], seed=50002)
    assert infos[1]["u_exec_mps2"] == pytest.approx(-env.action_scale)
    # after the kick the law's own a_max clip applies
    # (drive with the law so no guard ends the run; a constant full-range command trips one)
    env.reset(seed=50002, options={"world": world()})
    info = env.last_info
    kick = env.params["swingup"]["kick_duration_s"]
    seen_after = 0
    for _ in range(200):
        _, _, term, trunc, info = env.step(np.array([info["expert_action"]], np.float32))
        if term or trunc:
            break
        if info["t_s"] > kick + 0.02:
            seen_after += 1
            assert abs(info["u_exec_mps2"]) <= env.a_max + 1e-9
            if seen_after > 5:
                break
    assert seen_after > 5


def test_history_buffer(env):
    acts = [0.2, -0.4, 0.6]
    seq, _ = run(env, acts)
    # action history of the obs after step j+1 = [a_j, a_{j-1}, ...] newest first, zero padded
    tail = seq[:, 9 * (K + 1):]
    np.testing.assert_allclose(tail[1], [0.2, 0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(tail[3], [0.6, -0.4, 0.2, 0], atol=1e-6)
    # observation history shifts: block 1 of obs_{t+1} == block 0 of obs_t
    for t in range(len(seq) - 1):
        np.testing.assert_allclose(seq[t + 1][9:18], seq[t][:9], atol=1e-7)


def test_seeded_determinism(env):
    acts = [0.3, -0.2, 0.9, 0.1, -0.5]
    a, _ = run(env, acts, seed=50002)
    b, _ = run(env, acts, seed=50002)
    np.testing.assert_array_equal(a, b)
    # a different world (different encoder phase / latency) changes the observations
    c, _ = run(env, acts, seed=50001)
    assert not np.array_equal(a, c)


def test_default_world_sampling_is_seeded(env):
    w1 = W.sample_world(11)
    w2 = W.sample_world(11)
    assert w1 == w2
    assert W.sample_world(12) != w1
    assert w1["delay"] in (3, 5) and 2.0 <= w1["latency_ms"] <= 8.0


def test_init_noise_is_seeded_and_applied():
    e = make(init_noise={"phi_sw_rad": 0.05, "thetadot": 0.2})
    try:
        o1, i1 = e.reset(seed=5, options={"world": world()})
        o2, _ = e.reset(seed=5, options={"world": world()})
        o3, _ = e.reset(seed=6, options={"world": world()})
        np.testing.assert_array_equal(o1, o2)
        assert not np.array_equal(o1, o3)
    finally:
        e.close()


class _Recorder(NoiseHook):
    def __init__(self):
        self.calls = {"observe": 0, "perturb_command": 0, "perturb_torque": 0, "reset": 0,
                      "world_overrides": 0, "observe_cart": 0}

    def world_overrides(self, rng, w):
        self.calls["world_overrides"] += 1
        return {}

    def reset(self, rng):
        self.calls["reset"] += 1

    def observe(self, t, theta, thetadot):
        self.calls["observe"] += 1
        return theta, thetadot + 1.0

    def observe_cart(self, t, x, v):
        self.calls["observe_cart"] += 1
        return x, v

    def perturb_command(self, t, u):
        self.calls["perturb_command"] += 1
        return 0.0

    def perturb_torque(self, t, tau):
        self.calls["perturb_torque"] += 1
        return tau


def test_noise_hook_default_is_identity_and_hook_is_wired(env):
    ref, _ = run(env, [0.4, 0.4])
    ident = make(noise=NoiseHook())
    rec = _Recorder()
    noisy = make(noise=rec)
    try:
        a, _ = run(ident, [0.4, 0.4])
        np.testing.assert_array_equal(ref, a)          # pass-through == no noise
        b, infos = run(noisy, [0.4, 0.4])
        assert all(v > 0 for v in rec.calls.values()), rec.calls
        # observe() added +1 rad/s to thetadot: obs[2] = thetadot/10 shifted by ~0.1 at tick 0
        assert abs((b[0][2] - ref[0][2]) - 0.1) < 1e-4
        # perturb_command zeroed the swing-up command
        assert infos[1]["u_exec_mps2"] == 0.0
    finally:
        ident.close()
        noisy.close()


def _install_stub_noise_module():
    """Stand-in for simulation/real_arm_noise.py (merged later): same names the env imports."""
    calls = {"specs": [], "observe": 0, "plant_torque": 0, "late_check": 0}

    class EP:
        def __init__(self, spec):
            self.level = spec["level"]
            self.seed = spec["seed"]
            self.friction_scale = 2.0
            self.delay_steps = 4

    class RT:
        def __init__(self, params, fk=None):
            self.last_plant_tau = np.zeros(6)

        def observe(self, state):
            calls["observe"] += 1
            return state

        def plant_torque(self, tau, tau_c):
            calls["plant_torque"] += 1
            self.last_plant_tau = np.asarray(tau)
            return tau

        def late_check(self):
            calls["late_check"] += 1
            return 0

        def summary(self):
            return {"stub": True}

    def episode_from_spec(spec):
        calls["specs"].append(dict(spec))
        return EP(spec)

    mod = types.ModuleType("simulation.real_arm_noise")
    mod.episode_from_spec, mod.RealArmNoise, mod.make_fk = episode_from_spec, RT, (lambda *a, **k: None)
    sys.modules["simulation.real_arm_noise"] = mod
    return calls


def test_real_arm_noise_spec_passthrough_and_per_episode_seed():
    calls = _install_stub_noise_module()
    try:
        spec = {"model": None, "level": "realistic", "seed": 7, "overrides": {"x": 1}}
        e = make(noise=spec)
        w = dict(world())
        w["delay"] = 0                       # harness rule: noise delay used only when the world's is 0
        e.reset(seed=21, options={"world": w})
        e.step(np.zeros(1, np.float32))
        e.reset(seed=22, options={"world": w})
        assert [s["level"] for s in calls["specs"]] == ["realistic", "realistic"]
        assert calls["specs"][0]["seed"] != calls["specs"][1]["seed"]          # derived per episode
        assert calls["specs"][0]["overrides"] == {"x": 1} and calls["specs"][0]["model"] is None
        assert e._ep.world["fs"] == pytest.approx(w["fs"] * 2.0)                # friction scale multiplies
        assert e._ep.world["delay"] == 4                                        # noise delay used (world had 0)
        assert calls["observe"] > 0 and calls["plant_torque"] > 0 and calls["late_check"] > 0
        e.set_noise({**spec, "level": "off"})
        e.reset(seed=23, options={"world": w})
        assert e._ep.nrt is None                                                # level off == no noise runtime
        e.close()
    finally:
        sys.modules.pop("simulation.real_arm_noise", None)


def test_guard_trip_terminates_as_failure():
    """Force the production rate guard to trip (TCP speed limit shrunk to 5 cm/s on the env's own
    limits object; the guard code itself is untouched) and check the failure semantics."""
    import dataclasses
    e = make(duration_s=12.0)
    try:
        e._limits = dataclasses.replace(e._limits, max_tcp_speed_mps=0.05)
        e.reset(seed=50002, options={"world": world()})
        for _ in range(200):
            obs, r, term, trunc, info = e.step(np.array([info_a(e)], np.float32))
            if term or trunc:
                break
        assert term and not trunc
        assert info["outcome"] == "guard" and info["guard"]["reason"]
        assert r <= -e.reward_cfg.guard + 5.0
    finally:
        e.close()


def info_a(e):
    return e.last_info["expert_action"]


def test_timeout_without_handoff_is_truncated():
    e = make(duration_s=0.4)
    try:
        e.reset(seed=50002, options={"world": world()})
        for _ in range(100):
            _, r, term, trunc, info = e.step(np.zeros(1, np.float32))
            if term or trunc:
                break
        assert trunc and not term and info["outcome"] == "timeout" and info["TimeLimit.truncated"]
        assert r <= -e.reward_cfg.timeout + 1.0
    finally:
        e.close()
