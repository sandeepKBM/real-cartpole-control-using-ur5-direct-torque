"""Stage-1 policy plumbing (torch only, no simulator): save/load, numpy forward, BC fit, SB3 init."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rl_swingup.noise_hook import NoiseHook, call_hook, resolve_noise  # noqa: E402
from rl_swingup.policy import (NumpyPolicy, build_net, load_into_sb3, load_policy,  # noqa: E402
                               save_policy)

OBS = 9 * 5 + 4


def test_save_load_roundtrip_and_numpy_forward(tmp_path):
    torch.manual_seed(0)
    net = build_net(OBS, (16, 16))
    p = tmp_path / "p.pt"
    save_policy(p, net, obs_dim=OBS, hidden=(16, 16), meta={"decimation": 5})
    net2, ck = load_policy(p)
    assert ck["meta"]["decimation"] == 5 and ck["obs_dim"] == OBS
    x = np.random.default_rng(0).normal(size=(7, OBS)).astype(np.float32)
    with torch.no_grad():
        np.testing.assert_allclose(net(torch.as_tensor(x)).numpy(), net2(torch.as_tensor(x)).numpy(), atol=1e-7)
    npol = NumpyPolicy.from_checkpoint(p)
    for row in x:
        assert npol.mean(row) == pytest.approx(float(net2(torch.as_tensor(row[None])).detach()[0, 0]), abs=1e-5)
    assert -1.0 <= npol.act(x[0] * 100) <= 1.0


def test_bc_fit_reduces_loss(tmp_path):
    from rl_swingup.stage1 import train
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, OBS)).astype(np.float32)
    Y = np.tanh(X[:, 2] * 2.0 - X[:, 0]).astype(np.float32)
    net = build_net(OBS, (32, 32))
    log = tmp_path / "log.jsonl"
    best_val, sd = train(net, X[:1800], Y[:1800], X[1800:], Y[1800:], epochs=30, lr=3e-3, lr_end=1e-4,
                         batch=128, log_path=log, tag="t", threads=1)
    rows = [__import__("json").loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 30 and rows[-1]["train_mse"] < 0.5 * rows[0]["train_mse"]
    assert best_val < rows[0]["val_mse"] and sd is not None


def test_stage1_checkpoint_initialises_sb3_actor(tmp_path):
    sb3 = pytest.importorskip("stable_baselines3")
    import gymnasium as gym
    from gymnasium import spaces

    class Dummy(gym.Env):
        observation_space = spaces.Box(-np.inf, np.inf, (OBS,), np.float32)
        action_space = spaces.Box(-1, 1, (1,), np.float32)

        def reset(self, *, seed=None, options=None):
            return np.zeros(OBS, np.float32), {}

        def step(self, a):
            return np.zeros(OBS, np.float32), 0.0, True, False, {}

    torch.manual_seed(1)
    net = build_net(OBS, (16, 16))
    p = tmp_path / "p.pt"
    save_policy(p, net, obs_dim=OBS, hidden=(16, 16))
    model = sb3.PPO("MlpPolicy", Dummy(), device="cpu", n_steps=8, batch_size=8,
                    policy_kwargs=dict(net_arch=dict(pi=[16, 16], vf=[16, 16]), activation_fn=torch.nn.Tanh,
                                       ortho_init=False))
    load_into_sb3(model, p)
    x = np.random.default_rng(2).normal(size=(5, OBS)).astype(np.float32)
    with torch.no_grad():
        want = net(torch.as_tensor(x)).numpy()
        got = model.policy.get_distribution(torch.as_tensor(x)).distribution.mean.numpy()
    np.testing.assert_allclose(got, want, atol=1e-6)
    assert float(model.policy.log_std.mean()) == pytest.approx(-2.3)


def test_noise_hook_resolution_and_defaults():
    assert resolve_noise(None) is None
    assert isinstance(resolve_noise(NoiseHook), NoiseHook)
    h = NoiseHook()
    assert resolve_noise(h) is h
    assert call_hook(None, "observe", (1, 2), 0.0, 1, 2) == (1, 2)
    assert h.observe(0.0, 1.0, 2.0) == (1.0, 2.0)
    assert h.perturb_command(0.0, 3.0) == 3.0
    partial = type("P", (), {"observe": lambda self, t, a, b: (a, b + 1)})()
    assert call_hook(partial, "observe", None, 0.0, 1.0, 2.0) == (1.0, 3.0)
    assert call_hook(partial, "perturb_torque", "dflt", 0.0, 1) == "dflt"      # missing method = pass-through
