"""privileged_obs is a pure add-on: identical obs / reward / trajectory with it on or off."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("pinocchio")
pytest.importorskip("gymnasium")
pytest.importorskip("simulation.real_arm_noise")

from rl_swingup import worlds as W  # noqa: E402
from rl_swingup.env import PRIV_DIM, PRIV_LAYOUT, Goal1SwingupEnv  # noqa: E402

SPEC = {"model": None, "level": "worst", "seed": 5, "overrides": {}}


def _same(a, b, path="") -> None:
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), path
        for k in a:
            _same(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b), path
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def _episode(priv: bool, noise, tmp_path, seed=11, steps=400):
    env = Goal1SwingupEnv(decimation=5, history_k=4, hold_s=1.0, duration_s=4.0, noise=noise,
                          online_rate_guard=True, cfg_dir=str(tmp_path / "cfg"), privileged_obs=priv,
                          world_sampler=lambda s: W.sample_world(s, delay_choices=(0,)))
    try:
        obs, info = env.reset(seed=seed)
        rec = [("obs", obs.copy()), ("info", {k: v for k, v in info.items() if k != "priv_obs"})]
        privs = [info.get("priv_obs")]
        for t in range(steps):
            a = np.array([0.8 * np.sin(0.3 * t)], np.float32)
            obs, r, term, trunc, info = env.step(a)
            rec.append((float(r), obs.copy(), term, trunc, {k: v for k, v in info.items() if k != "priv_obs"}))
            privs.append(info.get("priv_obs"))
            if term or trunc:
                break
        return rec, privs
    finally:
        env.close()


@pytest.mark.parametrize("noise", [None, SPEC], ids=["clean", "worst_noise"])
def test_privileged_obs_changes_nothing_but_info(noise, tmp_path):
    off, p_off = _episode(False, noise, tmp_path)
    on, p_on = _episode(True, noise, tmp_path)
    assert len(off) == len(on) > 20
    _same(off, on)                                  # obs, rewards, flags and every other info field, every step
    assert all(p is None for p in p_off)
    assert all(p is not None and p.shape == (PRIV_DIM,) and p.dtype == np.float32 and np.all(np.isfinite(p)) for p in p_on)


def test_priv_obs_layout_values(tmp_path):
    rec, privs = _episode(True, SPEC, tmp_path, steps=60)
    assert len(PRIV_LAYOUT) == PRIV_DIM
    env = Goal1SwingupEnv(decimation=5, history_k=4, hold_s=1.0, duration_s=4.0, noise=SPEC, privileged_obs=True,
                          cfg_dir=str(tmp_path / "cfg"), world_sampler=lambda s: W.sample_world(s, delay_choices=(0,)))
    try:
        _, info = env.reset(seed=11)
        p = info["priv_obs"]
        world = info["world"]
        truth = info["truth"]
        phi = truth["theta"] - env._ep.hanging
        assert p[0] == pytest.approx(np.sin(phi), abs=1e-6) and p[1] == pytest.approx(np.cos(phi), abs=1e-6)
        assert p[7] * 5.0 == pytest.approx(world["delay"])           # the delay actually applied (from the noise model)
        assert p[10] == pytest.approx(world["fs"], rel=1e-6) and p[11] == pytest.approx((world["rod_scale"] - 1) / 0.05, abs=1e-6)
        assert 0.0 <= p[8] <= 1.0 and 0.0 < p[9] <= 1.5
        assert p[12] == 0.0 and p[5] > 0.9                           # t = 0; hanging at rest: E_top - E ~ E_top
        # later in the episode: time advances and the true cart has moved relative to its start
        assert privs[-1][12] > 0.0 and np.any(np.abs(np.array([q[3] for q in privs])) > 1e-4)
    finally:
        env.close()
