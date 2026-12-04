"""Env under the REAL simulation.real_arm_noise module (not the stub used in test_rl_swingup_env)."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("pinocchio")
pytest.importorskip("gymnasium")
pytest.importorskip("simulation.real_arm_noise")

from rl_swingup import worlds as W  # noqa: E402
from rl_swingup.env import Goal1SwingupEnv  # noqa: E402


@pytest.mark.parametrize("level", ["realistic", "worst"])
def test_real_noise_module_episode(level):
    """Drawn params are reported, the noise-supplied delay is used when the sampler leaves delay 0,
    and the episode runs under the law's own action."""
    spec = {"model": None, "level": level, "seed": 3, "overrides": {}}
    e = Goal1SwingupEnv(decimation=5, history_k=4, hold_s=0.0, duration_s=3.0, noise=spec,
                        world_sampler=lambda s: W.sample_world(s, delay_choices=(0,)))
    try:
        _, info = e.reset(seed=77)
        assert info["world"]["delay"] > 0              # came from the noise model, not the sampler
        for _ in range(400):
            _, _, term, trunc, info = e.step(np.array([info["expert_action"]], np.float32))
            if term or trunc:
                break
        n = info["noise"]
        assert n["level"] == level and n["actuation_delay_steps"] == e._ep.world["delay"]
        assert (n["observed_cycles"] > 100 or term) and n["observed_cycles"] > 20 and "q_std_rad" in n and n["friction_scale"] > 0
        assert max(n["q_std_rad"]) > 0 or n["qd_white_std_radps"] > 0
    finally:
        e.close()
