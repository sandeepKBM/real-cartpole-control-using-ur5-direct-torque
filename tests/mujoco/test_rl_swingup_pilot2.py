"""Pilot-2 additions: the 4-stage noise curriculum ("mid" stage) and the env-resolved stale_p_range."""
from __future__ import annotations

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("pinocchio")
pytest.importorskip("gymnasium")
pytest.importorskip("simulation.real_arm_noise")

from rl_swingup import worlds as W  # noqa: E402
from rl_swingup.env import Goal1SwingupEnv  # noqa: E402


def test_curriculum_stage_table():
    pytest.importorskip("stable_baselines3")
    from rl_swingup.stage2 import CURRICULUM_STAGES
    labels = [c[0] for c in CURRICULUM_STAGES]
    assert labels == ["off", "realistic", "mid", "worst"]
    mid = dict(CURRICULUM_STAGES[2][2])
    assert CURRICULUM_STAGES[2][1] == "worst"
    assert mid["stale_p_range"] == [0.0, 0.10] and mid["delay_range"] == [3, 4]


def test_stale_p_range_drawn_per_episode_within_bounds():
    spec = {"model": None, "level": "worst", "seed": 5,
            "overrides": {"stale_p_range": [0.0, 0.10], "delay_range": [3, 4]}}
    e = Goal1SwingupEnv(decimation=5, history_k=2, hold_s=0.0, duration_s=0.5, noise=spec,
                        world_sampler=lambda s: W.sample_world(s, delay_choices=(0,)),
                        noise_delay_rule="override")
    try:
        fr, dl = [], []
        for sd in (11, 12, 13, 14):
            _, info = e.reset(seed=sd)
            n = e._ep.nrt.summary()
            fr.append(n["stale_fraction"])
            dl.append(n["actuation_delay_steps"])
        assert all(0.0 <= f <= 0.10 + 1e-9 for f in fr)
        assert len(set(round(f, 6) for f in fr)) > 1      # drawn per episode, not fixed
        assert all(d in (3, 4) for d in dl)
    finally:
        e.close()


def test_stage_noise_delay_max_widens_only_mid_and_worst():
    pytest.importorskip("stable_baselines3")
    from rl_swingup.stage2 import CURRICULUM_STAGES, stage_noise
    for name, level, extra in CURRICULUM_STAGES:          # default: the table unchanged
        assert stage_noise(name) == (level, dict(extra))
    assert stage_noise("off", 5) == ("off", {})
    assert stage_noise("realistic", 5) == ("realistic", {})
    lv, mid = stage_noise("mid", 5)
    assert lv == "worst" and mid == {"stale_p_range": [0.0, 0.10], "delay_range": [3, 5]}
    assert stage_noise("worst", 5) == ("worst", {"delay_range": [3, 5]})
    assert CURRICULUM_STAGES[2][2]["delay_range"] == [3, 4]   # the shared table is not mutated


def test_worst_with_delay_max_5_draws_delay_5():
    spec = {"model": None, "level": "worst", "seed": 5, "overrides": {"delay_range": [3, 5]}}
    e = Goal1SwingupEnv(decimation=5, history_k=2, hold_s=0.0, duration_s=0.5, noise=spec,
                        world_sampler=lambda s: W.sample_world(s, delay_choices=(0,)),
                        noise_delay_rule="override")
    try:
        dl = set()
        for sd in range(20, 44):
            e.reset(seed=sd)
            dl.add(e._ep.nrt.summary()["actuation_delay_steps"])
        assert dl <= {3, 4, 5} and 5 in dl
    finally:
        e.close()
