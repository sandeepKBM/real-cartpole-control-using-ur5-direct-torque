"""Parity: the env reproduces the gain search's own rollout (catches wiring errors).

``law_mode="harness"`` + decimation 1 actuates the cascade's own output at every tick, so the env's
loop must give the same outcome as ``goal1_osc_gain_search.run_world`` on the same world.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("pinocchio")
pytest.importorskip("gymnasium")

from rl_swingup import worlds as W  # noqa: E402
from rl_swingup.env import Goal1SwingupEnv  # noqa: E402


@pytest.mark.slow
def test_env_matches_run_world_on_same_seed(tmp_path):
    gs = W.gs_module()
    p = W.load_params(None)
    w = W.validation_worlds("V1_delay3_latU2_8", 50)[2]          # seed 50002: flips at ~2.9 s, holds
    ref = gs.run_world(p, w, cfg_dir=Path(tmp_path))
    env = Goal1SwingupEnv(params=p, decimation=1, law_mode="harness", online_rate_guard=False,
                          online_tip_guard=False, abort_on_fall=False, record_series=True,
                          cfg_dir=str(tmp_path))
    try:
        env.reset(seed=w["seed"], options={"world": w})
        while True:
            _, _, term, trunc, info = env.step(np.zeros(1, np.float32))
            if term or trunc:
                break
    finally:
        env.close()
    off = info["official"]
    assert ref["success"] is True
    assert off["success"] == ref["success"]
    assert off["flip_and_hold"] == ref["flip_and_hold"]
    assert info["switch"]["t_s"] == pytest.approx(ref["switch"]["t_s"], abs=1e-9)
    assert info["hold_info"]["final_abs_phi_rad"] == pytest.approx(ref["final_abs_phi_rad"], abs=1e-9)
    assert info["switch"]["unstable_mode_s"] == pytest.approx(ref["switch"]["s_true"], abs=1e-9)


@pytest.mark.slow
def test_expert_through_the_interface_still_flips(tmp_path):
    """The law acting through the policy interface (decimation 1, expert action fed back) reaches
    the handoff and holds on the same world -- the label really is the law's action."""
    from rl_swingup.rollout import run_episode
    w = W.validation_worlds("V1_delay3_latU2_8", 50)[2]
    env = Goal1SwingupEnv(decimation=1, hold_s=4.0, duration_s=14.0, online_rate_guard=False,
                          online_tip_guard=False, record_series=True, cfg_dir=str(tmp_path))
    try:
        rec = run_episode(env, lambda o, i: i["expert_action"], seed=w["seed"], world=w)
    finally:
        env.close()
    assert rec["switch"] is not None and rec["flip_and_hold"]
