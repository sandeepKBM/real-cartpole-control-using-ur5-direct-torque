"""``x_line_cylinder`` workspace volume in the MuJoCo sims: the Goal 1 cascade sim and the RL swing-up env.

The tool point is the flange origin (``attachment_site`` = MuJoCo ``ee_pos``); the cylinder is centred on
it at the start state, before the first step. Run in the mujoco_ur5e env."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("mujoco")
pytest.importorskip("pinocchio")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from controller_core.workspace_points import PendulumGeometry, WorkspacePointModel  # noqa: E402
from tools.diagnostics.pendulum_goal1_cascade_sim import (  # noqa: E402
    make_rig,
    run_goal1_cascade_sim,
)

MODELRATE = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate.yaml"
CYLINDER = {
    "kind": "x_line_cylinder", "radius_m": 0.10, "x_half_length_m": 0.40,
    "anchor": "start_tool_point", "points": ["tool"],
}


@pytest.fixture(scope="module")
def rig():
    return make_rig()


def _run(rig, **kw):
    return run_goal1_cascade_sim(
        rig["model"], hanging_angle=rig["hanging_angle"], inverted_angle=rig["inverted_angle"],
        constants=rig["constants"], arm_q=rig["arm_q"], **kw,
    )


def test_cascade_sim_anchors_on_the_start_tool_point_and_does_not_trip_at_rest(rig):
    out = _run(rig, duration_s=0.3, workspace_volume=dict(CYLINDER))
    assert not out["guard_fired"], out.get("guard_reason")
    c = out["conditions"]
    assert c["workspace_volume"] == CYLINDER | {"frame": "base"}
    anchor = np.asarray(c["workspace_anchor_m"])
    fk = WorkspacePointModel(pendulum=PendulumGeometry.from_section({})).point_set(rig["arm_q"], rig["hanging_angle"])
    assert np.linalg.norm(anchor - fk.get("flange")) < 5e-3  # MuJoCo attachment_site vs the shared FK flange
    assert c["workspace_min_clearance_m"] > 0.05  # the arm holds still at the centre of the 10 cm tube


def test_cascade_sim_trips_on_the_axial_limit_with_the_volume_reason(rig):
    # the swing-up's X kick travels ~0.15 m: a +-1 cm axial limit must trip, on |dx| and not radially
    out = _run(rig, duration_s=6.0, hold_s=0.0, workspace_volume=dict(CYLINDER, x_half_length_m=0.01))
    assert out["guard_fired"]
    reason = out["guard_reason"]
    assert "x_line_cylinder" in reason and "tool point flange" in reason and "(limit 0.0100 m)" in reason, reason
    assert out["steps_completed"] > 0  # anchored at the start: a start-centred cylinder does not trip at step 0


def test_config_driven_cylinder_reaches_the_sim_monitor(rig):
    out = _run(rig, duration_s=0.2, config_path=MODELRATE)
    assert out["conditions"]["workspace_volume"]["kind"] == "x_line_cylinder"
    assert out["conditions"]["workspace_anchor_m"] is not None
    assert not out["guard_fired"]


def test_default_configs_without_a_volume_are_unchanged(rig):
    out = _run(rig, duration_s=0.1)
    assert out["conditions"]["workspace_volume"] is None and out["conditions"]["workspace_anchor_m"] is None


def test_rl_env_cylinder_is_opt_in_and_trips_as_a_guard_outcome():
    pytest.importorskip("gymnasium")
    from rl_swingup import worlds as W
    from rl_swingup.env import Goal1SwingupEnv

    world = W.validation_worlds("V1_delay3_latU2_8", 50)[2]
    plain = Goal1SwingupEnv(decimation=5, history_k=4, hold_s=0.0, duration_s=6.0, online_rate_guard=True)
    assert plain.workspace_volume is None  # default behaviour unchanged
    plain.close()
    e = Goal1SwingupEnv(
        decimation=5, history_k=4, hold_s=0.0, duration_s=12.0, online_rate_guard=True,
        workspace_volume=dict(CYLINDER, x_half_length_m=0.01),
    )
    try:
        e.reset(seed=50002, options={"world": world})
        term = trunc = False
        info = {}
        for _ in range(400):
            _, _, term, trunc, info = e.step(np.array([e.last_info["expert_action"]], np.float32))
            if term or trunc:
                break
        assert term and info["outcome"] == "guard", info.get("outcome")
        assert "x_line_cylinder" in info["guard"]["reason"]
    finally:
        e.close()


def test_rl_env_inner_config_source_has_no_volume():
    # the env's inner configs are written from tuned_v2 (not the two configs that carry the cylinder)
    from tools.diagnostics import goal1_osc_gain_search as gs

    base = yaml.safe_load(Path(gs.TUNED_V2).read_text())
    assert base["controller"]["safety"]["workspace_volume"] is None
