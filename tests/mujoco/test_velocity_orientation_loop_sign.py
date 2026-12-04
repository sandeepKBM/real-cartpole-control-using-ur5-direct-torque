"""Closed-loop sign/frame test for CartesianVelocityController's orientation hold.

The commanded twist is a BASE-frame angular velocity (speedL convention); the raw
``swing_twist_axis_error`` is a desired->current rotation in the DESIRED tool frame. Before
the 2026-12-03 fix the loop used ``+kp_rot * e_b`` (positive feedback): a 0.1 rad orientation
perturbation about ANY base axis, either sign, grew to 2-3 rad at both GOAL1_W2NEG90_Q and the
old well-conditioned MEGA_SEARCH_WINNER_Q pose in every mode except ik_seeded.

The loop here is the repo's velocity-mode kinematic sim idea (qd = pinv(J) @ twist, Euler q),
started from a perturbed orientation with the position target held.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")

from controller_core.cartesian_velocity_controller import CartesianVelocityConfig  # noqa: E402
from controller_core.kinematics_utils import rotmat_to_quat  # noqa: E402
from hardware.poses import GOAL1_W2NEG90_Q, MEGA_SEARCH_WINNER_Q  # noqa: E402

from velocity_orientation_loop import Kin, rot_axis, run_loop  # noqa: E402

POSES = {"goal1_w2neg90": GOAL1_W2NEG90_Q, "old_well_conditioned": MEGA_SEARCH_WINNER_Q}
PERTURB_RAD = 0.1
DURATION_S = 6.0

# Modes whose task holds ALL three rotation axes: every axis must decay.
FULL_MODES = {
    "full_hold": dict(reduced_task_dims=False),
    "reduced_all3": dict(reduced_task_dims=True, task_dim_rx=True, task_dim_ry=True, task_dim_rz=True),
    "ik_seeded": dict(reduced_task_dims=False, ik_seeded_resolution=True),
}
# Modes that hold only base-Z rotation by design: rz must decay, others must not GROW.
RZ_MODES = {
    "reduced_rz": dict(reduced_task_dims=True),
    "split_base_wrist": dict(reduced_task_dims=False, split_base_wrist_task=True),
}


@pytest.fixture(scope="module")
def kin():
    return Kin()


def _cfg(**kw):
    return CartesianVelocityConfig(kp_rot=2.0, max_ang_speed_radps=0.5, **kw)


@pytest.mark.parametrize("pose", list(POSES))
@pytest.mark.parametrize("mode", list(FULL_MODES))
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("sign", [+1, -1])
def test_full_orientation_hold_decays_on_every_axis(kin, pose, mode, axis, sign):
    hist = run_loop(kin, _cfg(**FULL_MODES[mode]), POSES[pose], axis, sign * PERTURB_RAD, DURATION_S)
    norms = np.linalg.norm(hist, axis=1)
    assert norms[0] == pytest.approx(PERTURB_RAD, abs=1e-6)
    assert norms.max() <= PERTURB_RAD * 1.05, "orientation error grew"
    assert norms[-1] < 0.05 * PERTURB_RAD, f"did not decay: {norms[-1]:.4f}"


@pytest.mark.parametrize("pose", list(POSES))
@pytest.mark.parametrize("mode", list(RZ_MODES))
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("sign", [+1, -1])
def test_rz_only_modes_decay_rz_and_never_grow(kin, pose, mode, axis, sign):
    hist = run_loop(kin, _cfg(**RZ_MODES[mode]), POSES[pose], axis, sign * PERTURB_RAD, DURATION_S)
    norms = np.linalg.norm(hist, axis=1)
    assert norms.max() <= PERTURB_RAD * 1.05, "orientation error grew"
    if axis == 2:
        assert norms[-1] < 0.2 * PERTURB_RAD, f"rz perturbation did not decay: {norms[-1]:.4f}"
        assert abs(hist[-1, 2]) < 0.02 * PERTURB_RAD


@pytest.mark.parametrize("pose", list(POSES))
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_world_frame_error_matches_applied_world_rotation(kin, pose, axis):
    """e_w = R_des @ e_b is the base-frame rotation taking desired -> current (small angle)."""
    from controller_core.cartesian_velocity_controller.modes import world_frame_orientation_error

    q0 = POSES[pose]
    _, quat0, R0, _ = kin.fk(q0)
    theta = 0.02
    R_cur = rot_axis(axis, theta) @ R0  # rotated about the BASE axis
    e_w = world_frame_orientation_error(quat0, rotmat_to_quat(R_cur))
    expected = np.zeros(3)
    expected[axis] = theta
    np.testing.assert_allclose(e_w, expected, atol=2e-4)
