"""Row order and reference point of the local Jacobians used by ``tcp_rate_source: model``.

The model rate guard computes v = J[:3] qd (+ w x r). That is only right if rows 0:3 are the LINEAR
velocity of the FK site, in the same frame as FK position. Checked against a central finite difference
of FK position, for both local providers (MuJoCo-backed and Pinocchio-backed), and the TCP-point
velocity the monitor computes is checked against a finite difference of FK of an offset point.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

pytest.importorskip("mujoco")
pytest.importorskip("pinocchio")

from controller_core.kinematics_utils import quat_to_rotmat, rotmat_to_quat  # noqa: E402
from hardware.local_dynamics import LocalMujocoDynamics, LocalPinocchioFastDynamics  # noqa: E402
from hardware.safety import CartesianMoveLimits, CartesianMoveMonitor  # noqa: E402

GOAL1_Q = np.array([-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206])
#: Real PolyScope TCP measured from outputs/real_pendulum/state_noise_goal1_still.jsonl: the RTDE TCP
#: sits at this offset in the MJCF attachment_site frame (|r| = 30.4 mm).
TCP_OFFSET_IN_SITE = np.array([0.00171, -0.00162, 0.0303])


@pytest.fixture(scope="module")
def mj():
    return LocalMujocoDynamics()


@pytest.fixture(scope="module")
def pin_dyn():
    return LocalPinocchioFastDynamics()


def _samples(n=8, seed=0):
    rng = np.random.default_rng(seed)
    out = [(GOAL1_Q, rng.normal(0.0, 1.0, 6))]
    for _ in range(n):
        out.append((rng.uniform(-3.0, 3.0, 6), rng.normal(0.0, 1.0, 6)))
    return out


@pytest.mark.parametrize("provider", ["mj", "pin_dyn"])
def test_linear_rows_are_first_and_match_fk_finite_difference(provider, request, mj):
    dyn = request.getfixturevalue(provider)
    h = 1e-6
    for q, qd in _samples():
        fd = (mj.site_position(q + h * qd) - mj.site_position(q - h * qd)) / (2 * h)
        J = dyn.jacobian(q)
        np.testing.assert_allclose(J[:3] @ qd, fd, atol=1e-7)
        # the angular rows are NOT the linear velocity (guards against a silent [w; v] ordering)
        assert np.max(np.abs(J[3:] @ qd - fd)) > 1e-2


@pytest.mark.parametrize("provider", ["mj", "pin_dyn"])
def test_angular_rows_match_rotation_finite_difference(provider, request, mj):
    dyn = request.getfixturevalue(provider)
    h = 1e-6
    for q, qd in _samples(seed=1):
        R_plus = quat_to_rotmat(mj.fk_and_jacobian(q + h * qd)[1])
        R_minus = quat_to_rotmat(mj.fk_and_jacobian(q - h * qd)[1])
        R = quat_to_rotmat(mj.fk_and_jacobian(q)[1])
        W = (R_plus - R_minus) / (2 * h) @ R.T  # skew(w) in the world frame
        w_fd = np.array([W[2, 1], W[0, 2], W[1, 0]])
        np.testing.assert_allclose(dyn.jacobian(q)[3:] @ qd, w_fd, atol=1e-6)


def test_pinocchio_site_position_matches_mujoco(mj, pin_dyn):
    for q, _ in _samples(seed=2):
        np.testing.assert_allclose(pin_dyn.site_position(q), mj.site_position(q), atol=1e-12)


def _rotvec(R):
    w, x, y, z = rotmat_to_quat(R)
    if w < 0:
        w, x, y, z = -w, -x, -y, -z
    s = np.linalg.norm([x, y, z])
    return np.zeros(3) if s < 1e-12 else np.array([x, y, z]) / s * 2.0 * np.arctan2(s, w)


@pytest.mark.parametrize("provider", ["mj", "pin_dyn"])
def test_monitor_measures_the_tcp_point_not_the_flange(provider, request, mj):
    """With tcp_pose = the PolyScope TCP (30 mm past the site), the monitor's model velocity equals the
    finite difference of FK of that offset point -- i.e. v_tcp = v_site + w x r, not v_site."""
    dyn = request.getfixturevalue(provider)
    h = 1e-6

    def tcp_pose(q):
        p, quat, _ = mj.fk_and_jacobian(q)
        R = quat_to_rotmat(quat)
        return np.concatenate([p + R @ TCP_OFFSET_IN_SITE, _rotvec(R)])

    mon = CartesianMoveMonitor(CartesianMoveLimits(tcp_rate_source="model"))
    for q, qd in _samples(seed=3):
        pose = tcp_pose(q)
        mon.set_start(pose, move_axis_index=0, model_reference_position=dyn.site_position(q))
        v = mon.model_point_velocity(qd=qd, tcp_pose=pose, jacobian=dyn.jacobian(q))
        fd = (tcp_pose(q + h * qd)[:3] - tcp_pose(q - h * qd)[:3]) / (2 * h)
        np.testing.assert_allclose(v, fd, atol=1e-7)
        v_site = dyn.jacobian(q)[:3] @ qd
        assert np.linalg.norm(v - v_site) > 1e-3  # the lever arm is really there
