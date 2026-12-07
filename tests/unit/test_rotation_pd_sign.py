"""Rotation-PD sign/frame fix (2026-12-07).

``orientation_error_vec_wxyz`` returns the desired->current rotation in the DESIRED BODY
frame, so ``kp_rot * e`` was positive feedback in the wrong frame.
``orientation_error_world_restoring`` returns the world-frame restoring error ``-delta`` and
every rotation-PD consumer uses it unless ``rotation_pd_legacy_sign`` is set (old behaviour,
bit-for-bit).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from controller_core.hard_constraint_qp import HardYConstraintQPConfig, HardYConstraintQPController  # noqa: E402
from controller_core.kinematics_utils import (  # noqa: E402
    orientation_error_vec_wxyz,
    orientation_error_world_restoring,
    quat_multiply_wxyz,
    quat_to_rotmat,
)
from controller_core.torque_task_qp import TorqueTaskQPConfig, TorqueTaskQPController  # noqa: E402
from controller_core.x_axis_cartesian_impedance import (  # noqa: E402
    CartesianImpedanceConfig,
    XAxisCartesianImpedanceController,
)
from controller_core.x_task_yz_corridor_qp.config import XTaskYZCorridorQPConfig  # noqa: E402
from controller_core.x_task_yz_corridor_qp.controller import XTaskYZCorridorQPController  # noqa: E402
from tests.unit.test_x_task_yz_corridor_qp import make_state as corridor_state  # noqa: E402


def _axis_quat(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate([[np.cos(angle / 2.0)], np.sin(angle / 2.0) * axis])


DES = [
    _axis_quat([1, 0, 0], 0.0),
    _axis_quat([0.3, -0.5, 0.8], 1.1),
    _axis_quat([0, 1, 0], -2.0),
    _axis_quat([1, 1, 1], 2.7),
]
AXES = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]


def _rotated(q_des, delta):
    """q_cur = exp(delta) * q_des  (delta is a WORLD-frame rotation vector)."""
    delta = np.asarray(delta, dtype=np.float64)
    ang = float(np.linalg.norm(delta))
    return quat_multiply_wxyz(_axis_quat(delta / ang, ang), q_des)


@pytest.mark.parametrize("q_des", DES)
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("ang", [0.01, -0.02])
def test_world_restoring_error_equals_minus_delta(q_des, axis, ang):
    delta = axis * ang
    q_cur = _rotated(q_des, delta)
    e = orientation_error_world_restoring(q_des, q_cur)
    np.testing.assert_allclose(e, -delta, atol=1e-6)
    e_b = orientation_error_vec_wxyz(q_des, q_cur)
    assert np.isclose(np.linalg.norm(e), np.linalg.norm(e_b), atol=1e-12)
    # the legacy body-frame error is R_des^T delta (documents the original frame error)
    np.testing.assert_allclose(e_b, quat_to_rotmat(q_des).T @ delta, atol=1e-6)


# ----------------------------------------------------------------------------- consumers
_TAU = np.array([150.0, 150.0, 150.0, 28.0, 28.0, 28.0])


def _gains(**kw):
    d = dict(
        kp_x=400.0, kd_x=40.0, kp_y=80.0, kd_y=15.0, kp_z=120.0, kd_z=20.0,
        kp_rot=100.0, kd_rot=0.0, kp_posture=0.0, kd_posture=0.0, kd_joint=0.0,
        tau_max_nm=_TAU,
    )
    d.update(kw)
    return d


def _imp_state(quat):
    return {
        "time": 0.0,
        "q": np.array([-0.7, -0.9, -1.2, -0.8, 0.2, 0.0]),
        "qd": np.zeros(6),
        "ee_pos": np.array([0.0, 0.0, 0.5]),
        "ee_quat": np.asarray(quat, dtype=np.float64),
        "ee_lin_vel": np.zeros(3),
        "ee_ang_vel": np.zeros(3),
        "target_x": 0.0,
        "target_x_vel": 0.0,
        "jacobian": np.eye(6),
        "mass_matrix": np.eye(6) * 2.0,
        "gravity_torque": np.zeros(6),
    }


def _moment(ctrl, q_des, q_cur):
    ctrl.reset_from_state(_imp_state(q_des))
    out = ctrl.compute(_imp_state(q_cur))
    return np.asarray(out.wrench, dtype=np.float64)[3:6]


CONSUMERS = [
    ("osc", CartesianImpedanceConfig, XAxisCartesianImpedanceController),
    ("torque_qp", TorqueTaskQPConfig, TorqueTaskQPController),
    ("hard_y_qp", HardYConstraintQPConfig, HardYConstraintQPController),
]


@pytest.mark.parametrize("name,cfg_cls,ctrl_cls", CONSUMERS)
@pytest.mark.parametrize("q_des", DES)
@pytest.mark.parametrize("axis", AXES)
def test_consumer_moment_opposes_rotation_error(name, cfg_cls, ctrl_cls, q_des, axis):
    delta = axis * 0.05
    q_cur = _rotated(q_des, delta)
    m_fix = _moment(ctrl_cls(cfg_cls(**_gains())), q_des, q_cur)
    # world-frame moment = -kp * delta (restoring, in the frame omega lives in)
    np.testing.assert_allclose(m_fix, -100.0 * delta, atol=1e-3)
    assert float(m_fix @ delta) < 0.0
    m_old = _moment(ctrl_cls(cfg_cls(**_gains(), rotation_pd_legacy_sign=True)), q_des, q_cur)
    e_b = orientation_error_vec_wxyz(q_des, q_cur)
    np.testing.assert_array_equal(m_old, 100.0 * e_b)  # legacy exact: kp_rot * e_b


def test_wrist_orientation_task_uses_fixed_error():
    q_des = DES[1]
    q_cur = _rotated(q_des, np.array([0.0, 0.05, 0.0]))
    taus = {}
    for legacy in (False, True):
        cfg = CartesianImpedanceConfig(
            **_gains(kp_rot=0.0), wrist_orientation_task=True, kp_rot_wrist=50.0,
            rotation_pd_legacy_sign=legacy,
        )
        c = XAxisCartesianImpedanceController(cfg)
        c.reset_from_state(_imp_state(q_des))
        out = c.compute(_imp_state(q_cur))
        taus[legacy] = np.asarray(out.tau_orient_wrist if hasattr(out, "tau_orient_wrist") else out.tau_command)
    assert not np.allclose(taus[False], taus[True])


def _corridor_cfg(**over):
    base = yaml.safe_load(
        open(ROOT / "config/ur5e_mujoco_torque_x_task_yz_corridor_qp_inplane_drive.yaml")
    )["controller"]
    base = dict(base)
    base["manipulability_cbf"] = False
    base.update(over)
    return XTaskYZCorridorQPConfig.from_controller_yaml_section(base)


def test_corridor_qp_rot_rows_restoring_and_legacy_exact():
    cfg_f = _corridor_cfg()
    cfg_l = _corridor_cfg(rotation_pd_legacy_sign=True)
    assert cfg_f.rotation_pd_legacy_sign is False
    assert cfg_l.rotation_pd_legacy_sign is True
    q_des = np.array([1.0, 0, 0, 0])
    q_cur = _rotated(q_des, np.array([0.0, 0.0, 0.05]))
    rows = {}
    for tag, cfg in (("fix", cfg_f), ("old", cfg_l)):
        cfg.kp_rot = 100.0
        cfg.kd_rot = 0.0
        ctrl = XTaskYZCorridorQPController(cfg)
        st0 = corridor_state(ee_pos=(0.4, -0.2, 0.3), target_x=0.4)
        ctrl.reset_from_state(st0)
        st1 = dict(st0)
        st1["ee_quat"] = q_cur
        out = ctrl.compute(st1)
        rows[tag] = np.asarray(out.wrench_reduced, dtype=np.float64)
    # R_des = I here, so e_w = -e_b exactly: the rotation rows flip sign
    np.testing.assert_allclose(rows["fix"][-3:], -rows["old"][-3:], atol=1e-9)
    assert rows["fix"][-1] < 0.0 < rows["old"][-1]


# ----------------------------------------------------------------------------- config key
@pytest.mark.parametrize(
    "cfg_cls",
    [CartesianImpedanceConfig, TorqueTaskQPConfig, HardYConstraintQPConfig, XTaskYZCorridorQPConfig],
)
def test_yaml_key_parses_on_every_config_class(cfg_cls):
    base = yaml.safe_load(open(ROOT / "config/ur5e_mujoco_torque_osc_tuned_friction_ff.yaml"))["controller"]
    assert cfg_cls.from_controller_yaml_section(dict(base)).rotation_pd_legacy_sign is False
    on = dict(base)
    on["rotation_pd_legacy_sign"] = True
    assert cfg_cls.from_controller_yaml_section(on).rotation_pd_legacy_sign is True


def test_cartesian_velocity_controller_already_restoring():
    # The velocity controller was fixed 2026-12-03 (w_cmd = -kp_rot * e_w); untouched here.
    from controller_core.cartesian_velocity_controller.modes import world_frame_orientation_error

    q_des = DES[1]
    delta = np.array([0.03, -0.02, 0.04])
    e_w = world_frame_orientation_error(q_des, _rotated(q_des, delta))
    assert float(e_w @ delta) > 0.0  # e_w ~ +delta there, so w_cmd = -kp * e_w restores
