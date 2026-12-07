"""Unit tests for ``lambda_regularization_mode: per_block`` (2026-12-07).

Pure numpy. The Jacobian/mass matrices are the real Goal 1 values (ARM_Q0 with
wrist_2 = -90 deg, composed arm + 0.12 m realrod pendulum) and ARM_Q0 itself,
hardcoded; the reference Lambda is rebuilt here with plain numpy, independently
of the controller.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from controller_core.x_axis_cartesian_impedance import (  # noqa: E402
    CartesianImpedanceConfig,
    XAxisCartesianImpedanceController,
)
from tests.unit.test_nullspace_inertia_regularization import (  # noqa: E402
    REAL_POSE_J as ARM_Q0_J,
    REAL_POSE_M as ARM_Q0_M,
)

GOAL1_J = np.array([
    [3.184862454e-01, 8.612365069e-02, -1.634039532e-01, 6.027957641e-02, -6.981373945e-02, 5.551115123e-17],
    [-5.185578500e-01, 8.397930266e-02, -1.593354431e-01, 5.877870656e-02, 7.159638109e-02, 5.551115123e-17],
    [0.000000000e+00, 5.936158115e-01, 3.503897657e-01, 1.136285014e-01, -2.650311443e-09, 3.469446952e-18],
    [0.000000000e+00, -6.981373973e-01, -6.981373973e-01, -6.981373973e-01, -7.081673548e-01, -1.053716094e-01],
    [0.000000000e+00, 7.159638081e-01, 7.159638081e-01, 7.159638081e-01, -6.905350638e-01, -1.027479790e-01],
    [1.000000000e+00, 0.000000000e+00, -2.775557562e-17, 5.551115123e-17, -1.471744654e-01, 9.891105483e-01],
])
GOAL1_M = np.array([
    [1.674570706e+00, -2.213244309e-01, 1.195720657e-01, -2.599984149e-03, -3.379014356e-02, -4.898529306e-05],
    [-2.213244309e-01, 1.904734018e+00, 5.075145851e-01, 1.155511140e-01, 4.972353447e-03, 2.539517575e-03],
    [1.195720657e-01, 5.075145851e-01, 7.622921052e-01, 6.196451861e-02, 3.313269007e-03, -7.957689711e-04],
    [-2.599984149e-03, 1.155511140e-01, 6.196451861e-02, 1.295648970e-01, 8.576216157e-04, 1.607392733e-03],
    [-3.379014356e-02, 4.972353447e-03, 3.313269007e-03, 8.576216157e-04, 1.105140014e-01, 1.742990058e-05],
    [-4.898529306e-05, 2.539517575e-03, -7.957689711e-04, 1.607392733e-03, 1.742990058e-05, 1.011580456e-01],
])
Q_GOAL1 = np.array([-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206])


def _cfg(**kw) -> CartesianImpedanceConfig:
    base = dict(
        tau_max_nm=np.full(6, 1e6),
        kp_x=400.0, kd_x=40.0, kp_y=80.0, kd_y=15.0, kp_z=120.0, kd_z=20.0,
        kp_rot=0.0, kd_rot=10.0, kp_posture=25.0, kd_posture=6.0, kd_joint=4.0,
        lambda_regularization=0.1, jacobian_singular_cond_max=1.0e18,
        task_space_inertia_shaping=True, nullspace_posture=True,
    )
    base.update(kw)
    return CartesianImpedanceConfig(**base)


def _state(q, J, M, *, dq=0.0, target_dx=0.02, w=0.1):
    q = np.asarray(q, dtype=np.float64) + dq
    return {
        "time": 0.0, "q": q, "qd": np.zeros(6),
        "ee_pos": np.array([0.4, 0.1, 0.5]), "ee_quat": np.array([1.0, 0.0, 0.0, 0.0]),
        "ee_lin_vel": np.zeros(3), "ee_ang_vel": np.array([w, -w, 0.5 * w]),
        "target_x": 0.4 + target_dx, "jacobian": J.copy(), "mass_matrix": M.copy(),
    }


def _run(cfg, q, J, M, **kw):
    ctl = XAxisCartesianImpedanceController(cfg)
    ctl.reset_from_state(_state(q, J, M, target_dx=0.0, w=0.0))
    return ctl.compute(_state(q, J, M, **kw))


def _a(J, M):
    return J @ np.linalg.inv(M) @ J.T


def _eps_ref(a, ratio=0.01, floor=1e-4, ceiling=0.1):
    e = np.empty(6)
    for sl in (slice(0, 3), slice(3, 6)):
        e[sl] = min(max(ratio * np.linalg.eigvalsh(a[sl, sl]).max(), floor), ceiling)
    return e


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
_LIMITS = {"torque_limits_initial": {n: 100.0 for n in (
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")}}


def test_default_is_scalar_and_parses_per_block():
    assert CartesianImpedanceConfig().lambda_regularization_mode == "scalar"
    cfg = CartesianImpedanceConfig.from_controller_yaml_section(dict(_LIMITS))
    assert cfg.lambda_regularization_mode == "scalar"
    cfg = CartesianImpedanceConfig.from_controller_yaml_section(
        {**_LIMITS, "lambda_regularization_mode": "Per_Block", "lambda_block_eps_ratio": 0.02,
         "lambda_block_eps_floor": 3e-4}
    )
    assert cfg.lambda_regularization_mode == "per_block"
    assert cfg.lambda_block_eps_ratio == 0.02 and cfg.lambda_block_eps_floor == 3e-4


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="per_block"):
        CartesianImpedanceConfig.from_controller_yaml_section({**_LIMITS, "lambda_regularization_mode": "perblock"})


# --------------------------------------------------------------------------- #
# default path
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("J,M", [(GOAL1_J, GOAL1_M), (ARM_Q0_J, ARM_Q0_M)])
def test_scalar_mode_is_bit_identical_to_unset(J, M):
    unset = _run(_cfg(), Q_GOAL1, J, M, dq=0.05)
    explicit = _run(_cfg(lambda_regularization_mode="scalar", lambda_block_eps_ratio=0.5), Q_GOAL1, J, M, dq=0.05)
    for f in ("tau", "tau_task_nominal", "tau_posture", "wrench"):
        assert np.array_equal(getattr(unset, f), getattr(explicit, f)), f
    assert unset.lambda_regularization_effective == explicit.lambda_regularization_effective == 0.1


def test_scalar_mode_matches_independent_scalar_reference():
    out = _run(_cfg(), Q_GOAL1, GOAL1_J, GOAL1_M, dq=0.05)
    lam = np.linalg.inv(_a(GOAL1_J, GOAL1_M) + 0.1 * np.eye(6))
    np.testing.assert_allclose(out.tau_task_nominal, GOAL1_J.T @ (lam @ out.wrench), rtol=1e-10, atol=1e-10)


# --------------------------------------------------------------------------- #
# per_block numbers
# --------------------------------------------------------------------------- #
def test_per_block_wrench_lambda_matches_reference_and_is_near_true_inverse_at_goal1():
    a = _a(GOAL1_J, GOAL1_M)
    out = _run(_cfg(lambda_regularization_mode="per_block"), Q_GOAL1, GOAL1_J, GOAL1_M, dq=0.05)
    lam = np.linalg.inv(a + np.diag(_eps_ref(a)))
    np.testing.assert_allclose(out.tau_task_nominal, GOAL1_J.T @ (lam @ out.wrench), rtol=1e-9, atol=1e-9)
    true = np.linalg.inv(a)
    assert lam[0, 0] == pytest.approx(true[0, 0], rel=0.04)       # 6.237 vs 6.395
    assert np.linalg.inv(a + 0.1 * np.eye(6))[0, 0] < 0.65 * true[0, 0]  # scalar: 3.83
    # rotation block keeps exactly today's eps (the scalar is the ceiling)
    np.testing.assert_allclose(_eps_ref(a)[3:], 0.1)
    assert out.lambda_regularization_effective == pytest.approx(0.1)


def test_per_block_translation_leak_is_small_at_goal1():
    a = _a(GOAL1_J, GOAL1_M)

    def leak(eps):
        return np.linalg.norm((np.diag(eps) @ np.linalg.inv(a + np.diag(eps)))[:3, :3], 2)

    assert leak(np.full(6, 0.1)) > 0.4
    assert leak(_eps_ref(a)) < 0.03


def test_per_block_controller_projector_leaks_little_translation_acceleration():
    """Closed check through compute(): a posture torque projected by the controller
    must produce (almost) no task-space translational acceleration."""
    a_inv = np.linalg.inv(GOAL1_M)
    dq = np.array([0.0, 0.1, -0.1, 0.05, 0.0, 0.0])
    res = {}
    for mode in ("scalar", "per_block"):
        out = _run(_cfg(lambda_regularization_mode=mode, kp_posture=25.0), Q_GOAL1, GOAL1_J, GOAL1_M, dq=dq, w=0.0)
        raw = 25.0 * (Q_GOAL1 - (Q_GOAL1 + dq))
        acc_proj = (GOAL1_J @ a_inv @ out.tau_posture)[:3]
        acc_raw = (GOAL1_J @ a_inv @ raw)[:3]
        res[mode] = np.linalg.norm(acc_proj) / np.linalg.norm(acc_raw)
    assert res["scalar"] > 0.2
    assert res["per_block"] < 0.05


def test_per_block_stays_bounded_at_the_wrist_singularity():
    a = _a(ARM_Q0_J, ARM_Q0_M)
    eps = _eps_ref(a)
    lam_b = np.linalg.inv(a + np.diag(eps))
    lam_s = np.linalg.inv(a + 0.1 * np.eye(6))
    assert np.all(np.isfinite(lam_b))
    assert np.max(np.abs(np.diag(lam_b))) < 1.0 / 1e-4          # hard floor bound
    assert np.max(np.abs(np.diag(lam_b))) < 25.0                # measured 19.6 vs scalar 5.99
    assert np.max(np.abs(np.diag(lam_b))) > np.max(np.abs(np.diag(lam_s)))
    out = _run(_cfg(lambda_regularization_mode="per_block"), Q_GOAL1, ARM_Q0_J, ARM_Q0_M, dq=0.05)
    assert np.all(np.isfinite(out.tau)) and out.lambda_regularization_effective <= 0.1


def test_floor_bounds_a_rank_lost_block():
    a = np.diag([1e-9, 1e-9, 1e-9, 5.0, 5.0, 5.0])
    ctl = XAxisCartesianImpedanceController(_cfg(lambda_regularization_mode="per_block"))
    eps = ctl._per_block_lambda_eps(a)
    np.testing.assert_allclose(eps[:3], 1e-4)
    np.testing.assert_allclose(eps[3:], 0.05)


# --------------------------------------------------------------------------- #
# refusals
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("other", [
    {"lambda_adaptive_regularization": True},
    {"wrench_lambda_adaptive_regularization": True},
    {"svd_singularity_filtering": True},
])
def test_incompatible_flags_raise(other):
    cfg = _cfg(lambda_regularization_mode="per_block", **other)
    with pytest.raises(ValueError, match="mutually exclusive"):
        _run(cfg, Q_GOAL1, GOAL1_J, GOAL1_M)


def test_non_six_row_task_raises():
    cfg = _cfg(lambda_regularization_mode="per_block", split_base_wrist_task=True,
               split_base_wrist_active_joints=(0, 1, 2))
    with pytest.raises(ValueError, match="6-row"):
        _run(cfg, Q_GOAL1, GOAL1_J, GOAL1_M)


# --------------------------------------------------------------------------- #
# scope: which Lambda gets the per-block eps
# --------------------------------------------------------------------------- #
_SCOPE_LIMITS = {"torque_limits_initial": {n: 100.0 for n in (
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")}}
_DQ = np.array([0.0, 0.1, -0.1, 0.05, 0.0, 0.0])


def test_scope_default_is_both_and_parse_is_strict():
    assert CartesianImpedanceConfig().lambda_block_scope == "both"
    for v in ("both", "wrench", "projector"):
        cfg = CartesianImpedanceConfig.from_controller_yaml_section({**_SCOPE_LIMITS, "lambda_block_scope": v})
        assert cfg.lambda_block_scope == v
    with pytest.raises(ValueError, match="lambda_block_scope"):
        CartesianImpedanceConfig.from_controller_yaml_section({**_SCOPE_LIMITS, "lambda_block_scope": "proj"})


def test_scope_projector_leaves_the_wrench_law_bit_identical_to_scalar():
    sc = _run(_cfg(), Q_GOAL1, GOAL1_J, GOAL1_M, dq=_DQ)
    pr = _run(_cfg(lambda_regularization_mode="per_block", lambda_block_scope="projector"),
              Q_GOAL1, GOAL1_J, GOAL1_M, dq=_DQ)
    assert np.array_equal(sc.tau_task_nominal, pr.tau_task_nominal)
    assert not np.array_equal(sc.tau_posture, pr.tau_posture)


def test_scope_wrench_leaves_the_projector_bit_identical_to_scalar():
    sc = _run(_cfg(), Q_GOAL1, GOAL1_J, GOAL1_M, dq=_DQ)
    wr = _run(_cfg(lambda_regularization_mode="per_block", lambda_block_scope="wrench"),
              Q_GOAL1, GOAL1_J, GOAL1_M, dq=_DQ)
    assert np.array_equal(sc.tau_posture, wr.tau_posture)
    assert not np.array_equal(sc.tau_task_nominal, wr.tau_task_nominal)
