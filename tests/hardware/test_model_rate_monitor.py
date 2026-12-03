"""CartesianMoveMonitor with ``tcp_rate_source: model`` (v = J(q) qd), pure numpy.

The finite-difference path is covered by test_hardware_safety.py; these tests pin the model path:
rest -> exactly zero, constant velocity -> zero accel, a known accel ramp, the TCP-vs-reference-point
lever arm, and fail-closed behaviour. The monitor's wall clock is replaced so elapsed time is exactly
the dt each test passes, independent of machine load.
"""

from __future__ import annotations

import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from hardware.safety import (  # noqa: E402
    MAX_MODEL_POINT_OFFSET_M,
    CartesianMoveLimits,
    CartesianMoveMonitor,
    ModelRateUnavailableError,
    rate_fields_from_section,
    require_jacobian_for_model_rate,
    validated_tcp_rate_source,
)

DT = 0.002
POSE0 = np.array([0.4, -0.2, 0.3, 0.0, 0.0, 0.0])
#: Joints 0..2 move the point along base X/Y/Z, joints 3..5 rotate it about X/Y/Z.
J_ID = np.eye(6)


@pytest.fixture
def fake_clock(monkeypatch):
    clock = {"ns": 0}
    monkeypatch.setattr("hardware.safety.time", types.SimpleNamespace(monotonic_ns=lambda: clock["ns"]))
    return clock


def _limits(**kw) -> CartesianMoveLimits:
    base = dict(
        tcp_rate_source="model",
        max_tcp_speed_mps=0.1,
        max_tcp_accel_mps2=1.0,
        speed_max_consecutive_violations=3,
        accel_max_consecutive_violations=3,
        speed_hard_multiple=5.0,
        accel_hard_multiple=5.0,
        qd_max_radps=3.0,
    )
    base.update(kw)
    return CartesianMoveLimits(**base)


def _monitor(limits, *, reference=None, pose=POSE0):
    mon = CartesianMoveMonitor(limits)
    ref = pose[:3] if reference is None else reference
    mon.set_start(pose, move_axis_index=0, model_reference_position=ref)
    return mon


def _step(mon, clock, *, qd, pose=POSE0, jacobian=J_ID, dt=DT):
    clock["ns"] += int(round(dt * 1e9))
    return mon.check(
        q=np.zeros(6), qd=qd, tcp_pose=pose, target_tcp_pose=POSE0, orientation_error_rad=0.0,
        axis_target_moving=True, dt_s=dt, jacobian=jacobian,
    )


# ---------------------------------------------------------------- config surface
def test_default_is_finite_difference_and_unknown_source_rejected():
    assert CartesianMoveLimits().tcp_rate_source == "finite_difference"
    assert validated_tcp_rate_source(None) == "finite_difference"
    assert validated_tcp_rate_source(" MODEL ") == "model"
    with pytest.raises(ValueError, match="tcp_rate_source"):
        CartesianMoveLimits(tcp_rate_source="kalman")
    assert rate_fields_from_section({}) == {"tcp_rate_source": "finite_difference"}
    assert rate_fields_from_section({"tcp_rate_source": "model"}) == {"tcp_rate_source": "model"}


# ---------------------------------------------------------------- estimator values
def test_rest_is_exactly_zero_even_with_position_noise_that_trips_finite_difference(fake_clock):
    """RTDE reports qd == 0 at rest; position jitter (here 20 um, alternating) must not matter."""
    rng = np.random.default_rng(0)
    noisy = [POSE0 + np.concatenate([rng.normal(0.0, 2e-5, 3), np.zeros(3)]) for _ in range(200)]

    mon = _monitor(_limits(accel_max_consecutive_violations=1))
    for pose in noisy:
        d = _step(mon, fake_clock, qd=np.zeros(6), pose=pose)
        assert d.ok, d.reason
        assert d.details["tcp_speed_mps"] == 0.0
        assert d.details["tcp_accel_mps2"] in (None, 0.0)

    fd = CartesianMoveMonitor(_limits(tcp_rate_source="finite_difference", accel_max_consecutive_violations=1))
    fd.set_start(POSE0, move_axis_index=0)
    tripped = [not _step(fd, fake_clock, qd=np.zeros(6), pose=pose, jacobian=None).ok for pose in noisy]
    assert any(tripped), "the same jitter should trip the finite-difference accel guard (control case)"


def test_constant_velocity_gives_exact_speed_and_zero_accel(fake_clock):
    qd = np.array([0.03, -0.04, 0.0, 0.0, 0.0, 0.0])  # 0.05 m/s
    mon = _monitor(_limits(accel_gap_cycles=5))
    for _ in range(20):
        d = _step(mon, fake_clock, qd=qd)
        assert d.ok
        assert d.details["tcp_speed_mps"] == pytest.approx(0.05, abs=1e-12)
        assert d.details["tcp_accel_mps2"] in (None, pytest.approx(0.0, abs=1e-12))


@pytest.mark.parametrize("gap", [1, 2, 5])
def test_known_accel_ramp_is_recovered_exactly(fake_clock, gap):
    a = 0.6  # m/s^2 along base X, under the 1.0 limit
    mon = _monitor(_limits(accel_gap_cycles=gap))
    accels = []
    for k in range(1, 40):
        d = _step(mon, fake_clock, qd=np.array([a * k * DT, 0, 0, 0, 0, 0]))
        assert d.ok, d.reason
        if d.details["tcp_accel_mps2"] is not None:
            accels.append(d.details["tcp_accel_mps2"])
    assert len(accels) == 39 - gap
    np.testing.assert_allclose(accels, a, rtol=1e-9)


def test_accel_over_limit_trips_after_consecutive_cycles_and_hard_multiple_trips_at_once(fake_clock):
    a = 2.0  # 2x the 1.0 limit, under the 5x hard ceiling
    mon = _monitor(_limits())
    results = [_step(mon, fake_clock, qd=np.array([a * k * DT, 0, 0, 0, 0, 0])) for k in range(1, 6)]
    # cycle 1: no accel yet; cycles 2,3 violate; cycle 4 is the 3rd consecutive violation -> trip
    assert [r.ok for r in results[:3]] == [True, True, True]
    assert not results[3].ok and "TCP acceleration" in results[3].reason and "3 consecutive" in results[3].reason

    mon = _monitor(_limits())
    _step(mon, fake_clock, qd=np.zeros(6))
    d = _step(mon, fake_clock, qd=np.array([6.0 * DT, 0, 0, 0, 0, 0]))  # 6 m/s^2 >= 5x hard ceiling
    assert not d.ok and "TCP acceleration 6.0000" in d.reason


def test_speed_ema_and_speed_trip(fake_clock):
    mon = _monitor(_limits(speed_limit_lowpass_alpha=0.5))
    d1 = _step(mon, fake_clock, qd=np.array([0.2, 0, 0, 0, 0, 0]))
    assert d1.details["tcp_speed_mps"] == pytest.approx(0.2)
    d2 = _step(mon, fake_clock, qd=np.zeros(6))
    assert d2.details["tcp_speed_mps"] == pytest.approx(0.1)

    mon = _monitor(_limits(speed_max_consecutive_violations=1))
    d = _step(mon, fake_clock, qd=np.array([0.0, 0.11, 0, 0, 0, 0]))
    assert not d.ok and "TCP speed 0.1100 m/s > 0.1 m/s" in d.reason


def test_joint_speed_guard_is_unchanged_under_model(fake_clock):
    mon = _monitor(_limits(qd_max_radps=1.0))
    d = _step(mon, fake_clock, qd=np.array([0, 0, 0, 1.2, 0, 0]))
    assert not d.ok and "|qd| > 1.0 rad/s" in d.reason


# ---------------------------------------------------------------- measured point (TCP vs reference)
def test_tcp_point_velocity_includes_lever_arm_from_reference_point(fake_clock):
    """Reference point 30 mm below the TCP along base Z (tool frame == base frame here); a pure
    rotation about base X at w gives |v_tcp| = w * 0.03 and v_tcp = w x r."""
    ref = POSE0[:3] - np.array([0.0, 0.0, 0.03])
    mon = _monitor(_limits(), reference=ref)
    w = 2.0
    d = _step(mon, fake_clock, qd=np.array([0, 0, 0, w, 0, 0]))
    assert d.details["tcp_speed_mps"] == pytest.approx(w * 0.03, rel=1e-12)
    v = mon.model_point_velocity(qd=np.array([0, 0, 0, w, 0, 0]), tcp_pose=POSE0, jacobian=J_ID)
    np.testing.assert_allclose(v, np.cross([w, 0, 0], [0, 0, 0.03]), atol=1e-15)


def test_offset_is_fixed_in_the_tool_frame_and_rotates_with_the_tool(fake_clock):
    ref = POSE0[:3] - np.array([0.0, 0.0, 0.03])
    mon = _monitor(_limits(), reference=ref)
    # tool rotated +90 deg about base X: the tool-frame +Z offset now points along base -Y
    rotated = POSE0.copy()
    rotated[3:] = [np.pi / 2, 0.0, 0.0]
    v = mon.model_point_velocity(qd=np.array([0, 0, 0, 0, 0, 1.0]), tcp_pose=rotated, jacobian=J_ID)
    np.testing.assert_allclose(v, np.cross([0, 0, 1.0], [0, -0.03, 0]), atol=1e-12)


# ---------------------------------------------------------------- fail closed
def test_model_without_jacobian_capability_refused_at_construction():
    with pytest.raises(ModelRateUnavailableError, match="cannot supply a verified Jacobian"):
        CartesianMoveMonitor(_limits(), jacobian_available=False)
    with pytest.raises(ModelRateUnavailableError):
        require_jacobian_for_model_rate("model", jacobian_available=False, entry_point="x")
    # finite_difference never needs J
    CartesianMoveMonitor(_limits(tcp_rate_source="finite_difference"), jacobian_available=False)
    require_jacobian_for_model_rate("finite_difference", jacobian_available=False, entry_point="x")


def test_model_set_start_requires_a_sane_reference_position():
    mon = CartesianMoveMonitor(_limits())
    with pytest.raises(ModelRateUnavailableError, match="model_reference_position"):
        mon.set_start(POSE0, move_axis_index=0)
    with pytest.raises(ModelRateUnavailableError, match="3 finite numbers"):
        mon.set_start(POSE0, move_axis_index=0, model_reference_position=[0.0, np.nan, 0.0])
    far = POSE0[:3] + np.array([MAX_MODEL_POINT_OFFSET_M + 0.01, 0.0, 0.0])
    with pytest.raises(ModelRateUnavailableError, match="TCP setting or the FK model is wrong"):
        mon.set_start(POSE0, move_axis_index=0, model_reference_position=far)


@pytest.mark.parametrize(
    "bad_jacobian, match",
    [
        (None, "no Jacobian supplied"),
        (np.eye(3), r"Jacobian shape \(3, 3\) != \(6, 6\)"),
        (np.full((6, 6), np.nan), "NaN/Inf"),
    ],
)
def test_missing_or_bad_jacobian_per_cycle_trips(fake_clock, bad_jacobian, match):
    mon = _monitor(_limits())
    d = _step(mon, fake_clock, qd=np.zeros(6), jacobian=bad_jacobian)
    assert not d.ok
    assert "tcp_rate_source=model" in d.reason
    import re

    assert re.search(match, d.reason)


def test_finite_difference_path_ignores_a_supplied_jacobian(fake_clock):
    """Passing J under finite_difference must not change a single decision."""
    lim = _limits(tcp_rate_source="finite_difference", accel_max_consecutive_violations=1)
    poses = [POSE0 + np.array([1e-4 * k * k, 0, 0, 0, 0, 0]) for k in range(30)]
    out = []
    for jac in (None, J_ID):
        mon = CartesianMoveMonitor(lim)
        mon.set_start(POSE0, move_axis_index=0)
        out.append([(d.ok, d.reason, d.details) for d in (
            _step(mon, fake_clock, qd=np.zeros(6), pose=p, jacobian=jac) for p in poses)])
    assert out[0] == out[1]


def test_replace_keeps_the_source_validated():
    lim = replace(CartesianMoveLimits(), tcp_rate_source="Model")
    assert lim.tcp_rate_source == "model"
