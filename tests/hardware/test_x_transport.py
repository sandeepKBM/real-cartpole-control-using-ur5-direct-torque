"""Tests for hardware/x_transport.py's start_q_rad plumbing -- fake RTDE
objects only, never opens a real socket.

Covers the new --start-q-rad support: pre-move validation (_validate_start_q_rad)
and that a caller-supplied pose actually reaches move_j instead of the
hardcoded default (HEIGHT_ALPHA_0_5_CLEARANCE_Q, since 2026-07-31 -- see
hardware/poses.py for why the default now includes the real-lab base
rotation).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from hardware.poses import HEIGHT_ALPHA_0_5_CLEARANCE_Q  # noqa: E402
from hardware.x_transport import _joint_move_ur5e_link, _validate_start_q_rad, run_x_transport  # noqa: E402
from hardware.link import UR5eLink  # noqa: E402

from _guard_profile_configs import legacy_tube_copy  # noqa: E402

# Live-torque modes read controller.safety before dispatch (workspace-volume refusal), so they need a
# real config; legacy_tube keeps the dispatch path under test unchanged.
LIVE_TORQUE_CONFIG = legacy_tube_copy(REPO_ROOT / "config" / "ur5e_mujoco_torque_osc_tuned.yaml")


ALPHA_0_1_Q = np.array([0.0, -1.423717, -0.240000, -1.453717, 0.0, 0.0], dtype=np.float64)


# --------------------------------------------------------------------------- #
# _validate_start_q_rad
# --------------------------------------------------------------------------- #
def test_validate_start_q_rad_accepts_good_pose():
    out = _validate_start_q_rad(ALPHA_0_1_Q)
    np.testing.assert_allclose(out, ALPHA_0_1_Q)


def test_validate_start_q_rad_rejects_wrong_shape():
    with pytest.raises(ValueError, match="6 elements"):
        _validate_start_q_rad(np.array([0.0, 1.0, 2.0]))


def test_validate_start_q_rad_rejects_non_finite():
    bad = ALPHA_0_1_Q.copy()
    bad[2] = float("nan")
    with pytest.raises(ValueError, match="NaN/Inf"):
        _validate_start_q_rad(bad)


def test_validate_start_q_rad_rejects_out_of_bounds():
    # A plausible degrees-instead-of-radians typo: 90 instead of ~1.57.
    bad = ALPHA_0_1_Q.copy()
    bad[1] = 90.0
    with pytest.raises(ValueError, match="exceeds absolute joint limits"):
        _validate_start_q_rad(bad)


# --------------------------------------------------------------------------- #
# _joint_move_ur5e_link -- caller-supplied target actually reaches move_j
# --------------------------------------------------------------------------- #
class _FakeReceiveSettling:
    """Reports getActualQ() == the last-commanded moveJ target, simulating
    an instantly-settling robot so the polling loop in _joint_move_ur5e_link
    returns immediately."""

    def __init__(self) -> None:
        self.q = [0.0, -1.57, 0.0, -1.57, 0.0, 0.0]
        self.qd = [0.0] * 6
        self.tcp_pose = [0.0, -0.234, 1.08, 0.0, 0.0, 0.0]

    def getActualQ(self):
        return list(self.q)

    def getActualQd(self):
        return list(self.qd)

    def getActualTCPPose(self):
        return list(self.tcp_pose)

    def getTimestamp(self):
        return 42.0

    def getSafetyStatusBits(self):
        return 1

    def disconnect(self):
        pass


class _FakeControlRecordingMoveJ:
    def __init__(self, receive: _FakeReceiveSettling) -> None:
        self._receive = receive
        self.move_j_calls: list[list[float]] = []

    def servoL(self, pose, speed, acceleration, time, lookahead_time, gain):
        raise AssertionError("servoL should not be called by _joint_move_ur5e_link")

    def moveJ(self, q, speed, acceleration):
        self.move_j_calls.append(list(q))
        self._receive.q = list(q)  # simulate instant settle
        return True

    def servoStop(self):
        pass

    def stopScript(self):
        pass

    def disconnect(self):
        pass


def _make_link_with_movej():
    receive = _FakeReceiveSettling()
    control = _FakeControlRecordingMoveJ(receive)
    link = UR5eLink(
        "127.0.0.1",
        125.0,
        receive_factory=lambda ip, freq: receive,
        control_factory=lambda ip, freq: control,
    )
    return link, control


def _legacy_preflight():
    """legacy_tube profile, no volume: the moveJ is allowed but nothing is spatially checked."""
    from hardware.workspace_guard import preflight_workspace

    return preflight_workspace(entry_point="test", cfg={"controller": {"safety": {"guard_profile": "legacy_tube"}}})


def test_joint_move_defaults_to_height_alpha_0_5():
    link, control = _make_link_with_movej()
    _joint_move_ur5e_link(link, motion_opt_in=True, workspace=_legacy_preflight())
    assert len(control.move_j_calls) == 1
    np.testing.assert_allclose(control.move_j_calls[0], HEIGHT_ALPHA_0_5_CLEARANCE_Q, atol=1e-9)


def test_joint_move_uses_caller_supplied_target():
    link, control = _make_link_with_movej()
    _joint_move_ur5e_link(link, motion_opt_in=True, target_q_rad=ALPHA_0_1_Q, workspace=_legacy_preflight())
    assert len(control.move_j_calls) == 1
    np.testing.assert_allclose(control.move_j_calls[0], ALPHA_0_1_Q, atol=1e-9)
    # sanity: not the default pose
    assert not np.allclose(control.move_j_calls[0], HEIGHT_ALPHA_0_5_CLEARANCE_Q, atol=1e-3)


def test_joint_move_requires_motion_opt_in():
    link, control = _make_link_with_movej()
    with pytest.raises(ValueError, match="motion_opt_in"):
        _joint_move_ur5e_link(link, motion_opt_in=False, target_q_rad=ALPHA_0_1_Q)
    assert control.move_j_calls == []


def test_joint_move_without_a_workspace_preflight_is_refused_before_connecting():
    link, control = _make_link_with_movej()
    with pytest.raises(ValueError, match="moveJ refused: no workspace preflight"):
        _joint_move_ur5e_link(link, motion_opt_in=True, target_q_rad=ALPHA_0_1_Q)
    assert control.move_j_calls == [] and not link.has_control


def _fk_consistent_receive(receive, q):
    """Make the fake report q and the FK flange pose as its RTDE TCP (offset 0)."""
    from controller_core.workspace_points import WorkspacePointModel
    from scipy.spatial.transform import Rotation

    p, R = WorkspacePointModel().flange(q)
    receive.q = list(q)
    receive.tcp_pose = list(p) + list(Rotation.from_matrix(R).as_rotvec())


def _box_preflight(**offsets):
    from hardware.workspace_guard import preflight_workspace

    o = dict(x_max=1.0, x_min=1.0, y_max=1.0, y_min=1.0, z_max=1.0, z_min=0.1)
    o.update(offsets)
    planes = [{"name": "x_max", "normal": [1, 0, 0], "offset_m": o["x_max"]},
              {"name": "x_min", "normal": [-1, 0, 0], "offset_m": o["x_min"]},
              {"name": "y_max", "normal": [0, 1, 0], "offset_m": o["y_max"]},
              {"name": "y_min", "normal": [0, -1, 0], "offset_m": o["y_min"]},
              {"name": "z_max", "normal": [0, 0, 1], "offset_m": o["z_max"]},
              {"name": "z_min", "normal": [0, 0, -1], "offset_m": o["z_min"]}]
    return preflight_workspace(entry_point="test", cfg={"controller": {"safety": {
        "guard_profile": "workspace", "workspace_volume": {"margin_m": 0.0, "planes": planes}}}})


def _path_crossing_plane():
    """(q_start, q_end, axis, offset): both ends inside a plane that the joint path between them crosses."""
    from controller_core.workspace_points import WorkspacePointModel, interpolate_joint_path

    pm = WorkspacePointModel()
    q0 = np.asarray(HEIGHT_ALPHA_0_5_CLEARANCE_Q, dtype=float)
    q1 = q0 + np.array([3.0, 0, 0, 0, 0, 0])
    for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
        n = np.zeros(3)
        n[axis] = sign
        sup = [float(np.max(pm.point_set(q).positions @ n + pm.point_set(q).radii)) for q in interpolate_joint_path(q0, q1)]
        if max(sup) > max(sup[0], sup[-1]) + 0.05:
            return q0, q1, n, 0.5 * (max(sup) + max(sup[0], sup[-1]))
    raise AssertionError("no crossing plane found")


def test_joint_move_refused_when_the_path_leaves_the_volume_even_with_both_ends_inside():
    q0, q1, n, offset = _path_crossing_plane()
    key = {(0, 1.0): "x_max", (0, -1.0): "x_min", (1, 1.0): "y_max", (1, -1.0): "y_min"}[
        (int(np.argmax(np.abs(n))), float(n[np.argmax(np.abs(n))]))]
    pre = _box_preflight(**{key: offset})
    from controller_core.workspace_points import WorkspacePointModel

    pm = WorkspacePointModel()
    assert pre.volume.check(pm.point_set(q0)).ok and pre.volume.check(pm.point_set(q1)).ok
    link, control = _make_link_with_movej()
    _fk_consistent_receive(link_receive(link), q0)
    with pytest.raises(ValueError, match="refused before sending moveJ: joint path sample"):
        _joint_move_ur5e_link(link, motion_opt_in=True, target_q_rad=q1, workspace=pre)
    assert control.move_j_calls == []


def test_joint_move_refused_when_rtde_tcp_disagrees_with_fk():
    pre = _box_preflight()
    link, control = _make_link_with_movej()
    q0 = np.asarray(HEIGHT_ALPHA_0_5_CLEARANCE_Q, dtype=float)
    rec = link_receive(link)
    _fk_consistent_receive(rec, q0)
    rec.tcp_pose[2] += 0.010   # 10 mm off FK
    with pytest.raises(ValueError, match="disagrees with it"):
        _joint_move_ur5e_link(link, motion_opt_in=True, target_q_rad=q0, workspace=pre)
    assert control.move_j_calls == []


def test_joint_move_inside_the_volume_is_sent():
    pre = _box_preflight()
    link, control = _make_link_with_movej()
    q0 = np.asarray(HEIGHT_ALPHA_0_5_CLEARANCE_Q, dtype=float)
    _fk_consistent_receive(link_receive(link), q0)
    _joint_move_ur5e_link(link, motion_opt_in=True, target_q_rad=q0 + np.array([0.1, 0, 0, 0, 0, 0]), workspace=pre)
    assert len(control.move_j_calls) == 1


def link_receive(link):
    return link._receive_factory("127.0.0.1", 125.0)


# --------------------------------------------------------------------------- #
# run_x_transport(control_mode="direct_torque", motion_opt_in=False) --
# guardrail-ordering regression test.
#
# Real bug found 2026-07-29: the direct_torque branch of run_x_transport()
# called UR5eDirectTorqueLink.connect() -- which unconditionally opens BOTH
# the RTDE receive AND control interfaces -- before motion_opt_in was ever
# checked, unlike the sibling position branch a few lines above (which never
# opens the control socket unless motion_opt_in is True). Not exploitable in
# practice because both real CLI callers already gate motion_opt_in at their
# own outer layer first, but this was a real, untested footgun at the
# library boundary. Fixed by checking motion_opt_in before connect() and
# calling connect(with_control=motion_opt_in).
# --------------------------------------------------------------------------- #
class _FakeDirectTorqueLink:
    """Records every call so the test can assert none of them fired."""

    def __init__(self, robot_ip: str, frequency_hz: float = 500.0) -> None:
        self.robot_ip = robot_ip
        self.frequency_hz = frequency_hz
        self.connect_calls: list[bool] = []
        self.direct_torque_calls = 0
        self.move_j_calls = 0
        self.safe_stop_calls = 0
        self.read_state_calls = 0

    def connect(self, *, with_control: bool = True) -> None:
        self.connect_calls.append(with_control)

    def read_state(self):
        self.read_state_calls += 1
        raise AssertionError("read_state() should never be reached when motion_opt_in is False")

    def direct_torque(self, tau_nm, *, friction_comp: bool = True) -> None:
        self.direct_torque_calls += 1

    def move_j(self, q_rad, *, speed_rad_s: float = 0.5, acceleration_rad_s2: float = 0.5) -> None:
        self.move_j_calls += 1

    def safe_stop(self, reason: str) -> None:
        self.safe_stop_calls += 1


def test_direct_torque_transport_blocks_before_connect_without_motion_opt_in(monkeypatch):
    fakes: list[_FakeDirectTorqueLink] = []

    def _factory(robot_ip: str, frequency_hz: float = 500.0):
        link = _FakeDirectTorqueLink(robot_ip, frequency_hz)
        fakes.append(link)
        return link

    monkeypatch.setattr("hardware.x_transport.UR5eDirectTorqueLink", _factory)

    with pytest.raises(ValueError, match="motion_opt_in"):
        run_x_transport(
            control_mode="direct_torque",
            robot_ip="127.0.0.1",
            config_path=LIVE_TORQUE_CONFIG,
            target_x_delta_m=0.02,
            move_duration_s=1.0,
            duration_s=2.0,
            output_dir=None,
            motion_opt_in=False,
        )

    assert len(fakes) == 1, "run_x_transport should construct exactly one UR5eDirectTorqueLink"
    fake = fakes[0]
    assert fake.connect_calls == [], "connect() must never be called when motion_opt_in is False"
    assert fake.read_state_calls == 0
    assert fake.direct_torque_calls == 0
    assert fake.move_j_calls == 0
    assert fake.safe_stop_calls == 0


def test_direct_torque_transport_connects_with_control_when_opted_in(monkeypatch):
    """Sanity check the positive path: when motion_opt_in is True, connect()
    is still called with with_control=True (i.e. this fix doesn't silently
    downgrade the real, opted-in case to a receive-only connection)."""
    fakes: list[_FakeDirectTorqueLink] = []

    def _factory(robot_ip: str, frequency_hz: float = 500.0):
        link = _FakeDirectTorqueLink(robot_ip, frequency_hz)
        fakes.append(link)
        return link

    monkeypatch.setattr("hardware.x_transport.UR5eDirectTorqueLink", _factory)

    # motion_opt_in=True proceeds past the guard into move_joints_to_pose /
    # run_x_transport_direct_torque, which need real RTDE machinery this fake
    # doesn't provide -- read_state() deliberately raises AssertionError
    # (never RTDEStateError) so any failure past connect() is unambiguous.
    with pytest.raises(AssertionError, match="should never be reached"):
        run_x_transport(
            control_mode="direct_torque",
            robot_ip="127.0.0.1",
            config_path=LIVE_TORQUE_CONFIG,
            target_x_delta_m=0.02,
            move_duration_s=1.0,
            duration_s=2.0,
            output_dir=None,
            motion_opt_in=True,
        )

    assert len(fakes) == 1
    assert fakes[0].connect_calls == [True], "connect(with_control=True) must still fire when opted in"


# --------------------------------------------------------------------------- #
# run_x_transport(control_mode="urscript") -- CartesianMoveLimits override
# dispatch. Real gap found 2026-07-30: run_urscript_x_transport's signature
# had no *_override kwargs at all, so the position/direct_torque branches'
# already-wired overrides were silently dropped for urscript mode. This
# checks the dispatch layer only (the override actually reaching
# CartesianMoveMonitor inside run_urscript_x_transport is covered by
# tests/hardware/test_deadline_and_staleness.py::
# test_urscript_move_limit_overrides_reach_cartesian_move_monitor).
# --------------------------------------------------------------------------- #
def test_run_x_transport_urscript_forwards_move_limit_overrides(monkeypatch):
    captured: dict[str, object] = {}

    def _fake_run_urscript_x_transport(**kwargs):
        captured.update(kwargs)
        from hardware.urscript_transport import UrscriptTransportResult

        return UrscriptTransportResult(
            ok=True, reason="", summary={"success": True}, script_path=None
        )

    monkeypatch.setattr(
        "hardware.x_transport.run_urscript_x_transport", _fake_run_urscript_x_transport
    )

    run_x_transport(
        control_mode="urscript",
        robot_ip="127.0.0.1",
        config_path=LIVE_TORQUE_CONFIG,
        target_x_delta_m=0.02,
        move_duration_s=1.0,
        duration_s=2.0,
        output_dir=None,
        motion_opt_in=True,
        max_tcp_accel_mps2_override=1.23,
        accel_gap_cycles_override=7,
        speed_lowpass_alpha_override=0.33,
        accel_max_consecutive_violations_override=4,
        accel_hard_multiple_override=6.5,
        speed_max_consecutive_violations_override=5,
        speed_hard_multiple_override=8.5,
    )

    assert captured["max_tcp_accel_mps2_override"] == 1.23
    assert captured["accel_gap_cycles_override"] == 7
    assert captured["speed_lowpass_alpha_override"] == 0.33
    assert captured["accel_max_consecutive_violations_override"] == 4
    assert captured["accel_hard_multiple_override"] == 6.5
    assert captured["speed_max_consecutive_violations_override"] == 5
    assert captured["speed_hard_multiple_override"] == 8.5


# --------------------------------------------------------------------------- #
# run_x_transport(control_mode="velocity") -- dispatch-level test only (the
# real speedL streaming loop is covered by tests/hardware/test_velocity_
# transport.py). Mirrors the urscript dispatch test above: patches both
# _joint_move_ur5e_link (so no real moveJ/RTDE machinery is needed) and
# run_x_transport_velocity, and checks the override kwargs reach it.
# --------------------------------------------------------------------------- #
def test_run_x_transport_velocity_forwards_move_limit_overrides(monkeypatch):
    captured: dict[str, object] = {}

    monkeypatch.setattr("hardware.x_transport._joint_move_ur5e_link", lambda *a, **k: None)

    def _fake_run_x_transport_velocity(link, **kwargs):
        captured.update(kwargs)
        from hardware.velocity_transport import VelocityTransportResult

        return VelocityTransportResult(ok=True, reason="", summary={"success": True}, trace_path=None)

    monkeypatch.setattr("hardware.x_transport.run_x_transport_velocity", _fake_run_x_transport_velocity)

    result = run_x_transport(
        control_mode="velocity",
        robot_ip="127.0.0.1",
        config_path=LIVE_TORQUE_CONFIG,
        target_x_delta_m=0.02,
        move_duration_s=1.0,
        duration_s=2.0,
        output_dir=None,
        motion_opt_in=True,
        max_tcp_accel_mps2_override=1.23,
        accel_gap_cycles_override=7,
        speed_lowpass_alpha_override=0.33,
        accel_max_consecutive_violations_override=4,
        accel_hard_multiple_override=6.5,
        speed_max_consecutive_violations_override=5,
        speed_hard_multiple_override=8.5,
    )

    assert captured["max_tcp_accel_mps2_override"] == 1.23
    assert captured["accel_gap_cycles_override"] == 7
    assert captured["speed_lowpass_alpha_override"] == 0.33
    assert captured["accel_max_consecutive_violations_override"] == 4
    assert captured["accel_hard_multiple_override"] == 6.5
    assert captured["speed_max_consecutive_violations_override"] == 5
    assert captured["speed_hard_multiple_override"] == 8.5
    assert result.ok is True
    assert result.control_mode == "velocity"
