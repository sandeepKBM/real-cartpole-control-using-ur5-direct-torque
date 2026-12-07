"""Start-up clock wait BEFORE the pre-loop moveJ, and start-up limits parsed BEFORE connecting.

Offline, fakes only: no real RTDE class is constructed and no socket is opened.
* S1: a frozen stream at connect -> no moveJ / no zero-torque is sent, refusal summary
  (phase "startup"); frozen-first-then-live -> the moveJ proceeds.
* S2: a bad ``startup_clock_*`` YAML value fails before ``connect()`` is ever called.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from hardware import x_transport  # noqa: E402
from hardware.direct_torque_transport import run_x_transport_direct_torque  # noqa: E402
from hardware.joint_motion import move_joints_to_pose  # noqa: E402
from hardware.link import UR5eLink, UR5eState  # noqa: E402
from hardware.position_transport import run_x_transport_position  # noqa: E402
from hardware.safety import EStopLatch, UR5eSafetyLimits  # noqa: E402
from hardware.startup import StartupClockError  # noqa: E402
from hardware.urscript_transport import run_urscript_x_transport  # noqa: E402
from hardware.velocity_transport import run_x_transport_velocity  # noqa: E402
from hardware.workspace_guard import preflight_workspace  # noqa: E402
from hardware.x_transport import _joint_move_ur5e_link, run_x_transport  # noqa: E402

from _guard_profile_configs import config_copy_with_safety  # noqa: E402
from test_deadline_and_staleness import (  # noqa: E402
    CONFIG as DT_BASE_CONFIG,
    DEFAULT_CONFIG as UR_DEFAULT_CONFIG,
    _MockDTLink,
    _UrControl,
    _UrReceive,
    _patch_rtde,
)
from test_workspace_guard_paths import Q0, _cfg, _planes, _tcp_from_fk  # noqa: E402
import test_velocity_transport as tvt  # noqa: E402

SHORT = 0.05
PARAMS_SHORT = (3, SHORT)

SHORT_CONFIG = config_copy_with_safety(DT_BASE_CONFIG, "premove_short", startup_clock_timeout_s=SHORT)
BAD_CONFIG = config_copy_with_safety(DT_BASE_CONFIG, "premove_bad", startup_clock_advances=0)
UR_SHORT_CONFIG = config_copy_with_safety(UR_DEFAULT_CONFIG, "premove_ur_short", startup_clock_timeout_s=SHORT)
UR_BAD_CONFIG = config_copy_with_safety(UR_DEFAULT_CONFIG, "premove_ur_bad", startup_clock_timeout_s=99.0)
VEL_SHORT_CONFIG = config_copy_with_safety(tvt.CONFIG, "premove_vel_short", startup_clock_timeout_s=SHORT)
VEL_BAD_CONFIG = config_copy_with_safety(tvt.CONFIG, "premove_vel_bad", startup_clock_timeout_s=-1)


class _GatedDTLink:
    """Duck-typed direct-torque link for ``move_joints_to_pose``: scripted robot clock, records commands."""

    def __init__(self, q, *, frozen_first: int = 0, frozen_forever: bool = False) -> None:
        self.q = np.asarray(q, float)
        self._frozen_first = frozen_first
        self._forever = frozen_forever
        self._reads = 0
        self._ts = 10.0
        self.limits = UR5eSafetyLimits()
        self.torque_calls: list[np.ndarray] = []
        self.move_j_calls: list[np.ndarray] = []
        self.connect_calls = 0
        self.stops: list[str] = []

    def connect(self, *, with_control: bool = True) -> None:
        self.connect_calls += 1

    def read_state(self) -> UR5eState:
        self._reads += 1
        if not (self._forever or self._reads <= self._frozen_first):
            self._ts += 0.002
        return UR5eState(q=self.q.copy(), qd=np.zeros(6), tcp_pose=_tcp_from_fk(self.q),
                         host_stamp_ns=time.monotonic_ns(), robot_timestamp_s=self._ts, safety_status=None)

    def direct_torque(self, tau, friction_comp=True):
        self.torque_calls.append(np.asarray(tau, float))

    def move_j(self, q, speed_rad_s, acceleration_rad_s2):
        self.move_j_calls.append(np.asarray(q, float))
        self.q = np.asarray(q, float)

    def safe_stop(self, reason):
        self.stops.append(reason)


# --------------------------------------------------------------------------- #
# S1 -- joint_motion.move_joints_to_pose (the direct_torque pre-loop moveJ)
# --------------------------------------------------------------------------- #
def test_move_joints_frozen_stream_sends_no_zero_torque_and_no_movej():
    pre = preflight_workspace(entry_point="t", cfg=_cfg(_planes()))
    link, estop = _GatedDTLink(Q0, frozen_forever=True), EStopLatch()
    res = move_joints_to_pose(link, estop, target_q_rad=Q0 + np.array([0.1, 0, 0, 0, 0, 0]),
                              motion_opt_in=True, workspace=pre, startup_clock_params=PARAMS_SHORT)
    assert not res.ok and res.reason.startswith("refused to start: robot clock advanced 0/3")
    assert res.startup_clock["outcome"] == "timeout"
    assert link.torque_calls == [] and link.move_j_calls == []
    assert estop.tripped


def test_move_joints_frozen_first_then_live_proceeds():
    pre = preflight_workspace(entry_point="t", cfg=_cfg(_planes()))
    link, estop = _GatedDTLink(Q0, frozen_first=6), EStopLatch()
    res = move_joints_to_pose(link, estop, target_q_rad=Q0 + np.array([0.1, 0, 0, 0, 0, 0]),
                              motion_opt_in=True, workspace=pre, startup_clock_params=PARAMS_SHORT)
    assert res.ok, res.reason
    assert len(link.move_j_calls) == 1 and len(link.torque_calls) == 1
    assert res.startup_clock is None


def test_move_joints_without_startup_params_is_unchanged():
    pre = preflight_workspace(entry_point="t", cfg=_cfg(_planes()))
    link, estop = _GatedDTLink(Q0, frozen_forever=True), EStopLatch()  # clock ignored when no params
    res = move_joints_to_pose(link, estop, target_q_rad=Q0 + np.array([0.1, 0, 0, 0, 0, 0]),
                              motion_opt_in=True, workspace=pre)
    assert res.ok and len(link.move_j_calls) == 1


# --------------------------------------------------------------------------- #
# S1 -- x_transport.run_x_transport direct_torque (fake link injected, no RTDE)
# --------------------------------------------------------------------------- #
def _x_transport_dt(monkeypatch, link, config, tmp_path):
    monkeypatch.setattr(x_transport, "UR5eDirectTorqueLink", lambda robot_ip, frequency_hz: link)
    return run_x_transport(
        control_mode="direct_torque", robot_ip="127.0.0.1", config_path=config,
        target_x_delta_m=0.01, move_duration_s=0.1, duration_s=0.2, output_dir=tmp_path, motion_opt_in=True,
    )


def test_x_transport_direct_torque_frozen_at_connect_refuses_before_movej(tmp_path, monkeypatch):
    link = _GatedDTLink(Q0, frozen_forever=True)
    res = _x_transport_dt(monkeypatch, link, SHORT_CONFIG, tmp_path)
    assert res.ok is False
    assert link.connect_calls == 1  # connected, then refused
    assert link.torque_calls == [] and link.move_j_calls == []
    assert res.summary["phase"] == "startup"
    assert res.summary["startup_clock"]["outcome"] == "timeout"
    assert res.summary["startup_clock"]["timeout_s"] == SHORT  # YAML value reached the helper
    assert res.summary["termination_reason"].startswith("refused to start")
    assert link.stops and link.stops[0] == res.summary["termination_reason"]
    assert json.loads((tmp_path / "summary.json").read_text())["phase"] == "startup"


def test_x_transport_direct_torque_bad_yaml_fails_before_connect(tmp_path, monkeypatch):
    link = _GatedDTLink(Q0)
    with pytest.raises(ValueError, match="startup_clock_advances"):
        _x_transport_dt(monkeypatch, link, BAD_CONFIG, tmp_path)
    assert link.connect_calls == 0


# --------------------------------------------------------------------------- #
# S1 -- position/velocity pre-loop moveJ (UR5eLink with fake RTDE objects)
# --------------------------------------------------------------------------- #
class _MoveJReceive:
    def __init__(self, *, frozen_first: int = 0, frozen_forever: bool = False) -> None:
        self.q = [0.0, -1.57, 0.0, -1.57, 0.0, 0.0]
        self.tcp_pose = [0.0, -0.234, 1.08, 0.0, 0.0, 0.0]
        self._frozen_first, self._forever, self._reads, self._ts = frozen_first, frozen_forever, 0, 42.0

    def getActualQ(self):
        return list(self.q)

    def getActualQd(self):
        return [0.0] * 6

    def getActualTCPPose(self):
        return list(self.tcp_pose)

    def getTimestamp(self):
        self._reads += 1
        if not (self._forever or self._reads <= self._frozen_first):
            self._ts += 0.008
        return self._ts

    def getSafetyStatusBits(self):
        return 1

    def disconnect(self):
        pass


class _MoveJControl:
    def __init__(self, receive) -> None:
        self._receive = receive
        self.move_j_calls: list[list[float]] = []
        self.servo_calls = 0
        self.speed_calls = 0

    def moveJ(self, q, speed, acceleration):
        self.move_j_calls.append(list(q))
        if self._receive is not None:
            self._receive.q = list(q)
        return True

    def servoL(self, pose, speed, acceleration, time, lookahead_time, gain):
        self.servo_calls += 1

    def speedL(self, xd, acceleration, time):
        self.speed_calls += 1

    def servoStop(self):
        pass

    def speedStop(self, acceleration=10.0):
        pass

    def stopScript(self):
        pass

    def disconnect(self):
        pass


def _legacy_pre():
    return preflight_workspace(entry_point="t", cfg={"controller": {"safety": {"guard_profile": "legacy_tube"}}})


def _movej_link(receive):
    control = _MoveJControl(receive)
    link = UR5eLink("127.0.0.1", 125.0, receive_factory=lambda ip, f: receive, control_factory=lambda ip, f: control)
    return link, control


def test_joint_move_ur5e_link_frozen_stream_sends_no_movej():
    receive = _MoveJReceive(frozen_forever=True)
    link, control = _movej_link(receive)
    with pytest.raises(StartupClockError):
        _joint_move_ur5e_link(link, motion_opt_in=True, workspace=_legacy_pre(), startup_clock_params=PARAMS_SHORT)
    assert control.move_j_calls == []


def test_joint_move_ur5e_link_frozen_first_then_live_proceeds():
    receive = _MoveJReceive(frozen_first=6)
    link, control = _movej_link(receive)
    _joint_move_ur5e_link(link, motion_opt_in=True, workspace=_legacy_pre(), startup_clock_params=PARAMS_SHORT)
    assert len(control.move_j_calls) == 1


@pytest.mark.parametrize("mode", ["position", "velocity"])
def test_x_transport_servo_modes_frozen_at_connect_refuse_before_movej(tmp_path, monkeypatch, mode):
    receive = _MoveJReceive(frozen_forever=True)
    control = _MoveJControl(receive)
    monkeypatch.setattr(
        x_transport, "UR5eLink",
        lambda robot_ip, frequency_hz: UR5eLink(robot_ip, frequency_hz, receive_factory=lambda ip, f: receive,
                                                control_factory=lambda ip, f: control),
    )
    config = SHORT_CONFIG if mode == "position" else VEL_SHORT_CONFIG
    res = run_x_transport(
        control_mode=mode, robot_ip="127.0.0.1", config_path=config, target_x_delta_m=0.01,
        move_duration_s=0.1, duration_s=0.2, output_dir=tmp_path, motion_opt_in=True, shadow_osc=False,
    )
    assert res.ok is False
    assert control.move_j_calls == [] and control.servo_calls == 0 and control.speed_calls == 0
    assert res.summary["phase"] == "startup"
    assert res.summary["startup_clock"]["outcome"] == "timeout"
    assert res.summary["termination_reason"].startswith("refused to start")
    assert json.loads((tmp_path / "summary.json").read_text())["startup_clock"]["outcome"] == "timeout"


# --------------------------------------------------------------------------- #
# S1 -- urscript pre-loop moveJ
# --------------------------------------------------------------------------- #
class _UrControlMoveJ(_UrControl):
    def __init__(self) -> None:
        super().__init__()
        self.move_j_calls: list = []

    def moveJ(self, q, speed, acceleration):
        self.move_j_calls.append(list(q))
        return True


UR_Q = np.array([0.0, -0.835, -1.2, -0.985, 0.0, 0.0])  # what _UrReceive reports: moveJ "settles" at once


def _ur_run(receive, control, tmp_path, monkeypatch, config):
    _patch_rtde(monkeypatch, control, receive)
    return run_urscript_x_transport(
        robot_ip="127.0.0.1", config_path=config, target_x_delta_m=0.01, move_duration_s=0.1,
        duration_s=0.4, output_dir=tmp_path, motion_opt_in=True, skip_joint_move=False,
        joint_target_q=UR_Q, monitor_hz=200.0,
    )


def test_urscript_frozen_at_connect_sends_no_movej_and_no_script(tmp_path, monkeypatch):
    control = _UrControlMoveJ()
    res = _ur_run(_UrReceive(frozen_ts=True), control, tmp_path, monkeypatch, UR_SHORT_CONFIG)
    assert res.ok is False
    assert control.move_j_calls == [] and control.script_sent is False
    assert res.summary["phase"] == "startup" and res.summary["startup_clock"]["outcome"] == "timeout"
    assert json.loads((tmp_path / "summary.json").read_text())["phase"] == "startup"


def test_urscript_frozen_first_then_live_moveJ_proceeds(tmp_path, monkeypatch):
    control = _UrControlMoveJ()
    res = _ur_run(_UrReceive(frozen_first=6), control, tmp_path, monkeypatch, UR_DEFAULT_CONFIG)
    assert len(control.move_j_calls) == 1
    assert "stale_state" not in res.summary["termination_reason"]
    assert res.summary["startup_clock"]["outcome"] == "live"


# --------------------------------------------------------------------------- #
# S2 -- bad startup_clock_* YAML fails before any connection
# --------------------------------------------------------------------------- #
def test_direct_torque_bad_yaml_fails_before_connect(tmp_path):
    link = _MockDTLink(ts_start=5.0)
    calls = {"connect": 0}
    link.connect = lambda: calls.__setitem__("connect", calls["connect"] + 1)
    with pytest.raises(ValueError, match="startup_clock_advances"):
        run_x_transport_direct_torque(
            link,  # type: ignore[arg-type]
            config_path=BAD_CONFIG, target_x_delta_m=0.01, move_duration_s=0.1, duration_s=0.2,
            output_dir=tmp_path, motion_opt_in=True, record_latency=False, dynamics_source="rtde",
        )
    assert calls["connect"] == 0


def _counting_link():
    calls = {"receive": 0, "control": 0}

    def rf(ip, f):
        calls["receive"] += 1
        return _MoveJReceive()

    def cf(ip, f):
        calls["control"] += 1
        return _MoveJControl(None)

    return UR5eLink("127.0.0.1", 125.0, receive_factory=rf, control_factory=cf), calls


def test_position_bad_yaml_fails_before_connect(tmp_path):
    link, calls = _counting_link()
    with pytest.raises(ValueError, match="startup_clock_advances"):
        run_x_transport_position(link, config_path=BAD_CONFIG, target_x_delta_m=0.01, move_duration_s=0.1,
                                 duration_s=0.2, output_dir=tmp_path, motion_opt_in=True, rate_hz=125.0,
                                 shadow_osc=False)
    assert calls == {"receive": 0, "control": 0}


def test_velocity_bad_yaml_fails_before_connect(tmp_path):
    link, calls = _counting_link()
    with pytest.raises(ValueError, match="startup_clock_timeout_s"):
        run_x_transport_velocity(link, config_path=VEL_BAD_CONFIG, target_x_delta_m=0.01, move_duration_s=0.04,
                                 duration_s=0.08, output_dir=tmp_path, motion_opt_in=True, rate_hz=50.0)
    assert calls == {"receive": 0, "control": 0}


def test_urscript_bad_yaml_fails_before_any_rtde_object(tmp_path, monkeypatch):
    built: list[str] = []
    monkeypatch.setattr(
        "hardware.urscript_transport._load_rtde_classes",
        lambda: (lambda ip, f: built.append("control"), lambda ip, f: built.append("receive")),
    )
    with pytest.raises(ValueError, match="startup_clock_timeout_s"):
        run_urscript_x_transport(robot_ip="127.0.0.1", config_path=UR_BAD_CONFIG, target_x_delta_m=0.01,
                                 move_duration_s=0.1, duration_s=0.4, output_dir=tmp_path, motion_opt_in=True,
                                 skip_joint_move=True)
    assert built == []
