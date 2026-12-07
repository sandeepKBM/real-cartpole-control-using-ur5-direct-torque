"""Start-up wait for a live robot clock (``hardware/startup.py``) -- offline, fakes only.

Context: in 11 of 136 real direct_torque runs the robot timestamp did not advance for the
first 5 cycles and the (unchanged) ``StaleStateMonitor`` stopped the run before any motion.
Each real loop now waits for ``startup_clock_advances`` clock advances before it starts.

* helper unit tests use a fake clock/sleep (no real sleeping);
* per transport: a receive frozen for the first reads then advancing must START and not end on
  ``stale_state``; a clock frozen forever must REFUSE at start-up with zero command sent and
  ``summary.startup_clock.outcome == "timeout"``;
* the limits / YAML fields are parsed and validated.

Nothing here constructs a real RTDE class or touches a network.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from hardware.direct_torque_transport import run_x_transport_direct_torque  # noqa: E402
from hardware.link import RTDEStateError, UR5eLink, UR5eState  # noqa: E402
from hardware.motion import move_cartesian_bounded  # noqa: E402
from hardware.position_transport import run_x_transport_position  # noqa: E402
from hardware.safety import (  # noqa: E402
    CartesianMoveLimits,
    CartesianMoveMonitor,
    EStopLatch,
    StaleStateMonitor,
    UR5eSafetyLimits,
    validate_startup_clock,
)
from hardware.startup import (  # noqa: E402
    StartupClockError,
    wait_for_live_robot_clock,
    wait_for_live_robot_clock_from_limits,
)
from hardware.transport_common import safety_section_from_config  # noqa: E402
from hardware.urscript_transport import run_urscript_x_transport  # noqa: E402
from hardware.velocity_transport import run_x_transport_velocity  # noqa: E402

from _guard_profile_configs import config_copy_with_safety, legacy_tube_copy  # noqa: E402
from test_deadline_and_staleness import (  # noqa: E402
    _MockDTLink,
    _MotionControl,
    _MotionReceive,
    _PosControl,
    _PosReceive,
    _UrControl,
    _UrReceive,
    _patch_rtde,
    _pos_link,
)
import test_velocity_transport as tvt  # noqa: E402

FOREVER = 10**9
SHORT_TIMEOUT_S = 0.05

DT_CONFIG = legacy_tube_copy(REPO_ROOT / "config" / "ur5e_mujoco_torque_osc_tuned.yaml")
DT_CONFIG_SHORT = config_copy_with_safety(
    DT_CONFIG, "startup_short", startup_clock_timeout_s=SHORT_TIMEOUT_S
)
UR_CONFIG = legacy_tube_copy(REPO_ROOT / "config" / "ur5e_mujoco_torque_osc_tuned.yaml")
UR_CONFIG_SHORT = config_copy_with_safety(UR_CONFIG, "startup_short", startup_clock_timeout_s=SHORT_TIMEOUT_S)
VEL_CONFIG_SHORT = config_copy_with_safety(
    tvt.CONFIG, "startup_short", startup_clock_timeout_s=SHORT_TIMEOUT_S
)


# --------------------------------------------------------------------------- #
# Helper unit tests (fake clock, no real sleeping)
# --------------------------------------------------------------------------- #
class _FakeClock:
    def __init__(self) -> None:
        self.t = 100.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


class _ScriptedLink:
    """read_state() returns scripted robot timestamps (None = no clock); the last repeats."""

    def __init__(self, stamps, clock: _FakeClock | None = None, read_cost_s: float = 0.0) -> None:
        self._stamps = list(stamps)
        self.reads = 0
        self._clock = clock
        self._cost = read_cost_s

    def read_state(self) -> UR5eState:
        i = min(self.reads, len(self._stamps) - 1)
        self.reads += 1
        if self._clock is not None:
            self._clock.t += self._cost
        return UR5eState(
            q=np.zeros(6), qd=np.zeros(6), tcp_pose=np.zeros(6),
            host_stamp_ns=self.reads, robot_timestamp_s=self._stamps[i], safety_status=None,
        )


def test_helper_frozen_first_five_then_live_returns_newest_after_three_advances():
    clock = _FakeClock()
    link = _ScriptedLink([1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], clock)
    state, report = wait_for_live_robot_clock(
        link, min_advances=3, timeout_s=0.5, clock=clock, sleep=clock.sleep
    )
    assert state.robot_timestamp_s == 4.0  # the newest read when the 3rd advance landed, not a later one
    assert link.reads == 8
    assert report["outcome"] == "live"
    assert report["advances"] == 3 and report["reads"] == 8
    assert report["wait_ms"] == pytest.approx(7 * 0.002 * 1000.0)
    assert clock.sleeps == [0.002] * 7


def test_helper_never_advancing_raises_after_timeout_without_real_sleep():
    clock = _FakeClock()
    link = _ScriptedLink([7.0], clock)
    t_real = time.monotonic()
    with pytest.raises(StartupClockError) as ei:
        wait_for_live_robot_clock(link, min_advances=3, timeout_s=0.05, clock=clock, sleep=clock.sleep)
    assert time.monotonic() - t_real < 0.5  # fake clock: it did not really wait 0.05 s x anything
    assert isinstance(ei.value, RTDEStateError)
    assert str(ei.value) == "refused to start: robot clock advanced 0/3 times in 0.05 s"
    assert ei.value.report["outcome"] == "timeout"
    assert ei.value.report["advances"] == 0
    assert clock.t - 100.0 >= 0.05


def test_helper_partial_progress_is_reported_in_the_message():
    clock = _FakeClock()
    link = _ScriptedLink([1.0, 2.0, 2.0], clock)  # one advance, then frozen forever
    with pytest.raises(StartupClockError, match=r"advanced 1/3 times in 0\.02 s"):
        wait_for_live_robot_clock(link, min_advances=3, timeout_s=0.02, clock=clock, sleep=clock.sleep)


def test_helper_none_clock_returns_at_once_with_no_robot_clock():
    clock = _FakeClock()
    link = _ScriptedLink([None], clock)
    state, report = wait_for_live_robot_clock(
        link, min_advances=3, timeout_s=0.5, clock=clock, sleep=clock.sleep
    )
    assert link.reads == 1 and clock.sleeps == []
    assert state.robot_timestamp_s is None
    assert report["outcome"] == "no_robot_clock" and report["advances"] == 0


def test_helper_rtde_state_error_propagates_unchanged():
    class _Boom:
        def read_state(self):
            raise RTDEStateError("boom")

    with pytest.raises(RTDEStateError, match="^boom$") as ei:
        wait_for_live_robot_clock(_Boom(), min_advances=3, timeout_s=0.5)
    assert not isinstance(ei.value, StartupClockError)


def test_helper_uses_the_stale_monitors_advance_threshold():
    # A 1e-10 s creep is NOT an advance for StaleStateMonitor.record (needs > 1e-9); same here.
    clock = _FakeClock()
    link = _ScriptedLink([1.0 + k * 1e-10 for k in range(2000)], clock)
    with pytest.raises(StartupClockError):
        wait_for_live_robot_clock(link, min_advances=1, timeout_s=0.02, clock=clock, sleep=clock.sleep)


@pytest.mark.parametrize("bad", [dict(min_advances=0, timeout_s=0.5), dict(min_advances=3, timeout_s=0.0),
                                 dict(min_advances=3, timeout_s=float("nan"))])
def test_helper_rejects_bad_arguments(bad):
    with pytest.raises(ValueError):
        wait_for_live_robot_clock(_ScriptedLink([1.0]), **bad)


def test_from_limits_reads_link_limits_and_yaml_override():
    clock = _FakeClock()
    link = _ScriptedLink([1.0], clock)
    link.limits = UR5eSafetyLimits(startup_clock_advances=2, startup_clock_timeout_s=0.3)
    with pytest.raises(StartupClockError) as ei:
        wait_for_live_robot_clock_from_limits(link, {"startup_clock_timeout_s": 0.01})
    assert ei.value.report["min_advances"] == 2  # from the link's limits
    assert ei.value.report["timeout_s"] == 0.01  # YAML section overrides
    with pytest.raises(ValueError):
        wait_for_live_robot_clock_from_limits(link, {"startup_clock_advances": 0})


# --------------------------------------------------------------------------- #
# Limits fields + YAML (re-parse, assert the fields)
# --------------------------------------------------------------------------- #
def test_limits_defaults_and_validation():
    limits = UR5eSafetyLimits()
    assert limits.startup_clock_advances == 3 and limits.startup_clock_timeout_s == 0.5
    limits.validate()
    for field_name, bad in (("startup_clock_advances", 0), ("startup_clock_advances", 2.5),
                            ("startup_clock_advances", True), ("startup_clock_advances", None),
                            ("startup_clock_advances", "3"), ("startup_clock_advances", 101),
                            ("startup_clock_timeout_s", 0.0), ("startup_clock_timeout_s", True),
                            ("startup_clock_timeout_s", None), ("startup_clock_timeout_s", "0.5"),
                            ("startup_clock_timeout_s", 5.01), ("startup_clock_timeout_s", float("nan")),
                            ("startup_clock_timeout_s", -1.0), ("startup_clock_timeout_s", float("inf"))):
        with pytest.raises(ValueError, match="startup_clock"):
            replace(limits, **{field_name: bad}).validate()
    assert validate_startup_clock(3, 0.5) == (3, 0.5)


def test_yaml_fields_parse_and_bad_values_raise(tmp_path):
    good = config_copy_with_safety(DT_CONFIG, "startup_yaml", startup_clock_advances=5, startup_clock_timeout_s=0.25)
    section = safety_section_from_config(good)  # re-parse the written file
    assert section["startup_clock_advances"] == 5 and section["startup_clock_timeout_s"] == 0.25
    limits = UR5eSafetyLimits.startup_clock_from_section(section)
    assert (limits.startup_clock_advances, limits.startup_clock_timeout_s) == (5, 0.25)
    # other safety limits untouched
    assert limits.max_deadline_ms == UR5eSafetyLimits().max_deadline_ms
    # absent keys keep the defaults
    plain = UR5eSafetyLimits.startup_clock_from_section(safety_section_from_config(DT_CONFIG))
    assert (plain.startup_clock_advances, plain.startup_clock_timeout_s) == (3, 0.5)
    bad = config_copy_with_safety(DT_CONFIG, "startup_yaml_bad", startup_clock_advances=0)
    with pytest.raises(ValueError, match="startup_clock_advances"):
        UR5eSafetyLimits.startup_clock_from_section(safety_section_from_config(bad))
    bad = config_copy_with_safety(DT_CONFIG, "startup_yaml_bad2", startup_clock_timeout_s=-0.1)
    with pytest.raises(ValueError, match="startup_clock_timeout_s"):
        UR5eSafetyLimits.startup_clock_from_section(safety_section_from_config(bad))


def test_stale_state_monitor_is_unchanged():
    mon = StaleStateMonitor()
    assert mon.max_frozen_cycles == 5
    host, reason = 0, None
    for _ in range(6):
        host += 1_000_000
        reason = mon.record(50.0, host)
    assert reason is not None and "stale_state" in reason


# --------------------------------------------------------------------------- #
# motion.move_cartesian_bounded (servoL)
# --------------------------------------------------------------------------- #
class _CountingMotionControl(_MotionControl):
    def __init__(self) -> None:
        super().__init__()
        self.servo_calls = 0

    def servoL(self, pose, speed, acceleration, time, lookahead_time, gain):
        self.servo_calls += 1


def _motion_run(receive, tmp_path, *, short_timeout: bool = False):
    control = _CountingMotionControl()
    link = UR5eLink(
        "127.0.0.1", 1000.0,
        receive_factory=lambda ip, freq: receive,
        control_factory=lambda ip, freq: control,
    )
    if short_timeout:
        link.limits = replace(link.limits, startup_clock_timeout_s=SHORT_TIMEOUT_S)
    link.connect(with_control=True)
    monitor = CartesianMoveMonitor(
        CartesianMoveLimits(guard_profile="legacy_tube", max_tcp_speed_mps=1e3, max_tcp_accel_mps2=1e6,
                            max_waypoint_jump_m=1e3)
    )
    estop = EStopLatch()
    summary_path = tmp_path / "summary.json"
    result = move_cartesian_bounded(
        link, monitor, estop, axis_index=1, distance_m=0.0, motion_opt_in=True,
        duration_s=0.05, rate_hz=1000.0, summary_path=summary_path,
    )
    return result, control, estop, json.loads(summary_path.read_text())


def test_motion_starts_when_clock_frozen_for_first_reads(tmp_path):
    receive = _MotionReceive([0.0, 0.0, 0.5, 0.0, 0.0, 0.0], frozen_first=8)
    result, control, estop, summary = _motion_run(receive, tmp_path)
    assert "stale_state" not in (result.reason or ""), result.reason
    assert control.servo_calls > 0  # not asserting ok: hold-phase completion is load-sensitive on the mock
    assert summary["startup_clock"]["outcome"] == "live"
    assert summary["startup_clock"]["advances"] == 3


def test_motion_frozen_forever_refuses_at_startup(tmp_path):
    receive = _MotionReceive([0.0, 0.0, 0.5, 0.0, 0.0, 0.0], frozen_ts=True)
    result, control, estop, summary = _motion_run(receive, tmp_path, short_timeout=True)
    assert result.ok is False and result.stopped_early is True and result.waypoints_sent == 0
    assert result.reason.startswith("refused to start: robot clock advanced 0/3 times")
    assert control.servo_calls == 0
    assert estop.tripped is True
    assert summary["startup_clock"]["outcome"] == "timeout"
    assert summary["phase"] == "startup"
    assert summary["termination_reason"] == result.reason


# --------------------------------------------------------------------------- #
# position_transport (servoL)
# --------------------------------------------------------------------------- #
def _position_run(receive, tmp_path, config):
    control_holder: dict = {}

    def control_factory(ip, freq):
        control_holder["c"] = _PosControl(receive)
        return control_holder["c"]

    link = UR5eLink("127.0.0.1", 500.0, receive_factory=lambda ip, freq: receive, control_factory=control_factory)
    result = run_x_transport_position(
        link, config_path=config, target_x_delta_m=0.01, move_duration_s=0.1, duration_s=0.2,
        output_dir=tmp_path, motion_opt_in=True, rate_hz=500.0, shadow_osc=False,
    )
    return result, control_holder["c"]


@pytest.mark.hardware
def test_position_starts_when_clock_frozen_for_first_reads(tmp_path):
    from test_deadline_and_staleness import CONFIG

    result, control = _position_run(_PosReceive(frozen_first=8), tmp_path, CONFIG)
    assert "stale_state" not in result.summary["termination_reason"], result.summary["termination_reason"]
    assert control.servo_calls > 0  # not asserting ok: hold-phase completion is load-sensitive on the mock
    assert result.summary["startup_clock"]["outcome"] == "live"
    on_disk = json.loads((tmp_path / "summary.json").read_text())
    assert on_disk["startup_clock"]["outcome"] == "live"


@pytest.mark.hardware
def test_position_frozen_forever_refuses_at_startup(tmp_path):
    result, control = _position_run(
        _PosReceive(frozen_ts=True), tmp_path, config_copy_with_safety(
            legacy_tube_copy(REPO_ROOT / "config" / "ur5e_mujoco_torque_osc_tuned.yaml"),
            "startup_short_pos", startup_clock_timeout_s=SHORT_TIMEOUT_S),
    )
    assert result.ok is False
    assert control.servo_calls == 0
    assert result.summary["startup_clock"]["outcome"] == "timeout"
    assert result.summary["startup_clock"]["timeout_s"] == SHORT_TIMEOUT_S  # YAML reached the helper
    assert result.summary["phase"] == "startup"
    assert result.summary["termination_reason"].startswith("refused to start")
    assert json.loads((tmp_path / "summary.json").read_text())["startup_clock"]["outcome"] == "timeout"


# --------------------------------------------------------------------------- #
# velocity_transport (speedL)
# --------------------------------------------------------------------------- #
class _GatedVelReceive(tvt._FakeReceive):
    def __init__(self, *, frozen_first: int = 0, frozen_forever: bool = False) -> None:
        super().__init__()
        self._frozen_first = frozen_first
        self._forever = frozen_forever
        self._reads = 0

    def getTimestamp(self):
        self._reads += 1
        if self._forever or self._reads <= self._frozen_first:
            return self._ts
        self._ts += 0.008
        return self._ts


def _velocity_run(receive, tmp_path, config):
    control = tvt._FakeControl(receive)
    link = UR5eLink("127.0.0.1", 125.0, receive_factory=lambda ip, freq: receive,
                    control_factory=lambda ip, freq: control)
    result = run_x_transport_velocity(
        link, config_path=config, target_x_delta_m=0.01, move_duration_s=0.04, duration_s=0.08,
        output_dir=tmp_path, motion_opt_in=True, rate_hz=50.0,
    )
    return result, control


@pytest.mark.hardware
def test_velocity_starts_when_clock_frozen_for_first_reads(tmp_path):
    result, control = _velocity_run(_GatedVelReceive(frozen_first=8), tmp_path, tvt.CONFIG)
    assert "stale_state" not in result.summary["termination_reason"], result.summary["termination_reason"]
    assert control.speed_l_calls >= 2
    assert result.summary["startup_clock"]["outcome"] == "live"


@pytest.mark.hardware
def test_velocity_frozen_forever_refuses_at_startup(tmp_path):
    result, control = _velocity_run(_GatedVelReceive(frozen_forever=True), tmp_path, VEL_CONFIG_SHORT)
    assert result.ok is False
    assert control.speed_l_calls == 0
    assert result.summary["startup_clock"]["outcome"] == "timeout"
    assert result.summary["phase"] == "startup"
    assert result.summary["termination_reason"].startswith("refused to start")
    assert json.loads((tmp_path / "summary.json").read_text())["startup_clock"]["outcome"] == "timeout"


# --------------------------------------------------------------------------- #
# direct_torque_transport
# --------------------------------------------------------------------------- #
def _dt_run(link, tmp_path, config):
    return run_x_transport_direct_torque(
        link,  # type: ignore[arg-type]
        config_path=config, target_x_delta_m=0.01, move_duration_s=0.1, duration_s=0.2,
        output_dir=tmp_path, motion_opt_in=True, record_latency=False, dynamics_source="rtde",
    )


@pytest.mark.hardware
def test_direct_torque_starts_when_clock_frozen_for_first_reads(tmp_path):
    link = _MockDTLink(frozen_first=8, ts_start=5.0)
    result = _dt_run(link, tmp_path, DT_CONFIG)
    # Not asserting duration_complete: under host load the mock can hit a deadline / TCP-accel trip.
    assert "stale_state" not in result.summary["termination_reason"], result.summary["termination_reason"]
    assert len(link.torque_log) > 0
    assert result.summary["startup_clock"]["outcome"] == "live"
    assert json.loads((tmp_path / "summary.json").read_text())["startup_clock"]["advances"] == 3


@pytest.mark.hardware
def test_direct_torque_frozen_forever_refuses_at_startup(tmp_path):
    link = _MockDTLink(frozen_ts=True, ts_start=5.0)
    result = _dt_run(link, tmp_path, DT_CONFIG_SHORT)
    assert result.ok is False
    assert link.torque_log == []  # no torque command was ever sent
    assert result.summary["startup_clock"]["outcome"] == "timeout"
    assert result.summary["startup_clock"]["timeout_s"] == SHORT_TIMEOUT_S
    assert result.summary["phase"] == "startup"
    assert result.summary["termination_reason"].startswith("refused to start: robot clock advanced 0/3")
    assert link.safe_stop_reasons and link.safe_stop_reasons[0] == result.summary["termination_reason"]
    assert json.loads((tmp_path / "summary.json").read_text())["startup_clock"]["outcome"] == "timeout"


@pytest.mark.hardware
def test_direct_torque_no_robot_clock_starts_at_once(tmp_path):
    link = _MockDTLink(ts_start=None)
    result = _dt_run(link, tmp_path, DT_CONFIG)
    assert result.summary["startup_clock"]["outcome"] == "no_robot_clock"
    assert result.summary["startup_clock"]["reads"] == 1
    assert len(link.torque_log) > 0


# --------------------------------------------------------------------------- #
# urscript_transport (supervisor; the script is only sent after the start-up wait)
# --------------------------------------------------------------------------- #
def _ur_run(receive, tmp_path, monkeypatch, config):
    control = _UrControl()
    _patch_rtde(monkeypatch, control, receive)
    result = run_urscript_x_transport(
        robot_ip="127.0.0.1", config_path=config,
        target_x_delta_m=0.01, move_duration_s=0.1, duration_s=0.4,
        output_dir=tmp_path, motion_opt_in=True, skip_joint_move=True, monitor_hz=200.0,
    )
    return result, control


@pytest.mark.hardware
def test_urscript_starts_when_clock_frozen_for_first_reads(tmp_path, monkeypatch):
    result, control = _ur_run(_UrReceive(frozen_first=8), tmp_path, monkeypatch, UR_CONFIG)
    assert "stale_state" not in result.summary["termination_reason"], result.summary["termination_reason"]
    assert control.script_sent is True
    assert result.summary["startup_clock"]["outcome"] == "live"


@pytest.mark.hardware
def test_urscript_frozen_forever_refuses_at_startup(tmp_path, monkeypatch):
    result, control = _ur_run(_UrReceive(frozen_ts=True), tmp_path, monkeypatch, UR_CONFIG_SHORT)
    assert result.ok is False
    assert control.script_sent is False  # nothing was sent to the robot
    assert result.summary["startup_clock"]["outcome"] == "timeout"
    assert result.summary["phase"] == "startup"
    assert result.summary["termination_reason"].startswith("refused to start")
    assert control._stop_requested is True  # the existing finally path still sets the stop register
    assert json.loads((tmp_path / "summary.json").read_text())["startup_clock"]["outcome"] == "timeout"
