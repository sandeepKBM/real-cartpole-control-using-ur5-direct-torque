"""Regression tests for the offline-review fixes to the real-arm loops (items 1-8).

Everything here is fakes and mocks: no RTDE object is ever constructed, no network, no robot IP.
Each test fails on the pre-fix code and passes after.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from controller_core.cartpole.real_contracts import EncoderSample  # noqa: E402
from controller_core.cartpole.velocity_estimators import CausalLSSlope  # noqa: E402
from controller_core.workspace_volume import XLineCylinderVolume, anchor_volume_from_points  # noqa: E402
from hardware import pendulum_osc_transport as pot  # noqa: E402
from hardware import x_transport as xt  # noqa: E402
from hardware.direct_torque_link import UR5eDirectTorqueLink  # noqa: E402
from hardware.joint_motion import move_joints_to_pose  # noqa: E402
from hardware.link import RTDEStateError, UR5eLink  # noqa: E402
from hardware.motion import move_cartesian_bounded  # noqa: E402
from hardware.pendulum_encoder import PendulumSensorLimits, PendulumSensorMonitor  # noqa: E402
from hardware.safety import (  # noqa: E402
    CartesianMoveLimits,
    CartesianMoveMonitor,
    EStopLatch,
    is_robot_safety_normal,
)
from hardware.velocity_transport import run_x_transport_velocity  # noqa: E402
from hardware.workspace_guard import WorkspacePreflight, point_model_from_config  # noqa: E402

import test_pendulum_osc_transport as tp  # noqa: E402
import test_velocity_transport as tv  # noqa: E402
from _guard_profile_configs import legacy_tube_copy  # noqa: E402

pytestmark = pytest.mark.hardware

_SC = {"n_ok": 0, "n_bad_checksum": 0, "n_lost": 0, "n_resets": 0, "reader_alive": True, "reader_error": None}


# ---------------------------------------------------------------- item 1: spikes inside a drained batch
class _ListSensor:
    def __init__(self):
        self.ring: list = []
        self._latest = None

    def push(self, s):
        self.ring.append(s)
        self._latest = s

    def latest(self):
        return self._latest

    def drain(self):
        out, self.ring = self.ring, []
        return out

    def stats(self):
        return dict(_SC)


class _Cal:
    def theta_sim(self, c):
        return c * 2 * np.pi / 16384

    def thetadot_sim(self, r):
        return r * 2 * np.pi / 16384


def _sample(seq, counts):
    return EncoderSample(seq=seq, t_ard_us=seq * 1000, t_rx_ns=time.monotonic_ns(), pos14=counts % 16384,
                         counts_unwrapped=counts, ok=True)


def test_item1_spike_not_last_in_batch_trips_monitor():
    sensor = _ListSensor()
    mon = PendulumSensorMonitor(PendulumSensorLimits(), armed=True)
    feed = pot._EncoderFeed(sensor, CausalLSSlope(n=8), _Cal(), [])
    seq = 0
    trip = None
    for cyc in range(40):
        for j in range(2):  # 1 kHz encoder into a 500 Hz loop
            seq += 1
            counts = 3000 if (cyc == 20 and j == 0) else 1000  # one-sample spike, NOT the latest
            sensor.push(_sample(seq, counts))
        latest, _ = feed.poll()
        r = feed.record_new(mon, time.monotonic_ns(), sensor.stats(), latest)
        if r and trip is None:
            trip = (cyc, r)
    assert trip is not None and trip[0] == 20 and "non-physical jump" in trip[1]


class _SpikeBatchSensor(tp.FakeSensor):
    """Exactly two fresh samples per drain(); the spike is the FIRST of one batch (latest() is clean)."""

    def __init__(self, spike_drain_call):
        super().__init__()
        self.n_drain = 0
        self.seq = 0
        self._last = None
        self.spike_drain_call = spike_drain_call

    def _mk(self, counts):
        self.seq += 1
        s = EncoderSample(seq=self.seq, t_ard_us=self.seq * 1000, t_rx_ns=time.monotonic_ns(),
                          pos14=counts % 16384, counts_unwrapped=counts)
        self._last = s
        return s

    def latest(self):
        return self._last if self.started else None

    def drain(self):
        self.n_drain += 1
        spike = self.n_drain == self.spike_drain_call
        return [self._mk(2000 if spike else 0), self._mk(0)]


def _fk():
    d = tp.LocalMujocoDynamics()
    return lambda q: np.asarray(d.fk_and_jacobian(q)[0], dtype=np.float64)


def test_item1_loop_trips_on_spike_inside_batch_before_more_torque(tmp_path):
    fk = _fk()
    link = tp.make_link(fk)
    sensor = _SpikeBatchSensor(spike_drain_call=700)
    res = tp.run("r2_damp", link, sensor, tp.CONFIG, tmp_path, dyn=tp.LocalPinocchioFastDynamics(), fk=fk,
                 duration=2.0)
    assert not res.ok
    assert "non-physical jump" in res.summary["termination_reason"], res.summary["termination_reason"]
    rows = [json.loads(l) for l in res.trace_path.read_text().splitlines()]
    # the tripped cycle is the LAST row and its torque was never sent (final zero-torque cleanup only)
    assert rows[-1].get("tripped")
    # (rows - 1) torques were sent in-loop, plus the single zero-torque cleanup in the finally
    assert len(link.log["torque"]) == len(rows), (len(link.log["torque"]), len(rows))


# ---------------------------------------------------------------- item 4: start-up backlog
def test_item4_backlog_is_drained_before_the_loop_not_in_cycle_one(tmp_path, monkeypatch):
    fk = _fk()
    orig = pot.wait_for_live_robot_clock_from_limits

    def slow_wait(link, **kw):
        out = orig(link, **kw)
        time.sleep(0.3)  # the encoder keeps queueing ~300 samples at 1 kHz meanwhile
        return out

    monkeypatch.setattr(pot, "wait_for_live_robot_clock_from_limits", slow_wait)
    link = tp.make_link(fk)
    res = tp.run("r2_damp", link, tp.FakeSensor(), tp.CONFIG, tmp_path, dyn=tp.LocalPinocchioFastDynamics(),
                 fk=fk, duration=0.1)
    rows = [json.loads(l) for l in res.trace_path.read_text().splitlines()]
    assert rows, res.summary["termination_reason"]
    assert rows[0]["encoder_new_samples"] < 100, rows[0]["encoder_new_samples"]
    assert "deadline" not in res.summary["termination_reason"]


# ---------------------------------------------------------------- item 2: velocity loop ordering
class _AbnormalReceive(tv._FakeReceive):
    def __init__(self, k):
        super().__init__()
        self.reads = 0
        self.k = k
        self.last_status = 1

    def getActualQ(self):
        self.reads += 1
        return super().getActualQ()

    def getSafetyStatusBits(self):
        self.last_status = 0 if self.reads >= self.k else 1
        return self.last_status


def test_item2_velocity_loop_sends_no_speedl_on_a_guard_tripped_cycle():
    recv = _AbnormalReceive(k=12)
    ctrl = tv._FakeControl(recv)
    sent_on_abnormal = []
    orig = ctrl.speedL

    def spy(xd, acceleration, time):
        if recv.last_status != 1:
            sent_on_abnormal.append(recv.reads)
        return orig(xd, acceleration, time)

    ctrl.speedL = spy
    link = UR5eLink("fake", 125.0, control_factory=lambda ip, f: ctrl, receive_factory=lambda ip, f: recv)
    res = run_x_transport_velocity(link, config_path=tv.CONFIG, target_x_delta_m=0.01, move_duration_s=1.0,
                                   duration_s=1.5, output_dir=None, motion_opt_in=True)
    assert "robot_safety_status_abnormal" in res.summary["termination_reason"]
    assert sent_on_abnormal == []


def test_item5_velocity_signature_failure_stops_the_link():
    recv = tv._FakeReceive()
    ctrl = tv._NoSpeedLControl(recv)
    link = UR5eLink("fake", 125.0, control_factory=lambda ip, f: ctrl, receive_factory=lambda ip, f: recv)
    with pytest.raises(Exception):
        run_x_transport_velocity(link, config_path=tv.CONFIG, target_x_delta_m=0.01, move_duration_s=0.04,
                                 duration_s=0.08, output_dir=None, motion_opt_in=True)
    assert link._control is None and link._receive is None  # safe_stop -> disconnected


# ---------------------------------------------------------------- item 3: validation before connect
XT_CFG = legacy_tube_copy(REPO / "config" / "ur5e_mujoco_torque_osc_tuned.yaml")


class _XtRecv:
    def __init__(self, events):
        self.events = events
        self.q = [0.0, -1.57, 0.0, -1.57, 0.0, 0.0]
        self.ts = 0.0

    def getActualQ(self):
        return list(self.q)

    def getActualQd(self):
        return [0.0] * 6

    def getActualTCPPose(self):
        return [0.3, -0.2, 0.4, 0.0, 3.14, 0.0]

    def getTimestamp(self):
        self.ts += 0.002
        return self.ts

    def getSafetyStatusBits(self):
        return 1

    def disconnect(self):
        self.events.append("recv.disconnect")


class _XtCtrl:
    def __init__(self, events, recv):
        self.events, self.recv = events, recv

    def directTorque(self, tau, fc):
        self.events.append("directTorque")
        return True

    def moveJ(self, q, s, a):
        self.events.append("moveJ")
        self.recv.q = list(q)
        return True

    def stopJ(self, a):
        self.events.append("stopJ")

    def servoStop(self):
        pass

    def stopScript(self):
        self.events.append("stopScript")

    def disconnect(self):
        self.events.append("ctrl.disconnect")


@pytest.fixture
def xt_fake(monkeypatch):
    events: list[str] = []
    recv = _XtRecv(events)
    ctrl = _XtCtrl(events, recv)

    def factory(ip, frequency_hz=500.0):
        events.append("link_constructed")
        return UR5eDirectTorqueLink(ip, frequency_hz, control_factory=lambda *a: ctrl,
                                    receive_factory=lambda *a: (events.append("rtde_receive_opened") or recv))

    monkeypatch.setattr(xt, "UR5eDirectTorqueLink", factory)
    return events


def _xt_kwargs(**kw):
    base = dict(control_mode="direct_torque", robot_ip="fake", config_path=XT_CFG, target_x_delta_m=0.02,
                move_duration_s=1.0, duration_s=2.0, output_dir=None, motion_opt_in=True)
    base.update(kw)
    return base


@pytest.mark.parametrize(
    "kw,match",
    [
        (dict(gain_overrides={"not_a_gain": 1.0}), None),
        (dict(target_accel_mps2=0.1), "target_accel_mps2"),
        (dict(move_duration_s=3.0), "move_duration_s"),
        (dict(coriolis_feedforward=True, dynamics_source="rtde"), "coriolis"),
        (dict(telemetry_gap_bridge=True, enable_residual_observer=False), "telemetry_gap_bridge"),
        (dict(trajectory_profile="accel_duration_scurve"), "target_accel_mps2"),
    ],
)
def test_item3_bad_args_refused_before_any_rtde_object(xt_fake, kw, match):
    with pytest.raises(ValueError, match=match):
        xt.run_x_transport(**_xt_kwargs(**kw))
    # constructing the link object opens nothing; no RTDE receive/control, no command
    assert [e for e in xt_fake if e != "link_constructed"] == [], f"something happened before the refusal: {xt_fake}"


def test_item3_failure_after_connect_stops_the_link(xt_fake, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("late failure")

    monkeypatch.setattr(xt, "run_x_transport_direct_torque", boom)
    with pytest.raises(RuntimeError, match="late failure"):
        xt.run_x_transport(**_xt_kwargs(skip_joint_move=True))
    assert any(e in ("stopJ", "stopScript", "ctrl.disconnect") for e in xt_fake), xt_fake


# ---------------------------------------------------------------- item 5: error paths stop the link
def test_item5_motion_unexpected_exception_stops_and_reraises():
    recv = tv._FakeReceive()
    calls = {"servo": 0, "stopped": 0}

    class Ctrl(tv._FakeControl):
        def servoL(self, pose, speed, acceleration, time, lookahead_time, gain):
            calls["servo"] += 1
            if calls["servo"] == 3:
                raise ValueError("unexpected non-RTDE failure")

        def servoStop(self):
            calls["stopped"] += 1

    ctrl = Ctrl(recv)
    link = UR5eLink("fake", 125.0, control_factory=lambda ip, f: ctrl, receive_factory=lambda ip, f: recv)
    link.connect(with_control=True)
    mon = CartesianMoveMonitor(CartesianMoveLimits(guard_profile="legacy_tube"))
    estop = EStopLatch()
    with pytest.raises(ValueError, match="unexpected non-RTDE"):
        move_cartesian_bounded(link, mon, estop, axis_index=0, distance_m=0.02, motion_opt_in=True,
                               duration_s=1.0, rate_hz=125.0)
    assert calls["stopped"] >= 1 and link._control is None and estop.tripped


class _JointCtrl:
    def __init__(self, events):
        self.events = events

    def moveJ(self, q, s, a):
        return True

    def directTorque(self, tau, fc):
        return True

    def stopJ(self, a):
        self.events.append("stopJ")

    def servoStop(self):
        pass

    def stopScript(self):
        pass

    def disconnect(self):
        self.events.append("ctrl.disconnect")


def _joint_link(events, recv=None):
    recv = recv or _XtRecv(events)
    ctrl = _JointCtrl(events)
    link = UR5eDirectTorqueLink("fake", 500.0, control_factory=lambda *a: ctrl, receive_factory=lambda *a: recv)
    link.connect(with_control=True)
    return link


def _legacy_ws():
    return WorkspacePreflight(guard_profile="legacy_tube", volume=None, model=point_model_from_config(None),
                              tcp_offset_in_flange_m=np.zeros(3))


def test_item5_joint_move_did_not_settle_stops_the_link():
    events: list[str] = []
    link = _joint_link(events)
    target = np.array([0.5, -1.0, 0.2, -1.0, 0.3, 0.1])  # the fake receive never reaches it
    res = move_joints_to_pose(link, EStopLatch(), target_q_rad=target, motion_opt_in=True,
                              settle_timeout_s=0.12, workspace=_legacy_ws())
    assert not res.ok and "did not settle" in res.reason
    assert "stopJ" in events and link._control is None


def test_item5_x_transport_joint_move_helper_stops_when_it_does_not_settle(monkeypatch):
    events: list[str] = []
    recv = _XtRecv(events)
    ctrl = _JointCtrl(events)
    link = UR5eLink("fake", 125.0, control_factory=lambda *a: ctrl, receive_factory=lambda *a: recv)
    # the fake control has no servoL/speedL: bypass connect()'s signature verification
    monkeypatch.setattr(
        UR5eLink, "connect",
        lambda self, with_control: (setattr(self, "_receive", recv), setattr(self, "_control", ctrl)),
    )
    monkeypatch.setattr(UR5eLink, "move_j", lambda self, *a, **k: None, raising=False)
    monkeypatch.setattr(xt.time, "monotonic", _fast_clock())
    monkeypatch.setattr(xt.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="did not settle"):
        xt._joint_move_ur5e_link(link, motion_opt_in=True,
                                 target_q_rad=np.array([0.5, -1.0, 0.2, -1.0, 0.3, 0.1]),
                                 workspace=_legacy_ws(), startup_clock_params=None)
    assert "ctrl.disconnect" in events and "recv.disconnect" in events, events  # safe_stop disconnected
    assert link._control is None and link._receive is None


def _fast_clock():
    state = {"t": 0.0}

    def clock():
        state["t"] += 5.0  # each call jumps 5 s: the 30 s settle deadline passes in a few polls
        return state["t"]

    return clock


# ---------------------------------------------------------------- item 6: timestamp getter raising
class _TsRecv(tv._FakeReceive):
    def getTimestamp(self):
        raise RuntimeError("timestamp read failed")


class _NoTsRecv(tv._FakeReceive):
    getTimestamp = None  # type: ignore[assignment]


def _mk_link(kind, recv):
    ctrl = tv._FakeControl(recv)
    cls, hz = (UR5eLink, 125.0) if kind == "link" else (UR5eDirectTorqueLink, 500.0)
    link = cls("fake", hz, control_factory=lambda *a: ctrl, receive_factory=lambda *a: recv)
    link.connect(with_control=False)
    return link


@pytest.mark.parametrize("kind", ["link", "dt"])
def test_item6_timestamp_getter_raising_fails_closed(kind):
    link = _mk_link(kind, _TsRecv())
    with pytest.raises(RTDEStateError, match="getTimestamp"):
        link.read_state()


@pytest.mark.parametrize("kind", ["link", "dt"])
def test_item6_receive_without_getter_keeps_none_path(kind):
    link = _mk_link(kind, _NoTsRecv())
    assert link.read_state().robot_timestamp_s is None


# ---------------------------------------------------------------- item 7: getSafetyStatus enum fallback
class _EnumRecv(tv._FakeReceive):
    getSafetyStatusBits = None  # type: ignore[assignment]

    def __init__(self, status):
        super().__init__()
        self._status = status

    def getSafetyStatus(self):
        return self._status


@pytest.mark.parametrize("enum_val,normal", [(1, True), (2, False), (3, False), (4, False), (5, False),
                                             (7, False), (9, False)])
def test_item7_enum_fallback_only_normal_is_normal(enum_val, normal):
    from hardware.safety import read_robot_safety_status  # new in the fix; imported lazily

    assert is_robot_safety_normal(read_robot_safety_status(_EnumRecv(enum_val))) is normal
    for kind in ("link", "dt"):
        link = _mk_link(kind, _EnumRecv(enum_val))
        assert is_robot_safety_normal(link.read_state().safety_status) is normal


def test_item7_bitmask_path_unchanged():
    from hardware.safety import read_robot_safety_status

    class Bits(tv._FakeReceive):
        def getSafetyStatusBits(self):
            return 0b11  # normal + reduced bits set

    assert read_robot_safety_status(Bits()) == 3 and is_robot_safety_normal(3)
    assert read_robot_safety_status(object()) is None


# ---------------------------------------------------------------- item 8: stale cylinder anchor
def test_item8_forced_reanchor_with_missing_tool_point_fails_closed():
    vol = XLineCylinderVolume(0.05, 0.10)
    assert anchor_volume_from_points(vol, {"tool": [0.3, 0.0, 0.3]}, force=True) is True and vol.anchored
    assert anchor_volume_from_points(vol, {}, force=True) is False
    assert not vol.anchored
    assert anchor_volume_from_points(vol, {"tool": [0.3, 0.0, 0.3]}, force=True) is True
    assert anchor_volume_from_points(vol, {"tool": [float("nan"), 0.0, 0.3]}, force=True) is False
    assert not vol.anchored
    # non-force behaviour unchanged: an anchored cylinder is left alone
    anchor_volume_from_points(vol, {"tool": [0.3, 0.0, 0.3]}, force=True)
    assert anchor_volume_from_points(vol, {}, force=False) is False and vol.anchored


# ---------------------------------------------------------------- item 6 (urscript receive path)
def test_item6_urscript_timestamp_getter_raising_fails_closed_and_missing_getter_keeps_none():
    from hardware.urscript_transport import _read_state_from_receive

    with pytest.raises(RTDEStateError, match="getTimestamp"):
        _read_state_from_receive(_TsRecv())
    assert _read_state_from_receive(_NoTsRecv()).robot_timestamp_s is None
    assert _read_state_from_receive(tv._FakeReceive()).robot_timestamp_s is not None


# ================================================================= second review round (S1-S3, N1-N5)
# ---- S1: a failed moveJ keeps ITS reason; no verify read on the disconnected link
def test_s1_x_transport_joint_move_not_settled_returns_that_reason(xt_fake, monkeypatch):
    import hardware.joint_motion as jm

    monkeypatch.setattr(_XtCtrl, "moveJ", lambda self, q, s, a: (self.events.append("moveJ"), True)[1])  # never moves

    real = jm.move_joints_to_pose
    monkeypatch.setattr(jm, "move_joints_to_pose", lambda *a, **k: real(*a, settle_timeout_s=0.1, **k))
    res = xt.run_x_transport(**_xt_kwargs())
    assert not res.ok and "did not settle" in res.reason, res.reason
    assert "did not settle" in res.summary["termination_reason"]
    assert any(e in ("stopJ", "ctrl.disconnect") for e in xt_fake)
    assert "directTorque" not in xt_fake[xt_fake.index("moveJ"):]  # nothing commanded after the failed move


def test_s1_ur5e_move_joints_prints_summary_with_the_real_reason(monkeypatch, capsys):
    import functools

    sys.path.insert(0, str(REPO / "tools"))
    import ur5e_move_joints as mj

    events: list[str] = []
    recv = _XtRecv(events)
    ctrl = _XtCtrl(events, recv)
    ctrl.moveJ = lambda q, s, a: (events.append("moveJ"), True)[1]  # never moves
    monkeypatch.setattr(mj, "UR5eDirectTorqueLink", lambda ip, frequency_hz=125.0: UR5eDirectTorqueLink(
        ip, frequency_hz, control_factory=lambda *a: ctrl, receive_factory=lambda *a: recv))
    monkeypatch.setattr(mj, "query_remote_control", lambda ip: True)
    monkeypatch.setattr(mj, "move_joints_to_pose", functools.partial(mj.move_joints_to_pose, settle_timeout_s=0.1))
    cfg = legacy_tube_copy(REPO / "config" / "ur5e_mujoco_torque_osc_tuned.yaml")
    monkeypatch.setattr(sys, "argv", ["ur5e_move_joints.py", "--robot-ip", "fake", "--config", str(cfg),
                                      "--skip-dashboard-power-on", "--yes", "--i-understand-this-moves-the-robot"])
    rc = mj.main()
    out = capsys.readouterr().out
    summary = json.loads(out[out.index("{"):])
    assert rc == 1 and summary["ok"] is False
    assert "did not settle" in summary["move_result"]["reason"]
    assert "verify skipped" in summary["verify_reason"]
    assert any(e in ("stopJ", "ctrl.disconnect") for e in events)


# ---- S2: CartesianMoveLimits overrides / bridge / dynamics validated before connect
@pytest.mark.parametrize(
    "kw",
    [
        dict(max_tcp_accel_mps2_override=-1.0),
        dict(max_tcp_speed_mps_override=float("nan")),
        dict(accel_max_consecutive_violations_override=0),
        dict(accel_hard_multiple_override=0.1),
        dict(speed_max_consecutive_violations_override=-3),
        dict(speed_hard_multiple_override=0.1),
        dict(telemetry_gap_bridge=True, telemetry_gap_bridge_max_cycles=0),
    ],
)
def test_s2_bad_overrides_refused_before_any_rtde_object(xt_fake, kw):
    with pytest.raises(ValueError):
        xt.run_x_transport(**_xt_kwargs(**kw))
    assert [e for e in xt_fake if e != "link_constructed"] == [], xt_fake


def test_s2_local_dynamics_constructor_failure_refused_before_connect(xt_fake, monkeypatch):
    import hardware.direct_torque_transport as dtt

    def boom():
        raise RuntimeError("model missing")

    monkeypatch.setattr(dtt, "LocalPinocchioDynamics", boom)
    with pytest.raises(RuntimeError, match="model missing"):
        xt.run_x_transport(**_xt_kwargs())
    assert [e for e in xt_fake if e != "link_constructed"] == [], xt_fake


# ---- S3 / N3: backlog spike trips before any torque, even when duration_s < dt
def test_s3_backlog_spike_trips_before_first_torque_and_loop_never_starts(tmp_path, monkeypatch):
    fk = _fk()
    orig = pot.wait_for_live_robot_clock_from_limits
    sensor = _SpikeBatchSensor(spike_drain_call=10**9)

    def wait_then_queue_spike(link, **kw):
        out = orig(link, **kw)
        sensor.spike_drain_call = sensor.n_drain + 1  # the NEXT drain is the pre-loop backlog discard
        return out

    monkeypatch.setattr(pot, "wait_for_live_robot_clock_from_limits", wait_then_queue_spike)
    link = tp.make_link(fk)
    res = tp.run("r2_damp", link, sensor, tp.CONFIG, tmp_path, dyn=tp.LocalPinocchioFastDynamics(), fk=fk,
                 duration=0.001)  # shorter than one control period
    assert not res.ok and "non-physical jump" in res.summary["termination_reason"], res.summary["termination_reason"]
    assert link.log["torque"] == []  # no torque at all: the loop never started
    assert link.log["safe_stop"] >= 1


# ---- S3: motion.py final-read RTDEStateError stops the link
def test_s3_motion_final_state_read_failure_stops():
    class Recv(tv._FakeReceive):
        done = False

        def getActualQ(self):
            if Recv.done:
                raise RuntimeError("read failed after the move")
            return super().getActualQ()

    class Ctrl(tv._FakeControl):
        def servoL(self, pose, speed, acceleration, time, lookahead_time, gain):
            pass

        def servoStop(self):
            Recv.done = True

    Recv.done = False
    recv = Recv()
    ctrl = Ctrl(recv)
    link = UR5eLink("fake", 125.0, control_factory=lambda ip, f: ctrl, receive_factory=lambda ip, f: recv)
    link.connect(with_control=True)
    mon = CartesianMoveMonitor(CartesianMoveLimits(guard_profile="legacy_tube"))
    estop = EStopLatch()
    res = move_cartesian_bounded(link, mon, estop, axis_index=0, distance_m=0.0, motion_opt_in=True,
                                 duration_s=0.1, rate_hz=125.0)
    assert not res.ok and "final state read failed" in res.reason, res.reason
    assert link._control is None and estop.tripped


# ---- N1: KeyboardInterrupt stops the link and re-raises
def test_n1_motion_keyboard_interrupt_stops_and_reraises():
    recv = tv._FakeReceive()
    calls = {"servo": 0}

    class Ctrl(tv._FakeControl):
        def servoL(self, pose, speed, acceleration, time, lookahead_time, gain):
            calls["servo"] += 1
            if calls["servo"] == 3:
                raise KeyboardInterrupt()

    ctrl = Ctrl(recv)
    link = UR5eLink("fake", 125.0, control_factory=lambda ip, f: ctrl, receive_factory=lambda ip, f: recv)
    link.connect(with_control=True)
    mon = CartesianMoveMonitor(CartesianMoveLimits(guard_profile="legacy_tube"))
    estop = EStopLatch()
    with pytest.raises(KeyboardInterrupt):
        move_cartesian_bounded(link, mon, estop, axis_index=0, distance_m=0.02, motion_opt_in=True,
                               duration_s=1.0, rate_hz=125.0)
    assert link._control is None and estop.tripped


# ---- N2: an abort after a guard already tripped keeps the FIRST reason
def test_n2_motion_abort_does_not_overwrite_an_existing_estop_reason():
    recv = tv._FakeReceive()
    estop = EStopLatch()
    calls = {"servo": 0}

    class Ctrl(tv._FakeControl):
        def servoL(self, pose, speed, acceleration, time, lookahead_time, gain):
            calls["servo"] += 1
            if calls["servo"] == 2:
                estop.trip("guard_first")  # a guard latches ...
            if calls["servo"] == 3:
                raise ValueError("... then something unexpected happens")

    ctrl = Ctrl(recv)
    link = UR5eLink("fake", 125.0, control_factory=lambda ip, f: ctrl, receive_factory=lambda ip, f: recv)
    link.connect(with_control=True)
    mon = CartesianMoveMonitor(CartesianMoveLimits(guard_profile="legacy_tube"))
    with pytest.raises(ValueError):
        move_cartesian_bounded(link, mon, estop, axis_index=0, distance_m=0.02, motion_opt_in=True,
                               duration_s=1.0, rate_hz=125.0)
    assert estop.reason == "guard_first"


def test_n2_joint_move_abort_does_not_overwrite_an_existing_reason():
    events: list[str] = []
    estop = EStopLatch()

    class Recv(_XtRecv):
        n = 0

        def getActualQ(self):
            Recv.n += 1
            if Recv.n > 3:
                estop.trip("guard_first")
                raise KeyError("abort")
            return super().getActualQ()

    Recv.n = 0
    link = _joint_link(events, Recv(events))
    Recv.n = 0
    res = move_joints_to_pose(link, estop, target_q_rad=np.array([0.5, -1.0, 0.2, -1.0, 0.3, 0.1]),
                              motion_opt_in=True, settle_timeout_s=1.0, workspace=_legacy_ws())
    assert not res.ok and "joint move failed" in res.reason
    assert estop.reason == "guard_first"  # the RTDEStateError branch keeps the first reason
    assert "stopJ" in events


# ---- S3: velocity init failure stops the link
def test_s3_velocity_init_failure_stops_the_link(monkeypatch):
    import hardware.velocity_transport as vt

    def boom(self, *a, **k):
        raise RuntimeError("set_start failed")

    monkeypatch.setattr(vt.CartesianMoveMonitor, "set_start", boom)
    recv = tv._FakeReceive()
    ctrl = tv._FakeControl(recv)
    link = UR5eLink("fake", 125.0, control_factory=lambda ip, f: ctrl, receive_factory=lambda ip, f: recv)
    with pytest.raises(RuntimeError, match="set_start failed"):
        run_x_transport_velocity(link, config_path=tv.CONFIG, target_x_delta_m=0.01, move_duration_s=0.04,
                                 duration_s=0.08, output_dir=None, motion_opt_in=True)
    assert link._control is None and ctrl.speed_l_calls == 0


# ---- S3: urscript enum fallback
@pytest.mark.parametrize("enum_val,normal", [(1, True), (3, False), (5, False)])
def test_s3_urscript_enum_safety_fallback(enum_val, normal):
    from hardware.urscript_transport import _read_state_from_receive

    assert is_robot_safety_normal(_read_state_from_receive(_EnumRecv(enum_val)).safety_status) is normal


# ---- S3: the preflight encoder window goes through record_new
def test_s3_preflight_uses_record_new(tmp_path, monkeypatch):
    fk = _fk()
    calls = {"n": 0}
    orig = pot._EncoderFeed.record_new

    def spy(self, *a, **k):
        calls["n"] += 1
        return orig(self, *a, **k)

    monkeypatch.setattr(pot._EncoderFeed, "record_new", spy)
    link = tp.make_link(fk)
    tp.run("r0_receive", link, tp.FakeSensor(), tp.CONFIG, tmp_path, duration=0.01, fk=fk)
    assert calls["n"] >= 20, calls  # ~0.2 s preflight window polled at ~1 kHz; the 0.01 s loop adds at most a few


# ---- N4: a status getter that exists but raises fails closed
class _BadStatusRecv(tv._FakeReceive):
    def getSafetyStatusBits(self):
        raise RuntimeError("status read failed")


class _BadEnumRecv(tv._FakeReceive):
    getSafetyStatusBits = None  # type: ignore[assignment]

    def getSafetyStatus(self):
        raise RuntimeError("status read failed")


class _NoStatusRecv(tv._FakeReceive):
    getSafetyStatusBits = None  # type: ignore[assignment]


@pytest.mark.parametrize("recv_cls", [_BadStatusRecv, _BadEnumRecv])
@pytest.mark.parametrize("kind", ["link", "dt", "urscript"])
def test_n4_safety_status_getter_raising_fails_closed(kind, recv_cls):
    if kind == "urscript":
        from hardware.urscript_transport import _read_state_from_receive

        with pytest.raises(RTDEStateError, match="getSafetyStatus"):
            _read_state_from_receive(recv_cls())
    else:
        with pytest.raises(RTDEStateError, match="getSafetyStatus"):
            _mk_link(kind, recv_cls()).read_state()


def test_n4_missing_status_getter_keeps_none():
    assert _mk_link("link", _NoStatusRecv()).read_state().safety_status is None


# ---- N5: backlog is drained BEFORE the workspace start check
def test_n5_backlog_drained_before_workspace_start_check(tmp_path, monkeypatch):
    order: list[str] = []
    orig_discard = pot._EncoderFeed.discard_backlog
    orig_theta = pot._EncoderFeed.theta_thetadot
    state = {"discarded": False, "waited": False}
    orig_wait = pot.wait_for_live_robot_clock_from_limits

    def wait(link, **kw):
        out = orig_wait(link, **kw)
        state["waited"] = True
        return out

    monkeypatch.setattr(pot, "wait_for_live_robot_clock_from_limits", wait)

    def discard(self, *a, **k):
        order.append("discard")
        state["discarded"] = True
        return orig_discard(self, *a, **k)

    def theta(self):
        if state["waited"] and not state["discarded"]:
            order.append("theta_before_discard")
        return orig_theta(self)

    monkeypatch.setattr(pot._EncoderFeed, "discard_backlog", discard)
    monkeypatch.setattr(pot._EncoderFeed, "theta_thetadot", theta)
    fk = _fk()
    cfg = tp._ws_config(tmp_path, tp.WIDE_WORKSPACE_VOLUME)
    tp.run("r2_damp", tp.make_link(fk), tp.FakeSensor(), cfg, tmp_path, dyn=tp.LocalPinocchioFastDynamics(),
           fk=fk, duration=0.05)
    assert order and order[0] == "discard", order  # no theta read between the clock wait and the discard
