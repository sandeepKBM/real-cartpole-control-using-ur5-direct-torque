"""Line frame in the real loops (direct_torque, cart-pole stage config, velocity) -- fakes only, no RTDE.

The line frame rotates ONLY line consumers (controller state, drift references, TCP-rate monitor, drive
travel, achieved delta). The raw base-frame TCP stays for the start check, workspace points and lab planes,
and the velocity loop rotates its commanded twist back to base right before speedL."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import hardware.direct_torque_transport as dtt  # noqa: E402
import hardware.pendulum_osc_transport as pot  # noqa: E402
from controller_core.workspace_points import UR5eForwardKinematics, WorkspacePointModel  # noqa: E402
from hardware.direct_torque_link import UR5eDirectTorqueLink  # noqa: E402
from hardware.direct_torque_transport import run_x_transport_direct_torque  # noqa: E402
from hardware.link import UR5eLink, UR5eState  # noqa: E402
from hardware.safety import UR5eSafetyLimits  # noqa: E402
from hardware.velocity_transport import run_x_transport_velocity  # noqa: E402
from hardware.x_transport import run_x_transport  # noqa: E402

V3N = REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v3n.yaml"
V3N_LF = REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v3n_linefrm.yaml"
VEL = REPO / "config" / "ur5e_real_velocity_goal1_xline.yaml"
VEL_LF = REPO / "config" / "ur5e_real_velocity_goal1_xline_linefrm.yaml"
GOAL1_Q = np.array([-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963267948966, 0.0206])
FK = UR5eForwardKinematics()
MODEL = WorkspacePointModel(FK)


def _flange(q):
    return np.asarray(MODEL.flange(q)[0], dtype=float)


def _ik_q(q0, delta, q_init=None, iters=60):
    target = _flange(q0) + delta
    q = (q0 if q_init is None else q_init).copy()
    for _ in range(iters):
        err = target - _flange(q)
        if float(np.linalg.norm(err)) < 1e-10:
            break
        J = np.zeros((3, 6))
        for j in range(6):
            dq = np.zeros(6)
            dq[j] = 1e-6
            J[:, j] = (_flange(q + dq) - _flange(q - dq)) / 2e-6
        q = q + J.T @ np.linalg.solve(J @ J.T + 1e-8 * np.eye(3), err)
    assert float(np.linalg.norm(target - _flange(q))) < 1e-7
    return q


def _table(direction, total_m, ramp_s, step_s=0.002):
    direction = np.asarray(direction, dtype=float)
    n = int(round(ramp_s / step_s))
    out: list[np.ndarray] = []
    for k in range(n + 2):
        u = min(k / n, 1.0)
        u = u * u * (3.0 - 2.0 * u)
        out.append(_ik_q(GOAL1_Q, u * total_m * direction, q_init=out[-1] if out else None))
    return out


def _psi() -> float:
    from hardware.local_dynamics import LocalMujocoDynamics

    dyn = LocalMujocoDynamics()
    pose = np.r_[dyn.site_position(GOAL1_Q), 0.0, 0.0, 0.0]
    from hardware.line_frame_start import resolve_line_frame

    lf, _ = resolve_line_frame({"enabled": True, "heading": "start_reach"}, GOAL1_Q, pose, dyn=dyn)
    return lf.heading_rad


PSI = _psi()
LINE_DIR = np.array([math.cos(PSI), math.sin(PSI), 0.0])


class ScriptedLink:
    """direct_torque fake following a joint table by read index (deterministic at any machine load)."""

    STEP_S = 0.002

    def __init__(self, table, tcp_offset):
        self.limits = UR5eSafetyLimits(max_deadline_ms=1000.0, max_deadline_fraction_of_period=1.0e6)
        self.table = [np.asarray(q, float) for q in table]
        self.offset = np.asarray(tcp_offset, float)
        self.reads = 0
        self.t0: float | None = None
        self.last_q = self.table[0].copy()
        self.torque_log: list[tuple[int, float]] = []
        self.safe_stops: list[str] = []

    def connect(self, *a, **k):
        return None

    def read_state(self) -> UR5eState:
        now = time.monotonic()
        k = min(self.reads, len(self.table) - 1)
        q = self.table[k].copy()
        q_prev = self.table[max(k - 1, 0)]
        dt = self.STEP_S  # one scripted step per read: deterministic at any host load
        qd = (q - q_prev) / dt
        self.t0 = now
        self.reads += 1
        self.last_q = q.copy()
        p, r = MODEL.flange(q)
        tcp = np.asarray(p) + np.asarray(r) @ self.offset
        rotvec = Rotation.from_matrix(np.asarray(r)).as_rotvec()
        return UR5eState(q=q.copy(), qd=qd, tcp_pose=np.concatenate([tcp, rotvec]),
                         host_stamp_ns=time.monotonic_ns(), robot_timestamp_s=None, safety_status=None)

    def get_jacobian(self):
        return np.eye(6)

    def get_mass_matrix(self):
        return np.eye(6)

    def direct_torque(self, tau_nm, *, friction_comp: bool = True):
        self.torque_log.append((self.reads, float(np.max(np.abs(tau_nm)))))

    def safe_stop(self, reason: str):
        self.safe_stops.append(reason)

    compose_robot_state = staticmethod(UR5eDirectTorqueLink.compose_robot_state)

    def build_robot_state(self, link_state, *, time_s, target_x, target_x_vel, dt_s=None, transport_axis_index=0,
                          line_frame=None):
        kw = {} if line_frame is None else {"line_frame": line_frame}
        return self.compose_robot_state(
            link_state, jacobian=self.get_jacobian(), mass_matrix=self.get_mass_matrix(), time_s=time_s,
            target_x=target_x, target_x_vel=target_x_vel, dt_s=dt_s, transport_axis_index=transport_axis_index, **kw)


def _tcp_offset():
    return np.asarray(yaml.safe_load(V3N.read_text())["hardware"]["tcp_offset_in_flange_m"], dtype=float)


def _run_dt(link, cfg, tmp_path, *, duration_s):
    return run_x_transport_direct_torque(
        link, config_path=cfg, target_x_delta_m=0.0, move_duration_s=duration_s / 2.0, duration_s=duration_s,  # type: ignore[arg-type]
        output_dir=tmp_path, motion_opt_in=True, record_latency=False, dynamics_source="local",
        enable_residual_observer=False, max_tcp_speed_mps_override=100.0, max_tcp_accel_mps2_override=1.0e5)


# ----------------------------------------------------------------------------- direct_torque loop
@pytest.fixture
def scripted_clock(monkeypatch):
    """Monitor clock (hardware.safety.time) advances exactly one scripted step per call, so the model-rate
    consistency check is deterministic regardless of host load (the loop reads the link by index)."""
    import types

    import hardware.safety as hw_safety

    tick = {"ns": 0}

    def fake_monotonic_ns():
        tick["ns"] += int(ScriptedLink.STEP_S * 1e9)
        return tick["ns"]

    monkeypatch.setattr(hw_safety, "time", types.SimpleNamespace(monotonic_ns=fake_monotonic_ns))


def test_direct_torque_move_along_the_rotated_line_raises_no_trip(tmp_path, scripted_clock):
    link = ScriptedLink(_table(LINE_DIR, 0.25, 0.5), _tcp_offset())
    spy = {}
    orig = dtt.require_start_state_inside

    def start_spy(pre, q, tcp_pose, **kw):
        spy["tcp_pose"] = np.asarray(tcp_pose, float).copy()
        spy["volume_heading_before_anchor"] = pre.volume.heading_rad
        orig(pre, q, tcp_pose, **kw)

    dtt.require_start_state_inside = start_spy
    try:
        res = _run_dt(link, V3N_LF, tmp_path, duration_s=2.0)
    finally:
        dtt.require_start_state_inside = orig
    s = res.summary
    assert s["termination_reason"] == "duration_complete", s["termination_reason"]
    assert s["line_frame"]["enabled"] is True and s["line_frame"]["heading_rad"] == pytest.approx(PSI, abs=1e-9)
    assert s["line_frame"]["source"] == "start_reach"
    # the start check got the RAW base-frame TCP (FK-consistent fake passes) and an already-headed cylinder
    st0 = ScriptedLink([GOAL1_Q], _tcp_offset()).read_state()
    np.testing.assert_allclose(spy["tcp_pose"], st0.tcp_pose, atol=1e-12)
    assert spy["volume_heading_before_anchor"] == pytest.approx(PSI, abs=1e-9)
    # achieved delta is along LINE X; the raw base start position is still reported
    assert s["achieved_x_delta_m"] == pytest.approx(0.25, abs=0.01)
    np.testing.assert_allclose(s["initial_ee_pos"], st0.tcp_pose[:3], atol=1e-12)
    # the workspace anchor is the base-frame start tool point
    np.testing.assert_allclose(s["workspace_anchor_m"], _flange(GOAL1_Q), atol=1e-9)
    assert s["workspace_volume"]["heading_rad"] == pytest.approx(PSI, abs=1e-9)
    # trace: raw base ee_pos kept, line_pos added
    rows = [__import__("json").loads(l) for l in Path(res.trace_path).read_text().splitlines()]
    r = rows[-1]
    assert np.allclose(r["ee_pos"], r["tcp_pose"][:3], atol=1e-12)
    lf_R = np.array([[math.cos(PSI), -math.sin(PSI), 0], [math.sin(PSI), math.cos(PSI), 0], [0, 0, 1]])
    assert np.allclose(lf_R.T @ np.asarray(r["ee_pos"]), r["line_pos"], atol=1e-9)
    # ee_quat is the BASE-frame orientation (same convention as ee_pos); line_quat carries the line frame
    from controller_core.kinematics_utils import rotvec_to_quat_wxyz

    np.testing.assert_allclose(r["ee_quat"], rotvec_to_quat_wxyz(np.asarray(r["tcp_pose"][3:6])), atol=1e-9)
    assert "line_quat" in r and not np.allclose(r["line_quat"], r["ee_quat"], atol=1e-3)
    # drift is lateral deviation from the line (tiny for a path along it)
    assert s["move_phase_max_abs_y_drift_m"] < 0.02 and s["move_phase_max_abs_z_drift_m"] < 0.02


def test_direct_torque_same_physical_move_with_frame_off_trips_the_base_x_cylinder(tmp_path, scripted_clock):
    """With the frame OFF the cylinder is along base X: the same physical move along the rotated reach line
    leaves it (0.25 m * sin(44 deg) ~ 0.17 m off the base-X line)."""
    link = ScriptedLink(_table(LINE_DIR, 0.25, 0.5), _tcp_offset())
    res = _run_dt(link, V3N, tmp_path, duration_s=2.0)
    assert "x_line_cylinder" in res.summary["termination_reason"], res.summary["termination_reason"]
    assert "line_frame" in res.summary and res.summary["line_frame"]["enabled"] is False


def test_direct_torque_base_x_move_trips_the_line_frame_cylinder(tmp_path, scripted_clock):
    link = ScriptedLink(_table([1.0, 0.0, 0.0], 0.25, 0.5), _tcp_offset())
    res = _run_dt(link, V3N_LF, tmp_path, duration_s=2.0)
    reason = res.summary["termination_reason"]
    assert "x_line_cylinder" in reason and "radial distance" in reason, reason


def test_direct_torque_default_off_state_is_unchanged_by_the_new_kwarg():
    q = GOAL1_Q
    link = ScriptedLink([q, q], _tcp_offset())
    st = link.read_state()
    a = UR5eDirectTorqueLink.compose_robot_state(st, jacobian=np.eye(6), mass_matrix=np.eye(6), time_s=0.0,
                                                 target_x=0.1, target_x_vel=0.0)
    b = UR5eDirectTorqueLink.compose_robot_state(st, jacobian=np.eye(6), mass_matrix=np.eye(6), time_s=0.0,
                                                 target_x=0.1, target_x_vel=0.0, line_frame=None)
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], np.ndarray):
            assert np.array_equal(a[k], b[k])
        else:
            assert a[k] == b[k]
    from controller_core.line_frame import LineFrame

    c = UR5eDirectTorqueLink.compose_robot_state(st, jacobian=np.eye(6), mass_matrix=np.eye(6), time_s=0.0,
                                                 target_x=0.1, target_x_vel=0.0, line_frame=LineFrame(0.5))
    assert np.allclose(c["ee_pos"], LineFrame(0.5).R.T @ st.tcp_pose[:3])
    assert np.allclose(c["jacobian"][:3, :3], LineFrame(0.5).R.T)  # identity jacobian rotated
    np.testing.assert_array_equal(c["q"], a["q"])  # joint state is frame-free
    np.testing.assert_array_equal(c["mass_matrix"], a["mass_matrix"])


# ----------------------------------------------------------------------------- cart-pole stage config
class _RecordingLink:
    """Any attribute use is a failure: the refusal must happen before the link is touched at all."""

    def __getattr__(self, name):
        raise AssertionError(f"link.{name} touched before the line-frame refusal")


@pytest.mark.parametrize("stage", ["r1_shadow", "r2_damp", "r3_catch", "r3_flip_hold"])
def test_pendulum_stages_accept_the_line_frame_but_refuse_before_any_connection_without_a_bundle_pose(tmp_path, stage):
    """The line frame is ACCEPTED (identification, tests/hardware/test_pendulum_line_identification.py); a
    bundle without arm_q (the pose the law was fitted at) is still refused before the link is touched."""
    assert yaml.safe_load(V3N_LF.read_text())["controller"]["line_frame"] == {"enabled": True, "heading": "start_reach"}
    from controller_core.cartpole.real_contracts import PendulumCalibration

    cal = PendulumCalibration(zero_counts=0, sign=1, hanging_angle_sim=0.0, inverted_angle_sim=math.pi, asset="realrod",
                              arm_q=list(GOAL1_Q), source="test", omega_measured_radps=10.8334)
    with pytest.raises(ValueError, match="params bundle's arm_q"):
        pot.run_pendulum_osc(_RecordingLink(), _RecordingLink(), stage=stage, config_path=V3N_LF, duration_s=1.0,
                             motion_opt_in=True, output_dir=tmp_path, calibration=cal,
                             cascade_factory=lambda mode: object(), estimator=object(),
                             params_bundle={"constants": {"omega": 10.8334}, "flip_hold_validated_robust": True},
                             expected_payload_kg=0.5)


def test_pendulum_stage_still_validates_a_malformed_line_frame_section_first(tmp_path):
    bad = yaml.safe_load(V3N_LF.read_text())
    bad["controller"]["line_frame"] = {"enabled": True, "headng": 1}
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match="unknown controller.line_frame keys"):
        pot.run_pendulum_osc(_RecordingLink(), _RecordingLink(), stage="r0_receive", config_path=p, duration_s=1.0)


# ----------------------------------------------------------------------------- velocity loop
class _Receive:
    def __init__(self, q):
        self.q = np.asarray(q, float)
        self._ts = 0.0

    def getActualQ(self):
        return self.q.tolist()

    def getActualQd(self):
        return [0.0] * 6

    def getActualTCPPose(self):
        p, r = MODEL.flange(self.q)
        off = np.asarray(yaml.safe_load(VEL.read_text())["hardware"]["tcp_offset_in_flange_m"], dtype=float)
        return list(np.asarray(p) + np.asarray(r) @ off) + list(Rotation.from_matrix(np.asarray(r)).as_rotvec())

    def getTimestamp(self):
        self._ts += 0.02
        return self._ts

    def getSafetyStatusBits(self):
        return 1

    def getSafetyStatus(self):
        return 1

    def disconnect(self):
        pass


class _Control:
    def __init__(self):
        self.speed_cmds: list[list[float]] = []

    def servoL(self, pose, speed, acceleration, time, lookahead_time, gain):
        return True

    def speedL(self, xd, acceleration, time):
        self.speed_cmds.append(list(xd))
        return True

    def speedStop(self):
        return True

    def servoStop(self):
        return True

    def stopScript(self):
        pass

    def stopJ(self, a=2.0):
        pass

    def moveJ(self, *a, **k):
        return True

    def disconnect(self):
        pass


def _velocity_link():
    ctl = _Control()
    link = UR5eLink("127.0.0.1", 125.0, receive_factory=lambda ip, f: _Receive(GOAL1_Q),
                    control_factory=lambda ip, f: ctl)
    return link, ctl


def _run_vel(cfg, tmp_path):
    link, ctl = _velocity_link()
    res = run_x_transport_velocity(
        link, config_path=cfg, target_x_delta_m=0.06, move_duration_s=1.0, duration_s=1.2,
        output_dir=tmp_path / "out", motion_opt_in=True, rate_hz=50.0,
        max_tcp_speed_mps_override=5.0, max_tcp_accel_mps2_override=500.0)
    return res, ctl


def test_velocity_loop_sends_speed_l_a_base_frame_twist_along_the_rotated_line(tmp_path):
    res, ctl = _run_vel(VEL_LF, tmp_path)
    assert ctl.speed_cmds, res.summary
    mid = np.asarray(ctl.speed_cmds[len(ctl.speed_cmds) // 3], dtype=float)  # inside the move: ff velocity > 0
    lin = mid[:3]
    assert np.linalg.norm(lin[:2]) > 1e-3
    # direction in base XY is the line direction (cos psi, sin psi), not base X
    cosang = float(lin[:2] @ LINE_DIR[:2]) / float(np.linalg.norm(lin[:2]))
    assert cosang > 0.999, (cosang, lin)
    assert abs(lin[1]) > 0.5 * abs(lin[0]) or abs(math.sin(PSI)) < 0.5  # genuinely not a base-X command
    # the trace logs the line-frame command and the base command side by side
    rows = [__import__("json").loads(l) for l in Path(res.trace_path).read_text().splitlines()]
    k = len(ctl.speed_cmds) // 3
    xd_line = np.asarray(rows[k]["xd_cmd"], float)
    xd_base = np.asarray(rows[k]["xd_send_base"], float)
    R = np.array([[math.cos(PSI), -math.sin(PSI), 0], [math.sin(PSI), math.cos(PSI), 0], [0, 0, 1]])
    np.testing.assert_allclose(xd_base[:3], R @ xd_line[:3], atol=1e-12)
    np.testing.assert_allclose(xd_base[3:], R @ xd_line[3:], atol=1e-12)
    np.testing.assert_allclose(ctl.speed_cmds[k], xd_base, atol=1e-12)
    assert res.summary["line_frame"]["heading_rad"] == pytest.approx(PSI, abs=1e-9)
    np.testing.assert_allclose(res.summary["initial_ee_pos"], _Receive(GOAL1_Q).getActualTCPPose()[:3], atol=1e-9)  # raw base position


def test_velocity_loop_default_off_sends_the_unrotated_command(tmp_path):
    res, ctl = _run_vel(VEL, tmp_path)
    mid = np.asarray(ctl.speed_cmds[len(ctl.speed_cmds) // 3], dtype=float)
    assert mid[0] > 1e-3 and abs(mid[1]) < 0.05 * abs(mid[0])  # base X, as today
    assert res.summary["line_frame"]["enabled"] is False
    rows = [__import__("json").loads(l) for l in Path(res.trace_path).read_text().splitlines()]
    assert "xd_send_base" not in rows[0] and "line_pos" not in rows[0]


def test_velocity_loop_refuses_reduced_task_dims_with_the_line_frame(tmp_path):
    cfg = yaml.safe_load(VEL_LF.read_text())
    cfg["controller"]["velocity_control"]["reduced_task_dims"] = True
    p = tmp_path / "reduced.yaml"
    p.write_text(yaml.safe_dump(cfg))

    class _Boom(UR5eLink):
        def connect(self, *a, **k):
            raise AssertionError("connected before refusing line_frame + reduced_task_dims")

    link = _Boom("127.0.0.1", 125.0, receive_factory=lambda ip, f: _Receive(GOAL1_Q),
                 control_factory=lambda ip, f: _Control())
    with pytest.raises(ValueError, match="line_frame is refused together with reduced_task_dims"):
        run_x_transport_velocity(link, config_path=p, target_x_delta_m=0.01, move_duration_s=1.0, duration_s=2.0,
                                 output_dir=None, motion_opt_in=True)


def test_velocity_loop_refuses_ik_seeded_resolution_with_the_line_frame(tmp_path):
    cfg = yaml.safe_load(VEL_LF.read_text())
    cfg["controller"]["velocity_control"]["ik_seeded_resolution"] = True
    p = tmp_path / "ikseed.yaml"
    p.write_text(yaml.safe_dump(cfg))

    class _Boom(UR5eLink):
        def connect(self, *a, **k):
            raise AssertionError("connected before refusing line_frame + ik_seeded_resolution")

    link = _Boom("127.0.0.1", 125.0, receive_factory=lambda ip, f: _Receive(GOAL1_Q),
                 control_factory=lambda ip, f: _Control())
    with pytest.raises(ValueError, match="line_frame is refused together with"):
        run_x_transport_velocity(link, config_path=p, target_x_delta_m=0.01, move_duration_s=1.0, duration_s=2.0,
                                 output_dir=None, motion_opt_in=True)


# ----------------------------------------------------------------------------- dispatch
@pytest.mark.parametrize("mode", ["position", "urscript"])
def test_x_transport_refuses_line_frame_for_modes_that_do_not_implement_it(tmp_path, mode):
    with pytest.raises(ValueError, match="does not implement it"):
        run_x_transport(
            control_mode=mode, robot_ip="127.0.0.1", config_path=VEL_LF, target_x_delta_m=0.01, move_duration_s=1.0,
            duration_s=2.0, output_dir=tmp_path, motion_opt_in=True, start_q_rad=GOAL1_Q)


# ----------------------------------------------------------------------------- shared refusal (position / urscript)
def _lf_cfg(tmp_path, section, name="lf.yaml"):
    cfg = yaml.safe_load(VEL.read_text())
    cfg["controller"]["line_frame"] = section
    p = tmp_path / name
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_position_transport_itself_refuses_the_line_frame_before_connect(tmp_path):
    from hardware.position_transport import run_x_transport_position

    with pytest.raises(ValueError, match="does not implement it"):
        run_x_transport_position(_RecordingLink(), config_path=VEL_LF, target_x_delta_m=0.01, move_duration_s=1.0,
                                 duration_s=2.0, motion_opt_in=True)


def test_urscript_transport_itself_refuses_the_line_frame_before_connect(tmp_path):
    from hardware.urscript_transport import run_urscript_x_transport

    with pytest.raises(ValueError, match="does not implement it"):
        run_urscript_x_transport(robot_ip="127.0.0.1", config_path=VEL_LF, target_x_delta_m=0.01,
                                 move_duration_s=1.0, duration_s=2.0, motion_opt_in=True)


@pytest.mark.parametrize("section", [{"enabled": "true"}, "yes", ["enabled"], {"enabled": 1}])
def test_malformed_line_frame_sections_are_refused_not_waved_through(tmp_path, section):
    """The old ``enabled is True`` check let enabled: "true" / a non-dict through; line_frame_from_section
    validates types, so these now raise at the shared check (before any connection)."""
    from hardware.line_frame_start import line_frame_enabled_in_config

    p = _lf_cfg(tmp_path, section)
    with pytest.raises(ValueError, match="controller.line_frame"):
        line_frame_enabled_in_config(p)
    with pytest.raises(ValueError, match="controller.line_frame"):
        run_x_transport(control_mode="position", robot_ip="127.0.0.1", config_path=p, target_x_delta_m=0.01,
                        move_duration_s=1.0, duration_s=2.0, output_dir=tmp_path, motion_opt_in=True,
                        start_q_rad=GOAL1_Q)


def test_urscript_cli_refuses_a_linefrm_config_before_any_contact(tmp_path, monkeypatch):
    import importlib

    sys.path.insert(0, str(REPO / "tools"))
    tool = importlib.import_module("ur5e_urscript_x_transport")

    def boom(*a, **k):
        raise AssertionError("the CLI contacted the robot / dashboard before refusing the line frame")

    monkeypatch.setattr(tool, "power_on_and_release", boom)
    monkeypatch.setattr(tool, "query_remote_control", boom)
    monkeypatch.setattr(tool, "run_urscript_x_transport", boom)
    monkeypatch.setattr(sys, "argv", ["ur5e_urscript_x_transport.py", "--robot-ip", "127.0.0.1", "--config", str(V3N_LF), "--yes",
                                      "--i-understand-this-moves-the-robot", "--output-dir", str(tmp_path)])
    assert tool.main() == 2
