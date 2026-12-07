"""``x_line_cylinder`` workspace volume through the real loops (fake links only, no RTDE).

User ruling 2026-12-07: the arm TOOL POINT stays within 0.10 m of the X line through its run-start
position and within +-0.40 m of its start X. The shipped real Goal 1 configs
``ur5e_real_pendulum_goal1_osc_tuned_v3n.yaml`` / ``..._v2_modelrate.yaml`` carry it.

Offline: a scripted fake direct_torque link whose joint angles follow an inverse-kinematics solution
of a scripted flange path, so the loop's FK workspace points (and the RTDE-TCP-vs-FK startup check)
see exactly that path."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import hardware.pendulum_osc_transport as pot  # noqa: E402
from controller_core.workspace_points import UR5eForwardKinematics, WorkspacePointModel  # noqa: E402
from controller_core.workspace_volume import XLineCylinderVolume, workspace_volume_from_section  # noqa: E402
from hardware.direct_torque_link import UR5eDirectTorqueLink  # noqa: E402
from hardware.direct_torque_transport import run_x_transport_direct_torque  # noqa: E402
from hardware.link import UR5eState  # noqa: E402
from hardware.safety import UR5eSafetyLimits, WorkspaceVolumeRequiredError  # noqa: E402
from hardware.transport_common import impedance_safety_config_from_section  # noqa: E402
from hardware.workspace_guard import preflight_workspace, require_start_state_inside  # noqa: E402

V3N = REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v3n.yaml"
MODELRATE = REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate.yaml"
EXPECTED = {
    "kind": "x_line_cylinder",
    "radius_m": 0.10,
    "x_half_length_m": 0.40,
    "anchor": "start_tool_point",
    "points": ["tool"],
}
# a start pose far from the config's pendulum.arm_q (the cylinder must centre on the MEASURED start)
Q_START = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])  # reaches +-0.45 m in X and 0.15 m in Y
FK = UR5eForwardKinematics()
MODEL = WorkspacePointModel(FK)


def _tcp_offset(cfg_path: Path) -> np.ndarray:
    return np.asarray(yaml.safe_load(cfg_path.read_text())["hardware"]["tcp_offset_in_flange_m"], dtype=float)


def _flange(q: np.ndarray) -> np.ndarray:
    return np.asarray(MODEL.flange(q)[0], dtype=float)


def _ik_path_q(q0: np.ndarray, delta: np.ndarray, *, q_init: np.ndarray | None = None, iters: int = 40) -> np.ndarray:
    """Joint angles whose flange point is ``flange(q0) + delta`` (damped Gauss-Newton on the FK)."""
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


class ScriptedLink:
    """Fake direct_torque link following a scripted path ``table`` (joint angles, one entry per READ:
    index-driven, not wall-clock; ``qd`` is the matching joint velocity, so the model-rate monitor
    sees a consistent robot at any loop speed). Every torque command and its read index are recorded so
    'no further command after the trip' can be asserted."""

    STEP_S = 0.002

    def __init__(self, table, tcp_offset):
        # Test harness: timing noise on a shared node must not trip the cycle-lateness integrity guard
        # (a different guard, not under test); every other guard is the shipped one.
        self.limits = UR5eSafetyLimits(max_deadline_ms=1000.0, max_deadline_fraction_of_period=1.0e6)
        self.table = [np.asarray(q, dtype=float) for q in table]
        self.offset = np.asarray(tcp_offset, dtype=float)
        self.reads = 0
        self.t0: float | None = None
        self.last_q = self.table[0].copy()
        self.torque_log: list[tuple[int, float]] = []
        self.safe_stops: list[str] = []

    def connect(self, *a, **k):
        return None

    def read_state(self) -> UR5eState:
        # The PATH is driven by read index (deterministic at any machine load): read k returns table[k].
        # qd is that step divided by max(STEP_S, wall time since the previous read), the same
        # max(nominal, measured) dt the model-rate monitor integrates with, so the model/measured TCP
        # guard sees a consistent robot even when a loaded node slows the loop.
        now = time.monotonic()
        k = min(self.reads, len(self.table) - 1)
        q = self.table[k].copy()
        q_prev = self.table[max(k - 1, 0)]
        dt = max(self.STEP_S, now - self.t0) if self.t0 is not None else self.STEP_S
        qd = (q - q_prev) / dt
        self.t0 = now
        self.reads += 1
        self.last_q = q.copy()
        p, r = MODEL.flange(q)
        tcp = np.asarray(p) + np.asarray(r) @ self.offset
        rotvec = Rotation.from_matrix(np.asarray(r)).as_rotvec()
        return UR5eState(
            q=q.copy(), qd=qd, tcp_pose=np.concatenate([tcp, rotvec]),
            host_stamp_ns=time.monotonic_ns(), robot_timestamp_s=None, safety_status=None,
        )

    def get_jacobian(self) -> np.ndarray:
        return np.eye(6)

    def get_mass_matrix(self) -> np.ndarray:
        return np.eye(6)

    def direct_torque(self, tau_nm, *, friction_comp: bool = True) -> None:
        self.torque_log.append((self.reads, float(np.max(np.abs(tau_nm)))))

    def safe_stop(self, reason: str) -> None:
        self.safe_stops.append(reason)

    compose_robot_state = staticmethod(UR5eDirectTorqueLink.compose_robot_state)

    def build_robot_state(self, link_state, *, time_s, target_x, target_x_vel, dt_s=None, transport_axis_index=0):
        return self.compose_robot_state(
            link_state, jacobian=self.get_jacobian(), mass_matrix=self.get_mass_matrix(), time_s=time_s,
            target_x=target_x, target_x_vel=target_x_vel, dt_s=dt_s, transport_axis_index=transport_axis_index,
        )


def _smooth_table(direction, total_m: float, ramp_s: float) -> list[np.ndarray]:
    """Joint-angle table (one entry per ScriptedLink.STEP_S): flange displacement =
    smoothstep(t / ramp_s) * total_m * direction, held afterwards; warm-started IK."""
    direction = np.asarray(direction, dtype=float)
    n = int(round(ramp_s / ScriptedLink.STEP_S))
    table: list[np.ndarray] = []
    for kk in range(n + 2):
        u = min(kk / n, 1.0)
        u = u * u * (3.0 - 2.0 * u)
        table.append(_ik_path_q(Q_START, u * total_m * direction, q_init=table[-1] if table else None))
    return table


def _run(link, tmp_path, *, duration_s: float):
    return run_x_transport_direct_torque(
        link,  # type: ignore[arg-type]
        config_path=V3N,
        target_x_delta_m=0.0,
        move_duration_s=duration_s / 2.0,
        duration_s=duration_s,
        output_dir=tmp_path,
        motion_opt_in=True,
        record_latency=False,
        dynamics_source="local",
        enable_residual_observer=False,
        # CLI rate-guard overrides (shipped defaults 0.05 m/s, 0.5 m/s^2 are for 1 cm moves): the scripted
        # 30-45 cm path would trip those first; the geometry guard is what these tests are about.
        max_tcp_speed_mps_override=100.0,
        max_tcp_accel_mps2_override=1.0e5,
    )


# --------------------------------------------------------------------------- config re-parse
@pytest.mark.parametrize("cfg_path", [V3N, MODELRATE], ids=lambda p: p.name)
def test_real_configs_carry_the_volume_every_field_reparsed(cfg_path):
    raw = yaml.safe_load(cfg_path.read_text())["controller"]["safety"]
    assert raw["guard_profile"] == "workspace"
    assert raw["workspace_volume"] == EXPECTED  # exactly the ruled numbers, nothing else, no margin key
    sc = impedance_safety_config_from_section(raw)
    v = sc.workspace_volume
    assert isinstance(v, XLineCylinderVolume)
    assert (v.kind, v.radius_m, v.x_half_length_m, v.anchor_mode, v.points, v.margin_m, v.frame) == (
        "x_line_cylinder", 0.10, 0.40, "start_tool_point", ("tool",), 0.0, "base")
    assert not v.anchored
    config = pot.load_pendulum_osc_config(cfg_path)
    for stage in config.envelopes_raw:
        env = config.envelope_for(stage)
        assert env.safety_cfg.guard_profile == "workspace"
        ev = env.safety_cfg.workspace_volume
        assert isinstance(ev, XLineCylinderVolume) and ev.to_dict() == v.to_dict() | {}
        assert env.move_limits.workspace_volume is ev


@pytest.mark.parametrize("cfg_path", [V3N, MODELRATE], ids=lambda p: p.name)
def test_preflight_accepts_the_shipped_real_configs(cfg_path):
    cfg = yaml.safe_load(cfg_path.read_text())
    pre = preflight_workspace(entry_point="t", cfg=cfg, config_path=cfg_path, start_q=cfg["pendulum"]["arm_q"])
    assert pre.active and isinstance(pre.volume, XLineCylinderVolume) and not pre.volume.anchored


# --------------------------------------------------------------------------- start anchor
def test_start_check_anchors_on_the_measured_start_tool_point_not_the_config_pose():
    cfg = yaml.safe_load(V3N.read_text())
    pre = preflight_workspace(entry_point="t", cfg=cfg, config_path=V3N)
    off = _tcp_offset(V3N)
    link = ScriptedLink([Q_START, Q_START], off)
    st = link.read_state()
    require_start_state_inside(pre, st.q, st.tcp_pose, entry_point="t")
    start_flange = _flange(Q_START)
    nominal_flange = _flange(np.asarray(cfg["pendulum"]["arm_q"], dtype=float))
    assert np.linalg.norm(start_flange - nominal_flange) > 0.03  # a genuinely different start (cm, far above the 5 mm FK tolerance)
    assert pre.volume.anchor_m == pytest.approx(tuple(start_flange), abs=1e-12)
    # and it is the cylinder around THAT start: +-0.0999/0.1001 radial, +-0.3999/0.4001 axial from it
    for d, ok in (([0, 0.0999, 0], True), ([0, 0.1001, 0], False), ([0.3999, 0, 0], True), ([-0.4001, 0, 0], False)):
        assert pre.volume.check({"flange": start_flange + d}).ok is ok
    # the body/pendulum balls of the start pose play no part
    assert pre.volume.check(MODEL.point_set(Q_START)).ok


def test_start_check_refuses_a_cylinder_that_does_not_bound_the_arm():
    cfg = yaml.safe_load(V3N.read_text())
    cfg["controller"]["safety"]["workspace_volume"] = dict(EXPECTED, x_half_length_m=1.9)
    pre = preflight_workspace(entry_point="t", cfg=cfg, config_path=V3N)  # closed by construction pre-anchor? 1.9 < 2.0
    link = ScriptedLink([Q_START, Q_START], _tcp_offset(V3N))
    st = link.read_state()
    with pytest.raises(WorkspaceVolumeRequiredError, match="does not bound the arm"):
        require_start_state_inside(pre, st.q, st.tcp_pose, entry_point="t")


# --------------------------------------------------------------------------- fake-link transport runs
def test_transport_trips_on_an_11_cm_y_drift_with_the_volume_reason_and_sends_nothing_after(tmp_path):
    link = ScriptedLink(_smooth_table([0.0, 1.0, 0.0], 0.15, 0.3), _tcp_offset(V3N))
    res = _run(link, tmp_path, duration_s=8.0)
    reason = res.summary["termination_reason"]
    assert "x_line_cylinder" in reason and "radial distance" in reason and "tool point flange" in reason, reason
    assert "(limit 0.1000 m)" in reason and "(limit 0.4000 m)" in reason
    assert "joint" not in reason and "TCP" not in reason  # the volume guard, not a rate/integrity guard
    assert link.safe_stops  # e-stop path: safe_stop after the trip
    total_reads = link.reads
    # the tripped cycle is the last read; no torque was commanded on it (or ever after) except the final zero
    nonzero = [(r, m) for r, m in link.torque_log if m > 0.0]
    assert nonzero and all(r < total_reads for r, _ in nonzero)
    assert link.torque_log[-1][1] == 0.0
    tripped_flange = _flange(link.last_q)
    dy = abs(tripped_flange[1] - _flange(Q_START)[1])
    assert 0.1 < dy < 0.115  # tripped at the first sample past 10 cm, not before


@pytest.mark.parametrize("sign", [+1.0, -1.0])
def test_transport_does_not_trip_on_30_cm_of_x_travel(tmp_path, sign):
    link = ScriptedLink(_smooth_table([sign, 0.0, 0.0], 0.30, 0.3), _tcp_offset(V3N))
    res = _run(link, tmp_path, duration_s=8.0)
    reason = res.summary["termination_reason"] or ""
    assert "x_line_cylinder" not in reason, reason
    reached = _flange(link.last_q) - _flange(Q_START)
    assert abs(reached[0]) > 0.1  # it really travelled along X


@pytest.mark.parametrize("sign", [+1.0, -1.0])
def test_transport_trips_on_41_cm_of_x_travel(tmp_path, sign):
    link = ScriptedLink(_smooth_table([sign, 0.0, 0.0], 0.45, 0.9), _tcp_offset(V3N))
    res = _run(link, tmp_path, duration_s=8.0)
    reason = res.summary["termination_reason"]
    assert "x_line_cylinder" in reason and "|dx| = 0.4" in reason, reason
    assert "(limit 0.4000 m)" in reason
    total_reads = link.reads
    assert all(r < total_reads for r, m in link.torque_log if m > 0.0)
    assert link.torque_log[-1][1] == 0.0
    dx = abs(_flange(link.last_q)[0] - _flange(Q_START)[0])
    assert 0.4 < dx < 0.41


def test_plane_volume_runs_are_unchanged_by_the_new_kind(tmp_path):
    cfg = yaml.safe_load(V3N.read_text())
    cfg["controller"]["safety"]["workspace_volume"] = {
        "margin_m": 0.0,
        "planes": [{"name": n, "normal": nv, "offset_m": 1.1} for n, nv in (
            ("x_max", [1, 0, 0]), ("x_min", [-1, 0, 0]), ("y_max", [0, 1, 0]),
            ("y_min", [0, -1, 0]), ("z_max", [0, 0, 1]), ("floor", [0, 0, -1]))],
    }
    out = tmp_path / "planes.yaml"
    out.write_text(yaml.safe_dump(cfg))
    link = ScriptedLink(_smooth_table([0.0, 1.0, 0.0], 0.15, 0.3), _tcp_offset(V3N))
    res = run_x_transport_direct_torque(
        link, config_path=out, target_x_delta_m=0.0, move_duration_s=0.5, duration_s=1.0,  # type: ignore[arg-type]
        output_dir=tmp_path, motion_opt_in=True, record_latency=False, dynamics_source="local",
        enable_residual_observer=False, max_tcp_speed_mps_override=100.0, max_tcp_accel_mps2_override=1.0e5,
    )
    assert "x_line_cylinder" not in (res.summary["termination_reason"] or "")
    assert workspace_volume_from_section(cfg["controller"]["safety"]["workspace_volume"]).planes


# --------------------------------------------------------------------------- position / velocity / urscript
class _ScriptedReceive:
    """RTDE receive fake for the servoL / speedL / URScript loops: ``q`` follows ``table`` by getActualQ call
    count (index-driven, not wall-clock), TCP = FK(q) (zero tcp offset), qd = 0."""

    def __init__(self, table):
        self.table = [np.asarray(q, dtype=float) for q in table]
        self.n = 0
        self.q = self.table[0].copy()
        self._ts = 0.0

    def getActualQ(self):
        self.q = self.table[min(self.n, len(self.table) - 1)].copy()
        self.n += 1
        return self.q.tolist()

    def getActualQd(self):
        return [0.0] * 6

    def getActualTCPPose(self):
        p, r = MODEL.flange(self.q)
        return list(np.asarray(p)) + list(Rotation.from_matrix(np.asarray(r)).as_rotvec())

    def getTimestamp(self):
        self._ts += 0.02
        return self._ts

    def getSafetyStatusBits(self):
        return 1

    def getSafetyStatus(self):
        return 1

    def disconnect(self):
        pass


class _NoopControl:
    """RTDE control fake: accepts every command, moves nothing (the scripted receive owns the robot)."""

    def servoL(self, pose, speed, acceleration, time, lookahead_time, gain):
        return True

    def speedL(self, xd, acceleration, time):
        return True

    def servoStop(self):
        return True

    def speedStop(self):
        return True

    def moveJ(self, q, speed=0.5, acceleration=0.5):
        return True

    def stopScript(self):
        pass

    def stopJ(self, a=2.0):
        pass

    def disconnect(self):
        pass


def _tcp_pose(q):
    return np.r_[_flange(q), Rotation.from_matrix(np.asarray(MODEL.flange(q)[1])).as_rotvec()]


def _y_table(total_m, n_reads, hold_reads=40):
    """Per-read joint table: flange moves 0 -> total_m along +Y over n_reads reads, then holds."""
    q = Q_START
    table = [Q_START] * 8  # the start checks read a few times before any motion
    for i in range(1, n_reads + 1):
        q = _ik_path_q(Q_START, np.array([0.0, total_m * i / n_reads, 0.0]), q_init=q)
        table.append(q)
    return table + [table[-1]] * hold_reads


def _volume_config(tmp_path):
    cfg = yaml.safe_load((REPO / "config" / "ur5e_mujoco_torque_osc_tuned.yaml").read_text())
    cfg.setdefault("controller", {}).setdefault("safety", {}).update(
        {"guard_profile": "workspace", "workspace_volume": dict(EXPECTED)})
    cfg.pop("hardware", None)
    out = tmp_path / "cyl_osc.yaml"
    out.write_text(yaml.safe_dump(cfg))
    return out


@pytest.mark.parametrize("mode", ["position", "velocity"])
def test_position_and_velocity_loops_trip_on_11_cm_of_y_and_record_the_anchor(tmp_path, mode):
    from hardware.link import UR5eLink
    from hardware.position_transport import run_x_transport_position
    from hardware.velocity_transport import run_x_transport_velocity

    recv = _ScriptedReceive(_y_table(0.16, 80))
    link = UR5eLink("127.0.0.1", 125.0, receive_factory=lambda ip, f: recv,
                    control_factory=lambda ip, f: _NoopControl())
    run = run_x_transport_position if mode == "position" else run_x_transport_velocity
    kw = {"shadow_osc": False} if mode == "position" else {}
    res = run(link, config_path=_volume_config(tmp_path), target_x_delta_m=0.01, move_duration_s=1.0,
              duration_s=3.0, output_dir=tmp_path / "out", motion_opt_in=True, rate_hz=50.0,
              max_tcp_speed_mps_override=5.0, max_tcp_accel_mps2_override=500.0, **kw)
    reason = str(res.summary["termination_reason"])
    assert "x_line_cylinder" in reason and "radial distance" in reason, reason
    anchor = res.summary["workspace_anchor_m"]
    assert anchor is not None and np.allclose(anchor, _flange(Q_START), atol=1e-6)


def test_start_check_force_re_anchors_a_stale_anchor_at_the_measured_start(tmp_path):
    """B1/S2: a stale anchor (an earlier path check, a reused instance) never survives the start check."""
    pre = preflight_workspace(entry_point="t", cfg=yaml.safe_load(_volume_config(tmp_path).read_text()))
    pre.volume.anchor_at(_flange(Q_START) + np.array([0.0, 0.12, 0.0]), force=True)
    require_start_state_inside(pre, Q_START, _tcp_pose(Q_START), entry_point="t")
    assert np.allclose(pre.volume.anchor_m, _flange(Q_START))


def test_urscript_loop_anchors_at_the_post_movej_start_and_the_movej_is_not_volume_checked(tmp_path, monkeypatch):
    """moveJ moves the flange several cm (and the volume is anchored nowhere before it): the cylinder ends
    up anchored at the POST-moveJ start, not the pre-moveJ pose, and a point 11 cm from it trips."""
    import hardware.urscript_transport as ut

    q_after = _ik_path_q(Q_START, np.array([0.0, 0.05, 0.0]))
    assert np.linalg.norm(_flange(q_after) - _flange(Q_START)) > 0.04

    class _Recv(_ScriptedReceive):
        moved = False

        def getActualQ(self):
            self.q = (q_after if _Recv.moved else Q_START).copy()
            return self.q.tolist()

    class _Ctl(_NoopControl):
        def moveJ(self, q, *a):
            _Recv.moved = True
            return True

    seen = {}
    orig = ut.require_start_state_inside

    def spy(pre, q, tcp_pose, **kw):
        seen["anchored_before_start_check"] = pre.volume.anchored
        orig(pre, q, tcp_pose, **kw)
        seen["volume"] = pre.volume
        raise ValueError("stop after the start check (the loop itself is not under test here)")

    monkeypatch.setattr(ut, "require_start_state_inside", spy)
    monkeypatch.setattr(ut, "_load_rtde_classes", lambda: (lambda ip, hz: _Ctl(), lambda ip, hz: _Recv([Q_START])))
    res = ut.run_urscript_x_transport(
        robot_ip="127.0.0.1", config_path=_volume_config(tmp_path), target_x_delta_m=0.01, move_duration_s=1.0,
        duration_s=2.0, output_dir=tmp_path / "out", motion_opt_in=True, joint_target_q=q_after)
    assert "workspace_startup_refused" in res.summary["termination_reason"], res.summary
    assert "moveJ refused" not in res.summary["termination_reason"]
    assert seen["anchored_before_start_check"] is False  # nothing anchored the run volume before the start
    vol = seen["volume"]
    assert np.allclose(vol.anchor_m, _flange(q_after)) and not np.allclose(vol.anchor_m, _flange(Q_START), atol=0.01)
    start = _flange(q_after)
    assert not vol.check({"flange": start + np.array([0.0, 0.11, 0.0])}).ok
    assert vol.check({"flange": start + np.array([0.0, 0.09, 0.0])}).ok
