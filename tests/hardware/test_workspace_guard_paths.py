"""Workspace gating of the real motion paths (review WP-S C2/C4/C5, probes): host-side preflight,
TCP-vs-FK startup check, moveJ joint-path pre-check, servoL per-cycle FK points, CLI --config.

Offline only: fakes, dry runs and source inspection. The two probe scripts are NOT executed
(review instruction); their gating order is checked from the source."""

from __future__ import annotations

import ast
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from controller_core.workspace_points import WorkspacePointModel  # noqa: E402
from hardware.joint_motion import move_joints_to_pose  # noqa: E402
from hardware.poses import HEIGHT_ALPHA_0_5_CLEARANCE_Q  # noqa: E402
from hardware.safety import (  # noqa: E402
    CartesianMoveLimits,
    CartesianMoveMonitor,
    EStopLatch,
    WorkspaceVolumeRequiredError,
)
from hardware.workspace_guard import (  # noqa: E402
    DEFAULT_REAL_CONFIG,
    WorkspaceModelMismatchError,
    check_joint_path,
    check_tcp_matches_fk,
    preflight_workspace,
    require_start_state_inside,
)

Q0 = np.asarray(HEIGHT_ALPHA_0_5_CLEARANCE_Q, dtype=float)
PM = WorkspacePointModel()


def _planes(**off):
    o = dict(x_max=1.0, x_min=1.0, y_max=1.0, y_min=1.0, z_max=1.0, z_min=0.1)
    o.update(off)
    axes = {"x_max": [1, 0, 0], "x_min": [-1, 0, 0], "y_max": [0, 1, 0], "y_min": [0, -1, 0],
            "z_max": [0, 0, 1], "z_min": [0, 0, -1]}
    return [{"name": k, "normal": axes[k], "offset_m": float(v)} for k, v in o.items()]


def _cfg(planes=None, profile="workspace", margin=0.0):
    vol = None if planes is None else {"margin_m": margin, "planes": planes}
    return {"controller": {"safety": {"guard_profile": profile, "workspace_volume": vol}}}


def _tcp_from_fk(q, offset=(0.0, 0.0, 0.0)):
    p, R = PM.flange(q)
    return np.r_[p + R @ np.asarray(offset), Rotation.from_matrix(R).as_rotvec()]


# ---------------------------------------------------------------- preflight (C5)
def test_preflight_refuses_missing_and_open_volumes_and_accepts_a_box():
    with pytest.raises(WorkspaceVolumeRequiredError, match="workspace_volume"):
        preflight_workspace(entry_point="t", cfg=_cfg(None))
    with pytest.raises(WorkspaceVolumeRequiredError, match="UNBOUNDED"):
        preflight_workspace(entry_point="t", cfg=_cfg([{"name": "floor", "normal": [0, 0, -1], "offset_m": 0.1}]))
    with pytest.raises(WorkspaceVolumeRequiredError, match="UNBOUNDED"):
        preflight_workspace(entry_point="t", cfg=_cfg(_planes()[:5]))
    pre = preflight_workspace(entry_point="t", cfg=_cfg(_planes()), start_q=Q0)
    assert pre.active
    legacy = preflight_workspace(entry_point="t", cfg=_cfg(None, profile="legacy_tube"))
    assert not legacy.active


def test_preflight_refuses_a_start_pose_whose_body_balls_are_outside():
    z_top = float(np.max(PM.point_set(Q0).positions[:, 2] + PM.point_set(Q0).radii))
    with pytest.raises(WorkspaceVolumeRequiredError, match="start"):
        preflight_workspace(entry_point="t", cfg=_cfg(_planes(z_max=z_top - 0.01)), start_q=Q0)
    preflight_workspace(entry_point="t", cfg=_cfg(_planes(z_max=z_top + 0.01)), start_q=Q0)


def test_preflight_refuses_a_start_pose_inside_by_less_than_the_margin():
    z_top = float(np.max(PM.point_set(Q0).positions[:, 2] + PM.point_set(Q0).radii))
    with pytest.raises(WorkspaceVolumeRequiredError):
        preflight_workspace(entry_point="t", cfg=_cfg(_planes(z_max=z_top + 0.01), margin=0.02), start_q=Q0)


def test_pendulum_section_adds_the_sweep_ball_at_the_start_pose():
    for section in ({}, {"rod_length_m": 0.12}):
        cfg = _cfg(_planes())
        cfg["pendulum"] = section
        pre = preflight_workspace(entry_point="t", cfg=cfg)
        assert "pendulum_sweep" in pre.model.point_set(Q0).names
    assert "pendulum_sweep" not in preflight_workspace(entry_point="t", cfg=_cfg(_planes())).model.point_set(Q0).names


# ---------------------------------------------------------------- TCP vs FK and start state (C4)
def test_tcp_vs_fk_with_offset_and_the_10mm_refusal():
    off = (0.0018, -0.0017, 0.0303)
    ok, err, _ = check_tcp_matches_fk(_tcp_from_fk(Q0, off), Q0, PM, off)
    assert ok and err < 1e-9
    bad = _tcp_from_fk(Q0, off)
    bad[1] += 0.010
    ok, err, detail = check_tcp_matches_fk(bad, Q0, PM, off)
    assert not ok and err == pytest.approx(0.010, abs=1e-9) and "implied offset" in detail
    pre = preflight_workspace(entry_point="t", cfg=_cfg(_planes()))
    with pytest.raises(WorkspaceModelMismatchError, match="disagrees with it"):
        require_start_state_inside(pre, Q0, bad, entry_point="t")


AXES = {"x_max": [1, 0, 0], "x_min": [-1, 0, 0], "y_max": [0, 1, 0], "y_min": [0, -1, 0],
        "z_max": [0, 0, 1], "z_min": [0, 0, -1]}


def _sup(q, key):
    ps = PM.point_set(q)
    return float(np.max(ps.positions @ np.asarray(AXES[key], float) + ps.radii))


def _separating_plane(q_in, q_out):
    """(plane key, offset) with every ball of q_in inside and some ball of q_out outside."""
    key = max(AXES, key=lambda k: _sup(q_out, k) - _sup(q_in, k))
    assert _sup(q_out, key) > _sup(q_in, key) + 0.02
    return key, 0.5 * (_sup(q_in, key) + _sup(q_out, key))


def test_start_state_outside_raises_and_no_volume_is_a_no_op():
    q_up = Q0 + np.array([0.8, 0, 0, 0, 0, 0])
    key, off = _separating_plane(Q0, q_up)
    pre = preflight_workspace(entry_point="t", cfg=_cfg(_planes(**{key: off})))
    require_start_state_inside(pre, Q0, _tcp_from_fk(Q0), entry_point="t")
    with pytest.raises(WorkspaceVolumeRequiredError, match="measured start pose is outside"):
        require_start_state_inside(pre, q_up, _tcp_from_fk(q_up), entry_point="t")
    legacy = preflight_workspace(entry_point="t", cfg=_cfg(None, profile="legacy_tube"))
    require_start_state_inside(legacy, q_up, np.zeros(6), entry_point="t")   # no volume: nothing checked


# ---------------------------------------------------------------- moveJ (C2)
def _crossing_case():
    from controller_core.workspace_points import interpolate_joint_path

    q1 = Q0 + np.array([3.0, 0, 0, 0, 0, 0])
    for key, n in (("x_max", [1, 0, 0]), ("x_min", [-1, 0, 0]), ("y_max", [0, 1, 0]), ("y_min", [0, -1, 0])):
        sup = [float(np.max(PM.point_set(q).positions @ np.asarray(n, float) + PM.point_set(q).radii))
               for q in interpolate_joint_path(Q0, q1)]
        if max(sup) > max(sup[0], sup[-1]) + 0.05:
            return q1, key, 0.5 * (max(sup) + max(sup[0], sup[-1]))
    raise AssertionError("no crossing plane")


def test_check_joint_path_catches_a_mid_path_exit_with_both_ends_inside():
    q1, key, off = _crossing_case()
    pre = preflight_workspace(entry_point="t", cfg=_cfg(_planes(**{key: off})))
    assert pre.volume.check(PM.point_set(Q0)).ok and pre.volume.check(PM.point_set(q1)).ok
    res = check_joint_path(pre.volume, pre.model, Q0, q1)
    assert not res.ok and 0 < res.worst_sample < res.n_samples - 1
    assert res.n_samples >= int(np.ceil(3.0 / np.radians(1.0))) + 1


@dataclass
class _State:
    q: np.ndarray
    qd: np.ndarray
    tcp_pose: np.ndarray


class _FakeDTLink:
    """Duck-typed UR5eDirectTorqueLink: instant-settling moveJ, records commands."""

    def __init__(self, q, tcp_error_m=0.0):
        self.q = np.asarray(q, float)
        self.tcp_error_m = tcp_error_m
        self.move_j_calls = []
        self.stops = []

    def read_state(self):
        tcp = _tcp_from_fk(self.q)
        tcp[0] += self.tcp_error_m
        return _State(self.q.copy(), np.zeros(6), tcp)

    def direct_torque(self, tau, friction_comp=True):
        pass

    def move_j(self, q, speed_rad_s, acceleration_rad_s2):
        self.move_j_calls.append(np.asarray(q, float))
        self.q = np.asarray(q, float)

    def safe_stop(self, reason):
        self.stops.append(reason)


def test_move_joints_to_pose_refuses_without_a_preflight():
    link, estop = _FakeDTLink(Q0), EStopLatch()
    res = move_joints_to_pose(link, estop, target_q_rad=Q0, motion_opt_in=True)
    assert not res.ok and "no workspace preflight" in res.reason and estop.tripped
    assert link.move_j_calls == []


def test_move_joints_to_pose_is_not_checked_against_the_volume():
    """User ruling 2026-12-07 "moveJ has no checks": a path that leaves the plane volume, and a target
    outside it, are NOT refused or stopped by the volume (integrity checks stay: see the tests below)."""
    q1, key, off = _crossing_case()
    pre = preflight_workspace(entry_point="t", cfg=_cfg(_planes(**{key: off})))
    link, estop = _FakeDTLink(Q0), EStopLatch()
    res = move_joints_to_pose(link, estop, target_q_rad=q1, motion_opt_in=True, workspace=pre)
    assert res.ok, res.reason
    assert len(link.move_j_calls) == 1 and not estop.tripped


def test_move_j_does_not_anchor_the_cylinder_and_the_start_check_anchors_after_it():
    cfg = {"controller": {"safety": {"guard_profile": "workspace", "workspace_volume": {
        "kind": "x_line_cylinder", "radius_m": 0.10, "x_half_length_m": 0.40,
        "anchor": "start_tool_point", "points": ["tool"]}}}}
    pre = preflight_workspace(entry_point="t", cfg=cfg)
    cyl = pre.volume
    q1 = Q0 + np.array([0.3, 0, 0, 0, 0, 0])
    link, estop = _FakeDTLink(Q0), EStopLatch()
    res = move_joints_to_pose(link, estop, target_q_rad=q1, motion_opt_in=True, workspace=pre)
    assert res.ok, res.reason
    assert not cyl.anchored  # the moveJ leaves no anchor behind
    st = link.read_state()
    require_start_state_inside(pre, st.q, st.tcp_pose, entry_point="t")
    assert cyl.anchored
    start = np.asarray(cyl.anchor_m)
    # a stale anchor from before is overridden: force re-anchor at the post-moveJ start
    cyl.anchor_at(start + np.array([0.0, 0.15, 0.0]), force=True)
    require_start_state_inside(pre, st.q, st.tcp_pose, entry_point="t")
    assert np.allclose(cyl.anchor_m, start)
    pts = {"tool": start + np.array([0.0, 0.11, 0.0])}
    assert not cyl.check(pts).ok


def test_move_joints_to_pose_refuses_a_tcp_that_disagrees_with_fk():
    pre = preflight_workspace(entry_point="t", cfg=_cfg(_planes()))
    link, estop = _FakeDTLink(Q0, tcp_error_m=0.01), EStopLatch()
    res = move_joints_to_pose(link, estop, target_q_rad=Q0, motion_opt_in=True, workspace=pre)
    assert not res.ok and "disagrees with it" in res.reason and link.move_j_calls == []


def test_move_joints_to_pose_inside_the_volume_moves():
    pre = preflight_workspace(entry_point="t", cfg=_cfg(_planes()))
    link, estop = _FakeDTLink(Q0), EStopLatch()
    res = move_joints_to_pose(link, estop, target_q_rad=Q0 + np.array([0.1, 0, 0, 0, 0, 0]),
                              motion_opt_in=True, workspace=pre)
    assert res.ok, res.reason
    assert len(link.move_j_calls) == 1


# ---------------------------------------------------------------- servoL (C2/C4)
def _servo_link(q_rows, tcp_rows):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_motion import _link_with_pose_and_q_sequences

    return _link_with_pose_and_q_sequences(tcp_rows, q_rows)


def test_servol_refuses_workspace_profile_without_a_volume():
    from hardware.motion import move_cartesian_bounded

    link, control = _servo_link([Q0], [_tcp_from_fk(Q0)])
    link.connect(with_control=True)
    monitor = CartesianMoveMonitor(CartesianMoveLimits(guard_profile="workspace"))
    with pytest.raises(WorkspaceVolumeRequiredError):
        move_cartesian_bounded(link, monitor, EStopLatch(), axis_index=0, distance_m=0.01, motion_opt_in=True,
                               duration_s=0.1)
    assert control.servo_l_calls == 0


def test_servol_checks_fk_body_points_each_cycle_not_the_rtde_tcp():
    """The RTDE TCP stays put; the reported q drifts so the FK forearm rises through the ceiling."""
    from hardware.motion import move_cartesian_bounded

    n = 40
    q_rows = [Q0 + np.array([0.02 * i, 0, 0, 0, 0, 0]) for i in range(n)]
    key, off = _separating_plane(q_rows[0], q_rows[-1])
    tcp0 = _tcp_from_fk(Q0)
    # The start-up wait consumes the first 4 reads (1 + 3 clock advances) before the move starts:
    # pad with 3 extra rest rows so the START state is still row 0 (TCP == FK(q) at the start).
    q_rows = [q_rows[0]] * 3 + q_rows
    # TCP-vs-FK must hold at the start; afterwards the TCP is frozen (would never trip on the TCP).
    link, control = _servo_link(q_rows, [tcp0] * len(q_rows))
    link.connect(with_control=True)
    vol = {"margin_m": 0.0, "planes": _planes(**{key: off})}
    lim = replace(CartesianMoveLimits(guard_profile="workspace", workspace_volume=vol), qd_max_radps=100.0)
    monitor = CartesianMoveMonitor(lim)
    res = move_cartesian_bounded(link, monitor, EStopLatch(), axis_index=0, distance_m=0.0, motion_opt_in=True,
                                 duration_s=n / 125.0)
    assert not res.ok and f"crossed {key}" in res.reason and "tcp" not in res.reason.split("crossed")[0]
    assert 0 < control.servo_l_calls < n


# ---------------------------------------------------------------- CLIs (dry run, no connection)
def _write_cfg(tmp_path, planes, profile="workspace"):
    base = yaml.safe_load(DEFAULT_REAL_CONFIG.read_text())
    base.setdefault("controller", {}).setdefault("safety", {})
    base["controller"]["safety"]["guard_profile"] = profile
    base["controller"]["safety"]["workspace_volume"] = None if planes is None else {"margin_m": 0.0, "planes": planes}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(base))
    return p


def _run_cli(args):
    return subprocess.run([sys.executable, *args], cwd=REPO, capture_output=True, text=True, timeout=120)


def test_move_joints_cli_dry_run_refuses_without_a_volume_and_reports_clearance_with_one(tmp_path):
    r = _run_cli(["tools/ur5e_move_joints.py", "--robot-ip", "127.0.0.1", "--dry-run", "--config",
                  str(_write_cfg(tmp_path, None))])
    assert r.returncode == 2 and "[BLOCKED]" in r.stderr, (r.stdout, r.stderr)
    big = _write_cfg(tmp_path, _planes(x_max=1.1, x_min=1.1, y_max=1.1, y_min=1.1, z_max=1.1, z_min=0.3))
    r = _run_cli(["tools/ur5e_move_joints.py", "--robot-ip", "127.0.0.1", "--dry-run", "--config", str(big)])
    assert r.returncode == 0 and "min clearance" in r.stdout, (r.stdout, r.stderr)


def test_move_joints_cli_defaults_to_the_goal1_real_config():
    r = _run_cli(["tools/ur5e_move_joints.py", "--help"])
    assert r.returncode == 0 and "--config" in r.stdout
    src = (REPO / "tools" / "ur5e_move_joints.py").read_text()
    assert "default=DEFAULT_REAL_CONFIG" in src
    assert DEFAULT_REAL_CONFIG.name == "ur5e_real_pendulum_goal1_osc.yaml"


def test_move_cli_dry_run_refuses_without_a_volume(tmp_path):
    r = _run_cli(["tools/ur5e_move.py", "--robot-ip", "127.0.0.1", "--axis", "x", "--direction", "left",
                  "--distance-m", "0.01", "--dry-run", "--config", str(_write_cfg(tmp_path, None))])
    assert r.returncode == 2 and "[BLOCKED]" in r.stderr, (r.stdout, r.stderr)


# ---------------------------------------------------------------- probes (source only; not executed)
NETWORK_CALLS = {"dashboard_command", "query_remote_control", "UR5eLink", "UR5eDirectTorqueLink",
                 "RTDEControlInterface", "RTDEReceiveInterface"}


@pytest.mark.parametrize("probe", ["_rtde_control_probe.py", "_direct_torque_pulse_test.py"])
def test_probes_gate_opt_in_and_workspace_before_any_network_call(probe):
    tree = ast.parse((REPO / "tools" / probe).read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    order = []
    for node in ast.walk(main):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            order.append((node.lineno, name))
        if isinstance(node, ast.Attribute) and node.attr == "motion_opt_in":
            order.append((node.lineno, "motion_opt_in"))
    order.sort()
    names = [n for _, n in order]
    first_net = min(i for i, n in enumerate(names) if n in NETWORK_CALLS)
    assert "motion_opt_in" in names[:first_net]
    assert "preflight_workspace" in names[:first_net]
    assert "require_start_state_inside" in names
    src = (REPO / "tools" / probe).read_text()
    assert "--i-understand-this-moves-the-robot" in src and "default=DEFAULT_REAL_CONFIG" in src


# ---------------------------------------------------------------- direct_torque startup (C4) + L6 wiring
def _dt_case(tmp_path, tcp_error_m, rate_source="finite_difference"):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_model_rate_transports as tmr
    from _guard_profile_configs import config_copy_with_safety
    from hardware.direct_torque_transport import run_x_transport_direct_torque

    q = tmr.Q0
    vol = {"margin_m": 0.0, "planes": _planes(x_max=1.1, x_min=1.1, y_max=1.1, y_min=1.1, z_max=1.1, z_min=0.3)}
    cfg = config_copy_with_safety(tmr.OSC_CONFIG, f"ws_dt_{rate_source}", guard_profile="workspace",
                                  workspace_volume=vol, tcp_rate_source=rate_source)
    pose = _tcp_from_fk(q)
    pose[0] += tcp_error_m
    link = tmr._DTLink(pose)
    sent, stops = [], []
    link.direct_torque = lambda tau, friction_comp=True: sent.append(np.asarray(tau))
    link.safe_stop = lambda reason: stops.append(reason)

    def run():
        return run_x_transport_direct_torque(
            link, config_path=cfg, target_x_delta_m=0.0, move_duration_s=0.02, duration_s=0.03, output_dir=tmp_path,
            motion_opt_in=True, record_latency=False, dynamics_source="local", enable_residual_observer=False)
    return run, sent, stops


def test_direct_torque_refuses_when_the_rtde_tcp_disagrees_with_fk(tmp_path):
    run, sent, stops = _dt_case(tmp_path, tcp_error_m=0.010)
    with pytest.raises(WorkspaceModelMismatchError, match="disagrees with it"):
        run()
    assert sent == [] and stops and "workspace startup check failed" in stops[0]


def test_direct_torque_runs_with_fk_consistent_tcp_and_seeds_the_model_accel_window(tmp_path, monkeypatch):
    import test_model_rate_transports as tmr

    run, sent, stops = _dt_case(tmp_path, tcp_error_m=0.0, rate_source="model")
    captured = tmr._spy(monkeypatch, "hardware.direct_torque_transport")
    res = run()
    assert sent, (res, stops)
    kw = captured["start"][0]
    assert {"model_reference_position", "start_qd", "start_jacobian", "nominal_dt_s"} <= set(kw)
    assert np.asarray(kw["start_jacobian"]).shape == (6, 6) and kw["nominal_dt_s"] == pytest.approx(0.002)
