"""Line frame: the arm is symmetric about the base's vertical axis, so

    "Goal 1 + line frame at psi (= start pan)"  ==  "pan rotated by -psi + base X, frame off".

Joint torques / velocities are frame-free; only Cartesian quantities rotate. These tests check that
identity at the controller (OSC torque and the velocity law's twist), in the full MuJoCo transport
rollout, and that rotating nothing / the wrong thing is detected (mutation check)."""

from __future__ import annotations

import glob
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from controller_core.cartesian_velocity_controller import CartesianVelocityConfig, CartesianVelocityController  # noqa: E402
from controller_core.line_frame import LineFrame, line_frame_from_section, reach_heading_rad, rot_z  # noqa: E402
from controller_core.x_axis_cartesian_impedance import (  # noqa: E402
    CartesianImpedanceConfig,
    XAxisCartesianImpedanceController,
)
from hardware.direct_torque_link import UR5eDirectTorqueLink  # noqa: E402
from hardware.line_frame_start import resolve_line_frame  # noqa: E402
from hardware.link import UR5eState  # noqa: E402
from hardware.local_dynamics import LocalMujocoDynamics  # noqa: E402

GOAL1_Q = np.array([-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963267948966, 0.0206])
V3N = REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v3n.yaml"
V3N_LF = REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v3n_linefrm.yaml"
VEL = REPO / "config" / "ur5e_real_velocity_goal1_xline.yaml"
VEL_LF = REPO / "config" / "ur5e_real_velocity_goal1_xline_linefrm.yaml"
QD = np.array([0.02, -0.03, 0.015, 0.04, -0.01, 0.02])


@pytest.fixture(scope="module")
def dyn():
    return LocalMujocoDynamics()


def _tcp_pose(dyn, q):
    pos, quat, _ = dyn.fk_and_jacobian(q)
    rotvec = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_rotvec()
    return np.concatenate([pos, rotvec])


def _link_state(dyn, q, qd):
    return UR5eState(q=np.asarray(q, float), qd=np.asarray(qd, float), tcp_pose=_tcp_pose(dyn, q),
                     host_stamp_ns=0, robot_timestamp_s=None, safety_status=None)


def _osc_tau(dyn, q, lf, *, dx=0.03, cfg_path=V3N):
    """Controller torque at ``q`` built exactly like the real loop (compose_robot_state, local dynamics)."""
    ctrl_cfg = yaml.safe_load(cfg_path.read_text())["controller"]
    controller = XAxisCartesianImpedanceController(CartesianImpedanceConfig.from_controller_yaml_section(ctrl_cfg))
    kw = {} if lf is None else {"line_frame": lf}
    s0 = _link_state(dyn, q, np.zeros(6))
    J0, M0 = dyn.jacobian_and_mass_matrix(q)
    x0 = float((s0.tcp_pose if lf is None else lf.rotvec_pose_to_line(s0.tcp_pose))[0])
    controller.reset_from_state(
        UR5eDirectTorqueLink.compose_robot_state(s0, jacobian=J0, mass_matrix=M0, time_s=0.0, target_x=x0,
                                                 target_x_vel=0.0, **kw))
    s1 = _link_state(dyn, q, QD)
    J, M = dyn.jacobian_and_mass_matrix(q)
    robot_state = UR5eDirectTorqueLink.compose_robot_state(
        s1, jacobian=J, mass_matrix=M, time_s=0.01, target_x=x0 + dx, target_x_vel=0.05, dt_s=0.002,
        target_x_accel=0.02, transport_axis_index=0, **kw)
    return np.asarray(controller.compute(robot_state).tau, dtype=float)


def _start_heading(dyn, q=GOAL1_Q):
    lf, rec = resolve_line_frame({"enabled": True, "heading": "start_reach"}, q, _tcp_pose(dyn, q), dyn=dyn)
    return lf, rec


def test_reach_heading_at_goal1_is_the_start_pan_and_points_outward(dyn):
    lf, rec = _start_heading(dyn)
    assert rec["source"] == "start_reach"
    assert lf.heading_rad == pytest.approx(GOAL1_Q[0], abs=1e-9)  # = start pan angle (FK of the lift axis)
    # outward: +line X has a positive component along the start tool point's base XY
    tool_xy = dyn.site_position(GOAL1_Q)[:2]
    u = np.array([math.cos(lf.heading_rad), math.sin(lf.heading_rad)])
    assert float(u @ tool_xy) > 0.3
    # the lift axis really is horizontal and perpendicular to the heading
    axis = dyn.joint_axis_world(GOAL1_Q, "shoulder_lift_joint")
    assert abs(axis[2]) < 1e-9 and abs(float(axis[:2] @ u)) < 1e-9
    # and it is independent of the sign hint when the hint is outward
    assert reach_heading_rad(axis, tool_xy) == pytest.approx(reach_heading_rad(-axis, tool_xy))


def test_default_off_resolves_to_no_frame(dyn):
    for section in (None, {}, {"enabled": False, "heading": "start_reach"}):
        lf, rec = resolve_line_frame(section, GOAL1_Q, _tcp_pose(dyn, GOAL1_Q), dyn=dyn)
        assert lf is None and rec["enabled"] is False


def test_osc_torque_invariance_goal1_line_frame_vs_pan_shifted_base_x(dyn):
    lf, _ = _start_heading(dyn)
    q_b = GOAL1_Q.copy()
    q_b[0] -= lf.heading_rad  # pan rotated by -psi
    tau_a = _osc_tau(dyn, GOAL1_Q, lf)
    tau_b = _osc_tau(dyn, q_b, None)
    assert np.max(np.abs(tau_a)) > 1e-3  # a real, non-trivial torque
    np.testing.assert_allclose(tau_a, tau_b, atol=1e-9, rtol=0)


def test_osc_torque_invariance_mutation_unrotated_jacobian_is_detected(dyn, monkeypatch):
    """The key test must FAIL if the Jacobian is not rotated with the state (mutation check)."""
    lf, _ = _start_heading(dyn)
    q_b = GOAL1_Q.copy()
    q_b[0] -= lf.heading_rad
    tau_b = _osc_tau(dyn, q_b, None)
    monkeypatch.setattr(LineFrame, "jacobian_to_line", lambda self, jac: np.asarray(jac, dtype=float))
    tau_mut = _osc_tau(dyn, GOAL1_Q, lf)
    assert np.max(np.abs(tau_mut - tau_b)) > 1e-3
    # and the un-mutated rotation of position only (state rotated, nothing else) is wrong as well
    monkeypatch.undo()
    tau_ok = _osc_tau(dyn, GOAL1_Q, lf)
    np.testing.assert_allclose(tau_ok, tau_b, atol=1e-9, rtol=0)


def test_osc_torque_line_frame_heading_zero_equals_no_frame(dyn):
    np.testing.assert_allclose(_osc_tau(dyn, GOAL1_Q, LineFrame(0.0)), _osc_tau(dyn, GOAL1_Q, None), atol=1e-12, rtol=0)


def _vel_twist(dyn, q, lf, dx=0.05, v=0.02):
    ctrl = yaml.safe_load(VEL.read_text())["controller"]
    controller = CartesianVelocityController(CartesianVelocityConfig.from_controller_yaml_section(ctrl))

    def view(link_state):
        pose = link_state.tcp_pose if lf is None else lf.rotvec_pose_to_line(link_state.tcp_pose)
        from controller_core.kinematics_utils import rotvec_to_quat_wxyz
        return pose, rotvec_to_quat_wxyz(pose[3:6])

    s0 = _link_state(dyn, q, np.zeros(6))
    pose0, quat0 = view(s0)
    controller.reset_from_state({"time": 0.0, "q": s0.q, "qd": s0.qd, "ee_pos": pose0[:3].copy(), "ee_quat": quat0,
                                 "target_x": float(pose0[0])})
    s1 = _link_state(dyn, q, QD)
    pose1, quat1 = view(s1)
    target = pose0[:3].copy()
    target[0] += dx
    xd = controller.compute({"time": 0.01, "q": s1.q, "qd": s1.qd, "ee_pos": pose1[:3].copy(), "ee_quat": quat1,
                             "target_x": float(target[0]), "target_ee_pos": target,
                             "target_ee_vel": np.array([v, 0.0, 0.0])})
    return np.asarray(xd, dtype=float)


def test_velocity_law_invariance_and_base_twist_back_rotation(dyn):
    lf, _ = _start_heading(dyn)
    q_b = GOAL1_Q.copy()
    q_b[0] -= lf.heading_rad
    xd_line = _vel_twist(dyn, GOAL1_Q, lf)
    xd_b = _vel_twist(dyn, q_b, None)
    np.testing.assert_allclose(xd_line, xd_b, atol=1e-9, rtol=0)
    base = lf.twist_to_base(xd_line)
    r6 = np.zeros((6, 6))
    r6[:3, :3] = r6[3:, 3:] = rot_z(lf.heading_rad)
    np.testing.assert_allclose(base, r6 @ xd_b, atol=1e-9, rtol=0)
    # the commanded motion is along line X = (cos psi, sin psi, 0) in the base frame
    lin = base[:3]
    assert abs(lin[0] * math.sin(lf.heading_rad) - lin[1] * math.cos(lf.heading_rad)) < 0.05 * np.linalg.norm(lin)
    assert lin[0] * math.cos(lf.heading_rad) + lin[1] * math.sin(lf.heading_rad) > 0.0


def test_build_mujoco_state_identity_frame_matches_off_and_rotation_is_consistent():
    import mujoco

    from simulation.ur5e_mujoco_torque import apply_start_q, build_mujoco_state, load_model

    model, data, site_id, joint_ids, _ = load_model(REPO / "assets" / "ur5e_torque" / "scene.xml")
    apply_start_q(model, data, GOAL1_Q)
    qd = QD.copy()
    for i, jid in enumerate(joint_ids):
        data.qvel[int(model.jnt_dofadr[jid])] = qd[i]
    base_kw = dict(site_id=site_id, joint_ids=joint_ids, time_s=0.0, dt_s=0.002, target_x=0.0)
    off = build_mujoco_state(model, data, **base_kw)
    ident = build_mujoco_state(model, data, **base_kw, line_frame=LineFrame(0.0))
    assert off.ee_pos_base is None
    for f in ("ee_pos", "ee_quat", "ee_lin_vel", "ee_ang_vel", "jacobian"):
        np.testing.assert_allclose(getattr(ident, f), getattr(off, f), atol=1e-12, rtol=0)
    lf = LineFrame(GOAL1_Q[0])
    rot = build_mujoco_state(model, data, **base_kw, line_frame=lf)
    np.testing.assert_allclose(rot.ee_pos_base, off.ee_pos, atol=0, rtol=0)
    np.testing.assert_allclose(rot.ee_pos, lf.R.T @ off.ee_pos, atol=1e-12)
    np.testing.assert_allclose(rot.ee_lin_vel, rot.jacobian[:3] @ qd, atol=1e-10)
    np.testing.assert_allclose(rot.ee_ang_vel, rot.jacobian[3:] @ qd, atol=1e-10)
    np.testing.assert_allclose(rot.mass_matrix, off.mass_matrix, atol=0, rtol=0)  # frame-free
    del mujoco


def _run_sim(cfg: Path, q, out: Path, *, dx=0.02, move=0.5, duration=0.6):
    out.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, str(REPO / "tools" / "ur5e_mujoco_torque_experiments.py"), "--mode", "controller-rollout",
         "--controller-kind", "impedance", "--gravity-mode", "gravity_comp", "--trajectory-profile",
         "min_jerk_move_hold", "--move-duration", str(move), "--duration", str(duration), "--target-x-delta",
         str(dx), "--config", str(cfg), "--start-q-rad", *[repr(float(v)) for v in q], "--no-plot",
         "--output-dir", str(out)],
        cwd=str(REPO), check=False, text=True, capture_output=True)
    traces = sorted(glob.glob(str(out / "**" / "trace.jsonl"), recursive=True))
    assert traces, proc.stderr[-2000:]
    rows = [json.loads(line) for line in Path(traces[-1]).read_text().splitlines()]
    summary = json.loads(Path(traces[-1].replace("trace.jsonl", "summary.json")).read_text())
    return np.array([r["q"] for r in rows]), rows, summary


def test_sim_x_transport_invariance_goal1_line_frame_vs_pan_shifted(tmp_path, dyn):
    lf, _ = _start_heading(dyn)
    q_b = GOAL1_Q.copy()
    q_b[0] -= lf.heading_rad
    qa, rows_a, sum_a = _run_sim(V3N_LF, GOAL1_Q, tmp_path / "linefrm")
    qb, _, sum_b = _run_sim(V3N, q_b, tmp_path / "panshift")
    assert qa.shape == qb.shape and qa.shape[0] > 100
    d = qa - qb
    assert np.ptp(d[:, 0]) < 1e-9 and d[0, 0] == pytest.approx(lf.heading_rad, abs=1e-9)  # constant pan offset only
    assert np.max(np.abs(d[:, 1:])) < 1e-9
    assert sum_a["line_frame"]["enabled"] is True
    assert sum_a["line_frame"]["heading_rad"] == pytest.approx(lf.heading_rad)
    assert sum_a["achieved_x_delta_m"] == pytest.approx(sum_b["achieved_x_delta_m"], abs=1e-9)
    assert sum_a["success"] is True and sum_b["success"] is True
    # trace keeps the raw base ee_pos and carries line_pos; the cylinder is anchored in the base frame
    r = rows_a[-1]
    assert np.allclose(lf.R.T @ np.asarray(r["ee_pos"]), r["line_pos"], atol=1e-12)
    assert sum_a["workspace_anchor_m"] == pytest.approx(list(sum_a["initial_ee_pos_base"]), abs=1e-9)
    assert sum_a["workspace_volume"]["heading_rad"] == pytest.approx(lf.heading_rad)
    assert "heading_rad" not in sum_b["workspace_volume"]


def test_sim_default_off_heading_zero_degrees_is_bit_identical_to_absent_key(tmp_path):
    cfg = yaml.safe_load(V3N.read_text())
    cfg["controller"]["line_frame"] = {"enabled": True, "heading": 0.0}
    p = tmp_path / "zero_heading.yaml"
    p.write_text(yaml.safe_dump(cfg))
    q_on, _, _ = _run_sim(p, GOAL1_Q, tmp_path / "on")
    q_off, _, _ = _run_sim(V3N, GOAL1_Q, tmp_path / "off")
    assert np.array_equal(q_on, q_off)


def test_line_frame_and_task_rotation_are_mutually_exclusive():
    from simulation.ur5e_mujoco_torque import build_initial_state_and_adapter, load_model

    model, data, site_id, joint_ids, _ = load_model(REPO / "assets" / "ur5e_torque" / "scene.xml")
    cfg = yaml.safe_load(V3N_LF.read_text())["controller"]
    cfg["task_rotation"] = np.eye(3).tolist()
    kw = dict(controller_cfg=cfg, transport_axis_index=0, target_x_delta=0.01, controller_kind="impedance",
              force_hold_current_pose=False, gravity_mode="gravity_comp", torque_limit_scale=1.0)
    with pytest.raises(ValueError, match="mutually exclusive"):
        build_initial_state_and_adapter(model, data, site_id, joint_ids, allow_line_frame=True, **kw)


def test_sim_entry_point_line_frame_is_an_explicit_opt_in():
    from simulation.ur5e_mujoco_torque import apply_start_q, build_initial_state_and_adapter, load_model

    model, data, site_id, joint_ids, _ = load_model(REPO / "assets" / "ur5e_torque" / "scene.xml")
    apply_start_q(model, data, GOAL1_Q)
    cfg = yaml.safe_load(V3N_LF.read_text())["controller"]
    kw = dict(controller_cfg=cfg, transport_axis_index=0, target_x_delta=0.01, controller_kind="impedance",
              force_hold_current_pose=False, gravity_mode="gravity_comp", torque_limit_scale=1.0)
    # a caller that did not opt in is refused (its later states would be base-frame vs line-frame refs)
    with pytest.raises(ValueError, match="did not opt in"):
        build_initial_state_and_adapter(model, data, site_id, joint_ids, **kw)
    # opting in works and wires the frame
    _, adapter = build_initial_state_and_adapter(model, data, site_id, joint_ids, allow_line_frame=True, **kw)
    assert adapter.line_frame is not None and adapter.line_frame.heading_rad == pytest.approx(GOAL1_Q[0], abs=1e-9)
    # a config without the key needs no opt-in (default path unchanged)
    off = yaml.safe_load(V3N.read_text())["controller"]
    kw["controller_cfg"] = off
    _, adapter_off = build_initial_state_and_adapter(model, data, site_id, joint_ids, **kw)
    assert adapter_off.line_frame is None


def test_config_reparse_line_frame_variants():
    for src, lf_path in ((V3N, V3N_LF), (VEL, VEL_LF)):
        a, b = yaml.safe_load(src.read_text()), yaml.safe_load(lf_path.read_text())
        assert "line_frame" not in a["controller"]
        assert b["controller"]["line_frame"] == {"enabled": True, "heading": "start_reach"}
        frame, rec = line_frame_from_section(b["controller"]["line_frame"], (-0.698, 0.716, 0.0), (-0.5, -0.3))
        assert frame is not None and rec["source"] == "start_reach"
        # every gain / limit / envelope unchanged: the two files differ ONLY by the line_frame key
        b["controller"].pop("line_frame")
        assert a == b
    # the headers state where the gains came from and what was checked
    for lf_path in (V3N_LF, VEL_LF):
        header = "".join(lf_path.read_text().splitlines(keepends=True)[:12])
        assert "copied from the source file" in header and "Sim check at Goal 1" in header
    assert "Cart-pole stages" in V3N_LF.read_text()[:1500]  # the header states how the cart-pole stages use the line
    # still parse through the real parsers
    ctrl = yaml.safe_load(V3N_LF.read_text())["controller"]
    src_ctrl = yaml.safe_load(V3N.read_text())["controller"]
    assert CartesianImpedanceConfig.from_controller_yaml_section(ctrl).kp_x == pytest.approx(
        CartesianImpedanceConfig.from_controller_yaml_section(src_ctrl).kp_x, rel=0, abs=0)
    vctrl = yaml.safe_load(VEL_LF.read_text())["controller"]
    assert CartesianVelocityConfig.from_controller_yaml_section(vctrl).reduced_task_dims is False


# ---------------------------------------------------------------------------- reviewer reference values
REF = json.loads((Path(__file__).parent / "fixtures" / "line_frame_reference_values.json").read_text())


def _osc_tau_case(dyn, case, lf):
    ctrl_cfg = yaml.safe_load(V3N.read_text())["controller"]
    controller = XAxisCartesianImpedanceController(CartesianImpedanceConfig.from_controller_yaml_section(ctrl_cfg))
    s0 = _link_state(dyn, case["q_start"], np.zeros(6))
    J0, M0 = dyn.jacobian_and_mass_matrix(s0.q)
    kw = {"line_frame": lf}
    controller.reset_from_state(UR5eDirectTorqueLink.compose_robot_state(
        s0, jacobian=J0, mass_matrix=M0, time_s=0.0, target_x=case["line_x0"], target_x_vel=0.0, **kw))
    s1 = _link_state(dyn, case["q"], case["qd"])
    J, M = dyn.jacobian_and_mass_matrix(s1.q)
    st = UR5eDirectTorqueLink.compose_robot_state(
        s1, jacobian=J, mass_matrix=M, time_s=0.01, target_x=case["target_x_line"],
        target_x_vel=case["target_x_vel_line"], **kw)
    return np.asarray(controller.compute(st).tau, dtype=float)


def test_reference_heading_and_rotation_matrix(dyn):
    lf, _ = _start_heading(dyn)
    assert lf.heading_rad == pytest.approx(REF["psi"], abs=1e-9)
    np.testing.assert_allclose(lf.R, np.asarray(REF["R"]), atol=1e-9)
    # flange-position atan2 would be ~12.8 deg off (the flange is offset from the reach plane)
    p = dyn.site_position(GOAL1_Q)
    assert abs(math.degrees(math.atan2(p[1], p[0]) - lf.heading_rad)) > 10.0


@pytest.mark.parametrize("i", [0, 1, 2])
def test_reference_osc_torque_cases(dyn, i):
    lf = LineFrame(REF["psi"])
    case = REF["osc_cases"][i]
    tau = _osc_tau_case(dyn, case, lf)
    np.testing.assert_allclose(tau, np.asarray(case["tau_base_frame_joint_Nm"]), atol=1e-6, rtol=0)
    if i == 0:
        np.testing.assert_allclose(tau, [5.3284, -7.7430, 11.8151, -1.2684, 0.0045, -0.0366], atol=5e-4)


@pytest.mark.parametrize("i", [0, 1, 2])
def test_reference_velocity_cases(dyn, i):
    from controller_core.kinematics_utils import rotvec_to_quat_wxyz

    lf = LineFrame(REF["psi"])
    case = REF["velocity_cases"][i]
    ctrl = yaml.safe_load(VEL.read_text())["controller"]
    controller = CartesianVelocityController(CartesianVelocityConfig.from_controller_yaml_section(ctrl))

    def view(q):
        pose = lf.rotvec_pose_to_line(_tcp_pose(dyn, q))
        return pose, rotvec_to_quat_wxyz(pose[3:6])

    pose0, quat0 = view(REF["q0"])
    controller.reset_from_state({"time": 0.0, "q": np.asarray(REF["q0"]), "qd": np.zeros(6), "ee_pos": pose0[:3].copy(),
                                 "ee_quat": quat0, "target_x": float(pose0[0])})
    np.testing.assert_allclose(pose0[:3], case["p0_line"], atol=1e-9)
    pose1, quat1 = view(case["q"])
    target = pose0[:3].copy()
    target[0] += case["target_dx_line"]
    xd = controller.compute({"time": 0.01, "q": np.asarray(case["q"]), "qd": np.zeros(6), "ee_pos": pose1[:3].copy(),
                             "ee_quat": quat1, "target_x": float(target[0]), "target_ee_pos": target,
                             "target_ee_vel": np.array([case["target_vff_line"], 0.0, 0.0])})
    np.testing.assert_allclose(lf.twist_to_base(xd), np.asarray(case["twist_base_frame_speedL"]), atol=1e-6, rtol=0)


# ---------------------------------------------------------------------------- heading rule edge cases
def _reach(dyn, q):
    q = np.asarray(q, float)
    ax = dyn.joint_axis_world(q)
    d = np.cross([0, 0, 1.0], ax)[:2]
    d /= np.linalg.norm(d)
    return float(d @ dyn.site_position(q)[:2])


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def test_heading_is_pan_or_pan_plus_pi_by_which_side_the_tool_is_on(dyn):
    for q, plus_pi in (([0.4, -2.6, 0.4, 0, 0, 0], False), ([0.4, -0.3, 0, 0, 0, 0], True)):
        assert abs(_reach(dyn, q)) > 0.3
        q = np.asarray(q, float)
        lf, _ = resolve_line_frame({"enabled": True, "heading": "start_reach"}, q, _tcp_pose(dyn, q), dyn=dyn)
        expect = _wrap(q[0] + (math.pi if plus_pi else 0.0))
        assert abs(_wrap(lf.heading_rad - expect)) < 1e-9, (q, lf.heading_rad, expect)
        u = np.array([math.cos(lf.heading_rad), math.sin(lf.heading_rad)])
        assert float(u @ dyn.site_position(q)[:2]) > 0.0  # outward


def test_vertical_arm_refuses_the_line_frame(dyn):
    q = np.array([0.4, -1.5708, 0.0, -1.5708, 0.0, 0.0])
    assert abs(_reach(dyn, q)) < 0.05
    with pytest.raises(ValueError, match="outward reach direction is undefined"):
        resolve_line_frame({"enabled": True, "heading": "start_reach"}, q, _tcp_pose(dyn, q), dyn=dyn)


def test_cylinder_max_reach_uses_the_rotated_axis():
    from controller_core.workspace_volume import XLineCylinderVolume

    a = np.array([-0.5186, -0.3185, 0.2833])
    for h in (0.0, 0.9, -2.3688, 2.0):
        v = XLineCylinderVolume(0.10, 0.40, anchor=a, heading_rad=h)
        u = np.array([math.cos(h), math.sin(h), 0.0])
        w = np.array([-math.sin(h), math.cos(h), 0.0])
        best = 0.0
        for s in (-0.4, 0.4):
            for ang in np.linspace(0, 2 * math.pi, 361):
                p = a + s * u + 0.10 * (math.cos(ang) * w + math.sin(ang) * np.array([0, 0, 1.0]))
                best = max(best, float(np.linalg.norm(p)))
        far = v.max_distance_from_base_m()
        assert far >= best - 1e-9 and far - best < 0.03
    assert XLineCylinderVolume(0.10, 0.40, anchor=a, heading_rad=-2.3688).max_distance_from_base_m() > \
        XLineCylinderVolume(0.10, 0.40, anchor=a).max_distance_from_base_m()
