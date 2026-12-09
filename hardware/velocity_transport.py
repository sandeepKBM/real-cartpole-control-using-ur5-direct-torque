"""X move+hold via ``speedL`` (native RTDE Cartesian velocity control).

Still no gravity compensation / mass matrix / torque -- but DOES compute a
kinematic Jacobian each cycle (via LocalMujocoDynamics, the same MuJoCo-
backed J(q) position_transport.py's shadow OSC already uses), because
CartesianVelocityConfig.reduced_task_dims defaults to True and requires it:
sim characterization found holding full 3D orientation drives wrist_2 back
toward its kinematic singularity, capping the safe transport range at
~0.047m -- see controller_core/cartesian_velocity_controller.py's module
docstring for the full story and controller_core/state_types.py's
`RobotState` contract at the ``as_robot_state`` level (no ``mass_matrix``
or ``ee_lin_vel``/``ee_ang_vel`` required here, unlike the impedance
controller's contract). Shares the SAME safety stack as
position_transport.py (CartesianMoveMonitor, DeadlineMonitor,
StaleStateMonitor, EStopLatch, robot safety-status check every cycle) --
this is a new command path, not a new safety policy.
"""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from controller_core.cartesian_velocity_controller import (
    CartesianVelocityConfig,
    CartesianVelocityController,
)
from controller_core.kinematics_utils import rotvec_to_quat_wxyz
from simulation.ur5e_mujoco_torque import x_profile_target
from transport_metrics import compute_valid_move_hold_metrics, summarize_move_hold_trace

from .link import RTDEStateError, UR5eLink
from .pendulum_sidecar import add_pendulum_trace_fields, attach_pendulum_summary
from .startup import (
    StartupClockError,
    startup_refusal_summary,
    resolve_startup_clock_params,
    wait_for_live_robot_clock_from_limits,
    write_refusal_summary,
)
from .local_dynamics import LocalMujocoDynamics
from .position_transport import _load_cartesian_limits
from .safety import (
    CartesianMoveMonitor,
    DeadlineMonitor,
    EStopLatch,
    StaleStateMonitor,
    UR5eSafetyLimits,
    is_robot_safety_normal,
)
from .transport_common import max_abs_qd_from_trace, safety_section_from_config
from .workspace_guard import preflight_workspace, require_start_state_inside
from .line_frame_start import (
    apply_heading_to_volume, check_line_frame_misspelling, line_frame_section_from_cfg, resolve_line_frame,
)
from controller_core.line_frame import line_frame_from_section


def _stop_link_quietly(link, reason: str) -> None:
    """Best-effort stop of a connected link on an error path; never masks the original exception."""
    try:
        link.safe_stop(reason)
    except Exception:  # noqa: BLE001
        pass


@dataclass
class VelocityTransportResult:
    ok: bool
    reason: str
    summary: dict[str, Any]
    trace_path: Path | None


def run_x_transport_velocity(
    link: UR5eLink,
    *,
    config_path: Path,
    target_x_delta_m: float,
    move_duration_s: float,
    duration_s: float,
    output_dir: Path | None = None,
    motion_opt_in: bool,
    rate_hz: float = 125.0,
    speed_l_acceleration: float = 1.2,
    max_tcp_accel_mps2_override: float | None = None,
    max_tcp_speed_mps_override: float | None = None,
    accel_gap_cycles_override: int | None = None,
    speed_lowpass_alpha_override: float | None = None,
    speed_limit_gap_cycles_override: int | None = None,
    speed_limit_lowpass_alpha_override: float | None = None,
    accel_max_consecutive_violations_override: int | None = None,
    accel_hard_multiple_override: float | None = None,
    speed_max_consecutive_violations_override: int | None = None,
    speed_hard_multiple_override: float | None = None,
) -> VelocityTransportResult:
    """Stream the same min-jerk move+hold X profile through ``speedL``.

    Unlike position mode's servoL (a position waypoint the robot tracks with
    its own internal gain), this streams a Cartesian VELOCITY every cycle:
    X gets the min-jerk profile's feedforward velocity plus a light P
    correction back onto the reference position; Y/Z/orientation get a pure
    P correction back to their value at reset (hold). See
    CartesianVelocityController's docstring for the exact law.
    """
    estop = EStopLatch()
    if not motion_opt_in:
        raise ValueError("motion_opt_in must be True for live velocity transport")

    move_duration_s = float(move_duration_s)
    duration_s = float(duration_s)
    if move_duration_s <= 0.0 or duration_s <= 0.0:
        raise ValueError("move_duration_s and duration_s must be positive")
    if move_duration_s > duration_s:
        raise ValueError("move_duration_s must not exceed duration_s")

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    velocity_cfg = CartesianVelocityConfig.from_controller_yaml_section(cfg.get("controller", {}) or {})
    # Line frame (controller.line_frame, default off): validated before any connection.
    check_line_frame_misspelling(cfg)
    line_frame_section = line_frame_section_from_cfg(cfg)
    line_frame_from_section(line_frame_section, (0.0, 1.0, 0.0), (1.0, 0.0))  # raises on a bad section
    if line_frame_section is not None and bool(line_frame_section.get("enabled", False)):
        if velocity_cfg.reduced_task_dims or velocity_cfg.split_base_wrist_task or velocity_cfg.ik_seeded_resolution:
            raise ValueError(
                "controller.line_frame is refused together with reduced_task_dims / split_base_wrist_task / "
                "ik_seeded_resolution: their row selectors and FK callbacks are physical base-frame rows, "
                "not line-frame rows"
            )
    controller = CartesianVelocityController(velocity_cfg)
    local_dyn: LocalMujocoDynamics | None = None
    if velocity_cfg.reduced_task_dims or velocity_cfg.split_base_wrist_task or velocity_cfg.ik_seeded_resolution:
        local_dyn = LocalMujocoDynamics()

    move_limits = _load_cartesian_limits(
        config_path,
        link.robot_ip,
        max_tcp_accel_mps2_override=max_tcp_accel_mps2_override,
        max_tcp_speed_mps_override=max_tcp_speed_mps_override,
        accel_gap_cycles_override=accel_gap_cycles_override,
        speed_lowpass_alpha_override=speed_lowpass_alpha_override,
        speed_limit_gap_cycles_override=speed_limit_gap_cycles_override,
        speed_limit_lowpass_alpha_override=speed_limit_lowpass_alpha_override,
        accel_max_consecutive_violations_override=accel_max_consecutive_violations_override,
        accel_hard_multiple_override=accel_hard_multiple_override,
        speed_max_consecutive_violations_override=speed_max_consecutive_violations_override,
        speed_hard_multiple_override=speed_hard_multiple_override,
    )
    # tcp_rate_source=model needs J(q) for the guard every cycle; a missing mujoco raises
    # ImportError here, before connecting (fail closed).
    model_rate = move_limits.tcp_rate_source == "model"
    guard_dyn = (local_dyn or LocalMujocoDynamics()) if model_rate else None
    monitor = CartesianMoveMonitor(move_limits, jacobian_available=guard_dyn is not None)
    # Volume present + closed (workspace profile), before connecting; FK body points per cycle.
    ws_pre = preflight_workspace(
        entry_point="velocity transport",
        cfg=cfg,
        config_path=config_path,
        guard_profile=move_limits.guard_profile,
        workspace_volume=move_limits.workspace_volume,
    )
    dt_s = 1.0 / float(rate_hz)

    # Parse/validate the start-up clock limits BEFORE any connection (a bad value fails here).
    startup_params = resolve_startup_clock_params(
        getattr(link, "limits", None), safety_section_from_config(config_path)
    )
    link.connect(with_control=True)
    try:
        link.verify_speedl_signature()
    except BaseException:
        _stop_link_quietly(link, "speedl_signature_check_failed")
        raise
    try:
        # Wait for a live robot clock (no speedL command is sent here); the in-loop
        # StaleStateMonitor is unchanged.
        state0, startup_clock_report = wait_for_live_robot_clock_from_limits(
            link, params=startup_params
        )
    except StartupClockError as exc:
        estop.trip(f"startup clock refused: {exc}")
        link.safe_stop(str(exc))
        refusal = startup_refusal_summary(exc, backend="speedL_velocity", config_path=str(config_path))
        write_refusal_summary(output_dir, refusal)
        return VelocityTransportResult(ok=False, reason=str(exc), summary=refusal, trace_path=None)
    except RTDEStateError as exc:
        estop.trip(f"initial state read failed: {exc}")
        link.safe_stop(str(exc))
        return VelocityTransportResult(
            ok=False,
            reason=str(exc),
            summary={"success": False, "termination_reason": str(exc)},
            trace_path=None,
        )

    try:
        # Line frame heading from the START q; the cylinder takes it before it is anchored. Lab planes
        # and the raw-TCP start check stay in the base frame.
        line_frame, line_frame_record = resolve_line_frame(
            line_frame_section, state0.q, state0.tcp_pose, dyn=local_dyn or guard_dyn
        )
        apply_heading_to_volume(getattr(ws_pre, "volume", None), line_frame)
        require_start_state_inside(ws_pre, state0.q, state0.tcp_pose, entry_point="velocity transport")
    except ValueError as exc:
        estop.trip(f"workspace startup check failed: {exc}")
        link.safe_stop(str(exc))
        return VelocityTransportResult(
            ok=False,
            reason=str(exc),
            summary={"success": False, "termination_reason": str(exc)},
            trace_path=None,
        )

    # start_pose is the LINE-frame start pose when the line frame is on (identical to the raw TCP
    # pose otherwise); raw_start_pose keeps the base-frame one for the summary.
    raw_start_pose = state0.tcp_pose.copy()
    start_pose = raw_start_pose if line_frame is None else line_frame.rotvec_pose_to_line(raw_start_pose)
    x0 = float(start_pose[0])

    def _to_line_pos(p):
        return p if line_frame is None else line_frame.pos_to_line(p)

    def _to_line_jac(j):
        return j if line_frame is None else line_frame.jacobian_to_line(j)

    try:
        monitor.set_start(
            start_pose,
            move_axis_index=0,
            **({"model_reference_position": _to_line_pos(guard_dyn.site_position(state0.q))} if model_rate else {}),
        )
        init_state = {
            "time": 0.0,
            "q": state0.q,
            "qd": state0.qd,
            "ee_pos": start_pose[:3].copy(),
            "ee_quat": rotvec_to_quat_wxyz(start_pose[3:6]),
            "target_x": x0,
        }
        controller.reset_from_state(init_state)
    except BaseException:
        _stop_link_quietly(link, "velocity_transport_init_failed")
        raise

    trace_rows: list[dict[str, Any]] = []
    termination_reason = "duration_complete"
    steps = 0
    t_s = 0.0
    last_state = state0

    safety_limits = getattr(link, "limits", None) or UR5eSafetyLimits()
    deadline_monitor = DeadlineMonitor(safety_limits.max_deadline_ms)
    stale_monitor = StaleStateMonitor()

    gc.disable()
    try:
        while t_s < duration_s - 1e-12:
            estop.raise_if_tripped()
            cycle_start = time.monotonic()

            target_x, target_x_vel = x_profile_target(
                "min_jerk_move_hold",
                x0,
                float(target_x_delta_m),
                t_s,
                duration_s,
                move_duration_s=move_duration_s,
            )
            target_ee_pos = start_pose[:3].copy()
            target_ee_pos[0] = float(target_x)
            target_ee_vel = np.array([target_x_vel, 0.0, 0.0], dtype=np.float64)
            waypoint = start_pose.copy()
            waypoint[0] = float(target_x)

            try:
                link_state = link.read_state()
            except RTDEStateError as exc:
                termination_reason = f"rtde_state_error: {exc}"
                estop.trip(termination_reason)
                break

            tcp_line = link_state.tcp_pose if line_frame is None else line_frame.rotvec_pose_to_line(link_state.tcp_pose)
            robot_state = {
                "time": t_s,
                "q": link_state.q,
                "qd": link_state.qd,
                "ee_pos": tcp_line[:3].copy(),
                "ee_quat": rotvec_to_quat_wxyz(tcp_line[3:6]),
                "target_x": float(target_x),
                "target_ee_pos": target_ee_pos,
                "target_ee_vel": target_ee_vel,
            }
            if velocity_cfg.ik_seeded_resolution and local_dyn is not None:
                # ik_seeded_resolution's compute() branch never reads
                # state["jacobian"] (only fk_jacobian_fn, called repeatedly
                # at intermediate IK-iteration configurations) -- skip the
                # otherwise-wasted extra mj_forward call for the current q.
                robot_state["fk_jacobian_fn"] = local_dyn.fk_and_jacobian
            elif local_dyn is not None:
                robot_state["jacobian"] = _to_line_jac(local_dyn.jacobian(link_state.q))
            xd_cmd = controller.compute(robot_state)
            # The controller works in the line frame; speedL takes a BASE-frame twist. This is the
            # only back-rotation in the loop.
            xd_send = xd_cmd if line_frame is None else line_frame.twist_to_base(xd_cmd)

            last_state = link_state

            stale_reason = stale_monitor.record(link_state.robot_timestamp_s, link_state.host_stamp_ns)
            if stale_reason:
                termination_reason = stale_reason
                estop.trip(termination_reason)
                break

            orientation_error_rad = float(np.linalg.norm(tcp_line[3:] - start_pose[3:]))
            decision = monitor.check(
                q=link_state.q,
                qd=link_state.qd,
                tcp_pose=tcp_line,
                target_tcp_pose=waypoint,
                orientation_error_rad=orientation_error_rad,
                axis_target_moving=bool(t_s <= move_duration_s),
                dt_s=dt_s,
                jacobian=_to_line_jac(guard_dyn.jacobian(link_state.q)) if model_rate else None,
                workspace_points=ws_pre.model.point_set(link_state.q) if ws_pre.active else None,
            )
            if not decision.ok:
                termination_reason = decision.reason or "safety_stop"
                estop.trip(termination_reason)
                break

            if not is_robot_safety_normal(link_state.safety_status):
                termination_reason = f"robot_safety_status_abnormal: {link_state.safety_status}"
                estop.trip(termination_reason)
                break

            # Every guard above runs on the state READ this cycle and must pass BEFORE a speed command
            # goes out (same order as the direct_torque / pendulum loops): a tripped cycle sends nothing.
            try:
                link.speed_l(xd_send, acceleration=float(speed_l_acceleration), time_s=dt_s * 1.5)
            except RTDEStateError as exc:
                termination_reason = f"rtde_state_error: {exc}"
                estop.trip(termination_reason)
                break

            row: dict[str, Any] = {
                "time_s": t_s,
                "q": link_state.q.tolist(),
                "qd": link_state.qd.tolist(),
                "tcp_pose": link_state.tcp_pose.tolist(),
                "target_x": target_x,
                "target_x_vel": target_x_vel,
                "xd_cmd": xd_cmd.tolist(),
                "command_mode": "speedL",
            }
            tcp_base = np.asarray(link_state.tcp_pose, dtype=np.float64).reshape(6)
            tcp = np.asarray(tcp_line, dtype=np.float64).reshape(6)
            # Raw BASE-frame pose stays in ee_pos/ee_quat; with the line frame on, the commanded
            # base twist and the line position are added alongside.
            row["ee_pos"] = tcp_base[:3].tolist()
            row["ee_quat"] = rotvec_to_quat_wxyz(tcp_base[3:6]).tolist()
            if line_frame is not None:
                row["line_pos"] = tcp[:3].tolist()
                row["xd_send_base"] = np.asarray(xd_send, dtype=np.float64).tolist()
            row["x_error"] = float(target_x - tcp[0])
            row["orientation_error_norm"] = float(np.linalg.norm(tcp[3:] - start_pose[3:]))
            add_pendulum_trace_fields(row, link_state)  # encoder captured at the same read as q/qd (logging only)
            trace_rows.append(row)
            steps += 1
            t_s += dt_s

            elapsed_s = time.monotonic() - cycle_start
            overrun_ns = int(max(0.0, elapsed_s - dt_s) * 1e9)
            deadline_reason = deadline_monitor.record(overrun_ns)
            if deadline_reason:
                termination_reason = deadline_reason
                estop.trip(termination_reason)
                break

            sleep_s = dt_s - elapsed_s
            if sleep_s > 0:
                time.sleep(sleep_s)
    finally:
        gc.enable()
        link.speed_stop()
        link.safe_stop("transport_exit")

    last_tcp_line = last_state.tcp_pose if line_frame is None else line_frame.rotvec_pose_to_line(last_state.tcp_pose)
    achieved_x_delta_m = float(last_tcp_line[0] - x0)
    max_abs_qd = max_abs_qd_from_trace(trace_rows)
    summary = {
        "backend": "speedL_velocity",
        "control_mode": "velocity",
        "config_path": str(config_path),
        "target_x_delta": float(target_x_delta_m),
        "target_x_delta_m": float(target_x_delta_m),
        "transport_axis_index": 0,
        "move_duration_s": move_duration_s,
        "hold_duration_s": max(duration_s - move_duration_s, 0.0),
        "duration_s": duration_s,
        "total_duration_s": duration_s,
        "sim_time_s": min(t_s, duration_s),
        "frequency_hz": float(rate_hz),
        "steps": steps,
        "termination_reason": termination_reason,
        "startup_clock": startup_clock_report,
        "workspace_anchor_m": getattr(getattr(ws_pre, "volume", None), "anchor_m", None),
        "achieved_x_delta_m": achieved_x_delta_m,
        "final_tcp_pose": last_state.tcp_pose.tolist(),
        "initial_ee_pos": state0.tcp_pose[:3].tolist(),
        "line_frame": line_frame_record,
        "success": termination_reason == "duration_complete" and not estop.tripped,
        "velocity_guard_ok": max_abs_qd <= monitor.limits.qd_max_radps,
        "max_abs_qd_radps": max_abs_qd,
        "joint_limit_guard_ok": True,
        "torque_saturation_percentage": 0.0,
    }
    summary.update(
        summarize_move_hold_trace(
            trace_rows
            if line_frame is None
            else [{**r, "ee_pos": r.get("line_pos", r["ee_pos"])} for r in trace_rows],
            initial_ee_pos=start_pose[:3],
            move_duration_s=move_duration_s,
            total_duration_s=duration_s,
            transport_axis_index=0,
        )
    )
    summary.update(compute_valid_move_hold_metrics(summary))
    summary["success"] = bool(
        not estop.tripped
        and summary.get("valid_move_and_hold", False)
        and termination_reason == "duration_complete"
    )

    attach_pendulum_summary(summary, output_dir)  # encoder block (+ pendulum_encoder.jsonl) or "not available"
    trace_path = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        trace_path = output_dir / "trace.jsonl"
        with trace_path.open("w", encoding="utf-8") as fh:
            for row in trace_rows:
                fh.write(json.dumps(row) + "\n")
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ok = bool(summary["success"])
    reason = "" if ok else str(summary.get("hold_failure_reason") or summary.get("move_failure_reason") or termination_reason)
    return VelocityTransportResult(ok=ok, reason=reason, summary=summary, trace_path=trace_path)
