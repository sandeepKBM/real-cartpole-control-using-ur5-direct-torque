"""Dispatch X transport to position, direct-torque, or URScript inner loop."""

from __future__ import annotations

import time

import numpy as np

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .control_mode import normalize_control_mode
from .direct_torque_link import UR5eDirectTorqueLink
from .direct_torque_transport import (
    DirectTorqueTransportResult,
    run_x_transport_direct_torque,
    validate_direct_torque_args,
)
from .line_frame_start import refuse_line_frame, validate_line_frame_config
from .link import RTDEStateError, UR5eLink
from .position_transport import PositionTransportResult, run_x_transport_position
from .safety import UR5eSafetyLimits
from .startup import StartupClockError, resolve_startup_clock_params, startup_refusal_summary, wait_for_live_robot_clock_from_limits, write_refusal_summary
from .workspace_guard import (
    WorkspacePreflight,
    load_config_dict,
    preflight_workspace,
    require_tcp_matches_fk,
)
from .transport_common import (
    impedance_safety_config_from_section,
    safety_section_from_config,
    validate_transport_axis_index,
)
from .urscript_transport import UrscriptTransportResult, run_urscript_x_transport
from .velocity_transport import VelocityTransportResult, run_x_transport_velocity


# Half-width of the refused band around the UR WRIST singularity (wrist_2 at 0
# or +-pi, where the wrist_1/wrist_3 axes align and the 6x6 Jacobian loses rank).
# Measured cond(J) at this pose family (hardware/poses.py): ~7e16 at wrist_2=0,
# ~9e2 at 0.005 rad, ~2e2 at 0.02 rad, ~30 at 0.2 rad. 0.05 rad (~2.9 deg) is a
# deliberately conservative fence: it catches the genuinely singular region a
# Cartesian command cannot survive while staying far from any well-conditioned
# working pose (e.g. the wrist_2=-90 deg Goal-1 pose is 90 deg away). WRIST joint
# only -- shoulder/elbow singularities are a separate concern this guard does not
# claim to cover.
WRIST_SINGULARITY_GUARD_RAD = 0.05
_WRIST_2_JOINT_INDEX = 4  # JOINT_NAME_ORDER: pan, lift, elbow, wrist_1, WRIST_2, wrist_3


def _check_wrist_singularity_for_cartesian_mode(mode: str, start_q_rad: np.ndarray | None) -> None:
    """Refuse a Cartesian control mode (``position``/``velocity``) at a start pose
    on or near the UR wrist singularity.

    ``position`` (``servoL``) and ``velocity`` (``speedL``) command the robot in
    TASK space, so PolyScope inverts the Jacobian every cycle; at the wrist
    singularity that inversion is ill-posed and the robot raises a singularity
    fault / protective stop. ``direct_torque`` and ``urscript`` command joint
    torques and bypass the IK layer, so they are the correct modes here. Fail
    fast on the host rather than trip a fault on the real arm mid-run.
    """
    if start_q_rad is None or mode not in ("position", "velocity"):
        return
    wrist_2 = float(np.asarray(start_q_rad, dtype=np.float64).reshape(-1)[_WRIST_2_JOINT_INDEX])
    dist_to_singular = min(abs(wrist_2), abs(abs(wrist_2) - np.pi))
    if dist_to_singular < WRIST_SINGULARITY_GUARD_RAD:
        raise ValueError(
            f"Start pose has wrist_2={np.degrees(wrist_2):.3f} deg, within "
            f"{np.degrees(WRIST_SINGULARITY_GUARD_RAD):.1f} deg of the UR wrist "
            f"singularity (wrist_2 = 0 or +-180 deg; cond(J) -> ~1e16). "
            f"control_mode={mode!r} commands through PolyScope's Cartesian IK "
            f"(servoL/speedL) and will raise a singularity fault at this pose. "
            f"Use --control-mode direct_torque (joint-space torque, bypasses the "
            f"IK layer) for singular or near-singular poses."
        )


#: Control modes that move the arm; with the ``workspace`` guard profile they
#: refuse to start unless a workspace volume is configured, since the tube no
#: longer bounds where the TCP can go.
LIVE_TORQUE_CONTROL_MODES = ("direct_torque", "urscript", "position", "velocity")


def _check_workspace_volume_for_live_torque(
    mode: str, config_path: Path, start_q_rad: np.ndarray | None = None
) -> WorkspacePreflight | None:
    """Refuse a motion mode whose config has no (closed) workspace volume under the
    ``workspace`` guard profile, or whose known start pose (the moveJ target) puts a
    body/tool ball outside it. Host-side; runs before any connection. Applies to EVERY
    mode (the name is historical): the moveJ every mode starts with uses the
    returned preflight for the TCP==FK check only (its path is not volume-checked), and the
    position/velocity loops refuse the same configs themselves."""
    cfg = load_config_dict(config_path)
    safety_cfg = impedance_safety_config_from_section((cfg.get("controller", {}) or {}).get("safety", {}) or {})
    return preflight_workspace(
        entry_point=f"control_mode={mode!r}",
        cfg=cfg,
        config_path=config_path,
        guard_profile=safety_cfg.guard_profile,
        workspace_volume=safety_cfg.workspace_volume,
        start_q=start_q_rad,
        start_label="the moveJ start pose",
    )


def _validate_start_q_rad(start_q_rad: np.ndarray) -> np.ndarray:
    """Sanity-check a caller-supplied start pose before it ever reaches the
    robot: shape, finiteness, and the same absolute q_lower/q_upper ceiling
    ``check_joint_state`` enforces post-move. Catches gross typos (e.g.
    degrees instead of radians) before a moveJ is ever issued, rather than
    relying solely on the robot's own firmware check or the post-move
    ``verify_joint_pose`` -- the hardcoded HEIGHT_ALPHA_0_5_Q default never
    needed this because it's a fixed, already-known-good constant; a
    free-form CLI value does.
    """
    q = np.asarray(start_q_rad, dtype=np.float64).reshape(-1)
    if q.shape[0] != 6:
        raise ValueError(f"start_q_rad must have exactly 6 elements; got {q.shape[0]}")
    if not np.all(np.isfinite(q)):
        raise ValueError("start_q_rad contains NaN/Inf")
    limits = UR5eSafetyLimits()
    if np.any(q < limits.q_lower) or np.any(q > limits.q_upper):
        raise ValueError(
            f"start_q_rad {q.tolist()} exceeds absolute joint limits "
            f"[{limits.q_lower.tolist()}, {limits.q_upper.tolist()}]"
        )
    return q


def _startup_refusal_result(
    exc: StartupClockError, mode: str, config_path: Path, output_dir: Path | None
) -> "XTransportResult":
    """Refusal result (same summary shape as the loops': phase \"startup\", startup_clock report)
    for a clock that never went live before the pre-loop moveJ. No command was sent."""
    summary = startup_refusal_summary(exc, control_mode=mode, config_path=str(config_path))
    write_refusal_summary(output_dir, summary)
    return XTransportResult(ok=False, reason=str(exc), summary=summary, trace_path=None, control_mode=mode)


@dataclass
class XTransportResult:
    ok: bool
    reason: str
    summary: dict[str, Any]
    trace_path: Path | None
    control_mode: str


class _HasDisconnect(Protocol):
    def safe_stop(self, reason: str) -> None: ...


def run_x_transport(
    *,
    control_mode: str,
    robot_ip: str,
    config_path: Path,
    target_x_delta_m: float,
    move_duration_s: float,
    duration_s: float,
    output_dir: Path | None,
    motion_opt_in: bool,
    transport_axis_index: int = 0,
    dynamics_source: str = "local",
    shadow_osc: bool = True,
    skip_joint_move: bool = False,
    record_latency: bool = True,
    start_q_rad: np.ndarray | None = None,
    coriolis_feedforward: bool = False,
    gain_overrides: dict[str, float] | None = None,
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
    accel_variable_tolerance_override: bool | None = None,
    speed_variable_tolerance_override: bool | None = None,
    enable_residual_observer: bool = True,
    residual_observer_async: bool = False,
    trajectory_profile: str = "min_jerk_move_hold",
    target_accel_mps2: float | None = None,
    osc_amplitude_m: float | None = None,
    osc_period_s: float | None = None,
    osc_cycles: int | None = None,
    table_json: str | Path | None = None,
    telemetry_gap_bridge: bool = False,
    telemetry_gap_bridge_max_cycles: int = 2,
) -> XTransportResult:
    mode = normalize_control_mode(control_mode)
    transport_axis_index = validate_transport_axis_index(transport_axis_index)
    if transport_axis_index != 0 and mode != "position":
        # Deliberate fail-fast, added with the axis plumbing itself (see the
        # three transport modules' `transport_axis_index` parameter). The
        # guards, the commanded waypoint and the reported metrics are now all
        # axis-generic, but the INNER CONTROL LAW of every mode except
        # `position` still regulates world-X and nothing else:
        #   * direct_torque -> controller_core/x_axis_cartesian_impedance/
        #     controller.py::compute() reads `ee_pos[0]` / `target_x` literally
        #     (`x_err = x_des - p[0]`); there is no axis field on
        #     CartesianImpedanceConfig or on its RobotState contract.
        #   * urscript      -> assets/urscript/x_axis_osc_inner.script.template
        #     computes `x0 = tcp0[0]` / `x_err = x_des - tcp[0]` on-robot.
        #   * velocity      -> hardware/velocity_transport.py is not plumbed
        #     for a transport axis at all (still hardcoded index 0).
        # Allowing a non-zero axis there would command motion along X while
        # guarding (and scoring) along Y/Z -- i.e. the robot pushes off-axis
        # until the 0.03 m orthogonal-drift guard trips. `position` mode is
        # exempt because its commanded motion IS the waypoint this function
        # writes (servoL), which is genuinely axis-generic; only its optional
        # `shadow_osc` diagnostic remains X-only (never sent to the robot).
        # Lifting this requires an axis-aware control law, not more plumbing.
        raise ValueError(
            f"transport_axis_index={transport_axis_index} is only supported for "
            f"control_mode='position'; control_mode={mode!r}'s inner control law regulates "
            "world-X only (see hardware/x_transport.py for the per-mode detail), so a "
            "non-zero axis would command X while guarding the selected axis"
        )
    if start_q_rad is not None:
        start_q_rad = _validate_start_q_rad(start_q_rad)
    _check_wrist_singularity_for_cartesian_mode(mode, start_q_rad)
    # controller.line_frame is wired for direct_torque and velocity only: refuse it for the other
    # modes rather than silently running them on base X.
    if mode not in ("direct_torque", "velocity"):
        refuse_line_frame(config_path, where=f"control_mode={mode!r} (only 'direct_torque' and 'velocity' do)")
    else:
        # Section syntax / misspelled key checked here, BEFORE the velocity branch builds its link and
        # moves the arm to the start pose (the direct_torque branch also re-checks in
        # validate_direct_torque_args). Heading resolution needs the start q and happens later.
        validate_line_frame_config(config_path)
    from .poses import HEIGHT_ALPHA_0_5_CLEARANCE_Q

    joint_move_target = None if skip_joint_move else (
        HEIGHT_ALPHA_0_5_CLEARANCE_Q if start_q_rad is None else start_q_rad
    )
    ws_pre = _check_workspace_volume_for_live_torque(mode, config_path, joint_move_target)
    # Parse/validate the start-up clock limits (defaults + YAML override) BEFORE any connection.
    startup_params = resolve_startup_clock_params(UR5eSafetyLimits(), safety_section_from_config(config_path))
    if trajectory_profile != "min_jerk_move_hold" and mode != "direct_torque":
        # accel/duration profiles are wired for the direct_torque OSC loop
        # only tonight -- position/urscript have their own separate
        # trajectory-generation paths not touched here.
        raise ValueError(
            f"trajectory_profile={trajectory_profile!r} is only supported for control_mode='direct_torque'"
        )
    if table_json is not None and mode != "direct_torque":
        raise ValueError(f"table_json is only supported for control_mode='direct_torque' (got {mode!r})")

    if mode == "urscript":
        raw: UrscriptTransportResult = run_urscript_x_transport(
            robot_ip=robot_ip,
            config_path=config_path,
            target_x_delta_m=target_x_delta_m,
            move_duration_s=move_duration_s,
            duration_s=duration_s,
            output_dir=output_dir,
            motion_opt_in=motion_opt_in,
            transport_axis_index=transport_axis_index,
            skip_joint_move=skip_joint_move,
            joint_target_q=start_q_rad,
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
        return XTransportResult(
            ok=raw.ok,
            reason=raw.reason,
            summary=raw.summary,
            trace_path=output_dir / "supervisor_trace.jsonl" if output_dir and raw.summary.get("monitor_samples") else None,
            control_mode=mode,
        )

    if mode == "position":
        link = UR5eLink(robot_ip, frequency_hz=125.0)
        if not skip_joint_move:
            try:
                _joint_move_ur5e_link(
                    link, motion_opt_in=motion_opt_in, target_q_rad=start_q_rad, workspace=ws_pre,
                    startup_clock_params=startup_params,
                )
            except StartupClockError as exc:
                return _startup_refusal_result(exc, mode, config_path, output_dir)
        raw_pos: PositionTransportResult = run_x_transport_position(
            link,
            config_path=config_path,
            target_x_delta_m=target_x_delta_m,
            move_duration_s=move_duration_s,
            duration_s=duration_s,
            output_dir=output_dir,
            motion_opt_in=motion_opt_in,
            transport_axis_index=transport_axis_index,
            shadow_osc=shadow_osc,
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
        return XTransportResult(
            ok=raw_pos.ok,
            reason=raw_pos.reason,
            summary=raw_pos.summary,
            trace_path=raw_pos.trace_path,
            control_mode=mode,
        )

    if mode == "velocity":
        link_v = UR5eLink(robot_ip, frequency_hz=125.0)
        if not skip_joint_move:
            try:
                _joint_move_ur5e_link(
                    link_v, motion_opt_in=motion_opt_in, target_q_rad=start_q_rad, workspace=ws_pre,
                    startup_clock_params=startup_params,
                )
            except StartupClockError as exc:
                return _startup_refusal_result(exc, mode, config_path, output_dir)
        raw_vel: VelocityTransportResult = run_x_transport_velocity(
            link_v,
            config_path=config_path,
            target_x_delta_m=target_x_delta_m,
            move_duration_s=move_duration_s,
            duration_s=duration_s,
            output_dir=output_dir,
            motion_opt_in=motion_opt_in,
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
        return XTransportResult(
            ok=raw_vel.ok,
            reason=raw_vel.reason,
            summary=raw_vel.summary,
            trace_path=raw_vel.trace_path,
            control_mode=mode,
        )

    link = UR5eDirectTorqueLink(robot_ip, frequency_hz=500.0)
    if not motion_opt_in:
        # (kept: also covered by validate_direct_torque_args, called just below)
        raise ValueError("motion_opt_in must be True for a live direct-torque transport")
    # Every host-side config/argument check of the direct_torque loop runs HERE, before any RTDE object
    # exists: previously they ran inside run_x_transport_direct_torque, i.e. AFTER connect, the zero
    # directTorque and moveJ, so a bad config only failed once the arm had already moved.
    validate_direct_torque_args(
        config_path=config_path,
        target_x_delta_m=target_x_delta_m,
        move_duration_s=move_duration_s,
        duration_s=duration_s,
        motion_opt_in=motion_opt_in,
        transport_axis_index=transport_axis_index,
        trajectory_profile=trajectory_profile,
        target_accel_mps2=target_accel_mps2,
        osc_amplitude_m=osc_amplitude_m,
        osc_period_s=osc_period_s,
        osc_cycles=osc_cycles,
        table_json=table_json,
        dynamics_source=dynamics_source,
        coriolis_feedforward=coriolis_feedforward,
        gain_overrides=gain_overrides,
        accel_gap_cycles_override=accel_gap_cycles_override,
        speed_lowpass_alpha_override=speed_lowpass_alpha_override,
        speed_limit_gap_cycles_override=speed_limit_gap_cycles_override,
        speed_limit_lowpass_alpha_override=speed_limit_lowpass_alpha_override,
        max_tcp_accel_mps2_override=max_tcp_accel_mps2_override,
        max_tcp_speed_mps_override=max_tcp_speed_mps_override,
        accel_max_consecutive_violations_override=accel_max_consecutive_violations_override,
        accel_hard_multiple_override=accel_hard_multiple_override,
        speed_max_consecutive_violations_override=speed_max_consecutive_violations_override,
        speed_hard_multiple_override=speed_hard_multiple_override,
        accel_variable_tolerance_override=accel_variable_tolerance_override,
        speed_variable_tolerance_override=speed_variable_tolerance_override,
        enable_residual_observer=enable_residual_observer,
        residual_observer_async=residual_observer_async,
        telemetry_gap_bridge=telemetry_gap_bridge,
        telemetry_gap_bridge_max_cycles=telemetry_gap_bridge_max_cycles,
    )
    link.connect(with_control=motion_opt_in)
    try:
        if not skip_joint_move:
            from .joint_motion import move_joints_to_pose, verify_joint_pose
            from .poses import HEIGHT_ALPHA_0_5_CLEARANCE_Q
            from .safety import EStopLatch

            target_q_rad = HEIGHT_ALPHA_0_5_CLEARANCE_Q if start_q_rad is None else start_q_rad
            estop = EStopLatch()
            jres = move_joints_to_pose(
                link,
                estop,
                target_q_rad=target_q_rad,
                motion_opt_in=motion_opt_in,
                workspace=ws_pre,
                startup_clock_params=startup_params,
            )
            if jres.startup_clock is not None:
                link.safe_stop(jres.reason)
                return _startup_refusal_result(
                    StartupClockError(jres.reason, jres.startup_clock), mode, config_path, output_dir
                )
            if jres.ok:
                try:
                    ok_v, reason_v, _ = verify_joint_pose(link, target_q_rad=target_q_rad)
                except RTDEStateError as exc:
                    ok_v, reason_v = False, f"verify failed: {exc}"
            else:
                # the failed move already stopped (disconnected) the link; keep ITS reason
                ok_v, reason_v = False, jres.reason
            if not jres.ok or not ok_v:
                link.safe_stop("joint_move_failed")
                return XTransportResult(
                    ok=False,
                    reason=jres.reason or reason_v or "joint_move_failed",
                    summary={"success": False, "termination_reason": jres.reason or reason_v},
                    trace_path=None,
                    control_mode=mode,
                )

        raw_dt: DirectTorqueTransportResult = run_x_transport_direct_torque(
            link,
            config_path=config_path,
            target_x_delta_m=target_x_delta_m,
            move_duration_s=move_duration_s,
            duration_s=duration_s,
            output_dir=output_dir,
            motion_opt_in=motion_opt_in,
            transport_axis_index=transport_axis_index,
            record_latency=record_latency,
            dynamics_source=dynamics_source,
            coriolis_feedforward=coriolis_feedforward,
            gain_overrides=gain_overrides,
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
            accel_variable_tolerance_override=accel_variable_tolerance_override,
            speed_variable_tolerance_override=speed_variable_tolerance_override,
            enable_residual_observer=enable_residual_observer,
            trajectory_profile=trajectory_profile,
            target_accel_mps2=target_accel_mps2,
            osc_amplitude_m=osc_amplitude_m,
            osc_period_s=osc_period_s,
            osc_cycles=osc_cycles,
            table_json=table_json,
            residual_observer_async=residual_observer_async,
            telemetry_gap_bridge=telemetry_gap_bridge,
            telemetry_gap_bridge_max_cycles=telemetry_gap_bridge_max_cycles,
        )
    except BaseException:
        # Anything raised after connect (verify_joint_pose, a bad argument the early validation missed, ...)
        # must not leave a live control connection behind. safe_stop is idempotent.
        try:
            link.safe_stop("x_transport_direct_torque_aborted")
        except Exception:  # noqa: BLE001
            pass
        raise

    return XTransportResult(
        ok=raw_dt.ok,
        reason=raw_dt.reason,
        summary=raw_dt.summary,
        trace_path=raw_dt.trace_path,
        control_mode=mode,
    )


def _joint_move_ur5e_link(
    link: UR5eLink,
    *,
    motion_opt_in: bool,
    target_q_rad: np.ndarray | None = None,
    workspace: WorkspacePreflight | None = None,
    startup_clock_params: tuple[int, float] | None = None,
) -> None:
    from .poses import HEIGHT_ALPHA_0_5_CLEARANCE_Q

    if not motion_opt_in:
        raise ValueError("motion_opt_in required")
    target_q = (
        HEIGHT_ALPHA_0_5_CLEARANCE_Q if target_q_rad is None else np.asarray(target_q_rad, dtype=np.float64).reshape(6)
    )
    if workspace is None:
        raise ValueError(
            "moveJ refused: no workspace preflight (hardware.workspace_guard.preflight_workspace) was given, "
            "so the joint path cannot be checked against controller.safety.workspace_volume"
        )
    link.connect(with_control=True)
    st_wait = None
    if startup_clock_params is not None:
        # Live-clock wait right after connect, BEFORE the moveJ pre-checks and any command.
        # StartupClockError propagates to run_x_transport, which returns the refusal summary.
        try:
            st_wait, _ = wait_for_live_robot_clock_from_limits(link, params=startup_clock_params)
        except StartupClockError as exc:
            link.safe_stop(str(exc))
            raise
    ws_active = workspace.active
    if ws_active:
        # Before sending moveJ: TCP == FK(q). The moveJ path is not volume-checked (ruling 2026-12-07).
        st0 = st_wait if st_wait is not None else link.read_state()
        try:
            require_tcp_matches_fk(st0.tcp_pose, st0.q, workspace, entry_point="moveJ")
            # moveJ is NOT checked against the workspace volume (user ruling 2026-12-07); integrity checks only.
        except ValueError as exc:
            link.safe_stop(f"moveJ refused: {exc}")
            raise
    try:
        link.move_j(target_q, speed_rad_s=0.5, acceleration_rad_s2=0.5)
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            st = link.read_state()
            if float(np.max(np.abs(st.q - target_q))) <= 0.03:
                return
            time.sleep(0.05)
        raise RuntimeError("joint move did not settle within tolerance")
    except BaseException as exc:  # RTDEStateError mid-poll, did-not-settle, ...: stop the link, then re-raise
        try:
            link.safe_stop(f"joint move failed: {type(exc).__name__}: {exc}")
        except Exception:  # noqa: BLE001
            pass
        raise
