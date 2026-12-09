"""Deploy and supervise the on-robot URScript OSC inner loop."""

from __future__ import annotations

import gc
import json
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from controller_core.safety import ImpedanceSafetyConfig, ImpedanceSafetyMonitor, guard_profile_summary

from .line_frame_start import refuse_line_frame
from .link import RTDELinkError, RTDEStateError, UR5eState, _load_rtde_classes
from .pendulum_sidecar import (
    PendulumHold,
    add_pendulum_trace_fields,
    attach_pendulum_summary,
    current_pendulum_reading,
)
from .poses import HEIGHT_ALPHA_0_5_CLEARANCE_Q
from .safety import (
    read_robot_safety_status,
    CartesianMoveLimits,
    CartesianMoveMonitor,
    DeadlineMonitor,
    StaleStateMonitor,
    UR5eSafetyLimits,
    is_robot_safety_normal,
    rate_fields_from_section,
    require_jacobian_for_model_rate,
)
from .startup import (
    StartupClockError,
    startup_refusal_summary,
    resolve_startup_clock_params,
    wait_for_live_robot_clock_from_limits,
    write_refusal_summary,
)
from .transport_common import (
    impedance_safety_config_from_section,
    safety_section_from_config,
    validate_transport_axis_index,
)
from .workspace_guard import (
    load_config_dict,
    preflight_workspace,
    require_start_state_inside,
    require_tcp_matches_fk,
)
from .urscript_gen import (
    DEFAULT_CONFIG,
    UrscriptOscParams,
    load_params_from_yaml,
    write_generated_script,
)


def _set_stop_register(control: Any, reg: int, value: int) -> None:
    """Set the on-robot stop register under whichever setter name this
    ur_rtde build exposes. Every call site that signals a stop must go
    through this helper, not call setInputIntRegister directly -- a build
    exposing only setInputIntegerRegister would otherwise silently fail to
    stop the robot on a real fault (setup already tried both names; the
    fault paths previously did not)."""
    if hasattr(control, "setInputIntRegister"):
        control.setInputIntRegister(reg, value)
    elif hasattr(control, "setInputIntegerRegister"):
        control.setInputIntegerRegister(reg, value)


@dataclass
class UrscriptTransportResult:
    ok: bool
    reason: str
    summary: dict[str, Any]
    script_path: Path | None


def _load_safety_cfg(config_path: Path) -> ImpedanceSafetyConfig:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    safety_raw = (cfg.get("controller", {}) or {}).get("safety", {}) or {}
    return impedance_safety_config_from_section(safety_raw)


def _read_state_from_receive(receive: Any) -> UR5eState:
    """Read q/qd/tcp_pose and raise RTDEStateError on any NaN/Inf -- matching
    hardware.link.UR5eLink.read_state()'s guarantee. Without this, a corrupt
    reading defeats the drift/orientation checks silently: abs(NaN) > thr is
    False, so a NaN tcp_pose would pass every CartesianMoveMonitor/
    ImpedanceSafetyMonitor check rather than failing loudly."""
    host_stamp_ns = time.monotonic_ns()
    try:
        q = np.asarray(receive.getActualQ(), dtype=np.float64).reshape(6)
        qd = np.asarray(receive.getActualQd(), dtype=np.float64).reshape(6)
        tcp_pose = np.asarray(receive.getActualTCPPose(), dtype=np.float64).reshape(6)
    except Exception as exc:
        raise RTDEStateError(f"RTDE state read failed: {exc}") from exc
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(qd)) and np.all(np.isfinite(tcp_pose))):
        raise RTDEStateError("NaN/Inf in q, qd, or tcp_pose")
    # Populate the robot clock too (was previously always None), matching
    # hardware.link.UR5eLink.read_state() -- StaleStateMonitor needs it to
    # detect a frozen-but-non-raising stream during motion.
    robot_timestamp_s = None
    get_timestamp = getattr(receive, "getTimestamp", None)
    if get_timestamp is not None:
        try:
            robot_timestamp_s = float(get_timestamp())
        except Exception as exc:
            # getter exists but failed: fail closed (None would disable stale detection / the clock wait)
            raise RTDEStateError(f"getTimestamp() failed: {exc}") from exc
    safety_status = read_robot_safety_status(receive)
    return UR5eState(
        q=q,
        qd=qd,
        tcp_pose=tcp_pose,
        host_stamp_ns=host_stamp_ns,
        robot_timestamp_s=robot_timestamp_s,
        safety_status=safety_status,
        pendulum=current_pendulum_reading(),  # same read as q/qd; None when no encoder (logging only)
    )


class _ReceiveStateLink:
    """Adapter giving a bare RTDE receive interface the ``read_state()`` /
    ``limits`` surface ``wait_for_live_robot_clock`` needs (this loop has no UR5eLink)."""

    def __init__(self, receive: Any, limits: UR5eSafetyLimits | None = None) -> None:
        self._receive = receive
        self.limits = limits or UR5eSafetyLimits()

    def read_state(self) -> UR5eState:
        return _read_state_from_receive(self._receive)


def run_urscript_x_transport(
    *,
    robot_ip: str,
    config_path: Path = DEFAULT_CONFIG,
    target_x_delta_m: float,
    move_duration_s: float,
    duration_s: float,
    output_dir: Path | None = None,
    motion_opt_in: bool,
    transport_axis_index: int = 0,
    joint_target_q: np.ndarray | None = None,
    skip_joint_move: bool = False,
    monitor_hz: float = 125.0,
    use_lambda: bool | None = None,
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
) -> UrscriptTransportResult:
    """Generate URScript, run it on PolyScope, supervise from Python at monitor_hz.

    ``transport_axis_index`` selects the world Cartesian axis the Python-side
    supervisor guards and reports along (0=X default — byte-identical to
    before this parameter existed, 1=Y, 2=Z). **The generated on-robot script
    is world-X only** (``assets/urscript/x_axis_osc_inner.script.template``
    computes ``x0 = tcp0[0]`` / ``x_err = x_des - tcp[0]``), so a non-zero
    value here would guard one axis while the robot drives another —
    ``hardware/x_transport.py`` rejects that combination before dispatch.
    """
    if not motion_opt_in:
        raise ValueError("motion_opt_in must be True for live URScript transport")
    refuse_line_frame(config_path, where="URScript transport")
    transport_axis_index = validate_transport_axis_index(transport_axis_index)
    require_jacobian_for_model_rate(
        rate_fields_from_section(safety_section_from_config(config_path))["tcp_rate_source"],
        jacobian_available=False,
        entry_point="urscript transport",
        why="the OSC runs on PolyScope; the host-side supervisor has no J(q)",
    )

    params = load_params_from_yaml(
        config_path,
        target_x_delta_m=target_x_delta_m,
        move_duration_s=move_duration_s,
        duration_s=duration_s,
        use_lambda=use_lambda,
    )
    script_path = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        script_path = output_dir / "x_axis_osc_inner.script"
        write_generated_script(params, script_path)
        script_text = script_path.read_text(encoding="utf-8")
    else:
        from .urscript_gen import render_urscript

        script_text = render_urscript(params)

    control_cls, receive_cls = _load_rtde_classes()
    safety_cfg = _load_safety_cfg(config_path)
    joint_move_target = (
        None
        if skip_joint_move
        else np.asarray(
            HEIGHT_ALPHA_0_5_CLEARANCE_Q if joint_target_q is None else joint_target_q, dtype=np.float64
        ).reshape(6)
    )
    # Volume present + closed (workspace profile); the moveJ target (when there is a moveJ)
    # must have every body/tool ball inside it. All before any RTDE object exists.
    ws_pre = preflight_workspace(
        entry_point="urscript transport",
        cfg=load_config_dict(config_path),
        config_path=config_path,
        guard_profile=safety_cfg.guard_profile,
        workspace_volume=safety_cfg.workspace_volume,
        start_q=joint_move_target,
        start_label="the moveJ start pose",
    )
    safety = ImpedanceSafetyMonitor(safety_cfg)

    # Parse/validate the start-up clock limits BEFORE any RTDE object exists (a bad value fails here).
    startup_params = resolve_startup_clock_params(
        UR5eSafetyLimits(), safety_section_from_config(config_path)
    )

    # Pendulum sidecar BEFORE any RTDE object exists (`require` refuses here); released in the finally below.
    pendulum_hold = PendulumHold()
    pendulum_hold._pendulum_start(RTDELinkError)
    try:
        control = control_cls(robot_ip, 500.0)
        receive = receive_cls(robot_ip, 500.0)
    except BaseException:
        pendulum_hold._pendulum_stop()
        raise

    trace_rows: list[dict[str, Any]] = []
    termination_reason = "duration_complete"
    startup_clock_report: dict[str, Any] | None = None
    monitor_fault: list[str] = []
    stop_monitor = threading.Event()

    try:
        if not skip_joint_move:
            # Live-clock wait BEFORE the moveJ pre-checks (they read the state) and before any
            # command, including moveJ. The later per-loop wait stays (moveJ may be skipped).
            try:
                st_pre_wait, startup_clock_report = wait_for_live_robot_clock_from_limits(
                    _ReceiveStateLink(receive), params=startup_params
                )
            except StartupClockError as exc:
                refusal = startup_refusal_summary(
                    exc, backend="urscript_inner_loop", config_path=str(config_path)
                )
                if output_dir is not None:
                    write_refusal_summary(output_dir, refusal)
                return UrscriptTransportResult(ok=False, reason=str(exc), summary=refusal, script_path=script_path)
            target_q = joint_move_target
            if ws_pre.active:
                # Before sending moveJ: TCP == FK(q). The moveJ path is not volume-checked (ruling 2026-12-07).
                try:
                    st_pre = st_pre_wait
                    require_tcp_matches_fk(st_pre.tcp_pose, st_pre.q, ws_pre, entry_point="urscript moveJ")
                    # moveJ is NOT checked against the workspace volume (user ruling 2026-12-07); integrity checks only.
                except Exception as exc:
                    return UrscriptTransportResult(
                        ok=False,
                        reason=f"moveJ refused: {exc}",
                        summary={"success": False, "termination_reason": f"moveJ_refused: {exc}"},
                        script_path=script_path,
                    )
            try:
                control.moveJ(target_q.tolist(), 0.5, 0.5)
            except Exception as exc:
                return UrscriptTransportResult(
                    ok=False,
                    reason=f"moveJ failed: {exc}",
                    summary={"success": False, "termination_reason": f"moveJ_failed: {exc}"},
                    script_path=script_path,
                )
            deadline = time.monotonic() + 30.0
            settled = False
            while time.monotonic() < deadline:
                st = _read_state_from_receive(receive)
                if float(np.max(np.abs(st.q - target_q))) <= 0.03:
                    settled = True
                    break
                time.sleep(0.05)
            if not settled:
                return UrscriptTransportResult(
                    ok=False,
                    reason="joint move did not settle",
                    summary={"success": False, "termination_reason": "joint_move_timeout"},
                    script_path=script_path,
                )

        # Wait for a live robot clock before seeding the start; the script is only sent below,
        # so a refusal here sends nothing (the finally block sets the stop register, as for any
        # early return). The supervisor's StaleStateMonitor is unchanged.
        try:
            state0, startup_clock_report = wait_for_live_robot_clock_from_limits(
                _ReceiveStateLink(receive), params=startup_params
            )
        except StartupClockError as exc:
            refusal = startup_refusal_summary(exc, backend="urscript_inner_loop", config_path=str(config_path))
            if output_dir is not None:
                write_refusal_summary(output_dir, refusal)
            return UrscriptTransportResult(ok=False, reason=str(exc), summary=refusal, script_path=script_path)
        try:
            require_start_state_inside(ws_pre, state0.q, state0.tcp_pose, entry_point="urscript transport")
        except ValueError as exc:
            return UrscriptTransportResult(
                ok=False,
                reason=str(exc),
                summary={"success": False, "termination_reason": f"workspace_startup_refused: {exc}"},
                script_path=script_path,
            )
        x0 = float(state0.tcp_pose[transport_axis_index])
        safety.reset(keep_workspace_anchor=True)
        safety.set_initial_position(
            np.asarray(state0.tcp_pose[:3], dtype=np.float64), move_axis=transport_axis_index
        )

        # ImpedanceSafetyMonitor (above) has no TCP speed/acceleration/waypoint-jump
        # ceiling -- only drift/orientation/joint-velocity/axis-growth. Layer
        # CartesianMoveMonitor on top for the checks position mode already has and
        # this mode was missing. Reuse safety_cfg's already-active thresholds for
        # qd/drift/orientation (so this doesn't introduce a second, different trip
        # point for a check that already exists) and CartesianMoveLimits' own
        # conservative defaults for the genuinely new speed/accel/jump checks.
        move_limits = CartesianMoveLimits.from_impedance_safety_config(safety_cfg)
        if max_tcp_accel_mps2_override is not None:
            # See the identical override in hardware/direct_torque_transport.py
            # for the full rationale (real-hardware noise-amplification
            # finding, 2026-07-28).
            move_limits = replace(move_limits, max_tcp_accel_mps2=float(max_tcp_accel_mps2_override))
        if max_tcp_speed_mps_override is not None:
            move_limits = replace(move_limits, max_tcp_speed_mps=float(max_tcp_speed_mps_override))
        accel_overrides: dict[str, float] = {}
        if accel_gap_cycles_override is not None:
            accel_overrides["accel_gap_cycles"] = int(accel_gap_cycles_override)
        if speed_lowpass_alpha_override is not None:
            accel_overrides["speed_lowpass_alpha"] = float(speed_lowpass_alpha_override)
        if speed_limit_gap_cycles_override is not None:
            accel_overrides["speed_limit_gap_cycles"] = int(speed_limit_gap_cycles_override)
        if speed_limit_lowpass_alpha_override is not None:
            accel_overrides["speed_limit_lowpass_alpha"] = float(speed_limit_lowpass_alpha_override)
        # DeadlineMonitor-style graduated tolerance overrides -- see
        # CartesianMoveLimits.accel_max_consecutive_violations' docstring and
        # NOISE_ROBUST_GUARD_OVERRIDES in hardware/safety.py. Explicit opt-in
        # only; default (None) leaves the class's own no-op defaults untouched.
        if accel_max_consecutive_violations_override is not None:
            accel_overrides["accel_max_consecutive_violations"] = int(accel_max_consecutive_violations_override)
        if accel_hard_multiple_override is not None:
            accel_overrides["accel_hard_multiple"] = float(accel_hard_multiple_override)
        if speed_max_consecutive_violations_override is not None:
            accel_overrides["speed_max_consecutive_violations"] = int(speed_max_consecutive_violations_override)
        if speed_hard_multiple_override is not None:
            accel_overrides["speed_hard_multiple"] = float(speed_hard_multiple_override)
        if accel_overrides:
            move_limits = replace(move_limits, **accel_overrides)
        move_monitor = CartesianMoveMonitor(move_limits, jacobian_available=False)
        move_monitor.set_start(state0.tcp_pose, move_axis_index=transport_axis_index)
        target_tcp_pose = state0.tcp_pose.copy()
        target_tcp_pose[transport_axis_index] = x0 + float(target_x_delta_m)

        stop_reg = int(params.stop_input_int_reg)
        _set_stop_register(control, stop_reg, 0)

        stop_monitor.clear()
        dt_monitor = 1.0 / float(monitor_hz)

        # Enforce the previously-unchecked max_deadline_ms, and catch a
        # frozen-but-non-raising RTDE stream, on every supervisor cycle (see
        # hardware/safety.py for the trip-condition reasoning). The control law
        # itself runs on-robot in URScript; this Python supervisor is the only
        # place that can notice the telemetry feeding its safety checks has
        # stalled or that its own loop can no longer keep its budget.
        deadline_monitor = DeadlineMonitor(UR5eSafetyLimits().max_deadline_ms)
        stale_monitor = StaleStateMonitor()

        def _supervisor() -> None:
            t0 = time.monotonic()
            while not stop_monitor.is_set():
                cycle_start = time.monotonic()
                try:
                    st = _read_state_from_receive(receive)
                except Exception as exc:
                    monitor_fault.append(f"monitor_read_failed: {exc}")
                    _set_stop_register(control, stop_reg, 1)
                    return
                stale_reason = stale_monitor.record(st.robot_timestamp_s, st.host_stamp_ns)
                if stale_reason:
                    monitor_fault.append(stale_reason)
                    _set_stop_register(control, stop_reg, 1)
                    return
                elapsed = time.monotonic() - t0
                trace_rows.append(
                    add_pendulum_trace_fields(
                        {
                            "time_s": elapsed,
                            "q": st.q.tolist(),
                            "qd": st.qd.tolist(),
                            "tcp_pose": st.tcp_pose.tolist(),
                            "achieved_x_delta_m": float(st.tcp_pose[transport_axis_index] - x0),
                        },
                        st,
                    )
                )
                robot_state = {
                    "q": st.q,
                    "qd": st.qd,
                    "ee_pos": st.tcp_pose[:3],
                    "ee_quat": np.array([1.0, 0.0, 0.0, 0.0]),
                    "target_x": x0 + float(target_x_delta_m),
                    "transport_axis_index": transport_axis_index,
                }
                orientation_error_rad = float(np.linalg.norm(st.tcp_pose[3:] - state0.tcp_pose[3:]))
                axis_target_moving = elapsed <= float(move_duration_s)
                # Workspace balls from FK(measured q) -- the OSC runs on PolyScope, the volume is host-side.
                ws_points = ws_pre.model.point_set(st.q) if ws_pre.active else None
                decision = safety.check(
                    robot_state,
                    x_error=float((x0 + float(target_x_delta_m)) - st.tcp_pose[transport_axis_index]),
                    orientation_error_norm=orientation_error_rad,
                    axis_target_moving=axis_target_moving,
                    workspace_points=ws_points,
                )
                if not decision.ok:
                    monitor_fault.append(decision.reason or "safety_stop")
                    _set_stop_register(control, stop_reg, 1)
                    return
                move_decision = move_monitor.check(
                    q=st.q,
                    qd=st.qd,
                    tcp_pose=st.tcp_pose,
                    target_tcp_pose=target_tcp_pose,
                    orientation_error_rad=orientation_error_rad,
                    axis_target_moving=axis_target_moving,
                    dt_s=dt_monitor,
                    workspace_points=ws_points,
                )
                if not move_decision.ok:
                    monitor_fault.append(move_decision.reason or "cartesian_move_stop")
                    _set_stop_register(control, stop_reg, 1)
                    return
                tube_advisory = "; ".join(
                    r for r in (decision.advisory_reason, move_decision.advisory_reason) if r
                )
                if tube_advisory:
                    trace_rows[-1]["tube_advisory"] = tube_advisory
                if decision.workspace_min_clearance_m is not None:
                    trace_rows[-1]["workspace_min_clearance_m"] = decision.workspace_min_clearance_m
                if not is_robot_safety_normal(st.safety_status):
                    monitor_fault.append(f"robot_safety_status_abnormal: {st.safety_status}")
                    _set_stop_register(control, stop_reg, 1)
                    return
                if elapsed > float(duration_s) + 2.0:
                    monitor_fault.append("supervisor_timeout")
                    _set_stop_register(control, stop_reg, 1)
                    return
                # Overrun = supervisor work (read + all checks) past its period
                # budget. A stalled supervisor read that still returns is the
                # case this catches.
                cycle_elapsed_s = time.monotonic() - cycle_start
                overrun_ns = int(max(0.0, cycle_elapsed_s - dt_monitor) * 1e9)
                deadline_reason = deadline_monitor.record(overrun_ns)
                if deadline_reason:
                    monitor_fault.append(deadline_reason)
                    _set_stop_register(control, stop_reg, 1)
                    return
                # 2026-07-30 fix: was a static `dt_monitor - 0.001` guess,
                # independent of how long this cycle's real work actually
                # took (see overrun_ns above, which already measures it) --
                # matches position_transport.py's existing adaptive pattern
                # instead. The static guess let real per-cycle work above
                # ~1ms silently stretch the ACTUAL supervisor polling period
                # past monitor_hz's nominal rate every single cycle, with no
                # guard catching the drift itself (DeadlineMonitor only
                # checks one cycle's own work-vs-budget, not the resulting
                # polling-rate degradation from an uncorrected fixed sleep).
                sleep_s = dt_monitor - cycle_elapsed_s
                if sleep_s > 0:
                    time.sleep(sleep_s)

        # Same real-hardware GC finding as direct_torque_transport.py/
        # position_transport.py (2026-07-30): trace_rows grows every
        # supervisor cycle and stays alive for the whole run, so disable the
        # cyclic collector's periodic re-scan while the supervisor thread is
        # live. gc is process-global (not per-thread), so this also covers
        # the main thread while it waits on supervisor.join() below.
        gc.disable()
        supervisor = threading.Thread(target=_supervisor, name="urscript-supervisor", daemon=True)
        supervisor.start()

        send_ok = False
        if hasattr(control, "sendCustomScript"):
            send_ok = bool(control.sendCustomScript(script_text))
        elif hasattr(control, "sendCustomScriptFile") and script_path is not None:
            send_ok = bool(control.sendCustomScriptFile(str(script_path)))
        else:
            raise RTDELinkError("ur_rtde RTDEControlInterface has no sendCustomScript()")

        stop_monitor.set()
        supervisor.join(timeout=5.0)

        if monitor_fault:
            termination_reason = monitor_fault[0]
        elif not send_ok:
            termination_reason = "sendCustomScript_failed"
        else:
            termination_reason = "duration_complete"

    except RTDEStateError as exc:
        termination_reason = f"rtde_error: {exc}"
    except Exception as exc:
        termination_reason = f"transport_error: {exc}"
    finally:
        gc.enable()
        stop_monitor.set()
        try:
            _set_stop_register(control, int(params.stop_input_int_reg), 1)
        except Exception:
            pass
        for obj in (control, receive):
            try:
                obj.disconnect()
            except Exception:
                pass
        pendulum_hold._pendulum_stop()

    final_state = trace_rows[-1] if trace_rows else {}
    achieved = float(final_state.get("achieved_x_delta_m", 0.0)) if final_state else 0.0
    summary: dict[str, Any] = {
        "backend": "urscript_inner_loop",
        "config_path": str(config_path),
        "target_x_delta_m": float(target_x_delta_m),
        "transport_axis_index": transport_axis_index,
        "move_duration_s": float(move_duration_s),
        "duration_s": float(duration_s),
        "termination_reason": termination_reason,
        "startup_clock": startup_clock_report,
        "achieved_x_delta_m": achieved,
        "monitor_samples": len(trace_rows),
        "use_lambda": bool(params.use_lambda),
        "direct_torque_friction": "v2_per_joint",
        "success": termination_reason == "duration_complete" and not monitor_fault,
        **guard_profile_summary(safety_cfg, trace_rows),
    }
    attach_pendulum_summary(summary, output_dir)  # encoder block (+ pendulum_encoder.jsonl) or "not available"
    if output_dir is not None:
        if trace_rows:
            trace_path = output_dir / "supervisor_trace.jsonl"
            with trace_path.open("w", encoding="utf-8") as fh:
                for row in trace_rows:
                    fh.write(json.dumps(row) + "\n")
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ok = bool(summary["success"])
    reason = "" if ok else str(termination_reason)
    return UrscriptTransportResult(ok=ok, reason=reason, summary=summary, script_path=script_path)
