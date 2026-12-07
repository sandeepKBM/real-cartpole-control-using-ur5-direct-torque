"""Joint-space repositioning for the direct-torque RTDE lane."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .direct_torque_link import UR5eDirectTorqueLink
from .link import RTDEStateError
from .startup import StartupClockError, wait_for_live_robot_clock_from_limits
from .safety import EStopLatch, UR5eSafetyLimits, WorkspaceVolumeRequiredError, check_joint_state
from .workspace_guard import (
    WorkspaceModelMismatchError,
    WorkspacePreflight,
    require_tcp_matches_fk,
)


@dataclass
class JointMoveResult:
    ok: bool
    reason: str
    final_q_rad: np.ndarray | None
    elapsed_s: float
    #: set (outcome "timeout") when the move was refused because the robot clock never went live
    startup_clock: dict | None = None


def move_joints_to_pose(
    link: UR5eDirectTorqueLink,
    estop: EStopLatch,
    *,
    target_q_rad: np.ndarray,
    motion_opt_in: bool,
    speed_rad_s: float = 0.5,
    acceleration_rad_s2: float = 0.5,
    q_tolerance_rad: float = 0.03,
    settle_timeout_s: float = 30.0,
    workspace: WorkspacePreflight | None = None,
    startup_clock_params: tuple[int, float] | None = None,
) -> JointMoveResult:
    """Move to a named joint pose with ``moveJ`` before a direct-torque session.

    ``workspace`` (from ``hardware.workspace_guard.preflight_workspace``): when it carries a
    volume, the measured TCP must match FK(q) before ``moveJ`` is sent. The moveJ path and the
    settle polls are NOT checked against the volume (user ruling 2026-12-07, "moveJ has no
    checks"); the run's start check after the move anchors and checks the volume.
    ``workspace=None`` is refused: build it with ``preflight_workspace`` (which also refuses a
    missing volume under the ``workspace`` guard profile; ``legacy_tube`` passes with no volume)."""
    estop.raise_if_tripped()
    if not motion_opt_in:
        return JointMoveResult(
            ok=False,
            reason="motion is blocked until motion_opt_in is enabled",
            final_q_rad=None,
            elapsed_s=0.0,
        )

    target_q = np.asarray(target_q_rad, dtype=np.float64).reshape(6)
    t0 = time.monotonic()
    if workspace is None:
        reason = (
            "moveJ refused: no workspace preflight (hardware.workspace_guard.preflight_workspace) was "
            "given, so the joint path cannot be checked against controller.safety.workspace_volume"
        )
        estop.trip(reason)
        return JointMoveResult(ok=False, reason=reason, final_q_rad=None, elapsed_s=0.0)
    ws_active = workspace.active
    wait_state = None
    if startup_clock_params is not None:
        # Live-clock wait BEFORE the pre-checks read the state and before ANY command (including
        # the zero direct_torque below). The caller pre-parsed the params before connecting.
        try:
            wait_state, _ = wait_for_live_robot_clock_from_limits(link, params=startup_clock_params)
        except StartupClockError as exc:
            reason = str(exc)
            estop.trip(reason)
            return JointMoveResult(
                ok=False, reason=reason, final_q_rad=None, elapsed_s=time.monotonic() - t0,
                startup_clock=dict(exc.report),
            )
        except RTDEStateError as exc:
            reason = f"moveJ refused: {exc}"
            estop.trip(reason)
            return JointMoveResult(ok=False, reason=reason, final_q_rad=None, elapsed_s=time.monotonic() - t0)
    if ws_active:
        try:
            state0 = wait_state if wait_state is not None else link.read_state()
            require_tcp_matches_fk(state0.tcp_pose, state0.q, workspace, entry_point="moveJ")
            # moveJ is NOT checked against the workspace volume (user ruling 2026-12-07); integrity checks only.
        except (WorkspaceVolumeRequiredError, WorkspaceModelMismatchError, RTDEStateError) as exc:
            reason = f"moveJ refused: {exc}"
            estop.trip(reason)
            return JointMoveResult(ok=False, reason=reason, final_q_rad=None, elapsed_s=time.monotonic() - t0)
    try:
        try:
            link.direct_torque(np.zeros(6), friction_comp=True)
        except Exception:
            pass
        link.move_j(
            target_q,
            speed_rad_s=float(speed_rad_s),
            acceleration_rad_s2=float(acceleration_rad_s2),
        )
        deadline = time.monotonic() + float(settle_timeout_s)
        final_q = None
        while time.monotonic() < deadline:
            state = link.read_state()
            final_q = np.asarray(state.q, dtype=np.float64).reshape(6)
            if float(np.max(np.abs(final_q - target_q))) <= float(q_tolerance_rad):
                return JointMoveResult(
                    ok=True,
                    reason="",
                    final_q_rad=final_q,
                    elapsed_s=time.monotonic() - t0,
                )
            time.sleep(0.05)
        reason = f"joint move did not settle within {q_tolerance_rad} rad in {settle_timeout_s}s"
        if not estop.tripped:
            estop.trip(reason)
        _safe_stop_quietly(link, reason)  # moveJ may still be executing: stop it, do not just return
        return JointMoveResult(ok=False, reason=reason, final_q_rad=final_q, elapsed_s=time.monotonic() - t0)
    except RTDEStateError as exc:
        reason = f"joint move failed: {exc}"
        link.safe_stop(reason)
        if not estop.tripped:  # keep the first reason
            estop.trip(reason)
        return JointMoveResult(ok=False, reason=reason, final_q_rad=None, elapsed_s=time.monotonic() - t0)
    except BaseException as exc:  # unexpected (non-RTDE) failure mid-move: stop, latch, re-raise
        reason = f"joint move aborted: {type(exc).__name__}: {exc}"
        if not estop.tripped:
            estop.trip(reason)
        _safe_stop_quietly(link, reason)
        raise


def _safe_stop_quietly(link, reason: str) -> None:
    try:
        link.safe_stop(reason)
    except Exception:  # noqa: BLE001 - never mask the original failure
        pass


def verify_joint_pose(
    link: UR5eDirectTorqueLink,
    *,
    target_q_rad: np.ndarray,
    q_tolerance_rad: float = 0.03,
    limits: UR5eSafetyLimits | None = None,
) -> tuple[bool, str, np.ndarray]:
    """Read state and check joint limits + pose tolerance."""
    limits = limits or link.limits
    state = link.read_state()
    q = np.asarray(state.q, dtype=np.float64).reshape(6)
    decision = check_joint_state(q, qd=state.qd, limits=limits)
    if not decision.ok:
        return False, decision.reason or "joint_state_check_failed", q
    err = float(np.max(np.abs(q - np.asarray(target_q_rad, dtype=np.float64).reshape(6))))
    if err > float(q_tolerance_rad):
        return False, f"joint pose error {err:.4f} rad exceeds tolerance {q_tolerance_rad}", q
    return True, "", q
