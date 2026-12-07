"""Workspace-volume body points for the real motion entry points (host side, no RTDE here).

One shared implementation for every real loop (pendulum OSC, direct_torque, urscript,
position, velocity) and the moveJ / servoL CLIs:

* :func:`point_model_from_config` -- the FK body/tool point model
  (``controller_core.workspace_points``) for a YAML config; pendulum points only when the
  config has a ``pendulum:`` section.
* :func:`preflight_workspace` -- the before-connecting refusal: volume present and closed
  under the ``workspace`` guard profile, and (when the start pose is known) the start
  pose's body points inside it.
* :func:`check_tcp_matches_fk` / :func:`require_tcp_matches_fk` -- startup check on the
  first measured state: the RTDE TCP must agree with FK(q) (+ the configured
  ``hardware.tcp_offset_in_flange_m``). The workspace points come from FK(q), never from the
  RTDE TCP, so this is the check that the FK model describes the real robot.
* :func:`check_joint_path` -- pre-check of a moveJ (linear joint interpolation, <= 1 deg
  steps) against the volume before the command is sent.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from controller_core.safety import validated_guard_profile
from controller_core.workspace_points import (
    PendulumGeometry,
    UR5eForwardKinematics,
    WorkspacePointModel,
    interpolate_joint_path,
)
from controller_core.workspace_volume import (
    WorkspaceVolume,
    anchor_volume_from_points,
    closed_volume_problems,
    workspace_volume_from_section,
)

from .safety import WorkspaceVolumeRequiredError, require_workspace_volume_for_live_torque

REPO_ROOT = Path(__file__).resolve().parents[1]
#: Default config for the moveJ / servoL CLIs (the Goal 1 real-rig config: pendulum mounted).
DEFAULT_REAL_CONFIG = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc.yaml"
#: Max |RTDE TCP - (FK flange + R_fk @ tcp_offset_in_flange_m)| at startup. Same 5 mm as the
#: pendulum loop's TCP_OFFSET_TOL_M. MuJoCo world vs RTDE base measured ~4 mm at the Goal 1
#: pose after the flange correction (independent review, 2026-12-03).
TCP_FK_TOLERANCE_M = 0.005
#: moveJ path pre-check step (every joint moves at most this much between checked samples).
JOINT_PATH_STEP_RAD = math.radians(1.0)


class WorkspaceModelMismatchError(ValueError):
    """The measured TCP does not match FK(q): the FK model (or the configured TCP offset)
    does not describe this robot, so FK body points cannot be trusted."""


@lru_cache(maxsize=4)
def _kinematics(mjcf_path: str | None) -> UR5eForwardKinematics:
    return UR5eForwardKinematics() if mjcf_path is None else UR5eForwardKinematics(mjcf_path)


def load_config_dict(config_path: Path | str) -> dict:
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}


def point_model_from_config(cfg: Mapping[str, Any] | None) -> WorkspacePointModel:
    """FK point model for a parsed YAML config. Pendulum points iff a ``pendulum:`` mapping is
    present (an empty one means the realrod defaults)."""
    cfg = cfg or {}
    pend = cfg.get("pendulum")
    geometry = PendulumGeometry.from_section(pend) if isinstance(pend, Mapping) else None
    return WorkspacePointModel(_kinematics(None), pendulum=geometry)


def safety_section(cfg: Mapping[str, Any] | None) -> dict:
    return dict(((cfg or {}).get("controller", {}) or {}).get("safety", {}) or {})


def tcp_offset_from_config(cfg: Mapping[str, Any] | None) -> np.ndarray:
    raw = ((cfg or {}).get("hardware", {}) or {}).get("tcp_offset_in_flange_m")
    v = np.zeros(3) if raw is None else np.asarray(raw, dtype=np.float64).reshape(-1)
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise ValueError(f"hardware.tcp_offset_in_flange_m must be 3 finite numbers; got {raw!r}")
    return v


@dataclass(frozen=True)
class WorkspacePreflight:
    """What a loop needs per cycle: the volume (None = check off) and the point model."""

    guard_profile: str
    volume: WorkspaceVolume | None
    model: WorkspacePointModel
    tcp_offset_in_flange_m: np.ndarray

    @property
    def active(self) -> bool:
        return self.volume is not None


def preflight_workspace(
    *,
    entry_point: str,
    cfg: Mapping[str, Any] | None,
    config_path=None,
    guard_profile: str | None = None,
    workspace_volume: Any = None,
    start_q=None,
    start_theta: float | None = None,
    start_label: str = "the configured start pose",
) -> WorkspacePreflight:
    """Host-side refusal, run BEFORE connecting. Guard profile / volume default to the
    config's ``controller.safety``; pass them to use a stage envelope's resolved values.
    ``start_q`` (known start pose, e.g. ``pendulum.arm_q`` or a moveJ target) adds the
    "start pose inside the volume" requirement; the pendulum uses its full sweep ball
    unless ``start_theta`` is given."""
    sec = safety_section(cfg)
    profile = validated_guard_profile(sec.get("guard_profile") if guard_profile is None else guard_profile)
    volume = workspace_volume_from_section(sec.get("workspace_volume") if workspace_volume is None else workspace_volume)
    model = point_model_from_config(cfg)
    start_points = None
    if start_q is not None and volume is not None:
        start_points = model.point_set(np.asarray(start_q, dtype=np.float64).reshape(-1), start_theta)
    require_workspace_volume_for_live_torque(
        profile,
        volume,
        entry_point=entry_point,
        config_path=config_path,
        start_points=start_points,
        start_label=start_label,
    )
    return WorkspacePreflight(
        guard_profile=profile, volume=volume, model=model, tcp_offset_in_flange_m=tcp_offset_from_config(cfg)
    )


def _rotvec_to_matrix(rotvec) -> np.ndarray:
    rv = np.asarray(rotvec, dtype=np.float64).reshape(3)
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def check_tcp_matches_fk(
    tcp_pose,
    q,
    model: WorkspacePointModel,
    tcp_offset_in_flange_m=(0.0, 0.0, 0.0),
    *,
    tol_m: float = TCP_FK_TOLERANCE_M,
) -> tuple[bool, float, str]:
    """``(ok, discrepancy_m, detail)`` for one RTDE capture: the RTDE TCP position vs
    ``FK_flange(q) + R_fk(q) @ tcp_offset_in_flange_m``."""
    pose = np.asarray(tcp_pose, dtype=np.float64).reshape(-1)
    if pose.shape[0] < 3 or not np.all(np.isfinite(pose[:3])):
        return False, math.inf, f"RTDE TCP pose is not finite: {pose.tolist()}"
    p_f, r_f = model.flange(np.asarray(q, dtype=np.float64).reshape(-1))
    off = np.asarray(tcp_offset_in_flange_m, dtype=np.float64).reshape(3)
    expected = p_f + r_f @ off
    err = float(np.linalg.norm(pose[:3] - expected))
    implied = r_f.T @ (pose[:3] - p_f)
    detail = (
        f"|RTDE TCP - (FK flange + R_fk @ tcp_offset_in_flange_m)| = {err * 1e3:.2f} mm (tol {tol_m * 1e3:.1f} mm; "
        f"configured offset {off.round(4).tolist()}, implied offset in the flange frame "
        f"[{implied[0]:.4f}, {implied[1]:.4f}, {implied[2]:.4f}] m)"
    )
    return err <= tol_m, err, detail


def require_tcp_matches_fk(
    tcp_pose,
    q,
    pre: WorkspacePreflight,
    *,
    entry_point: str,
    tol_m: float = TCP_FK_TOLERANCE_M,
) -> float:
    """Startup check (first measured state, before any motion command) whenever a volume is
    configured: raises :class:`WorkspaceModelMismatchError` above ``tol_m``. Returns the discrepancy."""
    ok, err, detail = check_tcp_matches_fk(tcp_pose, q, pre.model, pre.tcp_offset_in_flange_m, tol_m=tol_m)
    if pre.volume is not None and not ok:
        raise WorkspaceModelMismatchError(
            f"{entry_point} refused: the workspace points come from FK(q) and the robot disagrees with it: "
            f"{detail}. Fix hardware.tcp_offset_in_flange_m (or the PolyScope TCP) / the base calibration "
            "before running with a workspace volume."
        )
    return err


def require_start_state_inside(
    pre: WorkspacePreflight,
    q,
    tcp_pose,
    *,
    entry_point: str,
    theta: float | None = None,
    tol_m: float = TCP_FK_TOLERANCE_M,
) -> None:
    """First measured state of a loop, before any motion command, when a volume is configured:
    the RTDE TCP must match FK(q) (:func:`require_tcp_matches_fk`) and every body/tool ball at
    the measured q must be inside the volume. Raises; no-op without a volume."""
    if pre.volume is None:
        return
    require_tcp_matches_fk(tcp_pose, q, pre, entry_point=entry_point, tol_m=tol_m)
    start_set = pre.model.point_set(np.asarray(q, dtype=np.float64).reshape(-1), theta)
    # x_line_cylinder: centre it on the measured start tool point (before any command), then require
    # the resolved volume to be closed and within reach of the base. No-op for plane volumes.
    if anchor_volume_from_points(pre.volume, start_set, force=True):
        problems = closed_volume_problems(pre.volume)
        if problems:
            raise WorkspaceVolumeRequiredError(f"{entry_point} refused: {'; '.join(problems)}")
    res = pre.volume.check(start_set)
    if not res.ok:
        raise WorkspaceVolumeRequiredError(
            f"{entry_point} refused: the measured start pose is outside the workspace volume "
            f"(margin_m={pre.volume.margin_m} m): {res.reason}"
        )


@dataclass(frozen=True)
class JointPathCheck:
    ok: bool
    reason: str
    n_samples: int
    min_clearance_m: float
    worst_sample: int | None = None
    worst_point: str | None = None


def check_joint_path(
    volume: WorkspaceVolume,
    model: WorkspacePointModel,
    q_start,
    q_end,
    *,
    theta: float | None = None,
    max_step_rad: float = JOINT_PATH_STEP_RAD,
) -> JointPathCheck:
    """Every body/tool ball along the linear joint path ``q_start -> q_end`` (moveJ), sampled
    with <= ``max_step_rad`` per joint, inside ``volume``. ``theta=None`` = pendulum sweep ball."""
    path = interpolate_joint_path(q_start, q_end, max_step_rad)
    # A path check never anchors the run volume: a cylinder is checked on an unanchored COPY centred on q_start.
    if hasattr(volume, "fresh_copy"):
        volume = volume.fresh_copy()
        anchor_volume_from_points(volume, model.point_set(path[0], theta))
    min_c = math.inf
    worst_i: int | None = None
    worst_pt: str | None = None
    for i, q in enumerate(path):
        res = volume.check(model.point_set(q, theta))
        if res.min_clearance_m < min_c:
            min_c, worst_i, worst_pt = float(res.min_clearance_m), i, res.worst_point
        if not res.ok:
            return JointPathCheck(
                ok=False,
                reason=f"joint path sample {i}/{len(path) - 1} (q={np.round(q, 4).tolist()}): {res.reason}",
                n_samples=len(path),
                min_clearance_m=min_c,
                worst_sample=i,
                worst_point=res.worst_point,
            )
    return JointPathCheck(
        ok=True, reason="", n_samples=len(path), min_clearance_m=min_c, worst_sample=worst_i, worst_point=worst_pt
    )


def require_joint_path_inside(
    pre: WorkspacePreflight,
    q_start,
    q_end,
    *,
    entry_point: str,
    theta: float | None = None,
) -> JointPathCheck | None:
    """Refuse (raise) a moveJ whose path leaves the volume. No-op without a volume."""
    if pre.volume is None:
        return None
    res = check_joint_path(pre.volume, pre.model, q_start, q_end, theta=theta)
    if not res.ok:
        raise WorkspaceVolumeRequiredError(f"{entry_point} refused before sending moveJ: {res.reason}")
    return res


__all__ = [
    "DEFAULT_REAL_CONFIG",
    "JOINT_PATH_STEP_RAD",
    "JointPathCheck",
    "TCP_FK_TOLERANCE_M",
    "WorkspaceModelMismatchError",
    "WorkspacePreflight",
    "check_joint_path",
    "check_tcp_matches_fk",
    "load_config_dict",
    "point_model_from_config",
    "preflight_workspace",
    "require_joint_path_inside",
    "require_start_state_inside",
    "require_tcp_matches_fk",
    "safety_section",
    "tcp_offset_from_config",
]
