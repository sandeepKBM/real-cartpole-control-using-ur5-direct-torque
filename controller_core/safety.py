"""Safety checks for Cartesian-impedance torque control (simulator-independent)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .state_types import RobotState
from .workspace_volume import WorkspaceVolume, check_monitor_points, workspace_volume_from_section

#: Guard profiles. Under ``workspace`` the path-relative TUBE checks (drift from
#: the start pose, orientation error, tracking-error growth, and on the hardware
#: monitor the per-cycle waypoint jump) are computed and reported as advisories
#: but never trip; spatial safety comes from the absolute workspace volume.
#: Under ``legacy_tube`` the tube checks trip exactly as they always have.
GUARD_PROFILE_WORKSPACE = "workspace"
GUARD_PROFILE_LEGACY_TUBE = "legacy_tube"
GUARD_PROFILES = (GUARD_PROFILE_WORKSPACE, GUARD_PROFILE_LEGACY_TUBE)
DEFAULT_GUARD_PROFILE = GUARD_PROFILE_WORKSPACE


def validated_guard_profile(value: Any) -> str:
    """Normalize a guard profile name; ``None`` means the default. Unknown names raise."""
    if value is None:
        return DEFAULT_GUARD_PROFILE
    name = str(value).strip().lower()
    if name not in GUARD_PROFILES:
        raise ValueError(f"guard_profile must be one of {list(GUARD_PROFILES)}; got {value!r}")
    return name


def guard_fields_from_section(section: Mapping[str, Any] | None) -> dict[str, Any]:
    """``guard_profile`` and ``workspace_volume`` from a YAML ``safety:`` section.

    Shared by every loader that builds an ``ImpedanceSafetyConfig`` or a
    ``CartesianMoveLimits`` so both read the same two keys the same way.
    """
    section = section or {}
    return {
        "guard_profile": validated_guard_profile(section.get("guard_profile")),
        "workspace_volume": workspace_volume_from_section(section.get("workspace_volume")),
    }


def apply_safety_profile(ctrl_cfg: Mapping[str, Any], profile_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Overlay a named safety profile (e.g. ``config/safety_profiles/legacy_tube.yaml``)
    onto a ``controller:`` section.

    Only the profile's ``controller.safety`` keys are applied; they override the
    same keys of the run config. Returns a new dict; inputs are not modified.
    """
    profile_safety = ((profile_doc or {}).get("controller", {}) or {}).get("safety", {}) or {}
    if not isinstance(profile_safety, Mapping):
        raise ValueError("safety profile controller.safety must be a mapping")
    merged = dict(ctrl_cfg or {})
    safety = dict(merged.get("safety", {}) or {})
    safety.update(profile_safety)
    validated_guard_profile(safety.get("guard_profile"))
    workspace_volume_from_section(safety.get("workspace_volume"))
    merged["safety"] = safety
    return merged


def guard_profile_summary(safety_cfg: Any, trace_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Run-level guard-profile fields for a ``summary.json``.

    Reads the per-row ``tube_advisory`` / ``workspace_min_clearance_m`` keys a
    loop writes when they are present.
    """
    volume = getattr(safety_cfg, "workspace_volume", None)
    advisory_rows = [r for r in trace_rows if r.get("tube_advisory")]
    clearances = [
        float(r["workspace_min_clearance_m"])
        for r in trace_rows
        if r.get("workspace_min_clearance_m") is not None
    ]
    first = advisory_rows[0] if advisory_rows else None
    return {
        "guard_profile": getattr(safety_cfg, "guard_profile", DEFAULT_GUARD_PROFILE),
        "workspace_volume": None if volume is None else volume.to_dict(),
        "workspace_anchor_m": getattr(volume, "anchor_m", None),
        "tube_advisory_count": len(advisory_rows),
        "tube_advisory_first_reason": None if first is None else str(first["tube_advisory"]),
        "tube_advisory_first_time_s": None if first is None else first.get("time_s"),
        "workspace_min_clearance_m": min(clearances) if clearances else None,
    }


@dataclass
class ImpedanceSafetyConfig:
    max_abs_y_drift_m: float = 0.03
    max_abs_z_drift_m: float = 0.03
    max_abs_orthogonal_drift_m: float = 0.03
    max_orientation_error_rad: float = 0.25
    max_joint_velocity_radps: float = 1.5
    max_x_error_growth_steps: int = 100
    max_axis_error_growth_steps: int = 100
    emergency_stop_on_nan: bool = True
    emergency_stop_on_joint_limit: bool = True
    q_lower: np.ndarray = field(
        default_factory=lambda: np.full(6, -2.0 * np.pi, dtype=np.float64)
    )
    q_upper: np.ndarray = field(
        default_factory=lambda: np.full(6, 2.0 * np.pi, dtype=np.float64)
    )
    #: ``workspace`` (default): tube checks are advisories only.
    #: ``legacy_tube``: tube checks trip (max_abs_*_drift_m,
    #: max_orientation_error_rad, max_*_error_growth_steps).
    guard_profile: str = DEFAULT_GUARD_PROFILE
    #: Absolute keep-in volume in the robot base frame; ``None`` = check off.
    workspace_volume: WorkspaceVolume | None = None

    def __post_init__(self) -> None:
        self.guard_profile = validated_guard_profile(self.guard_profile)
        self.workspace_volume = workspace_volume_from_section(self.workspace_volume)

    @property
    def tube_trips(self) -> bool:
        return self.guard_profile == GUARD_PROFILE_LEGACY_TUBE


@dataclass
class ImpedanceSafetyStatus:
    ok: bool
    reason: str = ""
    #: Tube checks over their threshold that did not trip (``workspace`` profile).
    advisory_reason: str = ""
    guard_profile: str = DEFAULT_GUARD_PROFILE
    #: Smallest workspace-volume clearance this cycle; ``None`` when no volume is set.
    workspace_min_clearance_m: float | None = None
    #: The point with that clearance (e.g. ``pendulum_tip``); ``None`` when no volume is set.
    workspace_worst_point: str | None = None


#: Tolerance on ``R.T @ R - I`` for a supplied task-frame rotation. A basis
#: that is not orthonormal would rescale measured drift -- i.e. silently
#: weaken (or tighten) a safety threshold -- so it is rejected rather than
#: normalized. Reflections (det = -1) ARE accepted: a column permutation such
#: as ``[tool_y | tool_x | tool_z]`` (used to put the transported direction in
#: the skipped column) is a legitimate basis and preserves every length.
TASK_ROTATION_ORTHONORMAL_TOL = 1.0e-6


def validated_task_rotation(rotation: np.ndarray) -> np.ndarray:
    """Return ``rotation`` as a checked 3x3 orthonormal world->task basis.

    Columns are the task axes expressed in world coordinates, so
    ``R.T @ (p - p0)`` is the displacement resolved along the task axes.
    """
    rot = np.asarray(rotation, dtype=np.float64)
    if rot.shape != (3, 3):
        raise ValueError(f"task_rotation must be 3x3; got shape {rot.shape}")
    if not np.all(np.isfinite(rot)):
        raise ValueError("task_rotation contains NaN/Inf")
    ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
    if ortho_err > TASK_ROTATION_ORTHONORMAL_TOL:
        raise ValueError(
            "task_rotation columns are not orthonormal "
            f"(max|R^T R - I| = {ortho_err:.3e} > {TASK_ROTATION_ORTHONORMAL_TOL:.1e}); "
            "a non-orthonormal basis would rescale measured drift and therefore "
            "silently change the effective drift threshold"
        )
    return rot


def validated_tracked_axes(
    tracked_axes: Sequence[int] | None, move_axis: int
) -> frozenset[int]:
    """Return the set of axes exempt from the drift check.

    ``None`` -> ``{move_axis}``, the historical single-axis behavior.

    Rejects, loudly rather than silently:
      * indices outside 0..2, which would exempt nothing and give a false
        sense that an axis was excluded;
      * a set that omits ``move_axis``, which would charge the commanded
        transport direction itself as drift;
      * all three axes, which would leave NOTHING checked -- that is a guard
        disabled by configuration, and this module never permits that.
    """
    if tracked_axes is None:
        return frozenset({int(move_axis)})
    axes = frozenset(int(a) for a in tracked_axes)
    bad = sorted(a for a in axes if a not in (0, 1, 2))
    if bad:
        raise ValueError(f"tracked_axes entries must be in 0..2; got {bad}")
    if int(move_axis) not in axes:
        raise ValueError(
            f"tracked_axes {sorted(axes)} does not contain move_axis {int(move_axis)}; "
            "the commanded transport direction would be charged as drift"
        )
    if len(axes) == 3:
        raise ValueError(
            "tracked_axes cannot contain all three axes -- no component would be "
            "left for the drift check, which silently disables the guard"
        )
    return axes


class ImpedanceSafetyMonitor:
    """Tracks drift from an initial pose and monotonic transport-axis error growth.

    DRIFT FRAME (opt-in, added 2026-08-14). By default the two non-transport
    drift components are the WORLD axes other than ``move_axis`` -- the exact
    historical behavior, and the only behavior any caller gets unless it opts
    in. That default is correct only while the commanded task direction IS a
    world axis. It is not for a tool-frame task: with the tool-Y direction at
    ``[0.7103, 0.6924, 0.1268]`` in world, 0.7039 of every metre of INTENDED
    travel lands in the world-orthogonal components, so the guard counts
    commanded motion as a fault and caps clean displacement at
    ``tolerance / 0.7039`` regardless of controller or gains.

    A caller that drives a non-world-axis task may therefore supply a
    ``task_rotation`` -- a 3x3 orthonormal matrix whose columns are the task
    axes in world coordinates, with the TRANSPORTED direction in column
    ``move_axis``. Drift is then measured as ``R.T @ (ee - pos0)``, i.e. along
    the two directions genuinely perpendicular to the commanded one. The
    thresholds are untouched: the same ``max_abs_orthogonal_drift_m`` is
    applied to the same number of components, just resolved on the right axes.

    Supply it once via :meth:`set_initial_position` for a frame frozen at
    reset, and/or per cycle via :meth:`check` for a live (rotating) frame; the
    per-cycle value wins when both are given. Omit both for world behavior.
    """

    def __init__(self, cfg: ImpedanceSafetyConfig) -> None:
        self.cfg = cfg
        #: Sims set this: an unanchored x_line_cylinder is anchored on the first checked tool point.
        #: Real loops leave it False and anchor explicitly (workspace_guard.require_start_state_inside).
        self.workspace_auto_anchor: bool = False
        self._y0: float | None = None
        self._z0: float | None = None
        self._prev_abs_x_err: float | None = None
        self._x_err_grow_count: int = 0
        self._pos0: np.ndarray | None = None
        self._move_axis: int | None = None
        self._prev_abs_axis_err: float | None = None
        self._axis_err_grow_count: int = 0
        self._task_rotation: np.ndarray | None = None
        self._tracked_axes: frozenset[int] | None = None

    def reset(self, *, keep_workspace_anchor: bool = False) -> None:
        """``keep_workspace_anchor``: real loops anchor the x_line_cylinder at the measured start
        (workspace_guard.require_start_state_inside) just BEFORE this reset, so they keep it; the
        default clears it so a reused config instance never carries an old run's anchor."""
        reset_anchor = getattr(self.cfg.workspace_volume, "reset_anchor", None)
        if reset_anchor is not None and not keep_workspace_anchor:  # x_line_cylinder: one run's anchor must not carry into the next
            reset_anchor()
        self._y0 = None
        self._z0 = None
        self._prev_abs_x_err = None
        self._x_err_grow_count = 0
        self._pos0 = None
        self._move_axis = None
        self._prev_abs_axis_err = None
        self._axis_err_grow_count = 0
        self._task_rotation = None
        self._tracked_axes = None

    def set_initial_yz(self, y0: float, z0: float) -> None:
        self._y0 = float(y0)
        self._z0 = float(z0)

    def set_initial_position(
        self,
        position: np.ndarray,
        move_axis: int,
        *,
        task_rotation: np.ndarray | None = None,
        tracked_axes: Sequence[int] | None = None,
    ) -> None:
        """Capture the drift reference pose.

        ``tracked_axes`` (opt-in) lists EVERY axis the controller actively
        commands, so drift is measured only on the ones it does not. Default
        ``None`` means ``{move_axis}`` -- the historical single-axis behavior,
        bit-for-bit.

        This exists because a multi-axis task otherwise has its own commanded
        motion counted as drift: a controller tracking tool X AND tool Y with
        ``move_axis=1`` would have every metre of intended tool-X travel
        charged against ``max_abs_orthogonal_drift_m``. That is the same class
        of error as measuring tool-frame drift on world axes, one level up.
        """
        self._pos0 = np.asarray(position, dtype=np.float64).reshape(3)
        self._move_axis = int(move_axis)
        self._task_rotation = (
            None if task_rotation is None else validated_task_rotation(task_rotation)
        )
        self._tracked_axes = validated_tracked_axes(tracked_axes, self._move_axis)

    @property
    def task_rotation(self) -> np.ndarray | None:
        """The frozen task-frame basis, or ``None`` for world-frame drift."""
        return None if self._task_rotation is None else self._task_rotation.copy()

    def drift_vector(
        self,
        ee_pos: np.ndarray,
        *,
        task_rotation: np.ndarray | None = None,
    ) -> np.ndarray:
        """Drift from the captured start pose, in the frame :meth:`check` uses.

        Exposed so a harness can log/report the same three numbers the guard
        compares, instead of re-deriving the rotation and risking a different
        convention.
        """
        if self._pos0 is None:
            raise RuntimeError("set_initial_position() must be called first")
        delta = np.asarray(ee_pos, dtype=np.float64).reshape(3) - self._pos0
        rot = self._task_rotation if task_rotation is None else validated_task_rotation(task_rotation)
        return delta if rot is None else rot.T @ delta

    def check(
        self,
        state: RobotState,
        *,
        axis_error: float | None = None,
        x_error: float | None = None,
        orientation_error_norm: float,
        axis_target_moving: bool = False,
        task_rotation: np.ndarray | None = None,
        extra_points: Mapping[str, Any] | None = None,
        point_radii: Mapping[str, float] | None = None,
        workspace_points: Any = None,
    ) -> ImpedanceSafetyStatus:
        """Evaluate every guard for one cycle.

        ``extra_points`` (e.g. ``{"pendulum_tip": p}``) are checked against the
        workspace volume alongside the end-effector, which is checked as
        ``"tcp"``; ``point_radii`` gives an optional uncertainty radius per point.
        ``workspace_points`` (a ``WorkspacePointSet`` from
        ``controller_core.workspace_points``, or a ``{name: xyz}`` mapping) REPLACES
        that point set: only those balls are checked (the FK body/tool points).
        """
        reasons: list[str] = []
        # Tube checks (drift, orientation, growth) all run after the
        # integrity/rate checks above them, so collecting them separately and
        # appending them under legacy_tube keeps the reason order unchanged.
        tube: list[str] = []
        q = np.asarray(state["q"], dtype=np.float64).reshape(-1)
        qd = np.asarray(state["qd"], dtype=np.float64).reshape(-1)
        ee = np.asarray(state["ee_pos"], dtype=np.float64).reshape(-1)
        axis_names = ("X", "Y", "Z")

        if self.cfg.emergency_stop_on_nan:
            if not np.all(np.isfinite(q)) or not np.all(np.isfinite(qd)):
                reasons.append("NaN/Inf in joint state")

        if self.cfg.emergency_stop_on_joint_limit:
            if np.any(q < self.cfg.q_lower) or np.any(q > self.cfg.q_upper):
                reasons.append("joint limit violated")

        if np.any(np.abs(qd) > self.cfg.max_joint_velocity_radps + 1e-9):
            reasons.append(f"|qd| > {self.cfg.max_joint_velocity_radps} rad/s")

        if self._pos0 is not None and self._move_axis is not None:
            rot = (
                self._task_rotation
                if task_rotation is None
                else validated_task_rotation(task_rotation)
            )
            # Axes the controller actively commands are exempt from the drift
            # check. Defaults to {move_axis}, i.e. the historical behavior.
            exempt = (
                self._tracked_axes
                if self._tracked_axes is not None
                else frozenset({self._move_axis})
            )
            if rot is None:
                # WORLD FRAME -- the historical path, deliberately left
                # expression-for-expression as it was so it stays
                # byte-identical rather than merely numerically close (no
                # identity matmul, no rewritten subtraction).
                for idx in range(3):
                    if idx in exempt:
                        continue
                    if abs(float(ee[idx]) - float(self._pos0[idx])) > self.cfg.max_abs_orthogonal_drift_m:
                        tube.append(
                            f"|{axis_names[idx]}-{axis_names[idx]}0| > {self.cfg.max_abs_orthogonal_drift_m} m"
                        )
            else:
                # TASK FRAME -- same threshold, same component count, resolved
                # on the axes the task is actually driven along. Column
                # `move_axis` is the commanded direction and is skipped, so
                # what is checked is genuinely off-task motion.
                drift = rot.T @ (ee - self._pos0)
                for idx in range(3):
                    if idx in exempt:
                        continue
                    if abs(float(drift[idx])) > self.cfg.max_abs_orthogonal_drift_m:
                        tube.append(
                            f"|task {axis_names[idx]} drift| > {self.cfg.max_abs_orthogonal_drift_m} m"
                        )
        else:
            if self._y0 is not None:
                if abs(float(ee[1]) - self._y0) > self.cfg.max_abs_y_drift_m:
                    tube.append(f"|Y-Y0| > {self.cfg.max_abs_y_drift_m} m")
            if self._z0 is not None:
                if abs(float(ee[2]) - self._z0) > self.cfg.max_abs_z_drift_m:
                    tube.append(f"|Z-Z0| > {self.cfg.max_abs_z_drift_m} m")

        if orientation_error_norm > self.cfg.max_orientation_error_rad:
            tube.append(
                f"||orientation error|| > {self.cfg.max_orientation_error_rad} rad"
            )

        axis_err = axis_error if axis_error is not None else x_error
        if axis_err is not None:
            abs_axis_err = abs(float(axis_err))
            if self._move_axis is not None:
                if axis_target_moving:
                    # The transport target is actively ramping (e.g. a
                    # min-jerk move profile): the tracking error growing
                    # while chasing a moving target is expected dynamics,
                    # not divergence. Don't accumulate the growth streak
                    # here, but keep the reference current so growth from
                    # this point is detected once the target settles.
                    self._axis_err_grow_count = 0
                elif self._prev_abs_axis_err is not None:
                    if abs_axis_err > self._prev_abs_axis_err + 1e-9:
                        self._axis_err_grow_count += 1
                    else:
                        self._axis_err_grow_count = 0
                    if self._axis_err_grow_count >= self.cfg.max_axis_error_growth_steps:
                        tube.append(
                            f"|axis_error| grew for {self._axis_err_grow_count} consecutive steps"
                        )
                self._prev_abs_axis_err = abs_axis_err
            else:
                if axis_target_moving:
                    self._x_err_grow_count = 0
                elif self._prev_abs_x_err is not None:
                    if abs_axis_err > self._prev_abs_x_err + 1e-9:
                        self._x_err_grow_count += 1
                    else:
                        self._x_err_grow_count = 0
                    if self._x_err_grow_count >= self.cfg.max_x_error_growth_steps:
                        tube.append(
                            f"|x_error| grew for {self._x_err_grow_count} consecutive steps"
                        )
                self._prev_abs_x_err = abs_axis_err

        advisories: list[str] = []
        if self.cfg.tube_trips:
            reasons.extend(tube)
        else:
            advisories = tube

        ws_clearance: float | None = None
        ws_worst: str | None = None
        volume = self.cfg.workspace_volume
        if volume is not None:
            ws = check_monitor_points(
                volume,
                default_points={"tcp": ee},
                extra_points=extra_points,
                point_radii=point_radii,
                workspace_points=workspace_points,
                auto_anchor=self.workspace_auto_anchor,
            )
            ws_clearance = float(ws.min_clearance_m)
            ws_worst = ws.worst_point
            if not ws.ok:
                reasons.append(ws.reason)

        ok = len(reasons) == 0
        return ImpedanceSafetyStatus(
            ok=ok,
            reason="; ".join(reasons),
            advisory_reason="; ".join(advisories),
            guard_profile=self.cfg.guard_profile,
            workspace_min_clearance_m=ws_clearance,
            workspace_worst_point=ws_worst,
        )
