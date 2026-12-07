"""Safety limits and decisions for the real-UR5e hardware lane.

Every numeric threshold that can stop the robot lives in this one file, and
nothing here imports RTDE -- these are plain dataclasses and numpy math, so
they can be fully tested without a robot (see tests/hardware/test_safety.py).

This module has two families of checks:
- ``UR5eSafetyLimits`` / ``check_joint_state`` / ``check_tcp_pose``: absolute
  ceilings the real robot's own joints and telemetry must never violate,
  regardless of what we're doing.
- ``CartesianMoveLimits`` / ``CartesianMoveMonitor``: a live monitor for one
  bounded Cartesian move, ported from the simulation's
  ``controller_core.safety.ImpedanceSafetyMonitor`` (drift-from-start,
  orientation-error, monotonic-growth-abort) but operating on real
  ``getActualTCPPose()`` telemetry instead of MuJoCo state, since there is no
  Jacobian/torque law running on real hardware in this lane.

``ConnectionHealth`` and ``EStopLatch`` fix a real bug found in the previous
hardware lane's ROS2 node: a failed state read left stale data in place
forever, so a dropped connection went undetected indefinitely. Here,
``hardware.link.UR5eLink.read_state()`` never returns a stale value -- it
raises -- and every caller must route failures through ``ConnectionHealth``,
which trips a real ``EStopLatch`` (no reset/clear method exists anywhere in
that class) once too many failures accumulate.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from controller_core.safety import (
    DEFAULT_GUARD_PROFILE,
    GUARD_PROFILE_LEGACY_TUBE,
    GUARD_PROFILE_WORKSPACE,
    validated_guard_profile,
)
from controller_core.kinematics_utils import quat_to_rotmat, rotvec_to_quat_wxyz
from controller_core.safety_utils import (
    UR5_MANUFACTURER_QD_MAX_RAD_S,
    UR5_QLIM_LOWER_RAD,
    UR5_QLIM_UPPER_RAD,
)
from controller_core.workspace_volume import (
    WorkspacePointSet,
    WorkspaceVolume,
    XLineCylinderVolume,
    check_monitor_points,
    closed_volume_problems,
    workspace_volume_from_section,
)

#: ``CartesianMoveLimits.tcp_rate_source`` values. ``finite_difference`` (the
#: default, unchanged behaviour) differentiates RTDE TCP position; ``model``
#: uses v = J(q) qd from a kinematic model, which is exactly zero at rest
#: because RTDE reports qd = 0 there (measured 2026-12-03, 4909/4909 samples
#: of outputs/real_pendulum/state_noise_goal1_still.jsonl).
TCP_RATE_SOURCE_FINITE_DIFFERENCE = "finite_difference"
TCP_RATE_SOURCE_MODEL = "model"
TCP_RATE_SOURCES = (TCP_RATE_SOURCE_FINITE_DIFFERENCE, TCP_RATE_SOURCE_MODEL)
DEFAULT_TCP_RATE_SOURCE = TCP_RATE_SOURCE_FINITE_DIFFERENCE
#: Largest accepted distance between the Jacobian's reference point and the
#: point ``tcp_pose`` describes. The real PolyScope TCP sits ~30 mm from the
#: flange; a larger value means the TCP setting or the FK model is wrong.
MAX_MODEL_POINT_OFFSET_M = 0.25


class ModelRateUnavailableError(ValueError):
    """``tcp_rate_source: model`` was selected for a loop that cannot supply a
    verified Jacobian. Raised before any connection is opened."""


def validated_tcp_rate_source(value) -> str:
    """Normalize a ``tcp_rate_source`` name; ``None`` means the default. Unknown names raise."""
    if value is None:
        return DEFAULT_TCP_RATE_SOURCE
    name = str(value).strip().lower()
    if name not in TCP_RATE_SOURCES:
        raise ValueError(f"tcp_rate_source must be one of {list(TCP_RATE_SOURCES)}; got {value!r}")
    return name


def rate_fields_from_section(section) -> dict:
    """``tcp_rate_source`` from a YAML ``controller.safety`` section (the same
    section ``guard_fields_from_section`` reads)."""
    section = section or {}
    return {"tcp_rate_source": validated_tcp_rate_source(section.get("tcp_rate_source"))}


def require_jacobian_for_model_rate(tcp_rate_source, *, jacobian_available: bool, entry_point: str, why: str = "") -> None:
    """Refuse ``tcp_rate_source: model`` on a loop that cannot supply J. Call before connecting."""
    if validated_tcp_rate_source(tcp_rate_source) == TCP_RATE_SOURCE_MODEL and not jacobian_available:
        detail = f" ({why})" if why else ""
        raise ModelRateUnavailableError(
            f"{entry_point} refused before connecting: controller.safety.tcp_rate_source is 'model' but this "
            f"loop cannot supply a verified Jacobian{detail}. Use tcp_rate_source: finite_difference."
        )


def _rotvec_to_matrix(rotvec) -> np.ndarray:
    return quat_to_rotmat(rotvec_to_quat_wxyz(np.asarray(rotvec, dtype=np.float64).reshape(3)))

# Bit 0 of RTDEReceiveInterface.getSafetyStatusBits() is IS_NORMAL_MODE, per
# Universal Robots' documented SafetyStatusBits convention. Confirmed against
# this project's actual runtime, not just documentation: a live URSim
# URControl instance was checked directly earlier in this project's history
# and getSafetyStatusBits is what's actually present (getSafetyStatus, the
# older enum-valued fallback in UR5eState population, is not) -- so the
# bitmask interpretation applies to whatever this codebase actually populates
# safety_status with in practice.
_SAFETY_STATUS_IS_NORMAL_MODE_BIT = 1  # bit 0


#: ur_rtde ``SafetyStatus`` enum value for NORMAL (``RTDEReceiveInterface::getSafetyStatus()``);
#: 2 = REDUCED, 3 = PROTECTIVE_STOP, 4 = RECOVERY, 5 = SAFEGUARD_STOP, ... all NOT normal.
_SAFETY_STATUS_ENUM_NORMAL = 1


def read_robot_safety_status(receive) -> int | None:
    """Read the robot safety status as a value ``is_robot_safety_normal`` interprets correctly.

    ``getSafetyStatusBits()`` is a bitmask (bit 0 = IS_NORMAL_MODE) and is returned as-is. The older
    ``getSafetyStatus()`` fallback returns an ENUM, not a bitmask: read as bits, PROTECTIVE_STOP (3)
    has bit 0 set and would look normal. It is therefore mapped to a mask value: 1 (normal bit set) only
    for enum NORMAL (1), otherwise 0 (anything not provably normal is not normal). ``None`` only when no
    getter exists ("cannot verify"); a getter that exists but raises -> ``RTDEStateError`` (fail closed)."""
    from .link import RTDEStateError  # lazy: link.py imports this module

    get_bits = getattr(receive, "getSafetyStatusBits", None)
    if get_bits is not None:
        try:
            return int(get_bits())
        except Exception as exc:
            # getter exists but failed: fail closed (None would read as "normal")
            raise RTDEStateError(f"getSafetyStatusBits() failed: {exc}") from exc
    get_enum = getattr(receive, "getSafetyStatus", None)
    if get_enum is not None:
        try:
            return 1 if int(get_enum()) == _SAFETY_STATUS_ENUM_NORMAL else 0
        except Exception as exc:
            raise RTDEStateError(f"getSafetyStatus() failed: {exc}") from exc
    return None


def is_robot_safety_normal(safety_status: int | None) -> bool:
    """True if the robot's own reported safety status is normal, or if the
    status isn't available at all (None means the getter isn't exposed on
    this robot/simulator -- treated as "can't verify," not "abnormal," so
    this doesn't make the lane unusable wherever that telemetry is absent).
    False only for a confirmed abnormal reading -- callers should trip an
    e-stop on False."""
    if safety_status is None:
        return True
    return bool(int(safety_status) & _SAFETY_STATUS_IS_NORMAL_MODE_BIT)


#: YAML key the live-torque refusal below names.
WORKSPACE_VOLUME_CONFIG_KEY = "controller.safety.workspace_volume"


class WorkspaceVolumeRequiredError(ValueError):
    """A live-torque entry point was asked to run with the ``workspace`` guard
    profile but no workspace volume, i.e. with nothing bounding space."""


def require_workspace_volume_for_live_torque(
    guard_profile: str | None,
    workspace_volume: WorkspaceVolume | None,
    *,
    entry_point: str,
    config_path=None,
    config_key: str = WORKSPACE_VOLUME_CONFIG_KEY,
    start_points=None,
    start_label: str = "the configured start pose",
) -> None:
    """Refuse a live run whose spatial bound is missing or does not bound anything.
    Host-side only: call it before any RTDE connection is opened (or, for a check that
    needs the measured pose, before any motion command).

    Under ``workspace`` the path-relative tube no longer trips, so the workspace volume is
    the only spatial bound. Refused when it is missing, unbounded in some direction
    (recession cone != {0}), empty once shrunk by ``margin_m``, or reaching farther than
    ``MAX_WORKSPACE_VOLUME_RADIUS_M`` from the base (see
    ``controller_core.workspace_volume.closed_volume_problems``). ``legacy_tube`` keeps the
    tube as the bound and is not refused for those.

    ``start_points``: the body/tool balls at the start pose (a ``WorkspacePointSet``). When
    given and a volume is configured (either profile), every ball must be inside the volume
    shrunk by ``margin_m`` -- a run that starts outside would trip on its first cycle, or
    worse, the volume does not describe this rig.
    """
    profile = validated_guard_profile(guard_profile)
    where = f" in {config_path}" if config_path is not None else ""
    if profile == GUARD_PROFILE_WORKSPACE:
        if workspace_volume is None:
            raise WorkspaceVolumeRequiredError(
                f"{entry_point} refused before connecting: guard_profile is 'workspace' (the drift/orientation "
                f"tube does not trip) and no workspace volume is configured. Set `{config_key}` "
                f"(planes in the robot base frame){where}, or select guard_profile: legacy_tube."
            )
        problems = closed_volume_problems(workspace_volume)
        if problems:
            raise WorkspaceVolumeRequiredError(
                f"{entry_point} refused before connecting: `{config_key}`{where} cannot be the only spatial "
                f"bound: {'; '.join(problems)}"
            )
    # An x_line_cylinder is centred on the tool point MEASURED at run start, so a configured/nominal
    # pose is trivially inside it and must not anchor it: its start check is the measured one.
    cylinder_unanchored = isinstance(workspace_volume, XLineCylinderVolume) and not workspace_volume.anchored
    if workspace_volume is not None and start_points is not None and not cylinder_unanchored:
        if isinstance(start_points, WorkspacePointSet):
            res = workspace_volume.check(start_points)
        else:
            pts, radii = start_points
            res = workspace_volume.check(pts, radii=radii)
        if not res.ok:
            raise WorkspaceVolumeRequiredError(
                f"{entry_point} refused: at {start_label} the robot body/tool points are not inside "
                f"`{config_key}`{where} with margin_m={workspace_volume.margin_m} m: {res.reason}"
            )


@dataclass
class SafetyDecision:
    """Accumulates zero or more violation reasons. ``ok`` flips to False the
    moment any reason is added."""

    ok: bool = True
    reason: str = ""
    reasons: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)
    #: Checks over their threshold that are reported but do not trip
    #: (tube checks under the ``workspace`` guard profile).
    advisories: list[str] = field(default_factory=list)
    advisory_reason: str = ""

    def add(self, reason: str) -> None:
        self.reasons.append(reason)
        self.ok = False
        self.reason = "; ".join(self.reasons)

    def advise(self, reason: str) -> None:
        self.advisories.append(reason)
        self.advisory_reason = "; ".join(self.advisories)


@dataclass
class UR5eSafetyLimits:
    """Absolute ceilings for the real-UR5e hardware lane. Every value here is
    carried over unchanged from the previous lane's
    ``hardware/safety_limits.py::UR5eSafetyLimits`` (see AGENTS.md/plan for
    the line-by-line provenance) -- nothing loosened."""

    q_lower: np.ndarray = field(default_factory=lambda: UR5_QLIM_LOWER_RAD.copy())
    q_upper: np.ndarray = field(default_factory=lambda: UR5_QLIM_UPPER_RAD.copy())
    qd_max_radps: np.ndarray = field(default_factory=lambda: UR5_MANUFACTURER_QD_MAX_RAD_S.copy())
    qdd_max_radps2: np.ndarray = field(default_factory=lambda: np.full(6, 5.0, dtype=np.float64))
    tcp_speed_max_mps: float = 0.25
    tcp_jump_max_m: float = 0.05
    state_stale_max_s: float = 0.1
    max_deadline_ms: float = 3.0
    # Period-relative cap layered on top of max_deadline_ms (2026-07-29, see
    # docs/status/deadline_monitor_period_relative_fix_2026-07-29.md). The flat
    # 3.0 ms max_deadline_ms default is fine for the three 125 Hz loops (8 ms
    # period -- 3.0 ms is a real fraction of it) but tolerates up to ~250% of
    # a 500 Hz/2 ms loop's own period before DeadlineMonitor even starts
    # counting an overrun (test_deadline_monitor_ignores_clean_cycles asserts
    # this is intentional at 3.0 ms in isolation) -- too loose for that loop's
    # own budget, and a real ~2 ms overrun on real hardware slipped under it
    # undetected. Only hardware/direct_torque_transport.py's 500 Hz loop
    # currently applies this via min(max_deadline_ms, max_deadline_fraction_of_period
    # * dt_s * 1000.0); the other three loops are unaffected.
    max_deadline_fraction_of_period: float = 0.5
    # Start-up wait for a live robot clock (hardware/startup.py). Both values are ASSUMED
    # (recorded in the values ledger). StaleStateMonitor is unchanged; this only delays the loop start.
    startup_clock_advances: int = 3
    startup_clock_timeout_s: float = 0.5

    def validate(self) -> None:
        for name in ("q_lower", "q_upper", "qd_max_radps", "qdd_max_radps2"):
            value = np.asarray(getattr(self, name), dtype=np.float64).reshape(-1)
            if value.shape[0] != 6:
                raise ValueError(f"{name} must have exactly 6 elements")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} contains NaN/Inf")
        for name in (
            "tcp_speed_max_mps",
            "tcp_jump_max_m",
            "state_stale_max_s",
            "max_deadline_ms",
            "max_deadline_fraction_of_period",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        validate_startup_clock(self.startup_clock_advances, self.startup_clock_timeout_s)

    @classmethod
    def startup_clock_from_section(cls, section, base: "UR5eSafetyLimits | None" = None) -> "UR5eSafetyLimits":
        """Limits with the start-up clock fields read from a YAML ``controller.safety`` section."""
        limits = base or cls()
        section = section or {}
        advances, timeout_s = validate_startup_clock(
            section.get("startup_clock_advances", limits.startup_clock_advances),
            section.get("startup_clock_timeout_s", limits.startup_clock_timeout_s),
        )
        return replace(limits, startup_clock_advances=advances, startup_clock_timeout_s=timeout_s)


STARTUP_CLOCK_MAX_ADVANCES = 100  # ASSUMED sanity bound
STARTUP_CLOCK_MAX_TIMEOUT_S = 5.0  # ASSUMED sanity bound


def validate_startup_clock(advances, timeout_s) -> "tuple[int, float]":
    """Validate and normalize ``(startup_clock_advances, startup_clock_timeout_s)``.

    ``advances``: an int (not bool/str/float/None), 1..100. ``timeout_s``: an int or float (not
    bool/str/None), finite, > 0 and <= 5.0. Every bad value raises ``ValueError``."""
    import numbers

    if (
        advances is None
        or isinstance(advances, (bool, np.bool_))
        or not isinstance(advances, numbers.Integral)
    ):
        raise ValueError(f"startup_clock_advances must be an integer; got {advances!r}")
    advances = int(advances)
    if not 1 <= advances <= STARTUP_CLOCK_MAX_ADVANCES:
        raise ValueError(
            f"startup_clock_advances must be in [1, {STARTUP_CLOCK_MAX_ADVANCES}]; got {advances!r}"
        )
    if (
        timeout_s is None
        or isinstance(timeout_s, (bool, np.bool_))
        or not isinstance(timeout_s, numbers.Real)
    ):
        raise ValueError(f"startup_clock_timeout_s must be a number; got {timeout_s!r}")
    timeout_s = float(timeout_s)
    if not np.isfinite(timeout_s) or not 0.0 < timeout_s <= STARTUP_CLOCK_MAX_TIMEOUT_S:
        raise ValueError(
            f"startup_clock_timeout_s must be finite and in (0, {STARTUP_CLOCK_MAX_TIMEOUT_S:g}]; got {timeout_s!r}"
        )
    return advances, timeout_s


def check_joint_state(q, qd, limits: UR5eSafetyLimits) -> SafetyDecision:
    """One-shot check of a raw (q, qd) pair against absolute joint limits."""
    decision = SafetyDecision()
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    qd = np.asarray(qd, dtype=np.float64).reshape(-1)
    if q.shape[0] != 6 or qd.shape[0] != 6:
        decision.add(f"q/qd must have 6 elements each; got q={q.shape}, qd={qd.shape}")
        return decision
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(qd)):
        decision.add("NaN/Inf in joint state")
        return decision
    if np.any(q < limits.q_lower) or np.any(q > limits.q_upper):
        decision.add("joint position outside q_lower/q_upper")
    if np.any(np.abs(qd) > limits.qd_max_radps):
        decision.add("joint velocity exceeds manufacturer qd_max_radps")
    return decision


def check_tcp_pose(tcp_pose) -> SafetyDecision:
    """One-shot check that a raw 6-vector TCP pose is finite and well-shaped."""
    decision = SafetyDecision()
    pose = np.asarray(tcp_pose, dtype=np.float64).reshape(-1)
    if pose.shape[0] != 6:
        decision.add(f"tcp_pose must have 6 elements; got {pose.shape}")
        return decision
    if not np.all(np.isfinite(pose)):
        decision.add("NaN/Inf in TCP pose")
    return decision


class ConnectionHealth:
    """Tracks consecutive read failures and state staleness.

    Every ``read_state()`` failure must be reported here via
    ``record_failure()``, which returns True the instant the failure streak
    reaches ``max_consecutive_failures`` -- that return value is the signal
    for the caller to stop, call ``safe_stop()``, and trip the e-stop latch.
    There is no automatic recovery here: a caller must call
    ``record_success()`` again (a fresh successful read) to clear the streak.
    """

    def __init__(self, *, max_consecutive_failures: int = 3, max_state_age_s: float = 0.1) -> None:
        if max_consecutive_failures < 1:
            raise ValueError("max_consecutive_failures must be >= 1")
        if max_state_age_s <= 0.0:
            raise ValueError("max_state_age_s must be positive")
        self.max_consecutive_failures = int(max_consecutive_failures)
        self.max_state_age_s = float(max_state_age_s)
        self._consecutive_failures = 0
        self._last_success_ns: int | None = None

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    def record_success(self, host_stamp_ns: int) -> None:
        self._consecutive_failures = 0
        self._last_success_ns = int(host_stamp_ns)

    def record_failure(self) -> bool:
        """Increments the failure streak. Returns True once it has reached
        ``max_consecutive_failures`` -- the caller must treat that as fatal."""
        self._consecutive_failures += 1
        return self._consecutive_failures >= self.max_consecutive_failures

    def is_alive(self, now_ns: int | None = None) -> bool:
        """False if we've never had a successful read, if the failure streak
        has already tripped, or if the last successful read is older than
        ``max_state_age_s``."""
        if self._last_success_ns is None:
            return False
        if self._consecutive_failures >= self.max_consecutive_failures:
            return False
        now_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        age_s = (now_ns - self._last_success_ns) / 1e9
        return age_s <= self.max_state_age_s


class DeadlineMonitor:
    """Aborts a control loop that can't hold its real-time period.

    Each cycle reports how far it overran its control-period budget
    (nanoseconds *beyond* the period -- 0 if it finished on time; for a loop
    that schedules against an absolute deadline this is the start-lateness, for
    a relative-sleep loop it is ``work - period``). This enforces
    ``UR5eSafetyLimits.max_deadline_ms`` (3.0 ms), which was previously
    validated-but-never-checked: an overrun just ran late instead of aborting.

    A single transient overrun (an OS scheduling hiccup, a GC pause) on an
    otherwise-healthy loop must NOT abort a physical robot mid-motion -- a
    spurious e-stop is itself a hazard -- so a lone spike is tolerated. There
    are two independent trip conditions:

    * ``max_consecutive_overruns`` cycles *in a row* each overran the deadline
      by more than ``max_deadline_ms``. Consecutive (not cumulative) because a
      loop that overruns once, recovers, and then runs thousands of clean
      cycles is healthy; it is *sustained* lateness that means the control law
      is now acting on stale state and commanding torques timed to a clock it
      cannot meet. N defaults to 3, matching this module's existing
      ``ConnectionHealth.max_consecutive_failures`` convention for "how many
      bad cycles before fatal."
    * a *single* cycle overran by more than ``hard_overrun_multiple`` x
      ``max_deadline_ms``. A lateness that large in one cycle is not jitter but
      a stall -- the loop blocked for many control periods at once and the
      robot ran with no fresh command that whole window. Waiting for two more
      equally-bad cycles just prolongs an already-unsafe open-loop interval, so
      this trips immediately. 5x (15 ms at the 3 ms default) sits well above
      any plausible single-cycle scheduling jitter yet is a small fraction of a
      human-noticeable delay.

    ``record()`` returns an abort-reason string the first time either
    condition trips, else ``None``. The caller must treat a non-None return as
    fatal (safe_stop + trip the e-stop latch), exactly like a monitor
    ``SafetyDecision`` that isn't ``ok``.
    """

    def __init__(
        self,
        max_deadline_ms: float,
        *,
        max_consecutive_overruns: int = 3,
        hard_overrun_multiple: float = 5.0,
    ) -> None:
        max_deadline_ms = float(max_deadline_ms)
        if not np.isfinite(max_deadline_ms) or max_deadline_ms <= 0.0:
            raise ValueError("max_deadline_ms must be positive and finite")
        if max_consecutive_overruns < 1:
            raise ValueError("max_consecutive_overruns must be >= 1")
        if not np.isfinite(hard_overrun_multiple) or hard_overrun_multiple < 1.0:
            raise ValueError("hard_overrun_multiple must be >= 1.0")
        self.max_deadline_ms = max_deadline_ms
        self.max_consecutive_overruns = int(max_consecutive_overruns)
        self.hard_overrun_multiple = float(hard_overrun_multiple)
        self._max_deadline_ns = int(round(max_deadline_ms * 1e6))
        self._hard_overrun_ns = int(round(max_deadline_ms * hard_overrun_multiple * 1e6))
        self._consecutive_overruns = 0

    @property
    def consecutive_overruns(self) -> int:
        return self._consecutive_overruns

    def record(self, overrun_ns: int) -> str | None:
        overrun_ns = max(0, int(overrun_ns))
        overrun_ms = overrun_ns / 1e6
        # A single catastrophic overrun trips at once -- see class docstring.
        if overrun_ns >= self._hard_overrun_ns:
            self._consecutive_overruns += 1
            return (
                f"deadline_overrun: single cycle late by {overrun_ms:.2f} ms > "
                f"{self.hard_overrun_multiple:g}x max_deadline_ms "
                f"({self.max_deadline_ms:g} ms)"
            )
        if overrun_ns > self._max_deadline_ns:
            self._consecutive_overruns += 1
            if self._consecutive_overruns >= self.max_consecutive_overruns:
                return (
                    f"deadline_overrun: {self._consecutive_overruns} consecutive cycles "
                    f"late by > max_deadline_ms ({self.max_deadline_ms:g} ms); "
                    f"latest {overrun_ms:.2f} ms"
                )
        else:
            self._consecutive_overruns = 0
        return None


class StaleStateMonitor:
    """Detects a frozen-but-non-erroring RTDE stream during motion.

    ``ur_rtde``'s receive interface can return the *last buffered* value
    without raising when the underlying stream stalls, so ``read_state()``'s
    "never returns stale data" guarantee only covers the raise-on-exception
    case -- not a stream that keeps handing back the same frozen sample. This
    monitor compares the robot's own clock (``getTimestamp()`` ->
    ``UR5eState.robot_timestamp_s``) across cycles: if it stops advancing for
    more than ``max_frozen_cycles`` consecutive reads *while the host clock
    keeps advancing*, the stream has stalled and the loop must abort.

    Why not trip on a single repeated timestamp: when the control/monitor loop
    polls faster than the robot's RTDE publish rate, two consecutive reads can
    legitimately return the same robot timestamp (we read between robot
    updates). ``max_frozen_cycles`` defaults to 5 -- large enough that ordinary
    poll-faster-than-publish duplicates never trip it, small enough that a
    genuine stall is caught within a bounded window (~10 ms at 500 Hz, ~40 ms
    at 125 Hz). At the 125 Hz position/monitor loops the robot clock advances
    ~4x per read, so a duplicate never occurs normally and 5-in-a-row is
    unambiguously a stall.

    ``robot_timestamp_s=None`` (``getTimestamp`` not exposed on this
    robot/simulator) is treated as "can't verify," never as stale -- consistent
    with ``is_robot_safety_normal(None)``. ``record()`` returns an abort-reason
    string the first time it trips, else ``None``.
    """

    def __init__(self, *, max_frozen_cycles: int = 5) -> None:
        if max_frozen_cycles < 1:
            raise ValueError("max_frozen_cycles must be >= 1")
        self.max_frozen_cycles = int(max_frozen_cycles)
        self._prev_robot_ts: float | None = None
        self._prev_host_ns: int | None = None
        self._frozen_count = 0

    @property
    def frozen_count(self) -> int:
        return self._frozen_count

    def record(self, robot_timestamp_s: float | None, host_stamp_ns: int) -> str | None:
        host_ns = int(host_stamp_ns)
        if robot_timestamp_s is None:
            # Can't verify -- drop any prior baseline so a stream that starts
            # exposing a clock later begins counting cleanly from that point.
            self._prev_robot_ts = None
            self._prev_host_ns = host_ns
            self._frozen_count = 0
            return None
        ts = float(robot_timestamp_s)
        if self._prev_robot_ts is not None and self._prev_host_ns is not None:
            host_advanced = host_ns > self._prev_host_ns
            robot_advanced = ts > self._prev_robot_ts + 1e-9
            if host_advanced and not robot_advanced:
                self._frozen_count += 1
                if self._frozen_count >= self.max_frozen_cycles:
                    return (
                        f"stale_state: robot timestamp frozen at {ts:.6f} s for "
                        f"{self._frozen_count} consecutive cycles while host clock "
                        f"advanced -- RTDE stream stalled"
                    )
            else:
                self._frozen_count = 0
        self._prev_robot_ts = ts
        self._prev_host_ns = host_ns
        return None


class EStopTripped(RuntimeError):
    """Raised by ``EStopLatch.raise_if_tripped()`` once the latch has tripped."""


class EStopLatch:
    """A one-way safety latch.

    Once ``trip()`` is called, ``tripped`` stays True for the lifetime of
    this object -- there is deliberately no ``reset()``/``clear()`` method
    anywhere in this class. The only way to run again after a trip is to
    build a fresh ``UR5eLink`` (a new process, in practice), matching
    AGENTS.md's "the e-stop latch has no un-latch path by design" rule for
    real, not just in a docstring.
    """

    def __init__(self) -> None:
        self._tripped = False
        self._reason = ""

    @property
    def tripped(self) -> bool:
        return self._tripped

    @property
    def reason(self) -> str:
        return self._reason

    def trip(self, reason: str) -> None:
        self._tripped = True
        self._reason = str(reason)

    def raise_if_tripped(self) -> None:
        if self._tripped:
            raise EStopTripped(self._reason)


@dataclass
class CartesianMoveLimits:
    """Limits for one bounded Cartesian move.

    ``max_off_axis_drift_m``/``max_orientation_error_rad``/
    ``max_axis_error_growth_steps`` are the same category of check as the
    simulation's ``controller_core.safety.ImpedanceSafetyConfig`` (whose
    defaults are 0.03 m / 0.25 rad / 100 steps) -- the drift and growth
    limits here are tightened (0.02 m) rather than reused verbatim, since
    this is the first-ever Cartesian move attempted on real hardware in this
    repo and there's no track record to trust yet. ``max_tcp_speed_mps``,
    ``max_tcp_accel_mps2``, and ``max_waypoint_jump_m`` are new -- no prior
    Cartesian-motion value existed on the hardware side to carry over.

    ``max_tcp_accel_mps2`` raised 0.2 -> 0.5 (2026-07-24) after testing a
    0.15m/1.3s min-jerk move (peak accel ~0.5 m/s^2, the duration needed to
    reach this ceiling at that distance) through the tuned OSC config in
    MuJoCo: clean pass, max orientation error 0.166 rad (34% margin under the
    0.25 rad guard), max |qd| 0.467 rad/s (well under the 1.5 rad/s operative
    cap). NOTE: raising this alone does not unlock faster real moves --
    max_tcp_speed_mps is a separate, still-unchanged guard, and a 1.3s/0.15m
    move's peak velocity (~0.22 m/s) would trip it first. Left unchanged
    pending a deliberate decision on speed, not accel.
    """

    max_off_axis_drift_m: float = 0.02
    max_orientation_error_rad: float = 0.25
    max_tcp_speed_mps: float = 0.05
    max_tcp_accel_mps2: float = 0.5
    max_waypoint_jump_m: float = 0.002
    max_axis_error_growth_steps: int = 100
    # Tighter operative trip point than UR5eSafetyLimits.qd_max_radps
    # (the manufacturer ceiling) -- matches the sim's
    # ImpedanceSafetyConfig.max_joint_velocity_radps default (1.5).
    qd_max_radps: float = 1.5
    # Noise-robust acceleration estimation (added 2026-07-28, real-hardware
    # finding: tools/analyze_state_noise_capture.py measured the accel
    # estimate's own noise floor from a 10s stationary real-RTDE capture --
    # MEDIAN 1.74 m/s^2 at rest, already ~3.5x the 0.5 default -- because
    # accel = |delta speed|/dt is a double finite-difference of raw position,
    # which amplifies real sensor noise by ~1/dt^2. Defaults below (1, 1.0)
    # reproduce the exact old single-cycle, unfiltered behavior -- opt-in
    # only. See CartesianMoveMonitor for the mechanism.
    #   accel_gap_cycles: use position from N cycles back (not 1) to form
    #     each speed sample fed into the acceleration estimate. Real position
    #     noise doesn't grow with N (still ~sqrt(2)*sigma between any two
    #     independent samples), but the time gap in the denominator grows by
    #     N, so speed noise shrinks by ~1/N and the accel estimate (a
    #     difference of two such speed samples) shrinks by ~1/N^2.
    #   speed_lowpass_alpha: EMA smoothing applied to that gap-windowed speed
    #     before differencing for accel (1.0 = no filtering).
    accel_gap_cycles: int = 1
    speed_lowpass_alpha: float = 1.0

    # Noise-robust TCP SPEED-LIMIT estimation (added 2026-08-01, real-hardware
    # finding). Unlike the accel estimate above, the speed-limit check was
    # deliberately kept as a raw, single-cycle, unfiltered
    # step_m/real_dt_s -- see the comment at its use site in check() -- on the
    # grounds that single-differenced position noise is far smaller than the
    # double-differenced accel noise. That's still true at rest (measured
    # tonight from real traces: stationary/near-static p100 <= ~0.030 m/s,
    # consistent with the original documented 0.036 m/s capture). But a real
    # trip tonight (direct_torque_20260801_193232, split_base_wrist_task
    # config, accel_duration_scurve, target_accel=0.02) was root-caused by
    # pulling the raw per-cycle speed trend for the 140ms before the trip:
    # the underlying smoothed trend climbed genuinely and monotonically
    # (~0.020 -> ~0.051 m/s, tracking a real, separately-confirmed
    # orientation-error growth), while raw single-cycle noise on top of that
    # trend (residual std ~0.007-0.009 m/s during real motion, vs ~0.006 at
    # rest -- meaningfully noisier moving than stationary, unlike the
    # documented rest-only capture the original no-smoothing decision was
    # based on) meant the *exact* 3 consecutive cycles that tripped
    # speed_max_consecutive_violations were partly noise-timing-dependent
    # rather than a clean threshold crossing. The real average had genuinely
    # already crossed 0.05 m/s -- smoothing does not prevent this class of
    # trip -- but it removes noise-driven jitter in exactly *when* it trips,
    # the same rationale already applied to the accel estimate. Separate
    # field names from accel_gap_cycles/speed_lowpass_alpha above (not
    # reused) because those are documented as feeding ONLY the accel
    # estimate, not the speed-limit decision -- conflating the two would
    # silently change what an existing --noise-robust-guards run does.
    # Defaults (1, 1.0) reproduce the exact old raw single-cycle behavior --
    # opt-in only, not folded into NOISE_ROBUST_GUARD_OVERRIDES below (that
    # preset is already validated on real hardware as-is; extending it is a
    # separate, deliberate decision, not bundled silently here).
    speed_limit_gap_cycles: int = 1
    speed_limit_lowpass_alpha: float = 1.0

    # DeadlineMonitor-style graduated tolerance (2026-07-30). Real-hardware
    # evidence (docs/status/safety_envelope_backtest_2026-07-30.md,
    # experiments/safety-envelope-study branch): of 21 real guard trips
    # across this project's history, 15 (71%) were single-cycle TCP
    # speed/accel noise spikes on an otherwise-clean, bounded-qd move -- not
    # real divergence -- while the genuinely real divergences found were
    # multi-cycle, escalating trends (qd roughly doubling cycle over cycle).
    # A falsifiable backtest of two different smooth/state-conditioned
    # envelope redesigns against this same real data both failed for real
    # structural reasons (one missed a genuine catch despite a better
    # aggregate score; the other nuisance-tripped at this project's own
    # validated wrist_2=0 transport pose) -- see that doc. What DID hold up
    # in the same investigation is this project's own DeadlineMonitor,
    # which already solves the identical shape of problem (a real, isolated
    # transient overrun must not abort a physical robot mid-motion) with
    # two independent, rigid trip conditions instead of a smooth/continuous
    # bound: N consecutive over-threshold cycles trips (tolerates one noise
    # spike, still catches a sustained real trend fast since real
    # divergences escalate quickly), and a single cycle over
    # `hard_multiple` x the base threshold trips immediately regardless
    # (catches a genuine one-shot catastrophic event without ever waiting
    # for N more, and is proven by this repo's own real trip data --
    # direct_torque_20260728_162206's single-cycle deadline spike -- to
    # catch what a purely graduated/consecutive-only rule would miss by
    # design). Applying that exact pattern to the TCP speed/accel checks
    # instead of a lookalike-but-untested "funnel" is not a compromise --
    # it is a validated pattern already proven correct in this codebase.
    #
    # Defaults (1, 5.0) are a no-op: max_consecutive_violations=1 means
    # every check() call passes straight through the hard-multiple branch's
    # exact old message/behavior, reproducing today's single-cycle instant
    # trip exactly. Opt-in only, same convention as accel_gap_cycles/
    # speed_lowpass_alpha above -- enabling this for a real run is a
    # deliberate, separate decision, not a silent default change.
    accel_max_consecutive_violations: int = 1
    accel_hard_multiple: float = 5.0
    speed_max_consecutive_violations: int = 1
    speed_hard_multiple: float = 5.0

    # Severity-scaled ("variable") consecutive-violation tolerance (added
    # 2026-08-02). The graduated-tolerance mechanism above applies ONE flat
    # cycle count to any violation between 1x the base threshold and
    # hard_multiple -- a reading just barely over threshold and one nearly
    # at the hard ceiling get the same tolerance. This adds real gradation:
    # more cycles tolerated near 1x (closer to a plausible noisy-but-real
    # signal), fewer as the reading approaches hard_multiple (closer to a
    # genuine severe event, where waiting longer is the wrong tradeoff --
    # real oscillations amplify with more cycles, they don't self-correct).
    # Three tiers by ratio = observed_value / base_threshold:
    #   ratio < tier1_multiple            -> tier1_cycles (most tolerant)
    #   tier1_multiple <= ratio < tier2   -> tier2_cycles
    #   tier2_multiple <= ratio < hard    -> tier3_cycles (least tolerant)
    #   ratio >= hard_multiple            -> UNCHANGED instant trip (this
    #     function/these fields never touch that path -- validated against
    #     a real catastrophic single-cycle event, direct_torque_20260728_162206,
    #     per accel_hard_multiple's own docstring above; loosening it is not
    #     what this mechanism is for).
    # Disabled (default) reproduces the flat accel_max_consecutive_violations/
    # speed_max_consecutive_violations behavior exactly -- opt-in only, same
    # convention as every other guard-tuning field in this class.
    accel_variable_tolerance: bool = False
    accel_tier1_multiple: float = 2.0
    accel_tier1_cycles: int = 10
    accel_tier2_multiple: float = 3.5
    accel_tier2_cycles: int = 5
    accel_tier3_cycles: int = 2
    speed_variable_tolerance: bool = False
    speed_tier1_multiple: float = 2.0
    speed_tier1_cycles: int = 10
    speed_tier2_multiple: float = 3.5
    speed_tier2_cycles: int = 5
    speed_tier3_cycles: int = 2

    #: ``workspace`` (default): max_off_axis_drift_m, max_orientation_error_rad,
    #: max_waypoint_jump_m and max_axis_error_growth_steps are reported as
    #: advisories and never trip. ``legacy_tube``: they trip.
    guard_profile: str = DEFAULT_GUARD_PROFILE
    #: Absolute keep-in volume in the robot base frame; ``None`` = check off.
    workspace_volume: WorkspaceVolume | None = None

    #: How the TCP speed/accel guards get their rates (added 2026-12-03).
    #: ``finite_difference`` (default): differences of RTDE TCP position, all
    #: fields above apply exactly as before. ``model``: v = J[:3] qd + w x r
    #: from a Jacobian the caller passes to ``check()``, evaluated at the same
    #: point ``tcp_pose`` describes (r = J reference point -> that point, fixed
    #: in the tool frame at ``set_start``). Under ``model``:
    #:   speed = ||v||, EMA'd by speed_limit_lowpass_alpha (speed_limit_gap_cycles unused);
    #:   accel = ||v_f(t) - v_f(t - accel_gap_cycles)|| / elapsed, with v_f the
    #:     velocity VECTOR EMA'd by speed_lowpass_alpha;
    #:   the consecutive-violation / hard-multiple / tier logic is unchanged.
    #: A cycle with no usable Jacobian trips.
    tcp_rate_source: str = DEFAULT_TCP_RATE_SOURCE

    #: Model/measured consistency (``tcp_rate_source == "model"`` only; added 2026-12-03, review
    #: SR1 M2). Over the last ``model_consistency_window_cycles`` cycles, the measured TCP
    #: displacement must agree with the integral of the model velocity sum(v_model * dt) to within
    #: ``max_model_measured_mismatch_m``; otherwise the model the speed/accel guards rely on does
    #: not describe the motion (e.g. qd reads zero while the TCP moves) and the monitor trips.
    #: ASSUMED 3 mm / 20 cycles: max over every real capture (still, xport_tq_p05,
    #: xport_tunedv1_p05, xport_vel_p02(_nr)) is 0.29 mm at 20 cycles (10x margin); at 500 Hz this
    #: trips on unmodelled TCP motion above ~0.075 m/s.
    model_consistency_window_cycles: int = 20
    max_model_measured_mismatch_m: float = 0.003

    #: Joint-velocity oscillation guard (added 2026-12-03, review SR1 M1). Per joint: high-pass
    #: = the middle sample of the last ``qd_hf_avg_cycles`` qd minus their mean (centered, so a
    #: smooth fast motion does not read as oscillation; costs a delay of half that window), then
    #: RMS over the last ``qd_hf_window_cycles`` high-pass values; trips when the max over joints
    #: exceeds ``max_qd_hf_rms_radps``. ``None`` = off (default). Cycle counts are at the loop
    #: rate (500 Hz: 13 cycles = 26 ms = the hf_osc_rms metric of
    #: tools/diagnostics/goal1_osc_gain_search.py, delayed 12 ms to make it causal). At 125 Hz
    #: use about 3 / 12 cycles for the same time scales.
    max_qd_hf_rms_radps: float | None = None
    qd_hf_avg_cycles: int = 13
    qd_hf_window_cycles: int = 50

    def __post_init__(self) -> None:
        self.guard_profile = validated_guard_profile(self.guard_profile)
        self.workspace_volume = workspace_volume_from_section(self.workspace_volume)
        self.tcp_rate_source = validated_tcp_rate_source(self.tcp_rate_source)

    def validate(self) -> None:
        self.guard_profile = validated_guard_profile(self.guard_profile)
        self.workspace_volume = workspace_volume_from_section(self.workspace_volume)
        self.tcp_rate_source = validated_tcp_rate_source(self.tcp_rate_source)
        for name in (
            "max_off_axis_drift_m",
            "max_orientation_error_rad",
            "max_tcp_speed_mps",
            "max_tcp_accel_mps2",
            "max_waypoint_jump_m",
            "qd_max_radps",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        if self.max_axis_error_growth_steps < 1:
            raise ValueError("max_axis_error_growth_steps must be >= 1")
        if int(self.accel_gap_cycles) < 1:
            raise ValueError("accel_gap_cycles must be >= 1")
        if not (0.0 < float(self.speed_lowpass_alpha) <= 1.0):
            raise ValueError("speed_lowpass_alpha must be in (0.0, 1.0]")
        if int(self.speed_limit_gap_cycles) < 1:
            raise ValueError("speed_limit_gap_cycles must be >= 1")
        if not (0.0 < float(self.speed_limit_lowpass_alpha) <= 1.0):
            raise ValueError("speed_limit_lowpass_alpha must be in (0.0, 1.0]")
        if int(self.accel_max_consecutive_violations) < 1:
            raise ValueError("accel_max_consecutive_violations must be >= 1")
        if not np.isfinite(self.accel_hard_multiple) or self.accel_hard_multiple < 1.0:
            raise ValueError("accel_hard_multiple must be >= 1.0")
        if int(self.speed_max_consecutive_violations) < 1:
            raise ValueError("speed_max_consecutive_violations must be >= 1")
        if not np.isfinite(self.speed_hard_multiple) or self.speed_hard_multiple < 1.0:
            raise ValueError("speed_hard_multiple must be >= 1.0")
        for prefix, hard_multiple in (("accel", self.accel_hard_multiple), ("speed", self.speed_hard_multiple)):
            tier1_mult = float(getattr(self, f"{prefix}_tier1_multiple"))
            tier2_mult = float(getattr(self, f"{prefix}_tier2_multiple"))
            tier1_cycles = int(getattr(self, f"{prefix}_tier1_cycles"))
            tier2_cycles = int(getattr(self, f"{prefix}_tier2_cycles"))
            tier3_cycles = int(getattr(self, f"{prefix}_tier3_cycles"))
            if not (1.0 < tier1_mult < tier2_mult < hard_multiple):
                raise ValueError(
                    f"{prefix}_tier1_multiple < {prefix}_tier2_multiple < {prefix}_hard_multiple "
                    f"must hold, all > 1.0 (got {tier1_mult}, {tier2_mult}, {hard_multiple})"
                )
            if tier1_cycles < 1 or tier2_cycles < 1 or tier3_cycles < 1:
                raise ValueError(f"{prefix}_tier{{1,2,3}}_cycles must all be >= 1")
        if int(self.model_consistency_window_cycles) < 1:
            raise ValueError("model_consistency_window_cycles must be >= 1")
        mm = float(self.max_model_measured_mismatch_m)
        if not np.isfinite(mm) or mm <= 0.0:
            raise ValueError("max_model_measured_mismatch_m must be positive and finite")
        if self.max_qd_hf_rms_radps is not None:
            hf = float(self.max_qd_hf_rms_radps)
            if not np.isfinite(hf) or hf <= 0.0:
                raise ValueError("max_qd_hf_rms_radps must be positive and finite (or None = off)")
        if int(self.qd_hf_avg_cycles) < 3 or int(self.qd_hf_avg_cycles) % 2 == 0 or int(self.qd_hf_window_cycles) < 1:
            raise ValueError("qd_hf_avg_cycles must be odd and >= 3 (centered), qd_hf_window_cycles >= 1")

    @classmethod
    def from_impedance_safety_config(cls, safety_cfg) -> "CartesianMoveLimits":
        """Layer Cartesian speed/accel/waypoint-jump guards on top of an
        already-active ``ImpedanceSafetyConfig`` (duck-typed on its
        ``max_joint_velocity_radps``/``max_abs_y_drift_m``/``max_abs_z_drift_m``/
        ``max_orientation_error_rad`` attributes).

        The qd/drift/orientation trip points are reused from ``safety_cfg`` so
        this doesn't introduce a second, different trip point for a check that
        already exists; the genuinely new speed/accel/waypoint-jump ceilings come
        from this class's own defaults. Byte-identical to the construction that
        was duplicated in ``direct_torque_transport`` and ``urscript_transport``.
        """
        return cls(
            qd_max_radps=safety_cfg.max_joint_velocity_radps,
            max_off_axis_drift_m=min(safety_cfg.max_abs_y_drift_m, safety_cfg.max_abs_z_drift_m),
            max_orientation_error_rad=safety_cfg.max_orientation_error_rad,
            guard_profile=getattr(safety_cfg, "guard_profile", DEFAULT_GUARD_PROFILE),
            workspace_volume=getattr(safety_cfg, "workspace_volume", None),
        )

    @classmethod
    def for_robot(cls, robot_ip: str, *, base: "CartesianMoveLimits | None" = None, **overrides) -> "CartesianMoveLimits":
        """Build limits for a target host; relax TCP kinematic guards on URSim."""
        limits = replace(base or cls(), **overrides) if overrides else (base or cls())
        if is_likely_ursim(robot_ip):
            limits = replace(
                limits,
                max_tcp_accel_mps2=max(float(limits.max_tcp_accel_mps2), 10.0),
                max_waypoint_jump_m=max(float(limits.max_waypoint_jump_m), 0.02),
                max_tcp_speed_mps=max(float(limits.max_tcp_speed_mps), 0.5),
            )
        limits.validate()
        return limits


# Validated 6-parameter combination that closes the real-hardware
# noise-driven-spurious-trip gap the graduated tolerance above does NOT close
# on its own (2026-07-30 backtest: docs/status/safety_envelope_backtest_2026-07-30.md
# section 9, experiments/safety-envelope-study branch). Using real measured
# RTDE noise magnitudes, the graduated-tolerance fields alone
# (accel_max_consecutive_violations=3/accel_hard_multiple=5.0, same for speed)
# still spuriously tripped 30/30 seeds on a profile constructed to be
# genuinely physically clean; only combining them with the older, separately
# existing accel_gap_cycles/speed_lowpass_alpha filtering (a 2026-07-28 fix,
# unrelated to the graduated-tolerance work) closed the gap: 0/30 spurious
# trips, while still correctly catching the real genuine-catch case (the
# documented -0.20m/1.0s min-jerk move, theoretical peak accel 1.1547 m/s^2)
# 30/30. Exposed via --noise-robust-guards in tools/ur5e_move.py and
# tools/ur5e_direct_torque_x_transport.py: apply this preset first, then let
# any explicit individual override flag win for that specific field.
NOISE_ROBUST_GUARD_OVERRIDES: dict[str, float | int] = {
    "accel_max_consecutive_violations": 3,
    "accel_hard_multiple": 5.0,
    "speed_max_consecutive_violations": 3,
    "speed_hard_multiple": 5.0,
    "accel_gap_cycles": 5,
    "speed_lowpass_alpha": 0.2,
}


def is_likely_ursim(robot_ip: str) -> bool:
    """True for loopback targets (Docker URSim on the same machine)."""
    ip = str(robot_ip).strip().lower()
    if ip in ("127.0.0.1", "localhost", "::1"):
        return True
    if ip.startswith("127."):
        return True
    return False


def _variable_tolerance_cycles(
    ratio: float,
    *,
    enabled: bool,
    base_cycles: int,
    tier1_multiple: float,
    tier1_cycles: int,
    tier2_multiple: float,
    tier2_cycles: int,
    tier3_cycles: int,
) -> int:
    """Severity-scaled consecutive-violation tolerance for the graduated
    accel/speed checks. ``ratio`` is the observed value divided by the base
    threshold (> 1.0 means a violation; the caller has already excluded the
    hard-multiple instant-trip case before calling this). Disabled
    (``enabled=False``) returns ``base_cycles`` unchanged -- reproduces
    today's flat tolerance exactly. See CartesianMoveLimits'
    accel_variable_tolerance docstring for the full rationale."""
    if not enabled:
        return base_cycles
    if ratio < tier1_multiple:
        return tier1_cycles
    if ratio < tier2_multiple:
        return tier2_cycles
    return tier3_cycles


class CartesianMoveMonitor:
    """Live safety monitor for one bounded Cartesian move.

    Call ``set_start()`` once before the move begins, then ``check()`` every
    control cycle with the freshly-read robot state. This has no Jacobian,
    no torque, no dynamics -- pure geometry on the six numbers
    ``getActualTCPPose()`` already gives us, plus joint velocity from
    ``getActualQd()``.

    Exception: with ``limits.tcp_rate_source == "model"`` the TCP speed/accel
    guards use v = J(q) qd instead (see ``CartesianMoveLimits.tcp_rate_source``).
    Then ``jacobian_available=False`` raises at construction, ``set_start()``
    needs ``model_reference_position`` and every ``check()`` needs ``jacobian``.
    """

    def __init__(self, limits: CartesianMoveLimits, *, jacobian_available: bool = True) -> None:
        limits.validate()
        require_jacobian_for_model_rate(
            limits.tcp_rate_source, jacobian_available=jacobian_available, entry_point="CartesianMoveMonitor"
        )
        self.limits = limits
        self._model_rate = limits.tcp_rate_source == TCP_RATE_SOURCE_MODEL
        # Model-rate state: tool-frame offset from the Jacobian's reference
        # point to the tcp_pose point, the EMA'd speed for the speed limit, the
        # EMA'd velocity vector and its (vector, corrected_clock_s) ring buffer
        # for the accel estimate.
        self._model_point_offset_tool: np.ndarray | None = None
        self._model_speed_ema: float | None = None
        self._model_vel_ema: np.ndarray | None = None
        self._model_vel_history: deque[tuple[np.ndarray, float]] = deque(
            maxlen=max(int(limits.accel_gap_cycles), 1)
        )
        self._start_pos: np.ndarray | None = None
        self._move_axis: int | None = None
        self._prev_pos: np.ndarray | None = None
        self._prev_speed_mps: float | None = None
        self._prev_abs_axis_err: float | None = None
        self._axis_err_grow_count = 0
        # Real elapsed wall-clock time between set_start()/check() calls,
        # used for the speed/accel estimate instead of the caller-supplied
        # dt_s. Added 2026-07-28: on real hardware, real elapsed time between
        # set_start() (called once, before any per-cycle setup work -- e.g.
        # direct_torque_transport.py's local_dynamics.jacobian_and_mass_matrix()
        # call, itself real wall-clock time) and the first check() call can be
        # meaningfully longer than the nominal control period. Dividing a
        # (tiny but real) position delta by the WRONG, too-small assumed dt_s
        # inflates the computed speed, and squares that error again for
        # accel -- reproduced twice on real hardware (13.9 m/s^2 on a cycle
        # with qd<=0.0001 rad/s and tau<=0.002 Nm; nothing physically moved).
        # Using real elapsed time fixes this for every cycle, not just the
        # first -- in steady-state control-loop operation, real elapsed time
        # is already close to dt_s, so this doesn't change behavior for a
        # real fast-motion event (confirmed separately: a genuine joint-
        # velocity divergence near the wrist singularity was still caught
        # correctly the same day, before this fix, at real elapsed times
        # close to nominal).
        self._prev_check_ns: int | None = None
        # Ring buffer of (pos, corrected_clock_s) pairs, up to
        # accel_gap_cycles entries, used ONLY to form the gap-windowed speed
        # sample fed into the accel estimate (see check()). corrected_clock_s
        # is a running sum of each cycle's own real_dt_s (the same
        # max(dt_s, measured) value used for the single-cycle speed check),
        # NOT raw wall-clock timestamps -- summing already-corrected
        # per-cycle values keeps this exact for synthetic/test call
        # sequences with no real sleep between check() calls, the same way
        # the single-cycle real_dt_s fix does. At accel_gap_cycles=1 this
        # reduces to exactly the original single-cycle behavior.
        self._gap = max(int(limits.accel_gap_cycles), 1)
        self._corrected_clock_s = 0.0
        self._pos_history: deque[tuple[np.ndarray, float]] = deque(maxlen=self._gap)
        # Separate gap-windowed ring buffer + EMA state for the SPEED-LIMIT
        # check specifically (see CartesianMoveLimits.speed_limit_gap_cycles/
        # speed_limit_lowpass_alpha docstring) -- independent from
        # _pos_history/_prev_speed_mps above, which feed only the
        # acceleration estimate.
        self._speed_limit_gap = max(int(limits.speed_limit_gap_cycles), 1)
        self._speed_limit_corrected_clock_s = 0.0
        self._speed_limit_pos_history: deque[tuple[np.ndarray, float]] = deque(
            maxlen=self._speed_limit_gap
        )
        self._prev_speed_limit_ema: float | None = None
        # DeadlineMonitor-style consecutive-violation counters -- see
        # CartesianMoveLimits.accel_max_consecutive_violations' docstring.
        self._speed_consecutive_violations = 0
        self._accel_consecutive_violations = 0
        # Model/measured consistency window: (measured TCP position, running integral of the model
        # velocity) pairs, oldest first.
        self._consistency: deque[tuple[np.ndarray, np.ndarray]] = deque(
            maxlen=int(limits.model_consistency_window_cycles) + 1
        )
        self._model_v_integral = np.zeros(3)
        # Joint-velocity oscillation guard state (see CartesianMoveLimits.max_qd_hf_rms_radps).
        self._qd_hist: deque[np.ndarray] = deque(maxlen=int(limits.qd_hf_avg_cycles))
        self._qd_hist_sum: np.ndarray | None = None
        self._hf_sq_hist: deque[np.ndarray] = deque(maxlen=int(limits.qd_hf_window_cycles))
        self._hf_sq_sum: np.ndarray | None = None

    def set_start(
        self,
        tcp_pose,
        move_axis_index: int,
        *,
        model_reference_position=None,
        start_qd=None,
        start_jacobian=None,
        nominal_dt_s: float | None = None,
    ) -> None:
        """``model_reference_position``: world position of the Jacobian's
        reference point (FK of the same site the Jacobian is taken at) at the
        start configuration. Required under ``tcp_rate_source == "model"``:
        the offset from it to ``tcp_pose`` is fixed in the tool frame here, so
        the model guard measures the same point the finite-difference guard
        measures (e.g. the PolyScope TCP, ~30 mm past the flange). Ignored
        under ``finite_difference``.

        ``start_qd`` / ``start_jacobian`` / ``nominal_dt_s`` (model rate, optional): seed the
        accel window with v0 = J(q0) qd0 as if the arm had moved at v0 for the window before
        the start, so the accel check is live from the FIRST ``check()`` instead of after
        ``accel_gap_cycles`` cycles (review SR1 L6)."""
        if move_axis_index not in (0, 1, 2):
            raise ValueError(f"move_axis_index must be 0, 1, or 2; got {move_axis_index!r}")
        pose = np.asarray(tcp_pose, dtype=np.float64).reshape(6)
        self._model_point_offset_tool = None
        self._model_speed_ema = None
        self._model_vel_ema = None
        self._model_vel_history.clear()
        if self._model_rate:
            if model_reference_position is None:
                raise ModelRateUnavailableError(
                    "tcp_rate_source=model: set_start() needs model_reference_position (FK of the Jacobian's "
                    "reference point at the start q)"
                )
            ref = np.asarray(model_reference_position, dtype=np.float64).reshape(-1)
            if ref.shape != (3,) or not np.all(np.isfinite(ref)) or not np.all(np.isfinite(pose)):
                raise ModelRateUnavailableError(
                    f"tcp_rate_source=model: model_reference_position must be 3 finite numbers; got {model_reference_position!r}"
                )
            offset_world = pose[:3] - ref
            if float(np.linalg.norm(offset_world)) > MAX_MODEL_POINT_OFFSET_M:
                raise ModelRateUnavailableError(
                    f"tcp_rate_source=model: tcp_pose is {np.linalg.norm(offset_world):.4f} m from the Jacobian's "
                    f"reference point (> {MAX_MODEL_POINT_OFFSET_M} m); the TCP setting or the FK model is wrong"
                )
            self._model_point_offset_tool = _rotvec_to_matrix(pose[3:]).T @ offset_world
            if start_qd is not None or start_jacobian is not None:
                if start_qd is None or start_jacobian is None or nominal_dt_s is None:
                    raise ValueError("seeding the model accel window needs start_qd, start_jacobian and nominal_dt_s")
                dt_nom = float(nominal_dt_s)
                if not np.isfinite(dt_nom) or dt_nom <= 0.0:
                    raise ValueError(f"nominal_dt_s must be positive and finite; got {nominal_dt_s!r}")
                v0 = self.model_point_velocity(qd=start_qd, tcp_pose=pose, jacobian=start_jacobian)
                if not np.all(np.isfinite(v0)):
                    raise ModelRateUnavailableError("tcp_rate_source=model: start velocity J(q0) qd0 is not finite")
                n = self._model_vel_history.maxlen
                for k in range(n):
                    self._model_vel_history.append((v0.copy(), -(n - 1 - k) * dt_nom))
                self._model_vel_ema = v0.copy()
        self._consistency.clear()
        self._model_v_integral = np.zeros(3)
        self._consistency.append((pose[:3].copy(), self._model_v_integral.copy()))
        self._qd_hist.clear()
        self._qd_hist_sum = None
        self._hf_sq_hist.clear()
        self._hf_sq_sum = None
        self._start_pos = pose[:3].copy()
        self._move_axis = int(move_axis_index)
        self._prev_pos = pose[:3].copy()
        self._prev_speed_mps = None
        self._prev_abs_axis_err = None
        self._axis_err_grow_count = 0
        self._prev_check_ns = time.monotonic_ns()
        self._corrected_clock_s = 0.0
        self._pos_history.clear()
        self._pos_history.append((pose[:3].copy(), 0.0))
        self._speed_limit_corrected_clock_s = 0.0
        self._speed_limit_pos_history.clear()
        self._speed_limit_pos_history.append((pose[:3].copy(), 0.0))
        self._prev_speed_limit_ema = None
        self._speed_consecutive_violations = 0
        self._accel_consecutive_violations = 0

    def check(
        self,
        *,
        q,
        qd,
        tcp_pose,
        target_tcp_pose,
        orientation_error_rad: float,
        axis_target_moving: bool,
        dt_s: float,
        extra_points=None,
        point_radii=None,
        jacobian=None,
        workspace_points=None,
    ) -> SafetyDecision:
        """One cycle of checks. ``extra_points`` (e.g. a pendulum tip) are
        checked against the workspace volume alongside the TCP (``"tcp"``).
        ``workspace_points`` (FK body/tool balls, a ``WorkspacePointSet`` or a
        ``{name: xyz}`` mapping with ``point_radii``) REPLACES that point set.

        ``jacobian``: 6xN at this cycle's ``q``, rows 0:3 linear and 3:6
        angular velocity in the robot base frame, at the reference point given
        to ``set_start(model_reference_position=...)``. Required (missing or
        malformed -> trip) under ``tcp_rate_source == "model"``; ignored
        otherwise."""
        if self._start_pos is None or self._move_axis is None:
            raise RuntimeError("CartesianMoveMonitor.set_start() must be called before check()")
        try:
            dt_finite = bool(np.isfinite(float(dt_s)))
        except (TypeError, ValueError):
            dt_finite = False
        if not dt_finite:
            # Fail closed, and leave every rate state untouched (a NaN must not reach the
            # corrected clock: max(nan, x) would poison every later speed/accel estimate).
            decision = SafetyDecision()
            decision.add(f"dt_s is not finite ({dt_s!r}): TCP speed/accel cannot be evaluated")
            return decision
        if dt_s <= 0.0:
            raise ValueError("dt_s must be positive")

        decision = SafetyDecision()
        # Tube checks trip under legacy_tube and are advisories otherwise.
        tube = decision.add if self.limits.guard_profile == GUARD_PROFILE_LEGACY_TUBE else decision.advise
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        qd = np.asarray(qd, dtype=np.float64).reshape(-1)
        pose = np.asarray(tcp_pose, dtype=np.float64).reshape(6)
        target = np.asarray(target_tcp_pose, dtype=np.float64).reshape(6)
        pos = pose[:3]

        if (
            not np.all(np.isfinite(q))
            or not np.all(np.isfinite(qd))
            or not np.all(np.isfinite(pose))
        ):
            decision.add("NaN/Inf in robot state")
            return decision

        if np.any(np.abs(qd) > self.limits.qd_max_radps):
            decision.add(f"|qd| > {self.limits.qd_max_radps} rad/s")
        self._check_qd_oscillation(decision, qd)

        axis_names = ("X", "Y", "Z")
        for idx in range(3):
            if idx == self._move_axis:
                continue
            drift = abs(float(pos[idx]) - float(self._start_pos[idx]))
            if drift > self.limits.max_off_axis_drift_m:
                tube(
                    f"|{axis_names[idx]}-{axis_names[idx]}0| = {drift:.4f} m "
                    f"> {self.limits.max_off_axis_drift_m} m"
                )

        if orientation_error_rad > self.limits.max_orientation_error_rad:
            tube(
                f"||orientation error|| = {orientation_error_rad:.4f} rad "
                f"> {self.limits.max_orientation_error_rad} rad"
            )

        step_m = float(np.linalg.norm(pos - self._prev_pos))
        if step_m > self.limits.max_waypoint_jump_m:
            tube(f"waypoint jump {step_m:.5f} m > {self.limits.max_waypoint_jump_m} m")

        # Use whichever is LONGER: the caller-supplied nominal dt_s, or the
        # real measured elapsed time since the previous check()/set_start()
        # call -- never shorter than either. See __init__'s _prev_check_ns
        # comment for the real-hardware bug this fixes (the gap between
        # set_start() and the first check() can be meaningfully longer than
        # one nominal control period, e.g. from real setup work in between,
        # and dividing a real position delta by too-small an assumed dt_s
        # inflates speed/accel). Taking the max (not just measured time)
        # keeps this a no-op for synthetic/test call sequences that invoke
        # check() back-to-back with no real sleep -- there, measured elapsed
        # time is always far smaller than the test's own intended dt_s, so
        # max() always resolves to dt_s, unchanged from before this fix.
        now_ns = time.monotonic_ns()
        measured_dt_s = (now_ns - self._prev_check_ns) / 1e9 if self._prev_check_ns is not None else float(dt_s)
        real_dt_s = max(float(dt_s), measured_dt_s)

        new_clock_s = self._corrected_clock_s + real_dt_s
        if self._model_rate:
            self._check_model_rates(
                decision, qd=qd, pose=pose, jacobian=jacobian, new_clock_s=new_clock_s, cycle_dt_s=real_dt_s
            )
        else:
            self._check_finite_difference_rates(
                decision, pos=pos, step_m=step_m, real_dt_s=real_dt_s, new_clock_s=new_clock_s
            )

        axis_err = abs(float(target[self._move_axis]) - float(pos[self._move_axis]))
        if axis_target_moving:
            self._axis_err_grow_count = 0
        elif self._prev_abs_axis_err is not None:
            if axis_err > self._prev_abs_axis_err + 1e-9:
                self._axis_err_grow_count += 1
            else:
                self._axis_err_grow_count = 0
            if self._axis_err_grow_count >= self.limits.max_axis_error_growth_steps:
                tube(
                    f"axis tracking error grew for {self._axis_err_grow_count} consecutive steps"
                )

        volume = self.limits.workspace_volume
        if volume is not None:
            ws = check_monitor_points(
                volume,
                default_points={"tcp": pos},
                extra_points=extra_points,
                point_radii=point_radii,
                workspace_points=workspace_points,
            )
            decision.details["workspace_min_clearance_m"] = float(ws.min_clearance_m)
            if not ws.ok:
                decision.add(ws.reason)

        self._prev_abs_axis_err = axis_err
        self._prev_pos = pos.copy()
        self._prev_check_ns = now_ns
        self._corrected_clock_s = new_clock_s
        self._pos_history.append((pos.copy(), new_clock_s))

        return decision

    def model_point_velocity(self, *, qd, tcp_pose, jacobian) -> np.ndarray:
        """Linear velocity of the ``tcp_pose`` point: v = J[:3] qd + w x r, with
        w = J[3:] qd and r = R(tcp_pose) @ (tool-frame offset fixed at set_start).
        Raises ValueError on a missing/malformed Jacobian."""
        if self._model_point_offset_tool is None:
            raise RuntimeError("tcp_rate_source=model: set_start() must be called before model_point_velocity()")
        qd = np.asarray(qd, dtype=np.float64).reshape(-1)
        if jacobian is None:
            raise ValueError("no Jacobian supplied")
        J = np.asarray(jacobian, dtype=np.float64)
        if J.shape != (6, qd.shape[0]):
            raise ValueError(f"Jacobian shape {J.shape} != (6, {qd.shape[0]})")
        if not np.all(np.isfinite(J)):
            raise ValueError("Jacobian has NaN/Inf")
        twist = J @ qd
        pose = np.asarray(tcp_pose, dtype=np.float64).reshape(6)
        r_world = _rotvec_to_matrix(pose[3:]) @ self._model_point_offset_tool
        return twist[:3] + np.cross(twist[3:], r_world)

    def _check_qd_oscillation(self, decision: SafetyDecision, qd: np.ndarray) -> None:
        """High-frequency joint-velocity RMS (see ``CartesianMoveLimits.max_qd_hf_rms_radps``)."""
        limit = self.limits.max_qd_hf_rms_radps
        if limit is None:
            return
        if len(self._qd_hist) == self._qd_hist.maxlen:
            self._qd_hist_sum = self._qd_hist_sum - self._qd_hist[0]
        self._qd_hist.append(qd.copy())
        self._qd_hist_sum = qd.copy() if self._qd_hist_sum is None else self._qd_hist_sum + qd
        if len(self._qd_hist) < self._qd_hist.maxlen:
            return
        # CENTERED: the sample in the middle of the averaging window minus the window mean (the
        # hf_osc_rms metric, delayed by half the window). A trailing mean would lag a smooth fast
        # motion and read qdd * lag as "oscillation" (measured: a 2 Hz, 2 rad/s swing reads 0.3).
        hp_sq = (self._qd_hist[len(self._qd_hist) // 2] - self._qd_hist_sum / len(self._qd_hist)) ** 2
        if len(self._hf_sq_hist) == self._hf_sq_hist.maxlen:
            self._hf_sq_sum = self._hf_sq_sum - self._hf_sq_hist[0]
        self._hf_sq_hist.append(hp_sq)
        self._hf_sq_sum = hp_sq.copy() if self._hf_sq_sum is None else self._hf_sq_sum + hp_sq
        if len(self._hf_sq_hist) < self._hf_sq_hist.maxlen:
            return
        rms = float(np.sqrt(np.maximum(self._hf_sq_sum, 0.0) / len(self._hf_sq_hist)).max())
        decision.details["qd_hf_rms_radps"] = rms
        if rms > float(limit):
            decision.add(
                f"joint velocity oscillation: high-frequency |qd| RMS {rms:.4f} rad/s > {float(limit)} rad/s "
                f"({self.limits.qd_hf_window_cycles}-cycle window, {self.limits.qd_hf_avg_cycles}-cycle mean removed)"
            )

    def _check_model_rates(
        self, decision: SafetyDecision, *, qd, pose, jacobian, new_clock_s: float, cycle_dt_s: float
    ) -> None:
        """TCP speed/accel from v = J(q) qd (see ``CartesianMoveLimits.tcp_rate_source``)."""
        try:
            v = self.model_point_velocity(qd=qd, tcp_pose=pose, jacobian=jacobian)
        except ValueError as exc:
            decision.add(f"tcp_rate_source=model: {exc} -- TCP speed/accel cannot be checked")
            return

        # Model/measured consistency: measured TCP displacement over the window vs the
        # integral of the model velocity (rectangle rule: this cycle's v over this cycle's
        # max(dt_s, measured interval) -- the same elapsed time the speed/accel estimates use, so an
        # overrun cycle is integrated over its real length; position/velocity loops pass nominal dt).
        self._model_v_integral = self._model_v_integral + v * float(cycle_dt_s)
        self._consistency.append((pose[:3].copy(), self._model_v_integral.copy()))
        if len(self._consistency) == self._consistency.maxlen:
            p_old, i_old = self._consistency[0]
            mismatch = float(np.linalg.norm((pose[:3] - p_old) - (self._model_v_integral - i_old)))
            decision.details["model_measured_mismatch_m"] = mismatch
            if not np.isfinite(mismatch) or mismatch > float(self.limits.max_model_measured_mismatch_m):
                decision.add(
                    f"model/measured TCP motion mismatch: |dp_measured - integral(v_model dt)| = "
                    f"{mismatch * 1e3:.2f} mm over {self.limits.model_consistency_window_cycles} cycles "
                    f"> {float(self.limits.max_model_measured_mismatch_m) * 1e3:.2f} mm"
                )

        speed = float(np.linalg.norm(v))
        alpha_speed = float(self.limits.speed_limit_lowpass_alpha)
        if self._model_speed_ema is not None:
            speed = alpha_speed * speed + (1.0 - alpha_speed) * self._model_speed_ema
        self._model_speed_ema = speed
        self._speed_verdict(decision, speed)

        alpha = float(self.limits.speed_lowpass_alpha)
        v_f = v if self._model_vel_ema is None else alpha * v + (1.0 - alpha) * self._model_vel_ema
        self._model_vel_ema = v_f
        accel = None
        if len(self._model_vel_history) >= self._model_vel_history.maxlen:
            v_old, clock_old = self._model_vel_history[0]
            accel = float(np.linalg.norm(v_f - v_old)) / max(new_clock_s - clock_old, 1e-9)
            self._accel_verdict(decision, accel)
        self._model_vel_history.append((v_f.copy(), new_clock_s))
        decision.details["tcp_rate_source"] = TCP_RATE_SOURCE_MODEL
        decision.details["tcp_speed_mps"] = speed
        decision.details["tcp_accel_mps2"] = accel

    def _check_finite_difference_rates(
        self, decision: SafetyDecision, *, pos: np.ndarray, step_m: float, real_dt_s: float, new_clock_s: float
    ) -> None:
        """TCP speed/accel from differences of RTDE TCP position (the original estimator, unchanged)."""
        # Speed used for the speed-limit check. At speed_limit_gap_cycles=1,
        # speed_limit_lowpass_alpha=1.0 (the defaults), this reduces exactly
        # to the original immediate single-cycle step_m/real_dt_s -- see
        # CartesianMoveLimits.speed_limit_gap_cycles/speed_limit_lowpass_alpha
        # docstring for the real-hardware finding motivating the opt-in
        # smoothing path. Mirrors the accel estimate's gap-windowed/EMA
        # mechanism below, with its own independent ring buffer/EMA state so
        # enabling this cannot change the (separately opt-in) accel
        # behavior.
        speed_mps = step_m / real_dt_s
        speed_limit_new_clock_s = self._speed_limit_corrected_clock_s + real_dt_s
        speed_mps_for_limit = speed_mps
        if len(self._speed_limit_pos_history) >= self._speed_limit_gap:
            limit_gap_pos, limit_gap_clock_s = self._speed_limit_pos_history[0]
            limit_gap_step_m = float(np.linalg.norm(pos - limit_gap_pos))
            limit_gap_dt_s = max(speed_limit_new_clock_s - limit_gap_clock_s, 1e-9)
            raw_limit_gap_speed_mps = limit_gap_step_m / limit_gap_dt_s

            limit_alpha = float(self.limits.speed_limit_lowpass_alpha)
            if self._prev_speed_limit_ema is None:
                speed_mps_for_limit = raw_limit_gap_speed_mps
            else:
                speed_mps_for_limit = (
                    limit_alpha * raw_limit_gap_speed_mps
                    + (1.0 - limit_alpha) * self._prev_speed_limit_ema
                )
            self._prev_speed_limit_ema = speed_mps_for_limit

        self._speed_verdict(decision, speed_mps_for_limit)
        self._speed_limit_corrected_clock_s = speed_limit_new_clock_s
        self._speed_limit_pos_history.append((pos.copy(), speed_limit_new_clock_s))

        # Gap-windowed, optionally low-pass-filtered speed sample, used ONLY
        # to feed the acceleration estimate (see CartesianMoveLimits'
        # accel_gap_cycles/speed_lowpass_alpha docstring for the mechanism
        # and the real-hardware finding motivating it). At the defaults
        # (gap=1, alpha=1.0) this reproduces the original single-cycle,
        # unfiltered accel_mps2 computation exactly.
        if len(self._pos_history) >= self._gap:
            gap_pos, gap_clock_s = self._pos_history[0]
            gap_step_m = float(np.linalg.norm(pos - gap_pos))
            gap_dt_s = max(new_clock_s - gap_clock_s, 1e-9)
            raw_gap_speed_mps = gap_step_m / gap_dt_s

            alpha = float(self.limits.speed_lowpass_alpha)
            if self._prev_speed_mps is None:
                gap_speed_mps = raw_gap_speed_mps
            else:
                gap_speed_mps = alpha * raw_gap_speed_mps + (1.0 - alpha) * self._prev_speed_mps

            if self._prev_speed_mps is not None:
                accel_mps2 = abs(gap_speed_mps - self._prev_speed_mps) / real_dt_s
                self._accel_verdict(decision, accel_mps2)

            self._prev_speed_mps = gap_speed_mps

    def _speed_verdict(self, decision: SafetyDecision, speed_mps_for_limit: float) -> None:
        if speed_mps_for_limit > self.limits.max_tcp_speed_mps:
            speed_hard_ceiling = self.limits.max_tcp_speed_mps * self.limits.speed_hard_multiple
            if self.limits.speed_max_consecutive_violations <= 1 or speed_mps_for_limit >= speed_hard_ceiling:
                decision.add(f"TCP speed {speed_mps_for_limit:.4f} m/s > {self.limits.max_tcp_speed_mps} m/s")
                self._speed_consecutive_violations = 0
            else:
                self._speed_consecutive_violations += 1
                speed_tolerance = _variable_tolerance_cycles(
                    speed_mps_for_limit / self.limits.max_tcp_speed_mps,
                    enabled=self.limits.speed_variable_tolerance,
                    base_cycles=self.limits.speed_max_consecutive_violations,
                    tier1_multiple=self.limits.speed_tier1_multiple,
                    tier1_cycles=self.limits.speed_tier1_cycles,
                    tier2_multiple=self.limits.speed_tier2_multiple,
                    tier2_cycles=self.limits.speed_tier2_cycles,
                    tier3_cycles=self.limits.speed_tier3_cycles,
                )
                if self._speed_consecutive_violations >= speed_tolerance:
                    decision.add(
                        f"TCP speed {speed_mps_for_limit:.4f} m/s > {self.limits.max_tcp_speed_mps} m/s "
                        f"for {self._speed_consecutive_violations} consecutive cycles"
                    )
        else:
            self._speed_consecutive_violations = 0

    def _accel_verdict(self, decision: SafetyDecision, accel_mps2: float) -> None:
        if accel_mps2 > self.limits.max_tcp_accel_mps2:
            accel_hard_ceiling = self.limits.max_tcp_accel_mps2 * self.limits.accel_hard_multiple
            if self.limits.accel_max_consecutive_violations <= 1 or accel_mps2 >= accel_hard_ceiling:
                decision.add(
                    f"TCP acceleration {accel_mps2:.4f} m/s^2 > {self.limits.max_tcp_accel_mps2} m/s^2"
                )
                self._accel_consecutive_violations = 0
            else:
                self._accel_consecutive_violations += 1
                accel_tolerance = _variable_tolerance_cycles(
                    accel_mps2 / self.limits.max_tcp_accel_mps2,
                    enabled=self.limits.accel_variable_tolerance,
                    base_cycles=self.limits.accel_max_consecutive_violations,
                    tier1_multiple=self.limits.accel_tier1_multiple,
                    tier1_cycles=self.limits.accel_tier1_cycles,
                    tier2_multiple=self.limits.accel_tier2_multiple,
                    tier2_cycles=self.limits.accel_tier2_cycles,
                    tier3_cycles=self.limits.accel_tier3_cycles,
                )
                if self._accel_consecutive_violations >= accel_tolerance:
                    decision.add(
                        f"TCP acceleration {accel_mps2:.4f} m/s^2 > {self.limits.max_tcp_accel_mps2} m/s^2 "
                        f"for {self._accel_consecutive_violations} consecutive cycles"
                    )
        else:
            self._accel_consecutive_violations = 0
