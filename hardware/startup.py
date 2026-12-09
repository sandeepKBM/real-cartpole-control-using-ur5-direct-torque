"""Start-up wait for a live robot clock (real UR5e loops).

In about 1 of 12 real direct_torque starts the robot timestamp did not advance
for the first 5 cycles; the unchanged ``StaleStateMonitor`` then stopped the run
before any motion. This helper reads the robot state until its clock has
advanced ``min_advances`` times, so the control loop (and its guard) only starts
on a live stream. The guard itself is NOT changed.

It sends no command: it only calls ``link.read_state()``. On timeout it raises
``StartupClockError`` (an ``RTDEStateError``), and each loop then takes its
existing safe-stop path with ``phase = "startup"``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from .link import RTDEStateError
from .safety import UR5eSafetyLimits, validate_startup_clock

# Same advance test as StaleStateMonitor.record (hardware/safety.py).
_ADVANCE_EPS_S = 1e-9


class StartupClockError(RTDEStateError):
    """The robot clock did not advance enough times before the start-up timeout."""

    def __init__(self, message: str, report: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.report = dict(report or {})


def wait_for_live_robot_clock(
    link: Any,
    *,
    min_advances: int,
    timeout_s: float,
    poll_s: float = 0.002,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[Any, dict[str, Any]]:
    """Read ``link.read_state()`` until ``robot_timestamp_s`` advanced ``min_advances`` times.

    Returns ``(newest_state, report)``; ``report`` = {reads, advances, wait_ms, outcome, ...}.
    ``outcome`` is ``"live"`` or ``"no_robot_clock"`` (first read had no timestamp: returned
    at once, as the stale monitor cannot check a missing clock either). Raises
    ``StartupClockError`` on timeout. ``RTDEStateError`` from ``read_state`` propagates.
    """
    min_advances, timeout_s = validate_startup_clock(min_advances, timeout_s)
    t_begin = clock()

    def _report(reads: int, advances: int, outcome: str) -> dict[str, Any]:
        return {
            "reads": reads,
            "advances": advances,
            "wait_ms": (clock() - t_begin) * 1000.0,
            "outcome": outcome,
            "min_advances": min_advances,
            "timeout_s": timeout_s,
        }

    state = link.read_state()
    reads = 1
    prev_ts = getattr(state, "robot_timestamp_s", None)
    if prev_ts is None:
        return state, _report(reads, 0, "no_robot_clock")
    prev_ts = float(prev_ts)
    advances = 0
    while advances < min_advances:
        if clock() - t_begin >= timeout_s:
            report = _report(reads, advances, "timeout")
            raise StartupClockError(
                f"refused to start: robot clock advanced {advances}/{min_advances} times in {timeout_s:g} s",
                report,
            )
        sleep(poll_s)
        state = link.read_state()
        reads += 1
        ts = getattr(state, "robot_timestamp_s", None)
        if ts is None:
            continue
        ts = float(ts)
        if ts > prev_ts + _ADVANCE_EPS_S:
            advances += 1
        prev_ts = ts
    return state, _report(reads, advances, "live")


def resolve_startup_clock_params(
    limits: Any = None, safety_section: Mapping[str, Any] | None = None
) -> tuple[int, float]:
    """Validated ``(min_advances, timeout_s)``: ``limits`` (``UR5eSafetyLimits``, default if
    ``None``), with the YAML ``controller.safety`` keys ``startup_clock_advances`` /
    ``startup_clock_timeout_s`` overriding. Call this BEFORE ``link.connect()`` so a bad value
    fails before any connection; raises ``ValueError``."""
    limits = UR5eSafetyLimits.startup_clock_from_section(safety_section, base=limits or UR5eSafetyLimits())
    return limits.startup_clock_advances, limits.startup_clock_timeout_s


def wait_for_live_robot_clock_from_limits(
    link: Any,
    safety_section: Mapping[str, Any] | None = None,
    params: tuple[int, float] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """``wait_for_live_robot_clock`` with ``params`` (pre-parsed by ``resolve_startup_clock_params``)
    or, if ``None``, limits from ``link.limits`` plus the YAML ``safety_section`` override."""
    if params is None:
        params = resolve_startup_clock_params(getattr(link, "limits", None), safety_section)
    return wait_for_live_robot_clock(link, min_advances=params[0], timeout_s=params[1])


def startup_refusal_summary(exc: StartupClockError, **extra: Any) -> dict[str, Any]:
    """Summary dict for a run refused at start-up (no command was sent)."""
    summary: dict[str, Any] = {
        "success": False,
        "termination_reason": str(exc),
        "phase": "startup",
        "startup_clock": dict(exc.report),
    }
    summary.update(extra)
    return summary


def write_refusal_summary(output_dir: Path | None, summary: Mapping[str, Any]) -> None:
    if output_dir is None:
        return
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out = dict(summary)
    from .pendulum_sidecar import attach_pendulum_summary  # local: startup.py is imported very early

    attach_pendulum_summary(out, output_dir)  # encoder block / "not available (<reason>)"
    (output_dir / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
