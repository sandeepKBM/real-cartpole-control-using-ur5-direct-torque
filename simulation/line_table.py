"""File-driven line trajectory (``--trajectory-profile table``).

A table is a JSON file giving the line-X OFFSET from the run start (metres) as a function of time:

    {"version": 1, "t_s": [...], "x_m": [...], optional "v_mps": [...], optional "a_mps2": [...],
     "provenance": {...}}

Strict schema: unknown keys are refused. The target is a C2 clamped cubic spline through (t_s, x_m);
velocity/acceleration are the spline's own derivatives (a given ``v_mps``/``a_mps2`` is only checked for
consistency against them). After the table ends the target holds offset 0.

Pure numpy (no scipy, no mujoco): the robot PC may lack scipy, and the real loop imports this. The spline is
cross-checked against ``scipy.interpolate.CubicSpline`` in tests/mujoco/test_line_table_profile.py.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

TABLE_VERSION = 1
TABLE_ALLOWED_KEYS = frozenset({"version", "t_s", "x_m", "v_mps", "a_mps2", "provenance"})
TABLE_MIN_SAMPLES = 4
TABLE_MAX_DT_S = 0.01
TABLE_MAX_DURATION_S = 15.0
TABLE_MIN_HOLD_AFTER_S = 0.5
TABLE_END_X_TOL_M = 1.0e-3
TABLE_END_V_TOL_MPS = 5.0e-3
TABLE_CYLINDER_MARGIN_M = 0.05
# Consistency of a GIVEN v/a against the spline's own derivatives at the knots.
TABLE_V_TOL_ABS_MPS = 0.02
TABLE_V_TOL_REL = 0.05
TABLE_A_TOL_ABS_MPS2 = 1.0
TABLE_A_TOL_REL = 0.10
_EPS = 1.0e-9


def _clamped_spline_second_derivs(t: np.ndarray, y: np.ndarray, d0: float, dn: float) -> np.ndarray:
    """Second derivatives M_i of the clamped cubic spline (first derivative d0 / dn at the ends),
    by the Thomas algorithm on the standard tridiagonal system."""
    n = t.size - 1
    h = np.diff(t)
    slope = np.diff(y) / h
    lower = np.zeros(n + 1)
    diag = np.zeros(n + 1)
    upper = np.zeros(n + 1)
    rhs = np.zeros(n + 1)
    diag[0], upper[0], rhs[0] = 2.0 * h[0], h[0], 6.0 * (slope[0] - d0)
    for i in range(1, n):
        lower[i], diag[i], upper[i] = h[i - 1], 2.0 * (h[i - 1] + h[i]), h[i]
        rhs[i] = 6.0 * (slope[i] - slope[i - 1])
    lower[n], diag[n], rhs[n] = h[n - 1], 2.0 * h[n - 1], 6.0 * (dn - slope[n - 1])
    # forward elimination
    for i in range(1, n + 1):
        w = lower[i] / diag[i - 1]
        diag[i] -= w * upper[i - 1]
        rhs[i] -= w * rhs[i - 1]
    m = np.zeros(n + 1)
    m[n] = rhs[n] / diag[n]
    for i in range(n - 1, -1, -1):
        m[i] = (rhs[i] - upper[i] * m[i + 1]) / diag[i]
    return m


@dataclass(frozen=True)
class LineTable:
    """A validated table plus its spline. ``state(t)`` -> (x_offset, v, a); zero after the table."""

    t_s: np.ndarray
    x_m: np.ndarray
    m2: np.ndarray  # spline second derivatives at the knots
    v_mps: np.ndarray | None = None
    a_mps2: np.ndarray | None = None
    provenance: Mapping[str, Any] | None = None
    path: str | None = None
    sha256: str | None = None

    @property
    def duration_s(self) -> float:
        return float(self.t_s[-1])

    def state(self, t_s: float) -> tuple[float, float, float]:
        t = float(t_s)
        ts = self.t_s
        if t <= 0.0 or t >= ts[-1]:
            # t <= 0: x[0] == 0 and v[0] ~ 0 by validation; t >= T: hold offset 0.
            return 0.0, 0.0, 0.0
        i = int(np.searchsorted(ts, t, side="right")) - 1
        i = min(max(i, 0), ts.size - 2)
        h = float(ts[i + 1] - ts[i])
        a_ = (float(ts[i + 1]) - t) / h
        b_ = (t - float(ts[i])) / h
        y0, y1 = float(self.x_m[i]), float(self.x_m[i + 1])
        m0, m1 = float(self.m2[i]), float(self.m2[i + 1])
        x = a_ * y0 + b_ * y1 + ((a_ ** 3 - a_) * m0 + (b_ ** 3 - b_) * m1) * h * h / 6.0
        v = (y1 - y0) / h - (3.0 * a_ * a_ - 1.0) * h / 6.0 * m0 + (3.0 * b_ * b_ - 1.0) * h / 6.0 * m1
        a = a_ * m0 + b_ * m1
        return float(x), float(v), float(a)

    def knot_derivatives(self) -> tuple[np.ndarray, np.ndarray]:
        """Spline first and second derivatives at the knots (for the consistency checks)."""
        t, y, m = self.t_s, self.x_m, self.m2
        h = np.diff(t)
        slope = np.diff(y) / h
        v = np.empty_like(y)
        v[:-1] = slope - h * (2.0 * m[:-1] + m[1:]) / 6.0
        v[-1] = slope[-1] + h[-1] * (m[-2] + 2.0 * m[-1]) / 6.0
        return v, m.copy()


def _as_float_list(name: str, value: Any) -> np.ndarray:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"table: {name} must be a list of numbers; got {type(value).__name__}")
    out = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"table: {name} must contain only numbers; got {item!r}")
        out.append(float(item))
    arr = np.asarray(out, dtype=np.float64)
    if arr.size and not np.all(np.isfinite(arr)):
        raise ValueError(f"table: {name} must be finite (no NaN/inf)")
    return arr


def build_line_table(
    data: Mapping[str, Any],
    *,
    cylinder_half_length_m: float | None = None,
    path: str | None = None,
    sha256: str | None = None,
) -> LineTable:
    """Validate a parsed table dict (strict) and build the spline. Raises ``ValueError`` on any violation."""
    if not isinstance(data, Mapping):
        raise ValueError("table: top level must be a JSON object")
    unknown = sorted(set(data) - TABLE_ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"table: unknown keys {unknown} (allowed: {sorted(TABLE_ALLOWED_KEYS)})")
    if data.get("version") != TABLE_VERSION or isinstance(data.get("version"), bool):
        raise ValueError(f"table: version must be {TABLE_VERSION}; got {data.get('version')!r}")
    for key in ("t_s", "x_m"):
        if key not in data:
            raise ValueError(f"table: missing required key {key!r}")
    if "provenance" in data and not isinstance(data["provenance"], dict):
        raise ValueError("table: provenance must be an object")
    t = _as_float_list("t_s", data["t_s"])
    x = _as_float_list("x_m", data["x_m"])
    v_given = _as_float_list("v_mps", data["v_mps"]) if "v_mps" in data else None
    a_given = _as_float_list("a_mps2", data["a_mps2"]) if "a_mps2" in data else None
    if t.size < TABLE_MIN_SAMPLES:
        raise ValueError(f"table: needs at least {TABLE_MIN_SAMPLES} samples; got {t.size}")
    for name, arr in (("x_m", x), ("v_mps", v_given), ("a_mps2", a_given)):
        if arr is not None and arr.size != t.size:
            raise ValueError(f"table: {name} has {arr.size} samples but t_s has {t.size}")
    # --- time axis
    if abs(t[0]) > _EPS:
        raise ValueError(f"table: t_s must start at 0; got t_s[0]={t[0]!r}")
    dt = np.diff(t)
    if not np.all(dt > 0.0):
        raise ValueError("table: t_s must be strictly increasing")
    if float(np.max(dt)) > TABLE_MAX_DT_S + _EPS:
        raise ValueError(f"table: sample spacing must be <= {TABLE_MAX_DT_S} s; max dt is {float(np.max(dt)):.6f} s")
    if float(t[-1]) > TABLE_MAX_DURATION_S + _EPS:
        raise ValueError(f"table: duration must be <= {TABLE_MAX_DURATION_S} s; got {float(t[-1]):.4f} s")
    # --- positions
    if abs(x[0]) > _EPS:
        raise ValueError(f"table: x_m must start at 0 (offset from the run start); got x_m[0]={x[0]!r}")
    if abs(x[-1]) > TABLE_END_X_TOL_M:
        raise ValueError(
            f"table: x_m must end within {TABLE_END_X_TOL_M} m of 0 (the run holds offset 0 afterwards); "
            f"got x_m[-1]={x[-1]!r}"
        )
    # --- end velocities (given v, else one-sided finite difference)
    if v_given is not None:
        v_start, v_end = float(v_given[0]), float(v_given[-1])
    else:
        v_start, v_end = float((x[1] - x[0]) / dt[0]), float((x[-1] - x[-2]) / dt[-1])
    if abs(v_start) > TABLE_END_V_TOL_MPS or abs(v_end) > TABLE_END_V_TOL_MPS:
        raise ValueError(
            f"table: start/end speed must be <= {TABLE_END_V_TOL_MPS} m/s; got {v_start:.5f} at the start and "
            f"{v_end:.5f} at the end"
        )
    # --- cylinder (knots; the spline peak is re-checked by check_table_plan_against_limits)
    if cylinder_half_length_m is not None:
        lim = float(cylinder_half_length_m) - TABLE_CYLINDER_MARGIN_M
        if float(np.max(np.abs(x))) > lim:
            raise ValueError(
                f"table: |x| peak {float(np.max(np.abs(x))):.4f} m exceeds the X-line cylinder half length "
                f"{float(cylinder_half_length_m):.3f} m minus {TABLE_CYLINDER_MARGIN_M} m = {lim:.3f} m"
            )
    d0 = float(v_given[0]) if v_given is not None else 0.0
    dn = float(v_given[-1]) if v_given is not None else 0.0
    m2 = _clamped_spline_second_derivs(t, x, d0, dn)
    table = LineTable(
        t_s=t, x_m=x, m2=m2, v_mps=v_given, a_mps2=a_given,
        provenance=dict(data["provenance"]) if "provenance" in data else None,
        path=path, sha256=sha256,
    )
    # --- a GIVEN v/a must agree with the spline's derivatives at the knots
    kv, ka = table.knot_derivatives()
    if v_given is not None:
        tol = TABLE_V_TOL_ABS_MPS + TABLE_V_TOL_REL * float(np.max(np.abs(v_given)))
        err = float(np.max(np.abs(kv - v_given)))
        if err > tol:
            raise ValueError(f"table: v_mps is inconsistent with the spline of x_m (max error {err:.4f} m/s > {tol:.4f})")
    if a_given is not None:
        tol = TABLE_A_TOL_ABS_MPS2 + TABLE_A_TOL_REL * float(np.max(np.abs(a_given)))
        err = float(np.max(np.abs(ka - a_given)))
        if err > tol:
            raise ValueError(f"table: a_mps2 is inconsistent with the spline of x_m (max error {err:.4f} m/s^2 > {tol:.4f})")
    return table


def load_line_table(path: str | Path, *, cylinder_half_length_m: float | None = None) -> LineTable:
    """Read, hash and validate a table file. Raises ``ValueError`` (also for unreadable / non-JSON files)."""
    p = Path(path)
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise ValueError(f"table: cannot read {str(p)!r}: {exc}") from exc
    digest = hashlib.sha256(raw).hexdigest()
    try:
        data = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"table: {str(p)!r} is not valid JSON: {exc}") from exc
    return build_line_table(data, cylinder_half_length_m=cylinder_half_length_m, path=str(p), sha256=digest)


def _reject_constant(name: str) -> float:
    raise ValueError(f"non-finite JSON constant {name}")


def validate_table_duration(table: LineTable, duration_s: float | None) -> None:
    """The run must outlast the table by TABLE_MIN_HOLD_AFTER_S (the hold at offset 0 after it)."""
    if duration_s is not None and float(duration_s) < table.duration_s + TABLE_MIN_HOLD_AFTER_S - _EPS:
        raise ValueError(
            f"table needs duration >= table duration + {TABLE_MIN_HOLD_AFTER_S} s "
            f"= {table.duration_s + TABLE_MIN_HOLD_AFTER_S:.3f} s; got {float(duration_s):.3f} s"
        )


def table_plan(table: LineTable, samples_per_s: float = 2000.0) -> dict[str, Any]:
    """Peak commanded |x|, |v|, |a| by dense sampling of the spline (what the loop will actually command)."""
    ts = np.arange(0.0, table.duration_s, 1.0 / samples_per_s)
    ts = np.append(ts, np.nextafter(table.duration_s, 0.0))
    # the knots themselves too (peaks of a piecewise cubic's acceleration sit at knots)
    ts = np.concatenate([ts, table.t_s[1:-1]])
    st = np.array([table.state(t) for t in ts])
    return {
        "table_path": table.path,
        "table_sha256": table.sha256,
        "duration_s": table.duration_s,
        "samples": int(table.t_s.size),
        "peak_abs_x_m": float(np.max(np.abs(st[:, 0]))),
        "peak_abs_v_mps": float(np.max(np.abs(st[:, 1]))),
        "peak_abs_a_mps2": float(np.max(np.abs(st[:, 2]))),
        "travel_m": float(np.sum(np.abs(np.diff(table.x_m)))),
    }


def format_table_plan(plan: Mapping[str, Any]) -> str:
    return (
        f"table plan: duration={plan['duration_s']:.3f} s samples={plan['samples']} "
        f"peak_|x|={plan['peak_abs_x_m']:.4f} m peak_speed={plan['peak_abs_v_mps']:.4f} m/s "
        f"peak_accel={plan['peak_abs_a_mps2']:.4f} m/s^2 travel={plan['travel_m']:.4f} m "
        f"sha256={str(plan['table_sha256'])[:12]}"
    )


def check_table_plan_against_limits(
    plan: Mapping[str, Any],
    *,
    max_tcp_speed_mps: float,
    max_tcp_accel_mps2: float,
    cylinder_half_length_m: float | None = None,
) -> None:
    """Refuse (``ValueError``) a plan whose peak speed exceeds max_tcp_speed/1.5, whose peak accel exceeds
    max_tcp_accel, or whose peak |x| exceeds the X-line cylinder half length - 5 cm. Same rules as oscillate."""
    if plan["peak_abs_v_mps"] > float(max_tcp_speed_mps) / 1.5:
        raise ValueError(
            f"table refused: planned peak speed {plan['peak_abs_v_mps']:.4f} m/s > "
            f"max_tcp_speed {float(max_tcp_speed_mps):.4f} / 1.5 = {float(max_tcp_speed_mps) / 1.5:.4f} m/s"
        )
    if plan["peak_abs_a_mps2"] > float(max_tcp_accel_mps2):
        raise ValueError(
            f"table refused: planned peak accel {plan['peak_abs_a_mps2']:.4f} m/s^2 > "
            f"max_tcp_accel {float(max_tcp_accel_mps2):.4f} m/s^2"
        )
    if cylinder_half_length_m is not None:
        lim = float(cylinder_half_length_m) - TABLE_CYLINDER_MARGIN_M
        if plan["peak_abs_x_m"] > lim:
            raise ValueError(
                f"table refused: peak |x| {plan['peak_abs_x_m']:.4f} m exceeds the X-line cylinder half "
                f"length {float(cylinder_half_length_m):.3f} m minus {TABLE_CYLINDER_MARGIN_M} m = {lim:.3f} m"
            )


def summarize_table_trace(
    rows: Sequence[Mapping[str, Any]], x0: float, axis_index: int, plan: Mapping[str, Any]
) -> dict[str, Any]:
    """Table identity + planned peaks plus achieved peak excursion each side of x0 (trace ``ee_pos`` axis)."""
    xs = np.asarray([float(r["ee_pos"][axis_index]) - float(x0) for r in rows], dtype=np.float64)
    out: dict[str, Any] = {
        "table_path": plan["table_path"],
        "table_sha256": plan["table_sha256"],
        "table_duration_s": plan["duration_s"],
        "table_planned_peak_abs_x_m": plan["peak_abs_x_m"],
        "table_planned_peak_abs_v_mps": plan["peak_abs_v_mps"],
        "table_planned_peak_abs_a_mps2": plan["peak_abs_a_mps2"],
        "table_planned_travel_m": plan["travel_m"],
    }
    if xs.size:
        out["table_achieved_peak_plus_m"] = float(max(np.max(xs), 0.0))
        out["table_achieved_peak_minus_m"] = float(max(-np.min(xs), 0.0))
    return out


def write_line_table(
    path: str | Path,
    t_s: Sequence[float],
    x_m: Sequence[float],
    *,
    v_mps: Sequence[float] | None = None,
    a_mps2: Sequence[float] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> Path:
    """Write a table file after validating it with the same rules the loops use."""
    data: dict[str, Any] = {"version": TABLE_VERSION, "t_s": [float(v) for v in t_s], "x_m": [float(v) for v in x_m]}
    if v_mps is not None:
        data["v_mps"] = [float(v) for v in v_mps]
    if a_mps2 is not None:
        data["a_mps2"] = [float(v) for v in a_mps2]
    if provenance is not None:
        data["provenance"] = dict(provenance)
    build_line_table(data)  # raises ValueError on any violation before anything is written
    p = Path(path)
    p.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return p


__all__ = [
    "LineTable", "build_line_table", "load_line_table", "validate_table_duration", "table_plan",
    "format_table_plan", "check_table_plan_against_limits", "summarize_table_trace", "write_line_table",
    "TABLE_MIN_HOLD_AFTER_S",
]
