"""Line frame: the base frame rotated about vertical so that line X is the arm's reach direction.

The UR arm is symmetric about the base's vertical axis (lift/elbow/wrist_1 axes are parallel and
horizontal, perpendicular to the reach plane). Moving "along base X" therefore turns the pan joint
whenever the start pan angle is not zero. A line frame ``R = Rz(heading)`` re-expresses every
CARTESIAN quantity a line consumer sees (position, orientation, twist, Jacobian rows) in axes whose
X points along the reach direction at run start. Joint torques and velocities are frame-free and are
never rotated.

Physics identity this module relies on (and the tests check): "Goal 1 + line frame at psi" is the
same dynamics as "pan rotated by -psi + base X".

numpy only. Disabled = no ``LineFrame`` object at all (callers pass ``None``), so default-off paths
are the unchanged code.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

LINE_FRAME_KEYS = frozenset({"enabled", "heading"})
HEADING_START_REACH = "start_reach"


def rot_z(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rotvec_to_matrix(rv: np.ndarray) -> np.ndarray:
    rv = np.asarray(rv, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(rv))
    if angle < 1e-12:
        return np.eye(3)
    k = rv / angle
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * kx + (1.0 - math.cos(angle)) * (kx @ kx)


def _matrix_to_rotvec(rot: np.ndarray) -> np.ndarray:
    rot = np.asarray(rot, dtype=np.float64)
    cos_a = max(-1.0, min(1.0, 0.5 * (float(np.trace(rot)) - 1.0)))
    angle = math.acos(cos_a)
    skew = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
    if angle < 1e-9:
        return 0.5 * skew
    if math.pi - angle < 1e-6:
        b = 0.5 * (rot + np.eye(3))  # = k k^T at angle pi
        i = int(np.argmax(np.diag(b)))
        axis = b[:, i] / math.sqrt(max(float(b[i, i]), 1e-30))
        return angle * axis / float(np.linalg.norm(axis))
    return angle * skew / (2.0 * math.sin(angle))


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


class LineFrame:
    """``R = Rz(heading_rad)``; the columns of R are the line axes expressed in the base frame."""

    def __init__(self, heading_rad: float = 0.0) -> None:
        h = float(heading_rad)
        if not math.isfinite(h):
            raise ValueError(f"line frame heading must be finite; got {heading_rad!r}")
        self.heading_rad = h
        self.R = rot_z(h)

    # ---- base -> line -------------------------------------------------
    def vec_to_line(self, v: Any) -> np.ndarray:
        return self.R.T @ np.asarray(v, dtype=np.float64).reshape(3)

    def pos_to_line(self, p: Any) -> np.ndarray:
        """Position about the base origin (the rotation axis is the base's vertical)."""
        return self.vec_to_line(p)

    def quat_to_line(self, q_wxyz: Any) -> np.ndarray:
        """Tool orientation in the line frame, R.T * R_ee, as a [w, x, y, z] quaternion."""
        q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
        half = -0.5 * self.heading_rad  # Rz(-heading)
        qz = np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)
        return _quat_mul(qz, q)

    def rotvec_pose_to_line(self, tcp_pose6: Any) -> np.ndarray:
        """UR ``tcp_pose`` (x, y, z, rx, ry, rz) -> same layout in the line frame."""
        pose = np.asarray(tcp_pose6, dtype=np.float64).reshape(6)
        out = np.empty(6, dtype=np.float64)
        out[:3] = self.pos_to_line(pose[:3])
        out[3:] = _matrix_to_rotvec(self.R.T @ _rotvec_to_matrix(pose[3:]))
        return out

    def jacobian_to_line(self, jac: Any) -> np.ndarray:
        """Both 3-row blocks of a (6, N) Jacobian left-multiplied by R.T."""
        j = np.asarray(jac, dtype=np.float64)
        if j.ndim != 2 or j.shape[0] != 6:
            raise ValueError(f"jacobian must be shape (6, n); got {j.shape}")
        out = np.empty_like(j)
        out[:3] = self.R.T @ j[:3]
        out[3:] = self.R.T @ j[3:]
        return out

    def twist_to_line(self, xd6: Any) -> np.ndarray:
        x = np.asarray(xd6, dtype=np.float64).reshape(6)
        return np.concatenate([self.R.T @ x[:3], self.R.T @ x[3:]])

    # ---- line -> base -------------------------------------------------
    def vec_to_base(self, v: Any) -> np.ndarray:
        return self.R @ np.asarray(v, dtype=np.float64).reshape(3)

    def twist_to_base(self, xd6: Any) -> np.ndarray:
        x = np.asarray(xd6, dtype=np.float64).reshape(6)
        return np.concatenate([self.R @ x[:3], self.R @ x[3:]])

    def __repr__(self) -> str:
        return f"LineFrame(heading_rad={self.heading_rad!r})"


def reach_heading_rad(lift_axis_world: Any, outward_hint_xy: Any = None) -> float:
    """Heading (rad about +Z) of the reach direction implied by the shoulder_lift axis.

    The reach plane contains vertical and is perpendicular to the (horizontal) lift axis, so the
    reach direction is ``cross(z, lift_axis)`` up to sign. The sign is chosen so +line-X points AWAY
    from the base: along ``outward_hint_xy`` (the start tool point's base-frame XY) when given,
    otherwise the ``cross(z, lift_axis)`` sign as is.
    """
    a = np.asarray(lift_axis_world, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"lift axis must be finite; got {lift_axis_world!r}")
    d = np.cross(np.array([0.0, 0.0, 1.0]), a)
    n = float(np.linalg.norm(d[:2]))
    if n < 1e-6:
        raise ValueError(f"shoulder_lift axis {a.tolist()} is vertical: no reach direction")
    d = d[:2] / n
    if outward_hint_xy is not None:
        # Sign from the start tool point's projection ONTO the reach line (not its atan2: the flange is
        # offset from the reach plane, which would put the heading ~13 deg off at Goal 1). A projection
        # near zero (arm vertical) leaves the outward side undefined: refuse.
        h = np.asarray(outward_hint_xy, dtype=np.float64).reshape(-1)[:2]
        reach = float(d @ h)
        if abs(reach) < 0.05:
            raise ValueError(
                f"tool point projection onto the reach line is {reach:+.3f} m (< 0.05 m): the arm is "
                "(nearly) vertical, so the outward reach direction is undefined; refusing the line frame"
            )
        if reach < 0.0:
            d = -d
    return float(math.atan2(d[1], d[0]))


def _record(enabled: bool, rad: float, source: str) -> dict[str, Any]:
    return {
        "enabled": bool(enabled),
        "heading_rad": float(rad),
        "heading_deg": float(math.degrees(rad)),
        "source": source,
    }


def line_frame_from_section(
    section: Any, lift_axis_world: Any = None, outward_hint_xy: Any = None
) -> tuple["LineFrame | None", dict[str, Any]]:
    """Parse ``controller.line_frame``. Returns ``(frame_or_None, summary_record)``.

    ``None`` / ``{enabled: false}`` -> ``(None, record)``. Keys: ``enabled`` (bool, default false) and
    ``heading`` (``"start_reach"`` or degrees). Unknown keys are refused. ``lift_axis_world`` is
    needed only for ``heading: start_reach``.
    """
    if section is None:
        return None, _record(False, 0.0, "off")
    if not isinstance(section, Mapping):
        raise ValueError(f"controller.line_frame must be a mapping; got {section!r}")
    unknown = set(section) - LINE_FRAME_KEYS
    if unknown:
        raise ValueError(f"unknown controller.line_frame keys {sorted(unknown)}; allowed {sorted(LINE_FRAME_KEYS)}")
    enabled = section.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"controller.line_frame.enabled must be a bool; got {enabled!r}")
    if not enabled:
        return None, _record(False, 0.0, "off")
    heading = section.get("heading", HEADING_START_REACH)
    if isinstance(heading, str):
        if heading != HEADING_START_REACH:
            raise ValueError(f"controller.line_frame.heading must be 'start_reach' or degrees; got {heading!r}")
        if lift_axis_world is None:
            raise ValueError("controller.line_frame.heading 'start_reach' needs the start shoulder_lift axis")
        rad = reach_heading_rad(lift_axis_world, outward_hint_xy)
        source = HEADING_START_REACH
    elif isinstance(heading, bool) or not isinstance(heading, (int, float)) or not math.isfinite(float(heading)):
        raise ValueError(f"controller.line_frame.heading must be 'start_reach' or degrees; got {heading!r}")
    else:
        rad = math.radians(float(heading))
        source = "degrees"
    return LineFrame(rad), _record(True, rad, source)
