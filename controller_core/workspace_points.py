"""Robot body and pendulum points for the workspace volume, from forward kinematics.

Numpy + stdlib only (no MuJoCo, no Pinocchio), so the same code runs in the sim, in every
real motion loop (including the URScript supervisor and the moveJ/servoL CLIs, which have
no local dynamics model) and on the robot PC.

Kinematics: :class:`UR5eForwardKinematics` reads the body chain of the MJCF the local
dynamics model uses (``assets/ur5e_torque/ur5e_torque.xml``: body ``pos``/``quat``, hinge
joint axes with MJCF default-class inheritance) once at construction and evaluates world
frames of every arm body plus the flange (``attachment_site``) in numpy. World frame = the
MuJoCo world = the UR base frame RTDE reports in.

Point set: every point is a ball (centre, radius) attached to one rigid frame. The
workspace volume is an intersection of half-spaces, i.e. CONVEX, and a point passes only if
its whole ball is inside. Since a convex set that contains two balls contains their convex
hull, checking the balls of one link bounds the convex hull of those balls -- a tapered
capsule along the link. Each link's balls below were sized (LP, then ceil to 1 mm + 2 mm
slack) so that every visual-mesh vertex of the link lies inside the convex hull of that
link's balls; a mesh lies inside the convex hull of its vertices, so the whole link mesh is
inside the checked region. Coverage is re-measured in ``tests/mujoco/test_workspace_points_fk.py``.

Not covered (by design): ``base`` and ``shoulder_link`` -- they do not move relative to the
base except a rotation about the base's vertical axis; a keep-in volume is about where the
arm can REACH.

Pendulum (only when a ``pendulum:`` config section is present): the rig is
``assets/ur5e_pendulum/pendulum_attachment_realrod.xml``: tool-changer stack on the flange
up to flange-z 0.0445 m, then a hub cylinder of radius 0.020 m running 0.12 m along flange
+X (= the hinge axis), then the rod (0.12 m, radius 0.004 m) rotating about the hinge axis.
The rod direction is ``Rot(hinge_axis, theta) @ rod_direction_at_zero`` in the flange frame,
with ``theta`` the SIM hinge angle (MuJoCo hinge qpos; on the real rig
``PendulumCalibration.theta_sim(counts)``). Points: ``pendulum_hub_root`` (covers the tool
changer and the hub start), ``pendulum_hub_end`` (the hinge-axis point where the rod is
clamped), and ``pendulum_tip`` whose radius adds the encoder zero uncertainty
``L * encoder_zero_uncertainty_rad`` and the rod radius. The rod between hub end and tip is
covered by the convex hull of those two balls. When ``theta`` is unknown (no encoder sample
yet) the tip is replaced by ``pendulum_sweep``: a ball of radius ``L + rod radius + slack``
centred on the hub end, which contains every rod position -- never a skip.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .workspace_volume import WorkspacePointSet

DEFAULT_UR5E_MJCF = Path(__file__).resolve().parents[1] / "assets" / "ur5e_torque" / "ur5e_torque.xml"
DEFAULT_FLANGE_SITE = "attachment_site"
#: Frame name of the flange (the ``attachment_site`` frame) in :meth:`UR5eForwardKinematics.frames`.
FLANGE_FRAME = "flange"
UR5E_JOINT_ORDER = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
_UNSUPPORTED_ORIENTATION_ATTRS = ("euler", "axisangle", "xyaxes", "zaxis")

Frame = tuple[np.ndarray, np.ndarray]  # (position (3,), rotation (3, 3)), world frame


def _vec(text: str | None, default: tuple[float, ...]) -> np.ndarray:
    if text is None:
        return np.asarray(default, dtype=np.float64)
    return np.asarray([float(v) for v in text.split()], dtype=np.float64)


def _quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        raise ValueError(f"zero quaternion in MJCF: {q.tolist()}")
    w, x, y, z = q / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _skew(a: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def axis_angle_matrix(axis, angle: float) -> np.ndarray:
    """Rotation by ``angle`` about the unit ``axis`` (Rodrigues)."""
    k = np.asarray(axis, dtype=np.float64).reshape(3)
    k = k / float(np.linalg.norm(k))
    K = _skew(k)
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _mm(a: tuple, b: tuple) -> tuple:
    """Row-major 3x3 product of two 9-tuples."""
    return (
        a[0] * b[0] + a[1] * b[3] + a[2] * b[6], a[0] * b[1] + a[1] * b[4] + a[2] * b[7], a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
        a[3] * b[0] + a[4] * b[3] + a[5] * b[6], a[3] * b[1] + a[4] * b[4] + a[5] * b[7], a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
        a[6] * b[0] + a[7] * b[3] + a[8] * b[6], a[6] * b[1] + a[7] * b[4] + a[8] * b[7], a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
    )


def _mv_add(a: tuple, v: tuple, p: tuple) -> tuple:
    """``p + a @ v`` with ``a`` a row-major 9-tuple."""
    return (
        p[0] + a[0] * v[0] + a[1] * v[1] + a[2] * v[2],
        p[1] + a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
        p[2] + a[6] * v[0] + a[7] * v[1] + a[8] * v[2],
    )


def _t(a: tuple) -> tuple:
    return (a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8])


def _check_orientation_attrs(elem: ET.Element, what: str) -> None:
    bad = [a for a in _UNSUPPORTED_ORIENTATION_ATTRS if a in elem.attrib]
    if bad:
        raise ValueError(f"{what}: orientation attribute(s) {bad} not supported by the numpy FK (use quat)")


def _joint_defaults(root: ET.Element) -> dict[str, dict[str, str]]:
    """Merged ``<joint>`` default attributes per default class (nested classes inherit)."""
    out: dict[str, dict[str, str]] = {}

    def walk(elem: ET.Element, inherited: dict[str, str], name: str) -> None:
        merged = dict(inherited)
        for child in elem:
            if child.tag == "joint":
                merged.update(child.attrib)
        out[name] = merged
        for child in elem:
            if child.tag == "default":
                walk(child, merged, child.get("class", name))

    for top in root.findall("default"):
        walk(top, {}, top.get("class", "main"))
    out.setdefault("main", {})
    return out


@dataclass(frozen=True)
class _BodySpec:
    name: str
    parent: int  # index into the body list, -1 = world
    pos: np.ndarray
    rot: np.ndarray
    joint_index: int  # index into q, -1 = welded
    joint_axis: np.ndarray | None
    joint_pos: np.ndarray | None
    joint_ref: float


class UR5eForwardKinematics:
    """World frames of the arm bodies and the flange from joint angles (numpy only)."""

    def __init__(
        self,
        mjcf_path: str | Path = DEFAULT_UR5E_MJCF,
        *,
        flange_site: str = DEFAULT_FLANGE_SITE,
        joint_order: tuple[str, ...] = UR5E_JOINT_ORDER,
    ) -> None:
        mjcf_path = Path(mjcf_path)
        if not mjcf_path.exists():
            raise FileNotFoundError(f"MJCF not found: {mjcf_path}")
        root = ET.parse(mjcf_path).getroot()
        defaults = _joint_defaults(root)
        worldbody = root.find("worldbody")
        if worldbody is None:
            raise ValueError(f"{mjcf_path}: no <worldbody>")
        bodies: list[_BodySpec] = []
        joint_names: list[str] = []
        site_spec: list[tuple[int, np.ndarray, np.ndarray]] = []

        def walk(elem: ET.Element, parent: int, childclass: str) -> None:
            for body in elem.findall("body"):
                name = body.get("name") or f"body{len(bodies)}"
                _check_orientation_attrs(body, f"body {name!r}")
                cls = body.get("childclass", childclass)
                joints = body.findall("joint")
                if len(joints) > 1:
                    raise ValueError(f"body {name!r} has {len(joints)} joints; the numpy FK supports one hinge")
                j_idx, axis, jpos, ref = -1, None, None, 0.0
                if joints:
                    j = joints[0]
                    attrs = dict(defaults.get(j.get("class", cls), defaults["main"]))
                    attrs.update(j.attrib)
                    if attrs.get("type", "hinge") != "hinge":
                        raise ValueError(f"joint {attrs.get('name')!r}: only hinge joints are supported")
                    axis = _vec(attrs.get("axis"), (0.0, 0.0, 1.0))
                    axis = axis / float(np.linalg.norm(axis))
                    jpos = _vec(attrs.get("pos"), (0.0, 0.0, 0.0))
                    ref = float(attrs.get("ref", 0.0))
                    j_idx = len(joint_names)
                    joint_names.append(str(attrs.get("name")))
                bodies.append(
                    _BodySpec(
                        name=name,
                        parent=parent,
                        pos=_vec(body.get("pos"), (0.0, 0.0, 0.0)),
                        rot=_quat_wxyz_to_matrix(_vec(body.get("quat"), (1.0, 0.0, 0.0, 0.0))),
                        joint_index=j_idx,
                        joint_axis=axis,
                        joint_pos=jpos,
                        joint_ref=ref,
                    )
                )
                me = len(bodies) - 1
                for site in body.findall("site"):
                    if site.get("name") == flange_site:
                        _check_orientation_attrs(site, f"site {flange_site!r}")
                        site_spec.append(
                            (
                                me,
                                _vec(site.get("pos"), (0.0, 0.0, 0.0)),
                                _quat_wxyz_to_matrix(_vec(site.get("quat"), (1.0, 0.0, 0.0, 0.0))),
                            )
                        )
                walk(body, me, cls)

        walk(worldbody, -1, "main")
        if tuple(joint_names) != tuple(joint_order):
            raise ValueError(f"{mjcf_path}: joint order {joint_names} != expected {list(joint_order)}")
        if len(site_spec) != 1:
            raise ValueError(f"{mjcf_path}: expected exactly one site {flange_site!r}, found {len(site_spec)}")
        self.mjcf_path = mjcf_path
        self.n_joints = len(joint_names)
        self._bodies = tuple(bodies)
        self._site_body, self._site_pos, self._site_rot = site_spec[0]
        self.body_names = tuple(b.name for b in bodies)
        # Hot-path precomputation, plain Python floats (3x3 numpy calls cost more than the
        # arithmetic at this size). With K the joint axis' skew matrix,
        # rot @ Rot(axis, a) = A0 + sin(a) A1 + (1 - cos(a)) A2.
        self._py: list[tuple] = []
        for b in bodies:
            if b.joint_index >= 0:
                K = _skew(b.joint_axis)
                A1, A2 = b.rot @ K, b.rot @ (K @ K)
                jp = tuple(float(v) for v in (b.joint_pos if b.joint_pos is not None else np.zeros(3)))
            else:
                A1 = A2 = np.zeros((3, 3))
                jp = (0.0, 0.0, 0.0)
            self._py.append(
                (
                    b.parent,
                    tuple(float(v) for v in b.pos),
                    tuple(float(v) for v in b.rot.reshape(-1)),
                    tuple(float(v) for v in A1.reshape(-1)),
                    tuple(float(v) for v in A2.reshape(-1)),
                    b.joint_index,
                    float(b.joint_ref),
                    jp if any(jp) else None,
                )
            )
        self._site_py = (tuple(float(v) for v in self._site_pos), tuple(float(v) for v in self._site_rot.reshape(-1)))
        self.frame_names = self.body_names + (FLANGE_FRAME,)

    def frames_py(self, q) -> tuple[list[tuple], list[tuple]]:
        """Hot path: world positions (3-tuples) and row-major rotations (9-tuples) of every
        body in ``body_names`` order followed by the flange (``frame_names`` order)."""
        if len(q) != self.n_joints:
            raise ValueError(f"q must have {self.n_joints} entries; got {len(q)}")
        qf = [float(v) for v in q]
        ps: list[tuple] = []
        rs: list[tuple] = []
        sin, cos = math.sin, math.cos
        for parent, pos, A0, A1, A2, jidx, ref, jp in self._py:
            if jidx >= 0:
                a = qf[jidx] - ref
                s = sin(a)
                c = 1.0 - cos(a)
                L = (
                    A0[0] + s * A1[0] + c * A2[0], A0[1] + s * A1[1] + c * A2[1], A0[2] + s * A1[2] + c * A2[2],
                    A0[3] + s * A1[3] + c * A2[3], A0[4] + s * A1[4] + c * A2[4], A0[5] + s * A1[5] + c * A2[5],
                    A0[6] + s * A1[6] + c * A2[6], A0[7] + s * A1[7] + c * A2[7], A0[8] + s * A1[8] + c * A2[8],
                )
            else:
                L = A0
            if parent < 0:
                p, R = pos, L
            else:
                p = _mv_add(rs[parent], pos, ps[parent])
                R = _mm(rs[parent], L)
            if jp is not None:
                # rotation about an axis through joint_pos (body frame): p += R_before (jp - Rj jp),
                # R_before = R_parent @ A0, Rj = A0^T @ L
                rb = A0 if parent < 0 else _mm(rs[parent], A0)
                rj = _mm(_t(A0), L)
                rjjp = _mv_add(rj, jp, (0.0, 0.0, 0.0))
                p = _mv_add(rb, (jp[0] - rjjp[0], jp[1] - rjjp[1], jp[2] - rjjp[2]), p)
            ps.append(p)
            rs.append(R)
        sp, sr = self._site_py
        pb, rb = ps[self._site_body], rs[self._site_body]
        ps.append(_mv_add(rb, sp, pb))
        rs.append(_mm(rb, sr))
        return ps, rs

    def frames(self, q) -> dict[str, Frame]:
        """World ``(position, rotation)`` of every body and of ``"flange"`` at ``q`` (numpy)."""
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        ps, rs = self.frames_py(q.tolist())
        return {
            name: (np.asarray(p, dtype=np.float64), np.asarray(r, dtype=np.float64).reshape(3, 3))
            for name, p, r in zip(self.frame_names, ps, rs)
        }

    def flange(self, q) -> Frame:
        return self.frames(q)[FLANGE_FRAME]


# ------------------------------------------------------------------------------------------
# Point set
# ------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class BodyPoint:
    """A ball of ``radius_m`` at ``offset`` (metres, in ``frame``'s local coordinates)."""

    name: str
    frame: str
    offset: tuple[float, float, float]
    radius_m: float


#: Default UR5e arm points (body frames of ``assets/ur5e_torque/ur5e_torque.xml``). Two balls per
#: link; the convex hull of each pair contains every visual-mesh vertex of that link (radii from
#: an LP over the menagerie meshes, ceil to 1 mm, + 2 mm slack). Measured coverage (max vertex
#: distance outside the hull, negative = inside): upper_arm -2.1 mm, forearm -2.9 mm,
#: wrist_1 -5.6 mm, wrist_2 -6.2 mm, wrist_3 -4.1 mm, tool-changer stack -3.1 mm.
DEFAULT_UR5E_BODY_POINTS: tuple[BodyPoint, ...] = (
    BodyPoint("upper_arm_shoulder", "upper_arm_link", (0.0, 0.0, 0.0), 0.089),
    BodyPoint("upper_arm_elbow", "upper_arm_link", (0.0, 0.0, 0.425), 0.099),
    BodyPoint("forearm_elbow", "forearm_link", (0.0, 0.0, 0.0), 0.082),
    BodyPoint("forearm_wrist", "forearm_link", (0.0, 0.0, 0.392), 0.068),
    BodyPoint("wrist_1_inner", "wrist_1_link", (0.0, 0.06, 0.0), 0.041),
    BodyPoint("wrist_1_outer", "wrist_1_link", (0.0, 0.127, 0.0), 0.077),
    BodyPoint("wrist_2_inner", "wrist_2_link", (0.0, 0.0, 0.06), 0.058),
    BodyPoint("wrist_2_outer", "wrist_2_link", (0.0, 0.0, 0.1), 0.071),
    BodyPoint("wrist_3_inner", "wrist_3_link", (0.0, 0.06, 0.0), 0.049),
    # Flange centre (attachment_site origin); also the bottom of the tool-changer stack.
    BodyPoint("flange", FLANGE_FRAME, (0.0, 0.0, 0.0), 0.038),
)

#: Pendulum config keys (``pendulum:`` section) read by :meth:`PendulumGeometry.from_section`.
PENDULUM_GEOMETRY_KEYS = (
    "hub_root_in_flange_m",
    "hinge_axis_in_flange",
    "hub_length_m",
    "hub_radius_m",
    "tool_radius_m",
    "rod_length_m",
    "rod_radius_m",
    "rod_direction_at_zero_in_flange",
    "encoder_zero_uncertainty_rad",
    "point_slack_m",
)


@dataclass(frozen=True)
class PendulumGeometry:
    """Pendulum geometry in the FLANGE frame. Defaults = ``pendulum_attachment_realrod.xml``.

    ``pendulum:`` YAML keys (all optional, defaults below):

    * ``hub_root_in_flange_m`` [0, 0, 0.0445]: hinge-axis point at the top of the tool-changer stack.
    * ``hinge_axis_in_flange`` [1, 0, 0]: hinge axis (= hub axis) direction.
    * ``hub_length_m`` 0.12: hub root -> rod clamp, along the hinge axis.
    * ``hub_radius_m`` 0.020: hub cylinder radius.
    * ``tool_radius_m`` 0.044: ball at the hub root covering the tool-changer stack top.
    * ``rod_length_m`` 0.12: hinge axis -> tip (``pendulum_tip_site``).
    * ``rod_radius_m`` 0.004.
    * ``rod_direction_at_zero_in_flange`` [0, 0, 1]: rod direction at sim theta = 0.
    * ``encoder_zero_uncertainty_rad`` 2 deg: zero-offset error of theta; adds ``L * delta`` to the tip radius.
    * ``point_slack_m`` 0.002: added to the hub-end, tip and sweep radii.
    """

    hub_root_in_flange_m: tuple[float, float, float] = (0.0, 0.0, 0.0445)
    hinge_axis_in_flange: tuple[float, float, float] = (1.0, 0.0, 0.0)
    hub_length_m: float = 0.12
    hub_radius_m: float = 0.020
    tool_radius_m: float = 0.044
    rod_length_m: float = 0.12
    rod_radius_m: float = 0.004
    rod_direction_at_zero_in_flange: tuple[float, float, float] = (0.0, 0.0, 1.0)
    encoder_zero_uncertainty_rad: float = math.radians(2.0)
    point_slack_m: float = 0.002

    def __post_init__(self) -> None:
        for name in ("hub_root_in_flange_m", "hinge_axis_in_flange", "rod_direction_at_zero_in_flange"):
            v = np.asarray(getattr(self, name), dtype=np.float64).reshape(-1)
            if v.shape != (3,) or not np.all(np.isfinite(v)):
                raise ValueError(f"pendulum.{name} must be 3 finite numbers; got {getattr(self, name)!r}")
        for name in ("hinge_axis_in_flange", "rod_direction_at_zero_in_flange"):
            if float(np.linalg.norm(getattr(self, name))) < 1e-9:
                raise ValueError(f"pendulum.{name} must be non-zero")
        a = np.asarray(self.hinge_axis_in_flange, dtype=np.float64)
        r = np.asarray(self.rod_direction_at_zero_in_flange, dtype=np.float64)
        if abs(float(a @ r)) / (np.linalg.norm(a) * np.linalg.norm(r)) > 1e-6:
            raise ValueError("pendulum.rod_direction_at_zero_in_flange must be perpendicular to hinge_axis_in_flange")
        for name in ("hub_length_m", "hub_radius_m", "tool_radius_m", "rod_length_m", "rod_radius_m",
                     "encoder_zero_uncertainty_rad", "point_slack_m"):
            v = float(getattr(self, name))
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"pendulum.{name} must be finite and >= 0; got {v!r}")
        if float(self.rod_length_m) <= 0.0:
            raise ValueError("pendulum.rod_length_m must be > 0")

    @classmethod
    def from_section(cls, section: Mapping[str, Any] | None) -> "PendulumGeometry":
        section = dict(section or {})
        kw: dict[str, Any] = {}
        for key in PENDULUM_GEOMETRY_KEYS:
            if section.get(key) is None:
                continue
            raw = section[key]
            if key in ("hub_root_in_flange_m", "hinge_axis_in_flange", "rod_direction_at_zero_in_flange"):
                kw[key] = tuple(float(v) for v in raw)
            else:
                kw[key] = float(raw)
        return cls(**kw)

    @property
    def tip_radius_m(self) -> float:
        return float(self.rod_radius_m + self.rod_length_m * self.encoder_zero_uncertainty_rad + self.point_slack_m)

    @property
    def sweep_radius_m(self) -> float:
        return float(self.rod_length_m + self.rod_radius_m + self.point_slack_m)

    @property
    def hub_end_radius_m(self) -> float:
        return float(max(self.hub_radius_m, self.rod_radius_m) + self.point_slack_m)


class WorkspacePointModel:
    """Named balls (centre, radius) for the workspace volume at a joint configuration."""

    def __init__(
        self,
        kinematics: UR5eForwardKinematics | None = None,
        *,
        body_points: tuple[BodyPoint, ...] = DEFAULT_UR5E_BODY_POINTS,
        pendulum: PendulumGeometry | None = None,
    ) -> None:
        self.kinematics = kinematics if kinematics is not None else UR5eForwardKinematics()
        frame_index = {name: i for i, name in enumerate(self.kinematics.frame_names)}
        names = [bp.name for bp in body_points]
        if len(set(names)) != len(names):
            raise ValueError(f"body point names must be unique; got {names}")
        for bp in body_points:
            if bp.frame not in frame_index:
                raise ValueError(f"body point {bp.name!r}: unknown frame {bp.frame!r}")
            if not (math.isfinite(bp.radius_m) and bp.radius_m >= 0.0):
                raise ValueError(f"body point {bp.name!r}: radius must be finite and >= 0")
        self.body_points = tuple(body_points)
        self._body_py = [
            (frame_index[bp.frame], tuple(float(v) for v in bp.offset)) for bp in self.body_points
        ]
        self._flange_index = frame_index[FLANGE_FRAME]
        self.pendulum = pendulum
        body_names = tuple(bp.name for bp in self.body_points)
        body_radii = tuple(float(bp.radius_m) for bp in self.body_points)
        if pendulum is None:
            self._names_known = self._names_unknown = body_names
            self._radii_known = self._radii_unknown = np.asarray(body_radii, dtype=np.float64)
        else:
            axis = np.asarray(pendulum.hinge_axis_in_flange, dtype=np.float64)
            axis = axis / float(np.linalg.norm(axis))
            rod0 = np.asarray(pendulum.rod_direction_at_zero_in_flange, dtype=np.float64)
            rod0 = rod0 / float(np.linalg.norm(rod0))
            hub_root = np.asarray(pendulum.hub_root_in_flange_m, dtype=np.float64)
            self._hub_root = tuple(float(v) for v in hub_root)
            self._hub_end = tuple(float(v) for v in hub_root + float(pendulum.hub_length_m) * axis)
            self._rod0 = tuple(float(v) for v in rod0)
            self._rod_cross = tuple(float(v) for v in np.cross(axis, rod0))
            pend_names = ("pendulum_hub_root", "pendulum_hub_end")
            pend_radii = (float(max(pendulum.tool_radius_m, pendulum.hub_radius_m)), pendulum.hub_end_radius_m)
            self._names_known = body_names + pend_names + ("pendulum_tip",)
            self._names_unknown = body_names + pend_names + ("pendulum_sweep",)
            self._radii_known = np.asarray(body_radii + pend_radii + (pendulum.tip_radius_m,), dtype=np.float64)
            self._radii_unknown = np.asarray(body_radii + pend_radii + (pendulum.sweep_radius_m,), dtype=np.float64)

    def rod_direction_in_flange(self, theta: float) -> np.ndarray:
        """Unit rod direction (hub end -> tip) in the flange frame at sim hinge angle ``theta``."""
        if self.pendulum is None:
            raise ValueError("no pendulum geometry configured")
        # Rodrigues with k = hinge axis and rod0 perpendicular to k: R v = v cos + (k x v) sin
        c, s = math.cos(theta), math.sin(theta)
        return np.asarray([self._rod0[i] * c + self._rod_cross[i] * s for i in range(3)], dtype=np.float64)

    def point_set(self, q, theta: float | None = None) -> WorkspacePointSet:
        """Hot path: every ball at joint angles ``q`` and sim hinge angle ``theta``
        (``None`` or non-finite = unknown -> ``pendulum_sweep`` instead of ``pendulum_tip``)."""
        ps, rs = self.kinematics.frames_py(q)
        pts = [_mv_add(rs[fi], off, ps[fi]) for fi, off in self._body_py]
        known = theta is not None and math.isfinite(float(theta))
        if self.pendulum is not None:
            pf, rf = ps[self._flange_index], rs[self._flange_index]
            pts.append(_mv_add(rf, self._hub_root, pf))
            hub_end = _mv_add(rf, self._hub_end, pf)
            pts.append(hub_end)
            if known:
                th = float(theta)
                c, s = math.cos(th), math.sin(th)
                L = float(self.pendulum.rod_length_m)
                d = tuple(L * (self._rod0[i] * c + self._rod_cross[i] * s) for i in range(3))
                pts.append(_mv_add(rf, d, hub_end))
            else:
                pts.append(hub_end)
        if known or self.pendulum is None:
            names, radii = self._names_known, self._radii_known
        else:
            names, radii = self._names_unknown, self._radii_unknown
        return WorkspacePointSet(names=names, positions=np.asarray(pts, dtype=np.float64), radii=radii)

    def points(self, q, theta: float | None = None) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        """``(points, radii)`` dicts at joint angles ``q`` and sim hinge angle ``theta``."""
        return self.point_set(q, theta).as_dicts()

    def flange(self, q) -> Frame:
        return self.kinematics.flange(q)


def interpolate_joint_path(q_start, q_end, max_step_rad: float = math.radians(1.0)) -> np.ndarray:
    """Linear joint-space path from ``q_start`` to ``q_end`` (both included) with every
    joint's step <= ``max_step_rad``. moveJ interpolates linearly in joint space."""
    a = np.asarray(q_start, dtype=np.float64).reshape(-1)
    b = np.asarray(q_end, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"q_start/q_end shapes differ: {a.shape} vs {b.shape}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("q_start/q_end must be finite")
    if not (math.isfinite(max_step_rad) and max_step_rad > 0.0):
        raise ValueError("max_step_rad must be > 0")
    n = max(1, int(math.ceil(float(np.max(np.abs(b - a))) / float(max_step_rad))))
    s = np.linspace(0.0, 1.0, n + 1)
    return a[None, :] + s[:, None] * (b - a)[None, :]
