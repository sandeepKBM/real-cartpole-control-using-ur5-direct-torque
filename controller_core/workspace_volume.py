"""Absolute keep-in workspace volume (simulator-independent, numpy only).

A volume is an intersection of half-spaces in the ROBOT BASE frame -- the
frame RTDE ``getActualTCPPose()`` reports in and the frame of the MuJoCo
``ee_pos`` (sim world == UR base frame). Each plane keeps the points ``p``
with ``normal . p <= offset_m``; ``margin_m`` shrinks every plane inward by
the same distance. A point is inside when, for every plane,

    clearance = offset_m - margin_m - normal . p - radius >= 0

``radius`` is an optional per-point uncertainty (a ball around the point
must stay inside), used when only a bound on a point's position is known.

Normals are normalized on load together with their offsets, so the region is
exactly the one written in the config and every clearance is a true distance
in metres.

YAML schema (under a ``safety:`` section)::

    workspace_volume:
      frame: base            # optional; only "base" is accepted
      margin_m: 0.02         # optional, default 0.0
      planes:
        - {name: floor,  normal: [0, 0, -1], offset_m: -0.05}   # keep z >= 0.05
        - {name: x_max,  normal: [1, 0, 0],  offset_m: 0.40}    # keep x <= 0.40

An absent/null section, an empty mapping, or an empty ``planes`` list means
"no volume configured" (:func:`workspace_volume_from_section` returns
``None``) and the check is off.

Second kind, ``x_line_cylinder`` (:class:`XLineCylinderVolume`): a finite cylinder whose axis is
the base-frame X line through the TOOL POINT measured at run start. Only the tool point is
checked (no body or pendulum balls)::

    workspace_volume:
      kind: x_line_cylinder
      radius_m: 0.10             # sqrt((y-y0)^2 + (z-z0)^2) <= radius_m
      x_half_length_m: 0.40      # |x - x0| <= x_half_length_m
      anchor: start_tool_point   # (x0, y0, z0) = tool point at run start
      points: [tool]             # only the tool point is checked

The tool point is the flange origin (``attachment_site`` in the sim, the ``flange`` FK point of
the real loops). ``kind: planes`` is the default and is the form above.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

WORKSPACE_FRAME_BASE = "base"
_ALLOWED_FRAMES = frozenset({WORKSPACE_FRAME_BASE})
_ALLOWED_SECTION_KEYS = frozenset({"frame", "margin_m", "planes"})
_ALLOWED_CYLINDER_KEYS = frozenset({"kind", "frame", "radius_m", "x_half_length_m", "anchor", "points"})
KIND_PLANES = "planes"
KIND_X_LINE_CYLINDER = "x_line_cylinder"
ANCHOR_START_TOOL_POINT = "start_tool_point"
#: Names under which the tool point appears in a checked point set, in preference order: an
#: explicit ``tool``, the FK ``flange`` point (every real loop and the sim point model), and the
#: monitor's default ``tcp`` (end-effector position, used when no FK point set is supplied).
TOOL_POINT_NAMES = ("tool", "flange", "tcp")
_ALLOWED_PLANE_KEYS = frozenset({"name", "normal", "offset_m"})


@dataclass(frozen=True)
class HalfSpace:
    """Keep ``normal . p <= offset_m``. ``normal`` is unit length."""

    name: str
    normal: tuple[float, float, float]
    offset_m: float

    @classmethod
    def from_raw(cls, name: Any, normal: Any, offset_m: Any) -> "HalfSpace":
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"workspace plane name must be a non-empty string; got {name!r}")
        n = np.asarray(normal, dtype=np.float64).reshape(-1)
        if n.shape != (3,) or not np.all(np.isfinite(n)):
            raise ValueError(f"workspace plane {name!r}: normal must be 3 finite numbers; got {normal!r}")
        norm = float(np.linalg.norm(n))
        if norm < 1e-9:
            raise ValueError(f"workspace plane {name!r}: normal must be non-zero")
        off = float(offset_m)
        if not math.isfinite(off):
            raise ValueError(f"workspace plane {name!r}: offset_m must be finite; got {offset_m!r}")
        unit = n / norm
        return cls(
            name=name.strip(),
            normal=(float(unit[0]), float(unit[1]), float(unit[2])),
            offset_m=off / norm,
        )


@dataclass(frozen=True)
class WorkspaceCheckResult:
    ok: bool
    reason: str = ""
    #: Smallest clearance over every (point, plane); ``inf`` when nothing was checked.
    min_clearance_m: float = math.inf
    #: ``clearances[point][plane]`` in metres (negative = outside).
    clearances: dict[str, dict[str, float]] = field(default_factory=dict)
    worst_point: str | None = None
    worst_plane: str | None = None


@dataclass(frozen=True)
class WorkspaceVolume:
    planes: tuple[HalfSpace, ...]
    margin_m: float = 0.0
    frame: str = WORKSPACE_FRAME_BASE

    def __post_init__(self) -> None:
        if not self.planes:
            raise ValueError("WorkspaceVolume needs at least one plane (use None for 'no volume')")
        names = [p.name for p in self.planes]
        if len(set(names)) != len(names):
            raise ValueError(f"workspace plane names must be unique; got {names}")
        if not math.isfinite(float(self.margin_m)) or float(self.margin_m) < 0.0:
            raise ValueError(f"workspace margin_m must be finite and >= 0; got {self.margin_m!r}")
        if self.frame not in _ALLOWED_FRAMES:
            raise ValueError(f"workspace frame must be one of {sorted(_ALLOWED_FRAMES)}; got {self.frame!r}")

    def _plane_arrays(self) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
        cached = self.__dict__.get("_plane_cache")
        if cached is None:
            cached = (
                np.asarray([p.normal for p in self.planes], dtype=np.float64),
                np.asarray([p.offset_m for p in self.planes], dtype=np.float64),
                tuple(p.name for p in self.planes),
            )
            object.__setattr__(self, "_plane_cache", cached)
        return cached

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "margin_m": float(self.margin_m),
            "planes": [
                {"name": p.name, "normal": list(p.normal), "offset_m": float(p.offset_m)} for p in self.planes
            ],
        }

    def check(
        self,
        points: "Mapping[str, Any] | WorkspacePointSet",
        radii: Mapping[str, float] | None = None,
    ) -> WorkspaceCheckResult:
        """Check every named point against every plane.

        ``points`` is a ``{name: xyz}`` mapping (``radii`` optional per point) or a
        :class:`WorkspacePointSet` (carries its own radii; ``radii`` must be None). The
        point-set form is the per-cycle fast path: ``clearances`` is filled only for the
        points that crossed a plane.

        A non-finite point is a violation (fail closed), never silently skipped.
        """
        if isinstance(points, WorkspacePointSet):
            if radii is not None:
                raise ValueError("a WorkspacePointSet carries its own radii; pass radii=None")
            return self._check_arrays(points.names, points.positions, points.radii, full=False)
        radii = radii or {}
        names = tuple(points.keys())
        if not names:
            return WorkspaceCheckResult(ok=True)
        rows: list[np.ndarray] = []
        for k in names:
            p = np.asarray(points[k], dtype=np.float64).reshape(-1)
            if p.shape != (3,):
                raise ValueError(f"workspace point {k!r} must have 3 coordinates; got shape {p.shape}")
            rows.append(p)
        r = np.asarray([float(radii.get(k, 0.0)) for k in names], dtype=np.float64)
        return self._check_arrays(names, np.asarray(rows), r, full=True)

    def _check_arrays(self, names, P: np.ndarray, r: np.ndarray, *, full: bool) -> WorkspaceCheckResult:
        names = tuple(names)
        if not names:
            return WorkspaceCheckResult(ok=True)
        P = np.asarray(P, dtype=np.float64)
        r = np.asarray(r, dtype=np.float64).reshape(-1)
        if P.shape != (len(names), 3) or r.shape != (len(names),):
            raise ValueError(f"point set shapes {P.shape}/{r.shape} do not match {len(names)} names")
        bad_r = ~np.isfinite(r) | (r < 0.0)
        if np.any(bad_r):
            i = int(np.argmax(bad_r))
            raise ValueError(f"workspace radius for {names[i]!r} must be finite and >= 0; got {float(r[i])!r}")
        normals, offsets, plane_names = self._plane_arrays()
        finite = np.all(np.isfinite(P), axis=1)
        all_finite = bool(np.all(finite))
        P_eval = P if all_finite else np.where(finite[:, None], P, 0.0)
        C = (offsets - float(self.margin_m))[None, :] - P_eval @ normals.T - r[:, None]
        if not all_finite:
            C[~finite, :] = -math.inf
        flat = int(np.argmin(C))
        i_min, j_min = divmod(flat, C.shape[1])
        min_c = float(C[i_min, j_min])
        clearances: dict[str, dict[str, float]] = {}
        reasons: list[str] = []
        worst_point, worst_plane = names[i_min], plane_names[j_min]
        if full or min_c < 0.0:
            rows = C.tolist()
            for i, k in enumerate(names):
                row = rows[i]
                if full or min(row) < 0.0:
                    clearances[k] = dict(zip(plane_names, row))
                if not finite[i]:
                    reasons.append(f"workspace: {k} position is non-finite")
                    continue
                for j, c in enumerate(row):
                    if c < 0.0:
                        reasons.append(f"workspace: {k} crossed {plane_names[j]} by {-c:.4f} m")
            if not all_finite:
                # report the LAST non-finite point as the worst (legacy behaviour)
                last_bad = max(i for i in range(len(names)) if not finite[i])
                worst_point, worst_plane = names[last_bad], plane_names[0]
        return WorkspaceCheckResult(
            ok=not reasons,
            reason="; ".join(reasons),
            min_clearance_m=min_c,
            clearances=clearances,
            worst_point=worst_point,
            worst_plane=worst_plane,
        )


@dataclass(frozen=True)
class WorkspacePointSet:
    """Balls to check, as arrays: ``positions`` (k, 3) in the base frame, ``radii`` (k,)."""

    names: tuple[str, ...]
    positions: np.ndarray
    radii: np.ndarray

    def as_dicts(self) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        pos = np.asarray(self.positions, dtype=np.float64)
        return (
            {k: pos[i].copy() for i, k in enumerate(self.names)},
            {k: float(self.radii[i]) for i, k in enumerate(self.names)},
        )

    def get(self, name: str) -> np.ndarray | None:
        try:
            return np.asarray(self.positions[self.names.index(name)], dtype=np.float64)
        except ValueError:
            return None


def _tool_point(points: Any) -> tuple[str | None, np.ndarray | None]:
    """The tool point of a checked point set (``WorkspacePointSet`` or ``{name: xyz}`` mapping)."""
    for name in TOOL_POINT_NAMES:
        if isinstance(points, WorkspacePointSet):
            p = points.get(name)
        elif isinstance(points, Mapping) and name in points:
            p = points[name]
        else:
            p = None
        if p is not None:
            arr = np.asarray(p, dtype=np.float64).reshape(-1)
            if arr.shape != (3,):
                raise ValueError(f"workspace point {name!r} must have 3 coordinates; got shape {arr.shape}")
            return name, arr
    return None, None


def _cyl_fail(reason: str, name: str | None) -> WorkspaceCheckResult:
    return WorkspaceCheckResult(
        ok=False, reason=reason, min_clearance_m=-math.inf, worst_point=name, worst_plane="radial"
    )


class XLineCylinderVolume:
    """Finite cylinder around the base-frame X line through the tool point at run start.

    The tool point ``p`` is inside when ``hypot(y-y0, z-z0) <= radius_m`` AND
    ``|x-x0| <= x_half_length_m`` (exact circle). ``(x0, y0, z0)`` is the tool point at run
    start, taken from the FIRST tool point this volume is handed by a start check or by the
    per-cycle monitor (:func:`check_monitor_points`), i.e. before any command is sent; until it is
    anchored :meth:`check` FAILS CLOSED. Only the tool point is evaluated -- every other point in
    the set (body balls, pendulum) is ignored and per-point radii are not used.

    The instance carries the anchor, so it is one run's state: :meth:`to_dict` omits it, and
    re-parsing a section gives a fresh, unanchored volume.
    """

    kind = KIND_X_LINE_CYLINDER
    frame = WORKSPACE_FRAME_BASE
    margin_m = 0.0
    planes: tuple = ()
    anchor_mode = ANCHOR_START_TOOL_POINT
    points = ("tool",)

    def __init__(
        self, radius_m: Any, x_half_length_m: Any, *, anchor: Any = None, heading_rad: Any = 0.0
    ) -> None:
        for label, v in (("radius_m", radius_m), ("x_half_length_m", x_half_length_m)):
            if isinstance(v, (bool, str)):  # bool is an int, and float("0.1") would accept a quoted number
                raise ValueError(f"workspace x_line_cylinder {label} must be a finite number > 0; got {v!r}")
            try:
                f = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"workspace x_line_cylinder {label} must be a finite number > 0; got {v!r}") from None
            if not math.isfinite(f) or f <= 0.0:
                raise ValueError(f"workspace x_line_cylinder {label} must be a finite number > 0; got {v!r}")
        self.radius_m = float(radius_m)
        self.x_half_length_m = float(x_half_length_m)
        self.heading_rad = _checked_heading(heading_rad)
        self._anchor: np.ndarray | None = None
        if anchor is not None:
            self.anchor_at(anchor, force=True)

    @property
    def anchored(self) -> bool:
        return self._anchor is not None

    @property
    def anchor_m(self) -> tuple[float, float, float] | None:
        a = self._anchor
        return None if a is None else (float(a[0]), float(a[1]), float(a[2]))

    def anchor_at(self, point: Any, *, force: bool = False) -> bool:
        """Anchor on ``point`` (the measured start tool point). The first anchor wins unless
        ``force``. A non-finite point is refused (``ValueError``). Returns True if it anchored now."""
        p = np.asarray(point, dtype=np.float64).reshape(-1)
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            raise ValueError(f"workspace x_line_cylinder anchor must be 3 finite numbers; got {point!r}")
        if self._anchor is not None and not force:
            return False
        self._anchor = p.copy()
        return True

    def reset_anchor(self) -> None:
        self._anchor = None

    def fresh_copy(self) -> "XLineCylinderVolume":
        """Same cylinder (same heading), unanchored (a path check must not anchor the shared run volume)."""
        return XLineCylinderVolume(self.radius_m, self.x_half_length_m, heading_rad=self.heading_rad)

    def _to_line(self, v: np.ndarray) -> np.ndarray:
        """Rotate a base-frame vector into the cylinder's line frame (R.T v, R = Rz(heading_rad))."""
        if self.heading_rad == 0.0:
            return v  # bit-identical to the pre-line-frame behaviour
        c, s = math.cos(self.heading_rad), math.sin(self.heading_rad)
        return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]], dtype=np.float64)

    def max_distance_from_base_m(self) -> float | None:
        """Farthest point of the anchored cylinder from the base origin (None while unanchored)."""
        a = self._anchor
        if a is None:
            return None
        al = self._to_line(a)  # Rz is a rotation about vertical: distances from the base origin are unchanged
        rho_far = math.hypot(float(al[1]), float(al[2])) + self.radius_m
        return max(math.hypot(float(al[0]) + sx * self.x_half_length_m, rho_far) for sx in (-1.0, 1.0))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "frame": self.frame,
            "radius_m": self.radius_m,
            "x_half_length_m": self.x_half_length_m,
            "anchor": self.anchor_mode,
            "points": list(self.points),
        }
        if self.heading_rad != 0.0:  # absent at 0.0 so the historical dict is unchanged
            out["heading_rad"] = self.heading_rad
        return out

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, XLineCylinderVolume):
            return NotImplemented
        return (self.radius_m, self.x_half_length_m, self.anchor_m, self.heading_rad) == (
            other.radius_m, other.x_half_length_m, other.anchor_m, other.heading_rad)

    __hash__ = None  # type: ignore[assignment]  # mutable (anchor)

    def __repr__(self) -> str:
        return (
            f"XLineCylinderVolume(radius_m={self.radius_m}, x_half_length_m={self.x_half_length_m}, "
            f"anchor={self.anchor_m}, heading_rad={self.heading_rad})"
        )

    def check(
        self,
        points: "Mapping[str, Any] | WorkspacePointSet",
        radii: Mapping[str, float] | None = None,  # noqa: ARG002 - the tool point is a point
    ) -> WorkspaceCheckResult:
        name, p = _tool_point(points)
        if p is None:
            have = list(points.names) if isinstance(points, WorkspacePointSet) else list(points)
            return _cyl_fail(
                f"workspace: x_line_cylinder needs the tool point (one of {list(TOOL_POINT_NAMES)}) in the "
                f"checked point set; got {have}",
                None,
            )
        if not bool(np.all(np.isfinite(p))):
            return _cyl_fail(f"workspace: tool point {name} position is non-finite", name)
        a = self._anchor
        if a is None:
            return _cyl_fail(
                "workspace: x_line_cylinder is not anchored (no start tool point has been measured); "
                "refusing to evaluate it",
                name,
            )
        far = self.max_distance_from_base_m()
        if far is not None and far > MAX_WORKSPACE_VOLUME_RADIUS_M:
            return _cyl_fail(
                f"workspace: x_line_cylinder anchored at {self.anchor_m} reaches {far:.3f} m from the base "
                f"origin (> {MAX_WORKSPACE_VOLUME_RADIUS_M} m): it does not bound the arm",
                name,
            )
        d = self._to_line(np.asarray(p, dtype=np.float64) - a)
        rho = math.hypot(float(d[1]), float(d[2]))
        adx = abs(float(d[0]))
        c_rad = self.radius_m - rho
        c_ax = self.x_half_length_m - adx
        ok = c_rad >= 0.0 and c_ax >= 0.0
        reason = ""
        if not ok:
            reason = (
                f"workspace: tool point {name} left the x_line_cylinder volume: radial distance "
                f"sqrt(dy^2+dz^2) = {rho:.4f} m (limit {self.radius_m:.4f} m), "
                f"|dx| = {adx:.4f} m (limit {self.x_half_length_m:.4f} m)"
            )
        return WorkspaceCheckResult(
            ok=ok,
            reason=reason,
            min_clearance_m=min(c_rad, c_ax),
            clearances={name: {"radial": c_rad, "axial": c_ax}},
            worst_point=name,
            worst_plane="radial" if c_rad <= c_ax else "axial",
        )


def _checked_heading(heading_rad: Any) -> float:
    if isinstance(heading_rad, (bool, str)):
        raise ValueError(f"workspace x_line_cylinder heading_rad must be a finite number; got {heading_rad!r}")
    try:
        h = float(heading_rad)
    except (TypeError, ValueError):
        raise ValueError(f"workspace x_line_cylinder heading_rad must be a finite number; got {heading_rad!r}") from None
    if not math.isfinite(h):
        raise ValueError(f"workspace x_line_cylinder heading_rad must be a finite number; got {heading_rad!r}")
    return h


def anchor_volume_from_points(
    volume: Any, points: Any, *, force: bool = False, heading_rad: Any = None
) -> bool:
    """Anchor an :class:`XLineCylinderVolume` on the tool point of ``points`` (the measured start
    state's point set). No-op for any other volume, a point set without a finite tool point, or --
    unless ``force`` -- an already anchored cylinder (``force`` re-anchors: used by the start check of
    every run, so the anchor is always the state measured right before the first command).
    ``heading_rad`` (line frame on): the cylinder's axis heading about vertical, set even when the
    cylinder is already anchored (the anchor point itself is unchanged); None leaves the volume's heading untouched (0.0 = base X, the historical behaviour).
    Returns True if it anchored now."""
    if not isinstance(volume, XLineCylinderVolume):
        return False
    if heading_rad is not None:
        volume.heading_rad = _checked_heading(heading_rad)
    if volume.anchored and not force:
        return False
    if force:
        # Re-anchoring was requested: the OLD anchor must not survive a failed re-anchor (missing /
        # non-finite tool point), or the next check would silently run against a stale cylinder.
        # Cleared first so that case fails closed on "not anchored".
        volume.reset_anchor()
    _, p = _tool_point(points)
    if p is None or not bool(np.all(np.isfinite(p))):
        return False
    return volume.anchor_at(p, force=True)


def _cylinder_from_section(raw: Mapping[str, Any]) -> XLineCylinderVolume:
    if "heading_rad" in raw:
        raise ValueError(
            "workspace_volume.heading_rad is runtime-only (set from controller.line_frame at run start by "
            "apply_heading_to_volume); it cannot be configured in YAML"
        )
    unknown = set(raw) - _ALLOWED_CYLINDER_KEYS
    if unknown:
        raise ValueError(
            f"unknown workspace_volume keys {sorted(unknown)} for kind {KIND_X_LINE_CYLINDER!r}; "
            f"allowed {sorted(_ALLOWED_CYLINDER_KEYS)}"
        )
    for key in ("radius_m", "x_half_length_m"):
        if raw.get(key) is None:
            raise ValueError(f"workspace_volume kind {KIND_X_LINE_CYLINDER!r} requires {key}")
    frame = raw.get("frame", WORKSPACE_FRAME_BASE)
    frame = WORKSPACE_FRAME_BASE if frame is None else str(frame).strip().lower()
    if frame not in _ALLOWED_FRAMES:
        raise ValueError(f"workspace frame must be one of {sorted(_ALLOWED_FRAMES)}; got {frame!r}")
    anchor = raw.get("anchor", ANCHOR_START_TOOL_POINT)
    if anchor != ANCHOR_START_TOOL_POINT:
        raise ValueError(f"workspace_volume.anchor must be {ANCHOR_START_TOOL_POINT!r}; got {anchor!r}")
    pts = raw.get("points", ["tool"])
    if not isinstance(pts, (list, tuple)) or list(pts) != ["tool"]:
        raise ValueError(f"workspace_volume.points must be exactly ['tool'] for {KIND_X_LINE_CYLINDER!r}; got {pts!r}")
    return XLineCylinderVolume(raw["radius_m"], raw["x_half_length_m"])


def workspace_volume_from_section(raw: Any) -> "WorkspaceVolume | XLineCylinderVolume | None":
    """Parse a ``workspace_volume:`` YAML section. ``None`` = no volume configured.

    Accepts an already-built :class:`WorkspaceVolume` unchanged. Unknown keys are
    rejected so a misspelled key cannot silently drop a plane.
    """
    if raw is None:
        return None
    if isinstance(raw, (WorkspaceVolume, XLineCylinderVolume)):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError(f"workspace_volume must be a mapping; got {type(raw).__name__}")
    kind = raw.get("kind", KIND_PLANES)
    if kind == KIND_X_LINE_CYLINDER:
        return _cylinder_from_section(raw)
    if kind != KIND_PLANES:
        raise ValueError(f"unknown workspace_volume kind {kind!r}; allowed {[KIND_PLANES, KIND_X_LINE_CYLINDER]}")
    raw = {k: v for k, v in raw.items() if k != "kind"}
    unknown = set(raw) - _ALLOWED_SECTION_KEYS
    if unknown:
        raise ValueError(f"unknown workspace_volume keys {sorted(unknown)}; allowed {sorted(_ALLOWED_SECTION_KEYS)}")
    planes_raw = raw.get("planes")
    if planes_raw is None or (isinstance(planes_raw, (list, tuple)) and len(planes_raw) == 0):
        return None
    if not isinstance(planes_raw, (list, tuple)):
        raise ValueError("workspace_volume.planes must be a list")
    planes: list[HalfSpace] = []
    for i, pr in enumerate(planes_raw):
        if not isinstance(pr, Mapping):
            raise ValueError(f"workspace_volume.planes[{i}] must be a mapping")
        bad = set(pr) - _ALLOWED_PLANE_KEYS
        missing = _ALLOWED_PLANE_KEYS - set(pr)
        if bad or missing:
            raise ValueError(
                f"workspace_volume.planes[{i}]: keys must be exactly {sorted(_ALLOWED_PLANE_KEYS)} "
                f"(unknown {sorted(bad)}, missing {sorted(missing)})"
            )
        planes.append(HalfSpace.from_raw(pr["name"], pr["normal"], pr["offset_m"]))
    margin = raw.get("margin_m", 0.0)
    frame = raw.get("frame", WORKSPACE_FRAME_BASE)
    return WorkspaceVolume(
        planes=tuple(planes),
        margin_m=0.0 if margin is None else float(margin),
        frame=WORKSPACE_FRAME_BASE if frame is None else str(frame).strip().lower(),
    )


# ------------------------------------------------------------------------------------------
# Closedness / extent (exact, numpy only: scipy may be missing on the robot PC)
# ------------------------------------------------------------------------------------------
#: A keep-in volume reaching farther than this from the robot base origin bounds nothing
#: useful (UR5e reach 0.85 m + tool); such a volume is refused as if it were unbounded.
#: ASSUMED: 2.0 m = ~2x the arm's reach.
MAX_WORKSPACE_VOLUME_RADIUS_M = 2.0
_RECESSION_TOL = 1e-9
_VERTEX_TOL = 1e-9


def recession_direction(volume: WorkspaceVolume) -> np.ndarray | None:
    """A unit direction ``d`` with ``N d <= 0`` (the volume is unbounded along ``d``), or
    ``None`` when the recession cone ``{d : N d <= 0}`` is ``{0}`` (bounded volume, if non-empty).

    Exact for every plane set: if ``rank(N) < 3`` the null space of ``N`` is non-trivial and
    is spanned by some ``n_i x n_j`` (rank 2) or ``n_i x e_k`` (rank 1); if ``rank(N) = 3``
    the cone is pointed, so if it is not ``{0}`` it has an extreme ray, which has two linearly
    independent active rows ``n_i . d = n_j . d = 0``, i.e. ``d = +-(n_i x n_j)``. Every such
    candidate (and ``+-e_k``) is tested against ``N d <= tol``.
    """
    normals, _, _ = volume._plane_arrays()
    eye = np.eye(3)
    cands: list[np.ndarray] = [eye[k] for k in range(3)]
    m = normals.shape[0]
    for i in range(m):
        for k in range(3):
            cands.append(np.cross(normals[i], eye[k]))
        for j in range(i + 1, m):
            cands.append(np.cross(normals[i], normals[j]))
    for c in cands:
        n = float(np.linalg.norm(c))
        if n < 1e-12:
            continue
        for d in (c / n, -c / n):
            if float(np.max(normals @ d)) <= _RECESSION_TOL:
                return d
    return None


def volume_vertices(volume: WorkspaceVolume, *, include_margin: bool = True) -> np.ndarray:
    """Vertices (v, 3) of the polytope ``{p : n_i . p <= offset_i - margin}`` (margin only if
    ``include_margin``): every feasible intersection of three planes with independent normals.
    Empty array = the polytope has no vertex (empty, or unbounded without vertices)."""
    normals, offsets, _ = volume._plane_arrays()
    b = offsets - (float(volume.margin_m) if include_margin else 0.0)
    m = normals.shape[0]
    verts: list[np.ndarray] = []
    for i in range(m):
        for j in range(i + 1, m):
            for k in range(j + 1, m):
                A = normals[[i, j, k]]
                if abs(float(np.linalg.det(A))) < 1e-9:
                    continue
                v = np.linalg.solve(A, b[[i, j, k]])
                if float(np.max(normals @ v - b)) <= _VERTEX_TOL * max(1.0, float(np.max(np.abs(b)))):
                    verts.append(v)
    if not verts:
        return np.zeros((0, 3))
    V = np.asarray(verts)
    # de-duplicate (degenerate vertices where > 3 planes meet)
    _, idx = np.unique(np.round(V, 9), axis=0, return_index=True)
    return V[np.sort(idx)]


def closed_volume_problems(
    volume: "WorkspaceVolume | XLineCylinderVolume", *, max_radius_m: float = MAX_WORKSPACE_VOLUME_RADIUS_M
) -> list[str]:
    """Why ``volume`` cannot be the only spatial bound of a live run (empty list = OK):
    unbounded in some direction, empty once shrunk by ``margin_m``, or reaching farther than
    ``max_radius_m`` from the base origin. A cylinder is closed by construction (radius and half
    length finite and > 0); once anchored its resolved extent must also be within ``max_radius_m``
    of the base, and before anchoring its own half extent must be."""
    if isinstance(volume, XLineCylinderVolume):
        r, h = volume.radius_m, volume.x_half_length_m
        if not (math.isfinite(r) and math.isfinite(h) and r > 0.0 and h > 0.0):
            return [f"workspace x_line_cylinder needs finite radius_m > 0 and x_half_length_m > 0; got {r!r}, {h!r}"]
        far = volume.max_distance_from_base_m()
        if far is None:
            far = math.hypot(r, h)  # extent about its (not yet known) axis point
        if far > max_radius_m:
            return [
                f"workspace x_line_cylinder reaches {far:.3f} m from the base origin (> {max_radius_m} m): "
                "it does not bound the arm"
            ]
        return []
    d = recession_direction(volume)
    if d is not None:
        return [
            "workspace volume is UNBOUNDED along direction "
            f"[{d[0]:+.3f}, {d[1]:+.3f}, {d[2]:+.3f}] (base frame): its planes do not close a region; "
            "add planes until every direction is bounded (e.g. a box: floor, ceiling, +-x, +-y)"
        ]
    V = volume_vertices(volume, include_margin=True)
    if V.shape[0] == 0:
        return [f"workspace volume is EMPTY once shrunk by margin_m={volume.margin_m} m: no point satisfies every plane"]
    r = float(np.max(np.linalg.norm(V, axis=1)))
    if r > max_radius_m:
        return [
            f"workspace volume reaches {r:.3f} m from the base origin (> {max_radius_m} m): it does not bound the arm "
            "(an offset is probably wrong, e.g. a plane at 100 m)"
        ]
    return []


def check_monitor_points(
    volume: WorkspaceVolume,
    *,
    default_points: Mapping[str, Any],
    extra_points: Mapping[str, Any] | None = None,
    point_radii: Mapping[str, float] | None = None,
    workspace_points: "Mapping[str, Any] | WorkspacePointSet | None" = None,
    auto_anchor: bool = False,
) -> WorkspaceCheckResult:
    """The per-cycle volume check shared by the safety monitors.

    ``auto_anchor`` (default off; only the sims ask for it): an unanchored x_line_cylinder is
    anchored on this cycle's tool point. Real loops leave it off, so an unanchored cylinder FAILS
    CLOSED in the monitor instead of being centred on whatever the first sample was.

    ``workspace_points`` (the FK body/tool point set) REPLACES the monitor's default point
    (the measured TCP / end-effector) -- every real loop passes FK points so nothing is checked
    from the RTDE TCP. Without it the legacy behaviour holds: ``default_points`` plus
    ``extra_points``, with ``point_radii``.
    """
    if auto_anchor and isinstance(volume, XLineCylinderVolume) and not volume.anchored:
        # First live cycle: anchor on the measured tool point (the same point set the check uses).
        if workspace_points is not None:
            anchor_volume_from_points(volume, workspace_points)
        else:
            anchor_volume_from_points(volume, {**dict(default_points), **dict(extra_points or {})})
    if workspace_points is not None:
        if extra_points:
            raise ValueError("pass either workspace_points or extra_points, not both")
        if isinstance(workspace_points, WorkspacePointSet):
            return volume.check(workspace_points)
        return volume.check(workspace_points, radii=point_radii)
    points = dict(default_points)
    if extra_points:
        points.update(extra_points)
    return volume.check(points, radii=point_radii)
