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


def workspace_volume_from_section(raw: Any) -> WorkspaceVolume | None:
    """Parse a ``workspace_volume:`` YAML section. ``None`` = no volume configured.

    Accepts an already-built :class:`WorkspaceVolume` unchanged. Unknown keys are
    rejected so a misspelled key cannot silently drop a plane.
    """
    if raw is None:
        return None
    if isinstance(raw, WorkspaceVolume):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError(f"workspace_volume must be a mapping; got {type(raw).__name__}")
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
    volume: WorkspaceVolume, *, max_radius_m: float = MAX_WORKSPACE_VOLUME_RADIUS_M
) -> list[str]:
    """Why ``volume`` cannot be the only spatial bound of a live run (empty list = OK):
    unbounded in some direction, empty once shrunk by ``margin_m``, or reaching farther than
    ``max_radius_m`` from the base origin."""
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
) -> WorkspaceCheckResult:
    """The per-cycle volume check shared by the safety monitors.

    ``workspace_points`` (the FK body/tool point set) REPLACES the monitor's default point
    (the measured TCP / end-effector) -- every real loop passes FK points so nothing is checked
    from the RTDE TCP. Without it the legacy behaviour holds: ``default_points`` plus
    ``extra_points``, with ``point_radii``.
    """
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
