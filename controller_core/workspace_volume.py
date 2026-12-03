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
        points: Mapping[str, Any],
        radii: Mapping[str, float] | None = None,
    ) -> WorkspaceCheckResult:
        """Check every named point against every plane.

        A non-finite point is a violation (fail closed), never silently skipped.
        """
        radii = radii or {}
        reasons: list[str] = []
        clearances: dict[str, dict[str, float]] = {}
        min_c = math.inf
        worst_point: str | None = None
        worst_plane: str | None = None
        margin = float(self.margin_m)
        for point_name, raw in points.items():
            p = np.asarray(raw, dtype=np.float64).reshape(-1)
            if p.shape != (3,):
                raise ValueError(f"workspace point {point_name!r} must have 3 coordinates; got shape {p.shape}")
            radius = float(radii.get(point_name, 0.0))
            if not math.isfinite(radius) or radius < 0.0:
                raise ValueError(f"workspace radius for {point_name!r} must be finite and >= 0; got {radius!r}")
            if not np.all(np.isfinite(p)):
                reasons.append(f"workspace: {point_name} position is non-finite")
                clearances[point_name] = {plane.name: -math.inf for plane in self.planes}
                min_c = -math.inf
                worst_point, worst_plane = point_name, self.planes[0].name
                continue
            per_plane: dict[str, float] = {}
            for plane in self.planes:
                n = plane.normal
                dot = n[0] * float(p[0]) + n[1] * float(p[1]) + n[2] * float(p[2])
                c = plane.offset_m - margin - dot - radius
                per_plane[plane.name] = c
                if c < min_c:
                    min_c, worst_point, worst_plane = c, point_name, plane.name
                if c < 0.0:
                    reasons.append(f"workspace: {point_name} crossed {plane.name} by {-c:.4f} m")
            clearances[point_name] = per_plane
        return WorkspaceCheckResult(
            ok=not reasons,
            reason="; ".join(reasons),
            min_clearance_m=min_c,
            clearances=clearances,
            worst_point=worst_point,
            worst_plane=worst_plane,
        )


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
