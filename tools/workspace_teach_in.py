#!/usr/bin/env python3
"""Teach the keep-in workspace volume by hand: freedrive the arm to each boundary, record a point.

RECEIVE-ONLY. This tool reads the robot state over the RTDE receive interface and nothing else.
It never opens the control interface, so it cannot move the arm, switch modes, or write torques.
The operator moves the arm by hand in PolyScope freedrive; this tool only watches.

Session (live)::

    python tools/workspace_teach_in.py --robot-ip 172.16.71.77
    teach> wall +y        # arm resting ON the wall; +y points from free space INTO the wall
    teach> floor -z       # -z: the obstacle (floor) is below the arm
    teach> desk -x
    teach> side 0 0.7 0.7 # free plane: name nx ny nz (normalized)
    teach> list | undo | done

``<name> <+|-><x|y|z>`` records the current pose as a plane whose OUTWARD normal is that axis
direction (the normal points from the free space toward the obstacle). The region kept is
``normal . p <= offset_m`` with ``offset_m = normal . p_taught``, so the taught point lies ON the
plane. ``margin_m`` then shrinks every plane inward at run time.

What is recorded. Touch the boundary with the FLANGE (the tool flange face) as the probe. Each
live sample is the flange position from forward kinematics of the measured joint angles
(``controller_core.workspace_points``, the same FK the run loops use for every workspace point),
in the robot BASE frame -- not the RTDE TCP minus an offset. At connect the RTDE TCP is compared
with FK(q) + ``hardware.tcp_offset_in_flange_m``; a disagreement above
``hardware.workspace_guard.TCP_FK_TOLERANCE_M`` ends the session (the FK model would not describe
this robot). Body points (arm links, flange, tool changer, pendulum hub and rod) are NOT taught:
the run loops check every one of them, as a ball, against the taught planes. Before writing, the
tool prints where each body point sits at the start pose and its clearance.

Sim-vs-real frame caveat. The sim world frame is assumed equal to the RTDE base frame. That is
UNVERIFIED, so ``--check-trajectory`` against a sim trace is advisory only.

Offline use: ``--from-jsonl FILE`` replays rows ``{"name", "normal", "q" | "tcp_pose"}``
(``normal`` is a keyword such as ``"+y"`` or three numbers). ``q`` (6 joint angles, preferred) gives
the flange by FK. ``tcp_pose`` is a raw 6-vector PolyScope TCP pose, corrected to the flange with
the TCP offset, or a 3-vector that is taken as a FLANGE position as given (no correction).

Written only when: the planes are consistent, the volume is CLOSED (bounded in every direction,
``controller_core.workspace_volume.closed_volume_problems``) and the start pose is checked and
inside. The start pose is ``pendulum.arm_q`` from ``--config`` (else ``GOAL1_W2NEG90_Q``), checked
with every body ball (pendulum as its full sweep ball); ``--start-q-rad`` replaces it, and
``--start-tcp X Y Z`` checks only that FLANGE position (body points are then not checked).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from controller_core.workspace_volume import (  # noqa: E402
    WORKSPACE_FRAME_BASE,
    WorkspaceVolume,
    closed_volume_problems,
    workspace_volume_from_section,
)

DEFAULT_CONFIG = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc.yaml"
DEFAULT_OUT = REPO_ROOT / "config" / "workspace_volume_goal1_taught.yaml"
DEFAULT_MARGIN_M = 0.03
DEFAULT_SAMPLES = 20
DEFAULT_WINDOW_S = 0.2
DEFAULT_MAX_SPEED_MPS = 1e-3
#: A taught point may sit on another plane to within this much before planes are called contradictory.
CONTRADICTION_TOL_M = 1e-6
RESERVED_NAMES = frozenset({"undo", "list", "done", "help", "quit"})
_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
_AXIS_RE = re.compile(r"^([+-])([xyzXYZ])$")
_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}
SIM_FRAME_CAVEAT = (
    "NOTE: sim world frame == RTDE base frame is UNVERIFIED (independent review pending); "
    "a trajectory check against a sim trace is advisory only."
)


class TeachInError(RuntimeError):
    """A recording was refused or an input was invalid. The message is operator-facing."""


@dataclass(frozen=True)
class TaughtPlane:
    name: str
    normal: tuple[float, float, float]  # unit, outward (toward the obstacle)
    point: tuple[float, float, float]  # flange position in the base frame, on the plane
    timestamp: str
    source: str = "live"
    n_samples: int = 1
    speed_mps: float = 0.0

    @property
    def offset_m(self) -> float:
        n = self.normal
        p = self.point
        return float(n[0] * p[0] + n[1] * p[1] + n[2] * p[2])


@dataclass
class SampleResult:
    flange_xyz: np.ndarray
    n_samples: int
    speed_mps: float
    spread_m: float


@dataclass
class TeachInReport:
    ok: bool
    planes: list[TaughtPlane]
    margin_m: float
    yaml_text: str = ""
    volume: Optional[WorkspaceVolume] = None
    contradictions: list[dict] = field(default_factory=list)
    near_other_plane_warnings: list[dict] = field(default_factory=list)
    start_check: dict = field(default_factory=dict)
    trajectory_check: Optional[dict] = None
    out_path: Optional[Path] = None
    messages: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------------
# Command parsing and plane construction
# --------------------------------------------------------------------------------------------
def normal_from_keyword(keyword: str) -> tuple[float, float, float]:
    m = _AXIS_RE.match(str(keyword).strip())
    if not m:
        raise TeachInError(f"direction keyword must look like +x, -y, +z (got {keyword!r})")
    v = [0.0, 0.0, 0.0]
    v[_AXIS_INDEX[m.group(2).lower()]] = 1.0 if m.group(1) == "+" else -1.0
    return (v[0], v[1], v[2])


def unit_normal(raw: Sequence[float]) -> tuple[float, float, float]:
    n = np.asarray(raw, dtype=np.float64).reshape(-1)
    if n.shape != (3,) or not np.all(np.isfinite(n)):
        raise TeachInError(f"normal must be 3 finite numbers (got {list(raw)!r})")
    norm = float(np.linalg.norm(n))
    if norm < 1e-9:
        raise TeachInError("normal must be non-zero")
    u = n / norm
    return (float(u[0]) + 0.0, float(u[1]) + 0.0, float(u[2]) + 0.0)


def validate_name(name: str) -> str:
    if not isinstance(name, str) or not name:
        raise TeachInError("plane name must be a non-empty string")
    if name.lower() in RESERVED_NAMES:
        raise TeachInError(f"plane name {name!r} is a command word; pick another")
    if not _NAME_RE.match(name):
        raise TeachInError(f"plane name {name!r} may only contain letters, digits, '_', '.', '-'")
    return name


def parse_command(line: str) -> tuple[str, Any]:
    """Return ``(kind, payload)``. kind in add/undo/list/done/help/quit/empty."""
    tokens = line.strip().split()
    if not tokens:
        return "empty", None
    head = tokens[0].lower()
    if len(tokens) == 1 and head in RESERVED_NAMES:
        return head, None
    if len(tokens) == 2:
        return "add", (validate_name(tokens[0]), normal_from_keyword(tokens[1]))
    if len(tokens) == 4:
        try:
            raw = [float(t) for t in tokens[1:]]
        except ValueError as exc:
            raise TeachInError(f"normal components must be numbers: {exc}") from exc
        return "add", (validate_name(tokens[0]), unit_normal(raw))
    raise TeachInError("usage: <name> <+|-><x|y|z>   |   <name> nx ny nz   |   undo | list | done | quit")


# --------------------------------------------------------------------------------------------
# TCP -> flange and still sampling
# --------------------------------------------------------------------------------------------
def tcp_offset_from_config(config_path: Path) -> tuple[float, float, float]:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    raw = (cfg.get("hardware") or {}).get("tcp_offset_in_flange_m")
    if raw is None:
        return (0.0, 0.0, 0.0)
    v = np.asarray(raw, dtype=np.float64).reshape(-1)
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise TeachInError(f"hardware.tcp_offset_in_flange_m in {config_path} must be 3 finite numbers")
    return (float(v[0]), float(v[1]), float(v[2]))


def robot_ip_from_config(config_path: Path) -> Optional[str]:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    ip = (cfg.get("hardware") or {}).get("robot_ip")
    return None if ip is None else str(ip)


def tcp_pose_to_flange_xyz(tcp_pose: Sequence[float], offset_in_flange_m: Sequence[float]) -> np.ndarray:
    """6-vector TCP pose -> flange position (corrected). 3-vector -> taken as a flange position."""
    pose = np.asarray(tcp_pose, dtype=np.float64).reshape(-1)
    if pose.shape[0] == 3:
        return pose.copy()
    if pose.shape[0] != 6:
        raise TeachInError(f"tcp_pose must have 3 or 6 entries (got {pose.shape[0]})")
    if not np.any(np.asarray(offset_in_flange_m, dtype=np.float64)):
        return pose[:3].copy()
    from hardware.pendulum_osc_transport import tcp_pose_to_flange_pose  # same correction the run loop applies

    return tcp_pose_to_flange_pose(pose, offset_in_flange_m)[:3]


def sample_flange_point(
    read_tcp_pose: Callable[[], Sequence[float]],
    *,
    tcp_offset_in_flange_m: Sequence[float],
    n_samples: int = DEFAULT_SAMPLES,
    window_s: float = DEFAULT_WINDOW_S,
    max_speed_mps: float = DEFAULT_MAX_SPEED_MPS,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> SampleResult:
    """Average ``n_samples`` flange positions over ``window_s``; refuse if the arm is not still.

    Speed is the displacement between the mean of the first half and the mean of the second half of
    the window, divided by the time between those means. Averaging keeps RTDE position noise from
    reading as motion, and any real drift larger than ``max_speed_mps`` shows up.
    """
    if n_samples < 4:
        raise TeachInError("need at least 4 samples to judge stillness")
    if window_s <= 0.0:
        raise TeachInError("window_s must be positive")
    dt = window_s / (n_samples - 1)
    pts: list[np.ndarray] = []
    stamps: list[float] = []
    for i in range(n_samples):
        pts.append(tcp_pose_to_flange_xyz(read_tcp_pose(), tcp_offset_in_flange_m))
        stamps.append(float(clock()))
        if i < n_samples - 1:
            sleep(dt)
    arr = np.vstack(pts)
    if not np.all(np.isfinite(arr)):
        raise TeachInError("non-finite TCP sample; nothing recorded")
    t = np.asarray(stamps)
    half = n_samples // 2
    mean_a, mean_b = arr[:half].mean(axis=0), arr[-half:].mean(axis=0)
    dt_means = float(t[-half:].mean() - t[:half].mean())
    if dt_means <= 0.0:
        raise TeachInError("sample clock did not advance; cannot judge stillness")
    speed = float(np.linalg.norm(mean_b - mean_a) / dt_means)
    spread = float(np.max(np.linalg.norm(arr - arr.mean(axis=0), axis=1)))
    if speed > max_speed_mps:
        raise TeachInError(
            f"arm is not still: TCP speed {speed * 1e3:.2f} mm/s > {max_speed_mps * 1e3:.2f} mm/s; "
            "hold the arm steady and try again (nothing recorded)"
        )
    return SampleResult(flange_xyz=arr.mean(axis=0), n_samples=n_samples, speed_mps=speed, spread_m=spread)


def make_plane(
    name: str,
    normal: Sequence[float],
    point_xyz: Sequence[float],
    *,
    timestamp: str,
    source: str = "live",
    n_samples: int = 1,
    speed_mps: float = 0.0,
) -> TaughtPlane:
    p = np.asarray(point_xyz, dtype=np.float64).reshape(-1)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise TeachInError("taught point must be 3 finite numbers")
    n = unit_normal(normal)
    return TaughtPlane(
        name=validate_name(name),
        normal=n,
        point=(float(p[0]), float(p[1]), float(p[2])),
        timestamp=timestamp,
        source=source,
        n_samples=n_samples,
        speed_mps=speed_mps,
    )


# --------------------------------------------------------------------------------------------
# Volume building, YAML, round trip
# --------------------------------------------------------------------------------------------
def _clean(v: float, nd: int) -> float:
    return round(float(v), nd) + 0.0


def build_section(planes: Sequence[TaughtPlane], margin_m: float) -> dict:
    if not planes:
        raise TeachInError("no planes taught")
    if not math.isfinite(margin_m) or margin_m < 0.0:
        raise TeachInError(f"margin_m must be finite and >= 0 (got {margin_m!r})")
    names = [p.name for p in planes]
    if len(set(names)) != len(names):
        raise TeachInError(f"plane names must be unique (got {names})")
    return {
        "frame": WORKSPACE_FRAME_BASE,
        "margin_m": float(margin_m),
        "planes": [
            {
                "name": p.name,
                "normal": [_clean(c, 9) for c in p.normal],
                "offset_m": _clean(p.offset_m, 6),
            }
            for p in planes
        ],
    }


def render_yaml(planes: Sequence[TaughtPlane], margin_m: float, *, generated_at: str, notes: Sequence[str] = ()) -> str:
    section = build_section(planes, margin_m)
    lines = [
        "# Workspace volume taught by hand with tools/workspace_teach_in.py (receive-only).",
        f"# Generated {generated_at}. Frame: robot BASE (RTDE getActualTCPPose frame). Keep normal . p <= offset_m.",
        "# Taught points are FLANGE positions (FK of the measured joints; replayed tcp_pose rows are TCP-offset corrected).",
        "# Body points (arm links, flange, tool, pendulum) are not taught; the run loops check them against these planes.",
        "# Merge the block below into controller.safety.workspace_volume of the run config; this file edits nothing.",
    ]
    for p in planes:
        lines.append(
            f"# taught {p.name}: normal=({p.normal[0]:.4f}, {p.normal[1]:.4f}, {p.normal[2]:.4f}) "
            f"flange=({p.point[0]:.4f}, {p.point[1]:.4f}, {p.point[2]:.4f}) m "
            f"at {p.timestamp} [{p.source}, n={p.n_samples}, speed={p.speed_mps * 1e3:.3f} mm/s]"
        )
    for note in notes:
        lines.append(f"# {note}")
    lines += ["controller:", "  safety:", "    workspace_volume:"]
    lines.append(f"      frame: {section['frame']}")
    lines.append(f"      margin_m: {_clean(section['margin_m'], 6)}")
    lines.append("      planes:")
    for pl in section["planes"]:
        lines.append(
            "        - {name: %s, normal: [%s], offset_m: %s}"
            % (pl["name"], ", ".join(repr(c) for c in pl["normal"]), repr(pl["offset_m"]))
        )
    return "\n".join(lines) + "\n"


def verify_roundtrip(yaml_text: str, planes: Sequence[TaughtPlane], margin_m: float, *, tol_m: float = 5e-6) -> WorkspaceVolume:
    """Parse ``yaml_text`` back through the production parser and assert it says what we taught."""
    doc = yaml.safe_load(yaml_text)
    try:
        raw = doc["controller"]["safety"]["workspace_volume"]
    except (KeyError, TypeError) as exc:
        raise TeachInError("round trip: controller.safety.workspace_volume missing from output") from exc
    vol = workspace_volume_from_section(raw)
    if vol is None or len(vol.planes) != len(planes):
        raise TeachInError("round trip: parsed plane count differs from taught planes")
    if abs(vol.margin_m - margin_m) > 1e-9 or vol.frame != WORKSPACE_FRAME_BASE:
        raise TeachInError("round trip: margin/frame mismatch")
    for parsed, taught in zip(vol.planes, planes):
        on_plane = parsed.offset_m - float(np.dot(parsed.normal, taught.point))
        if parsed.name != taught.name or abs(on_plane) > tol_m:
            raise TeachInError(f"round trip: plane {taught.name!r} no longer passes through its taught point ({on_plane:.2e} m)")
    return vol


# --------------------------------------------------------------------------------------------
# Sanity checks
# --------------------------------------------------------------------------------------------
def check_contradictions(planes: Sequence[TaughtPlane], margin_m: float) -> tuple[list[dict], list[dict]]:
    """Every taught point must be inside or on every OTHER plane.

    Returns ``(contradictions, warnings)``. A contradiction is a taught point strictly outside
    another plane, which means the two planes cannot both be boundaries of one safe region. A
    warning is a taught point that is inside another plane but closer than ``margin_m`` to it.
    """
    contradictions: list[dict] = []
    warnings: list[dict] = []
    for pt in planes:
        for other in planes:
            if other.name == pt.name:
                continue
            c = other.offset_m - float(np.dot(other.normal, pt.point))
            rec = {"point": pt.name, "plane": other.name, "clearance_m": c}
            if c < -CONTRADICTION_TOL_M:
                contradictions.append(rec)
            elif c < margin_m:
                warnings.append(rec)
    return contradictions, warnings


def point_model_for_config(config_path: Optional[Path]):
    """FK body/tool point model for ``config_path`` (pendulum points iff it has a pendulum: section)."""
    from hardware.workspace_guard import load_config_dict, point_model_from_config

    return point_model_from_config(None if config_path is None else load_config_dict(config_path))


def default_start_q(config_path: Optional[Path]) -> tuple[np.ndarray, str]:
    """``pendulum.arm_q`` of the config when present, else ``hardware/poses.py::GOAL1_W2NEG90_Q``."""
    if config_path is not None:
        cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
        arm_q = (cfg.get("pendulum") or {}).get("arm_q")
        if arm_q is not None:
            return np.asarray(arm_q, dtype=np.float64).reshape(6), f"pendulum.arm_q of {Path(config_path).name}"
    from hardware.poses import GOAL1_W2NEG90_Q

    return np.asarray(GOAL1_W2NEG90_Q, dtype=np.float64).reshape(6), "GOAL1_W2NEG90_Q"


def start_flange_from_fk(q: Optional[Sequence[float]] = None) -> np.ndarray:
    """Flange position by FK (``controller_core.workspace_points``) at ``q`` (default GOAL1_W2NEG90_Q)."""
    from controller_core.workspace_points import WorkspacePointModel
    from hardware.poses import GOAL1_W2NEG90_Q

    q = GOAL1_W2NEG90_Q if q is None else q
    return WorkspacePointModel().flange(np.asarray(q, dtype=np.float64).reshape(6))[0]


def start_pose_check(
    volume: WorkspaceVolume,
    start_xyz: Optional[Sequence[float]],
    *,
    source: str,
    note: str = "",
    start_q: Optional[Sequence[float]] = None,
    point_model: Any = None,
) -> dict:
    """Start pose inside the volume with clearance >= margin.

    With ``start_q``: every FK body/tool ball of ``point_model`` at ``start_q`` (pendulum as its
    full sweep ball), reported per point. Else with ``start_xyz``: that flange position only.
    """
    if start_q is not None:
        if point_model is None:
            point_model = point_model_for_config(None)
        q = np.asarray(start_q, dtype=np.float64).reshape(6)
        pts = point_model.point_set(q)
        res = volume.check(pts)
        full = volume.check(pts.as_dicts()[0], radii=pts.as_dicts()[1])
        body = []
        for name, pos, r in zip(pts.names, pts.positions, pts.radii):
            per = full.clearances[name]
            plane = min(per, key=per.get)
            body.append({"point": name, "position_m": [float(v) for v in pos], "radius_m": float(r),
                         "min_clearance_m": float(per[plane]), "plane": plane})
        worst = min(body, key=lambda b: b["min_clearance_m"])
        return {
            "status": "ok" if res.ok else "outside",
            "ok": bool(res.ok),
            "source": source,
            "q_rad": [float(v) for v in q],
            "points_checked": "body",
            "point_m": [float(v) for v in point_model.flange(q)[0]],
            "min_clearance_m": float(res.min_clearance_m),
            "required_clearance_m": float(volume.margin_m),
            "raw_clearance_m": float(res.min_clearance_m + volume.margin_m),
            "worst_point": worst["point"],
            "worst_plane": res.worst_plane,
            "body_points": body,
            "detail": res.reason,
        }
    if start_xyz is None:
        return {"status": "unchecked", "ok": None, "source": source, "detail": note}
    res = volume.check({"start_flange": start_xyz})
    return {
        "status": "ok" if res.ok else "outside",
        "ok": bool(res.ok),
        "source": source,
        "points_checked": "flange_only",
        "point_m": [float(v) for v in np.asarray(start_xyz, dtype=np.float64).reshape(3)],
        "min_clearance_m": float(res.min_clearance_m),
        "required_clearance_m": float(volume.margin_m),
        "raw_clearance_m": float(res.min_clearance_m + volume.margin_m),
        "worst_point": "start_flange",
        "worst_plane": res.worst_plane,
        "per_plane_raw_clearance_m": {k: float(v + volume.margin_m) for k, v in res.clearances["start_flange"].items()},
        "detail": res.reason,
    }


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    for ln, text in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        s = text.strip()
        if not s or s.startswith("#"):
            continue
        try:
            row = json.loads(s)
        except json.JSONDecodeError as exc:
            raise TeachInError(f"{path}:{ln}: invalid JSON ({exc})") from exc
        if not isinstance(row, dict):
            raise TeachInError(f"{path}:{ln}: expected a JSON object per line")
        rows.append(row)
    return rows


def _row_time(row: dict) -> Optional[float]:
    for key in ("t", "t_s", "time", "time_s"):
        if key in row and isinstance(row[key], (int, float)):
            return float(row[key])
    return None


def check_trajectory(
    volume: WorkspaceVolume,
    path: Path,
    *,
    tcp_offset_in_flange_m: Sequence[float] = (0.0, 0.0, 0.0),
    max_listed: int = 10,
) -> dict:
    """Clearance of a recorded trajectory against ``volume`` (advisory; see ``SIM_FRAME_CAVEAT``).

    Flange point from ``ee_pos`` (3), else ``flange_pose`` (first 3), else ``tcp_pose`` (6, corrected
    to the flange; 3, taken as given). ``pendulum_tip`` (3) is checked too when present.
    Clearance uses the margin-shrunk planes, the same formula as ``WorkspaceVolume.check``.
    """
    rows = _load_jsonl(path)
    kinds: dict[str, list[tuple[int, Optional[float], np.ndarray]]] = {"flange": [], "pendulum_tip": []}
    skipped = 0
    for i, row in enumerate(rows):
        t = _row_time(row)
        got = False
        if "ee_pos" in row:
            kinds["flange"].append((i, t, np.asarray(row["ee_pos"], dtype=np.float64).reshape(3)))
            got = True
        elif "flange_pose" in row:
            kinds["flange"].append((i, t, np.asarray(row["flange_pose"], dtype=np.float64).reshape(-1)[:3]))
            got = True
        elif "tcp_pose" in row:
            kinds["flange"].append((i, t, tcp_pose_to_flange_xyz(row["tcp_pose"], tcp_offset_in_flange_m)))
            got = True
        if row.get("pendulum_tip") is not None:
            kinds["pendulum_tip"].append((i, t, np.asarray(row["pendulum_tip"], dtype=np.float64).reshape(3)))
            got = True
        if not got:
            skipped += 1
    if not kinds["flange"] and not kinds["pendulum_tip"]:
        raise TeachInError(f"{path}: no rows with ee_pos / flange_pose / tcp_pose / pendulum_tip")

    normals = np.asarray([p.normal for p in volume.planes], dtype=np.float64)  # P x 3
    offsets = np.asarray([p.offset_m for p in volume.planes], dtype=np.float64)
    names = [p.name for p in volume.planes]
    out: dict[str, Any] = {
        "path": str(path),
        "n_rows": len(rows),
        "n_rows_without_position": skipped,
        "margin_m": float(volume.margin_m),
        "points": {},
        "advisory": SIM_FRAME_CAVEAT,
    }
    violating_rows: set[int] = set()
    overall_min = math.inf
    for kind, entries in kinds.items():
        if not entries:
            continue
        pts = np.vstack([e[2] for e in entries])
        finite = np.all(np.isfinite(pts), axis=1)
        clear = offsets[None, :] - float(volume.margin_m) - pts @ normals.T  # N x P
        clear[~finite, :] = -math.inf  # fail closed, same as WorkspaceVolume.check
        row_min = clear.min(axis=1)
        arg_plane = clear.argmin(axis=1)
        bad = np.where(row_min < 0.0)[0]
        worst = int(np.argmin(row_min))
        listed = [
            {
                "row": entries[int(j)][0],
                "t": entries[int(j)][1],
                "plane": names[int(arg_plane[j])],
                "clearance_m": float(row_min[j]),
            }
            for j in bad[:max_listed]
        ]
        violating_rows.update(entries[int(j)][0] for j in bad)
        overall_min = min(overall_min, float(row_min[worst]))
        out["points"][kind] = {
            "n": len(entries),
            "min_clearance_m": float(row_min[worst]),
            "min_clearance_row": entries[worst][0],
            "min_clearance_t": entries[worst][1],
            "min_clearance_plane": names[int(arg_plane[worst])],
            "n_violations": int(bad.size),
            "first_violations": listed,
        }
    out["min_clearance_m"] = overall_min
    out["n_violating_rows"] = len(violating_rows)
    out["fits"] = len(violating_rows) == 0
    return out


# --------------------------------------------------------------------------------------------
# Report assembly
# --------------------------------------------------------------------------------------------
def finalize(
    planes: Sequence[TaughtPlane],
    *,
    margin_m: float,
    out_path: Optional[Path],
    start_xyz: Optional[Sequence[float]],
    start_source: str,
    start_note: str = "",
    check_trajectory_path: Optional[Path] = None,
    tcp_offset_in_flange_m: Sequence[float] = (0.0, 0.0, 0.0),
    overwrite: bool = False,
    start_q: Optional[Sequence[float]] = None,
    point_model: Any = None,
    now_fn: Callable[[], str] = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"),
    print_fn: Callable[..., None] = print,
) -> TeachInReport:
    """Build the YAML, verify it, run the sanity checks, and write the file only if they pass.

    Fails (writes nothing) on: contradictory planes, a volume that is not closed (or is empty /
    larger than the extent cap), an UNCHECKED start pose, or a start pose outside the volume."""
    report = TeachInReport(ok=False, planes=list(planes), margin_m=float(margin_m))
    if not planes:
        report.messages.append("no planes taught; nothing written")
        print_fn(report.messages[-1])
        return report

    contradictions, warns = check_contradictions(planes, margin_m)
    report.contradictions, report.near_other_plane_warnings = contradictions, warns
    yaml_text = render_yaml(planes, margin_m, generated_at=now_fn())
    volume = verify_roundtrip(yaml_text, planes, margin_m)
    report.yaml_text, report.volume = yaml_text, volume
    print_fn(f"round trip OK: {len(volume.planes)} planes parse through workspace_volume_from_section")

    failures: list[str] = []
    if contradictions:
        for c in contradictions:
            failures.append(
                f"CONTRADICTION: taught point of {c['point']!r} is {-c['clearance_m']:.4f} m OUTSIDE plane {c['plane']!r}"
            )
    for w in warns:
        print_fn(
            f"warning: taught point of {w['point']!r} is only {w['clearance_m']:.4f} m inside plane {w['plane']!r} "
            f"(< margin {margin_m:.3f} m)"
        )

    for problem in closed_volume_problems(volume):
        failures.append(f"NOT A CLOSED VOLUME: {problem}")

    report.start_check = start_pose_check(
        volume, start_xyz, source=start_source, note=start_note, start_q=start_q, point_model=point_model
    )
    sc = report.start_check
    if sc["status"] == "unchecked":
        print_fn(f"start pose check: UNCHECKED ({sc['detail']})")
        failures.append(
            "START POSE UNCHECKED: the volume is only written once the start pose is shown to be inside it; "
            "pass --start-q-rad (all body points) or --start-tcp (flange only)"
        )
    else:
        print_fn(
            f"start pose check ({sc['source']}, {sc['points_checked']}): {sc['status'].upper()}  raw clearance "
            f"{sc['raw_clearance_m']:.4f} m (need >= margin {margin_m:.3f} m), tightest {sc['worst_point']} vs plane "
            f"{sc['worst_plane']}"
        )
        if sc["points_checked"] == "flange_only":
            print_fn("  body points NOT checked (--start-tcp gives a flange position only; use --start-q-rad)")
        for b in sc.get("body_points", []):
            pos = b["position_m"]
            print_fn(
                f"  {b['point']:<20s} at ({pos[0]:+.4f}, {pos[1]:+.4f}, {pos[2]:+.4f}) m  r={b['radius_m']:.3f}  "
                f"clearance {b['min_clearance_m']:+.4f} m to {b['plane']}"
            )
        if not sc["ok"]:
            failures.append(
                f"START POSE OUTSIDE the volume: {sc['worst_point']} clearance {sc['raw_clearance_m']:.4f} m < margin "
                f"{margin_m:.3f} m on plane {sc['worst_plane']!r}"
            )

    if check_trajectory_path is not None:
        report.trajectory_check = check_trajectory(
            volume, check_trajectory_path, tcp_offset_in_flange_m=tcp_offset_in_flange_m
        )
        tc = report.trajectory_check
        print_fn(f"trajectory check ({tc['path']}): {tc['n_rows']} rows, min clearance {tc['min_clearance_m']:.4f} m, "
                 f"{tc['n_violating_rows']} violating rows -> {'FITS' if tc['fits'] else 'DOES NOT FIT'}")
        for kind, info in tc["points"].items():
            print_fn(f"  {kind}: n={info['n']} min {info['min_clearance_m']:.4f} m at row {info['min_clearance_row']} "
                     f"(t={info['min_clearance_t']}) plane {info['min_clearance_plane']}, {info['n_violations']} violations")
            for v in info["first_violations"]:
                print_fn(f"    row {v['row']} t={v['t']} crossed {v['plane']} by {-v['clearance_m']:.4f} m")
        print_fn(tc["advisory"])

    for f in failures:
        print_fn(f"FAIL: {f}")
    report.messages.extend(failures)
    if failures:
        print_fn("nothing written (fix the planes and re-teach, or undo the offending plane).")
        return report

    if out_path is not None:
        out_path = Path(out_path)
        if out_path.exists() and not overwrite:
            report.messages.append(f"{out_path} already exists; pass --overwrite to replace it. Nothing written.")
            print_fn(report.messages[-1])
            return report
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(yaml_text, encoding="utf-8")
        report.out_path = out_path
        verify_roundtrip(out_path.read_text(encoding="utf-8"), planes, margin_m)
        print_fn(f"wrote {out_path} (re-read and re-parsed OK)")
    report.ok = True
    return report


# --------------------------------------------------------------------------------------------
# Replay and interactive modes
# --------------------------------------------------------------------------------------------
def planes_from_jsonl(
    path: Path, *, tcp_offset_in_flange_m: Sequence[float], now_fn: Callable[[], str], point_model: Any = None
) -> list[TaughtPlane]:
    """Rows ``{name, normal, q | tcp_pose}``: ``q`` (6) -> FK flange (preferred); ``tcp_pose`` 6 -> TCP
    corrected to the flange; ``tcp_pose`` 3 -> a flange position as given."""
    planes: list[TaughtPlane] = []
    for i, row in enumerate(_load_jsonl(path)):
        for key in ("name", "normal"):
            if key not in row:
                raise TeachInError(f"{path}: row {i} is missing {key!r}")
        if "q" not in row and "tcp_pose" not in row:
            raise TeachInError(f"{path}: row {i} is missing 'q' or 'tcp_pose'")
        normal = row["normal"]
        n = normal_from_keyword(normal) if isinstance(normal, str) else unit_normal(normal)
        if "q" in row:
            q = np.asarray(row["q"], dtype=np.float64).reshape(-1)
            if q.shape != (6,) or not np.all(np.isfinite(q)):
                raise TeachInError(f"{path}: row {i}: q must be 6 finite joint angles")
            point = (point_model or point_model_for_config(None)).flange(q)[0]
        else:
            point = tcp_pose_to_flange_xyz(row["tcp_pose"], tcp_offset_in_flange_m)
        planes.append(
            make_plane(str(row["name"]), n, point, timestamp=str(row.get("timestamp") or now_fn()), source="replay")
        )
    return planes


def _receive_only_factory(robot_ip: str, frequency_hz: float) -> Any:
    """Build the RTDE RECEIVE interface only. No control interface is imported or constructed."""
    from rtde_receive import RTDEReceiveInterface

    return RTDEReceiveInterface(robot_ip, frequency_hz)


def run_session(
    read_tcp_pose: Callable[[], Sequence[float]],
    *,
    tcp_offset_in_flange_m: Sequence[float],
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[..., None] = print,
    n_samples: int = DEFAULT_SAMPLES,
    window_s: float = DEFAULT_WINDOW_S,
    max_speed_mps: float = DEFAULT_MAX_SPEED_MPS,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    now_fn: Callable[[], str] = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"),
) -> Optional[list[TaughtPlane]]:
    """Interactive loop. Returns the taught planes on ``done``, or ``None`` if the operator quit."""
    planes: list[TaughtPlane] = []
    print_fn("Hold the arm still ON a boundary, then type: <name> <+|-><x|y|z>   (undo | list | done | quit)")
    while True:
        try:
            line = input_fn("teach> ")
        except EOFError:
            print_fn("input closed without 'done'; aborting, nothing written.")
            return None
        try:
            kind, payload = parse_command(line)
            if kind == "empty":
                continue
            if kind == "quit":
                print_fn("quit; nothing written.")
                return None
            if kind == "done":
                return planes
            if kind == "help":
                print_fn("<name> <+|-><x|y|z> | <name> nx ny nz | undo | list | done | quit")
            elif kind == "undo":
                if planes:
                    gone = planes.pop()
                    print_fn(f"removed {gone.name}")
                else:
                    print_fn("nothing to undo")
            elif kind == "list":
                if not planes:
                    print_fn("(no planes taught yet)")
                for p in planes:
                    print_fn(
                        f"  {p.name}: normal=({p.normal[0]:.3f}, {p.normal[1]:.3f}, {p.normal[2]:.3f}) "
                        f"offset={p.offset_m:.4f} m  flange=({p.point[0]:.4f}, {p.point[1]:.4f}, {p.point[2]:.4f})"
                    )
            elif kind == "add":
                name, normal = payload
                if any(p.name == name for p in planes):
                    raise TeachInError(f"plane name {name!r} already taught; undo it or pick another name")
                s = sample_flange_point(
                    read_tcp_pose,
                    tcp_offset_in_flange_m=tcp_offset_in_flange_m,
                    n_samples=n_samples,
                    window_s=window_s,
                    max_speed_mps=max_speed_mps,
                    sleep=sleep,
                    clock=clock,
                )
                plane = make_plane(
                    name, normal, s.flange_xyz, timestamp=now_fn(), n_samples=s.n_samples, speed_mps=s.speed_mps
                )
                planes.append(plane)
                print_fn(
                    f"recorded {name}: flange=({plane.point[0]:.4f}, {plane.point[1]:.4f}, {plane.point[2]:.4f}) m "
                    f"normal=({plane.normal[0]:.3f}, {plane.normal[1]:.3f}, {plane.normal[2]:.3f}) "
                    f"offset={plane.offset_m:.4f} m  (speed {s.speed_mps * 1e3:.3f} mm/s, spread {s.spread_m * 1e3:.2f} mm)"
                )
        except TeachInError as exc:
            print_fn(f"refused: {exc}")
        except Exception as exc:  # noqa: BLE001 - a read failure must not end the session or record anything
            print_fn(f"refused: state read failed ({type(exc).__name__}: {exc}); nothing recorded")


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                   help="read hardware.robot_ip and hardware.tcp_offset_in_flange_m from here (never modified)")
    p.add_argument("--robot-ip", default=None, help="default: hardware.robot_ip from --config (receive-only connection)")
    p.add_argument("--rtde-frequency-hz", type=float, default=125.0)
    p.add_argument("--tcp-offset-in-flange-m", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                   help="override hardware.tcp_offset_in_flange_m (PolyScope TCP position in the flange frame)")
    p.add_argument("--margin-m", type=float, default=DEFAULT_MARGIN_M)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="NEW file to write (existing files are never overwritten "
                   "unless --overwrite)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--from-jsonl", type=Path, default=None,
                   help="offline replay of rows {name, normal, tcp_pose}; connects to nothing")
    start = p.add_mutually_exclusive_group()
    start.add_argument("--start-q-rad", type=float, nargs=6, default=None, metavar="Q",
                       help="start joint angles: every body/tool ball at this q must be inside the volume "
                       "(default: pendulum.arm_q of --config, else GOAL1_W2NEG90_Q)")
    start.add_argument("--start-tcp", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                       help="start FLANGE position (base frame; taken as given, no TCP-offset correction). Checks "
                       "that one point only, not the body points -- prefer --start-q-rad")
    p.add_argument("--check-trajectory", type=Path, default=None,
                   help="jsonl trace with ee_pos or tcp_pose (and optional pendulum_tip); advisory, see caveat")
    p.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    p.add_argument("--window-s", type=float, default=DEFAULT_WINDOW_S)
    p.add_argument("--max-speed-mm-s", type=float, default=DEFAULT_MAX_SPEED_MPS * 1e3,
                   help="reject a recording if TCP speed over the window exceeds this")
    return p.parse_args(argv)


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[..., None] = print,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    args = parse_args(argv)
    try:
        offset = tuple(args.tcp_offset_in_flange_m) if args.tcp_offset_in_flange_m else tcp_offset_from_config(args.config)
        now_fn = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")  # noqa: E731
        model = point_model_for_config(args.config)
        print_fn("Probe: touch each boundary with the FLANGE (tool flange face). Body points (arm links, tool, "
                 "pendulum) are not taught; the run loops check every one of them against these planes.")

        if args.from_jsonl is not None:
            planes: Optional[list[TaughtPlane]] = planes_from_jsonl(
                args.from_jsonl, tcp_offset_in_flange_m=offset, now_fn=now_fn, point_model=model
            )
            print_fn(f"replayed {len(planes)} planes from {args.from_jsonl} (no robot connection)")
        else:
            ip = args.robot_ip or robot_ip_from_config(args.config)
            if not ip:
                raise TeachInError("no robot IP: pass --robot-ip or set hardware.robot_ip in --config")
            from hardware.link import UR5eLink

            link = UR5eLink(ip, args.rtde_frequency_hz, receive_factory=_receive_only_factory)
            link.connect(with_control=False)
            if link.has_control:  # cannot happen; asserted so a future change to the link cannot silently arm control
                link.disconnect()
                raise TeachInError("internal error: control interface is open in a receive-only tool")
            print_fn(f"connected RECEIVE-ONLY to {ip}; TCP offset in flange {list(offset)}")
            try:
                from hardware.workspace_guard import TCP_FK_TOLERANCE_M, check_tcp_matches_fk

                try:
                    st0 = link.read_state()
                except Exception as exc:  # noqa: BLE001 - no usable state: refuse, record nothing
                    raise TeachInError(
                        f"state read failed at connect ({type(exc).__name__}: {exc}); nothing recorded"
                    ) from exc
                fk_ok, _, detail = check_tcp_matches_fk(st0.tcp_pose, st0.q, model, offset)
                print_fn(f"TCP vs FK at connect: {detail}")
                if not fk_ok:
                    raise TeachInError(
                        f"the RTDE TCP disagrees with FK(q) by more than {TCP_FK_TOLERANCE_M * 1e3:.1f} mm; taught "
                        "flange points come from FK(q), so fix hardware.tcp_offset_in_flange_m (or the PolyScope TCP / "
                        "base calibration) first. Nothing recorded."
                    )
                planes = run_session(
                    # FLANGE from FK of the measured joints (3-vector: no TCP-offset correction applied).
                    lambda: model.flange(link.read_state().q)[0],
                    tcp_offset_in_flange_m=offset,
                    input_fn=input_fn,
                    print_fn=print_fn,
                    n_samples=args.samples,
                    window_s=args.window_s,
                    max_speed_mps=args.max_speed_mm_s * 1e-3,
                    sleep=sleep,
                    clock=clock,
                    now_fn=now_fn,
                )
            finally:
                link.disconnect()
        if planes is None:
            return 2

        start_xyz: Optional[np.ndarray] = None
        start_q: Optional[np.ndarray] = None
        start_note = ""
        if args.start_tcp is not None:
            start_xyz = np.asarray(args.start_tcp, dtype=np.float64)
            start_source = "--start-tcp (flange position)"
        elif args.start_q_rad is not None:
            start_q, start_source = np.asarray(args.start_q_rad, dtype=np.float64), "--start-q-rad"
        else:
            try:
                start_q, start_source = default_start_q(args.config)
            except Exception as exc:  # noqa: BLE001 - an unreadable start pose is an explicit UNCHECKED (fatal)
                start_source = "none"
                start_note = f"start pose unavailable ({type(exc).__name__}: {exc}); pass --start-q-rad or --start-tcp"

        report = finalize(
            planes,
            margin_m=args.margin_m,
            out_path=args.out,
            start_xyz=start_xyz,
            start_source=start_source,
            start_note=start_note,
            check_trajectory_path=args.check_trajectory,
            tcp_offset_in_flange_m=offset,
            overwrite=args.overwrite,
            now_fn=now_fn,
            print_fn=print_fn,
            start_q=start_q,
            point_model=model,
        )
        return 0 if report.ok else 1
    except TeachInError as exc:
        print_fn(f"error: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
