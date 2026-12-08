"""XLineCylinderVolume.heading_rad (line frame): heading 0 is today's cylinder, bit for bit."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from controller_core.workspace_volume import (  # noqa: E402
    XLineCylinderVolume,
    anchor_volume_from_points,
    workspace_volume_from_section,
)

ANCHOR = np.array([-0.5186, -0.3185, 0.2833])
SECTION = {"kind": "x_line_cylinder", "radius_m": 0.10, "x_half_length_m": 0.40,
           "anchor": "start_tool_point", "points": ["tool"]}


def _along(heading, s, lat=0.0, dz=0.0):
    u = np.array([math.cos(heading), math.sin(heading), 0.0])
    v = np.array([-math.sin(heading), math.cos(heading), 0.0])
    return ANCHOR + s * u + lat * v + np.array([0.0, 0.0, dz])


def test_heading_zero_is_the_unchanged_cylinder():
    a = XLineCylinderVolume(0.10, 0.40, anchor=ANCHOR)
    b = XLineCylinderVolume(0.10, 0.40, anchor=ANCHOR, heading_rad=0.0)
    assert a.heading_rad == 0.0 and a == b
    assert "heading_rad" not in a.to_dict()  # historical dict
    for d in ([0, 0.0999, 0], [0, 0.1001, 0], [0.3999, 0, 0], [-0.4001, 0, 0], [0.2, 0.05, 0.05]):
        p = ANCHOR + np.array(d)
        ra, rb = a.check({"tool": p}), b.check({"tool": p})
        assert (ra.ok, ra.min_clearance_m, ra.reason) == (rb.ok, rb.min_clearance_m, rb.reason)
    assert a.max_distance_from_base_m() == b.max_distance_from_base_m()


@pytest.mark.parametrize("heading", [-2.3688, 0.7, 2.5])
def test_along_line_inside_perpendicular_trips(heading):
    v = XLineCylinderVolume(0.10, 0.40, anchor=ANCHOR, heading_rad=heading)
    assert v.check({"tool": _along(heading, 0.3999)}).ok
    assert v.check({"tool": _along(heading, -0.3999)}).ok
    assert not v.check({"tool": _along(heading, 0.4001)}).ok
    assert v.check({"tool": _along(heading, 0.2, lat=0.0999)}).ok
    res = v.check({"tool": _along(heading, 0.0, lat=0.11)})
    assert not res.ok and "radial distance" in res.reason
    assert not v.check({"tool": _along(heading, 0.0, dz=0.11)}).ok
    # 0.11 m along BASE Y is not the same thing once the line is rotated
    base_y = ANCHOR + np.array([0.0, 0.11, 0.0])
    lat = abs(math.cos(heading) * 0.11)  # component of base-Y perpendicular to the line
    assert v.check({"tool": base_y}).ok == (math.hypot(lat, 0.0) <= 0.10 and abs(math.sin(heading) * 0.11) <= 0.40)


def test_to_dict_eq_repr_include_the_heading_and_yaml_refuses_it():
    v = XLineCylinderVolume(0.10, 0.40, heading_rad=-2.3688)
    d = v.to_dict()
    assert d["heading_rad"] == -2.3688
    assert "heading_rad=-2.3688" in repr(v)
    assert v != XLineCylinderVolume(0.10, 0.40)
    with pytest.raises(ValueError, match="runtime-only"):
        workspace_volume_from_section(d)  # heading_rad is never configurable in YAML
    d.pop("heading_rad")
    assert workspace_volume_from_section(d).heading_rad == 0.0
    assert v.fresh_copy().heading_rad == -2.3688
    with pytest.raises(ValueError):
        XLineCylinderVolume(0.10, 0.40, heading_rad=float("nan"))
    with pytest.raises(ValueError):
        XLineCylinderVolume(0.10, 0.40, heading_rad="1.0")


def test_anchor_volume_from_points_sets_the_heading_even_when_already_anchored():
    v = workspace_volume_from_section(SECTION)
    assert anchor_volume_from_points(v, {"tool": ANCHOR}, force=True, heading_rad=1.2)
    assert v.heading_rad == 1.2 and v.anchor_m == pytest.approx(tuple(ANCHOR))
    # not forced, already anchored: no re-anchor, but the heading is still taken
    assert not anchor_volume_from_points(v, {"tool": ANCHOR + 1.0}, heading_rad=-0.5)
    assert v.heading_rad == -0.5 and v.anchor_m == pytest.approx(tuple(ANCHOR))
    # None leaves it alone
    anchor_volume_from_points(v, {"tool": ANCHOR}, force=True)
    assert v.heading_rad == -0.5


def test_closed_distance_is_rotation_invariant_for_the_same_geometry():
    # the same anchor with a rotated cylinder: far point is |anchor_line + (+-L, rho)|, a real geometric bound
    for h in (0.0, 1.0, -2.3688):
        v = XLineCylinderVolume(0.10, 0.40, anchor=ANCHOR, heading_rad=h)
        far = v.max_distance_from_base_m()
        corner = _along(h, 0.40, lat=0.10)  # a real point of the cylinder
        assert np.linalg.norm(corner) <= far + 1e-12


def test_lab_plane_volumes_ignore_the_heading():
    plane = workspace_volume_from_section(
        {"margin_m": 0.0, "planes": [{"name": "x_max", "normal": [1, 0, 0], "offset_m": 1.0}]})
    assert not hasattr(plane, "heading_rad")
    p = {"tcp": np.array([0.99, 0.0, 0.3])}
    assert plane.check(p).ok
    # anchoring helper is a no-op for planes, with or without a heading
    assert anchor_volume_from_points(plane, p, force=True, heading_rad=1.0) is False
    assert plane.check(p).ok and not plane.check({"tcp": np.array([1.01, 0.0, 0.3])}).ok
