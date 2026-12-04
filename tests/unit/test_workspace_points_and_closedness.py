"""controller_core.workspace_points (FK body/tool balls) and the exact closedness check of
controller_core.workspace_volume (review WP-S C1/C3/C5). Pure numpy."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from controller_core.workspace_points import (  # noqa: E402
    DEFAULT_UR5E_BODY_POINTS,
    PendulumGeometry,
    UR5eForwardKinematics,
    WorkspacePointModel,
    interpolate_joint_path,
)
from controller_core.workspace_volume import (  # noqa: E402
    MAX_WORKSPACE_VOLUME_RADIUS_M,
    WorkspacePointSet,
    closed_volume_problems,
    recession_direction,
    volume_vertices,
    workspace_volume_from_section,
)

GOAL1_Q = np.array([-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206])
HANGING = 2.993912520992083   # sim hinge angle of the hanging equilibrium at GOAL1_Q (realrod)


def _vol(planes, margin=0.0):
    return workspace_volume_from_section({"margin_m": margin, "planes": [
        {"name": f"p{i}", "normal": list(n), "offset_m": float(o)} for i, (n, o) in enumerate(planes)]})


CUBE = [((1, 0, 0), 1.0), ((-1, 0, 0), 1.0), ((0, 1, 0), 1.0), ((0, -1, 0), 1.0), ((0, 0, 1), 1.0), ((0, 0, -1), 0.2)]


# ------------------------------------------------------------------ closedness (C5)
def test_one_plane_is_unbounded():
    v = _vol([((0, 0, -1), 0.1)])
    d = recession_direction(v)
    assert d is not None and np.max(np.array([[0, 0, -1]]) @ d) <= 1e-9
    assert "UNBOUNDED" in closed_volume_problems(v)[0]


def test_two_parallel_planes_are_unbounded():
    v = _vol([((0, 0, 1), 1.0), ((0, 0, -1), 0.2)])
    d = recession_direction(v)
    assert d is not None and abs(d[2]) < 1e-9      # any horizontal direction
    assert "UNBOUNDED" in closed_volume_problems(v)[0]


def test_three_planes_of_rank_two_are_unbounded_along_the_common_line():
    # normals all perpendicular to z: a triangular prism, infinite along z
    v = _vol([((1, 0, 0), 1.0), ((0, 1, 0), 1.0), ((-1, -1, 0), 1.0)])
    d = recession_direction(v)
    assert d is not None and abs(abs(d[2]) - 1.0) < 1e-9
    assert "UNBOUNDED" in closed_volume_problems(v)[0]


def test_cube_is_closed():
    v = _vol(CUBE)
    assert recession_direction(v) is None
    assert closed_volume_problems(v) == []
    assert volume_vertices(v).shape == (8, 3)


@pytest.mark.parametrize("missing", range(6))
def test_cube_minus_one_face_is_unbounded_along_that_face_normal(missing):
    planes = [p for i, p in enumerate(CUBE) if i != missing]
    v = _vol(planes)
    d = recession_direction(v)
    n_missing = np.asarray(CUBE[missing][0], float)
    assert d is not None and float(d @ n_missing) > 0.5
    assert "UNBOUNDED" in closed_volume_problems(v)[0]


def test_tetrahedron_is_closed_and_cone_with_rank_three_is_not():
    tet = _vol([((-1, 0, 0), 0.0), ((0, -1, 0), 0.0), ((0, 0, -1), 0.0), ((1, 1, 1), 1.0)])
    assert closed_volume_problems(tet) == []
    cone = _vol([((-1, 0, 0), 0.0), ((0, -1, 0), 0.0), ((0, 0, -1), 0.0)])   # rank 3, still open
    assert "UNBOUNDED" in closed_volume_problems(cone)[0]


def test_empty_after_margin_and_too_large_are_rejected():
    assert "EMPTY" in closed_volume_problems(_vol(CUBE, margin=0.7))[0]
    big = [(n, 100.0) for n, _ in CUBE]
    assert "reaches" in closed_volume_problems(_vol(big))[0]
    assert MAX_WORKSPACE_VOLUME_RADIUS_M == 2.0


def test_random_boxes_and_rotations_are_closed_and_open_ones_are_caught():
    rng = np.random.default_rng(0)
    for _ in range(30):
        R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        planes = [(tuple(R @ np.asarray(n, float)), o) for n, o in CUBE]
        assert closed_volume_problems(_vol(planes)) == []
        k = int(rng.integers(6))
        assert recession_direction(_vol([p for i, p in enumerate(planes) if i != k])) is not None


# ------------------------------------------------------------------ point set (C1/C3)
def _flange(q):
    return UR5eForwardKinematics().flange(q)


def test_point_names_and_radii_with_and_without_theta():
    pm = WorkspacePointModel(pendulum=PendulumGeometry())
    known = pm.point_set(GOAL1_Q, 0.3)
    unknown = pm.point_set(GOAL1_Q, None)
    body = [bp.name for bp in DEFAULT_UR5E_BODY_POINTS]
    assert list(known.names) == body + ["pendulum_hub_root", "pendulum_hub_end", "pendulum_tip"]
    assert list(unknown.names) == body + ["pendulum_hub_root", "pendulum_hub_end", "pendulum_sweep"]
    g = PendulumGeometry()
    assert known.radii[-1] == pytest.approx(0.004 + 0.12 * math.radians(2.0) + 0.002)
    assert unknown.radii[-1] == pytest.approx(0.12 + 0.004 + 0.002) == g.sweep_radius_m
    # no pendulum section -> arm only
    assert list(WorkspacePointModel().point_set(GOAL1_Q).names) == body


def test_realrod_tip_formula_hub_along_tool_x_rod_rotates_about_tool_x():
    """C1: hub root at tool (0,0,0.0445), hub 0.12 along tool X, rod 0.12, tip at rod-local +Z."""
    pm = WorkspacePointModel(pendulum=PendulumGeometry())
    p, R = _flange(GOAL1_Q)
    for th in np.linspace(-np.pi, np.pi, 13):
        tip = pm.point_set(GOAL1_Q, th).get("pendulum_tip")
        rod = np.array([0.0, -math.sin(th), math.cos(th)])   # R_x(th) @ (0,0,1)
        want = p + R @ (np.array([0.0, 0.0, 0.0445]) + np.array([0.12, 0.0, 0.0]) + 0.12 * rod)
        assert np.allclose(tip, want, atol=1e-12)
    hub_end = pm.point_set(GOAL1_Q, 0.0).get("pendulum_hub_end")
    assert np.allclose(hub_end, p + R @ np.array([0.12, 0.0, 0.0445]), atol=1e-12)


def test_hanging_tip_is_straight_below_the_hub_end_at_goal1_pose():
    pm = WorkspacePointModel(pendulum=PendulumGeometry())
    ps = pm.point_set(GOAL1_Q, HANGING)
    tip, hub_end = ps.get("pendulum_tip"), ps.get("pendulum_hub_end")
    assert np.linalg.norm(tip[:2] - hub_end[:2]) < 0.002
    assert hub_end[2] - tip[2] == pytest.approx(0.12, abs=0.001)


def test_the_legacy_world_z_formula_is_wrong_by_about_the_hub_length():
    """The pre-fix formula (flange + world-z hinge offset + rod along -z) misses the 0.12 m
    hub along tool X; measured error at the Goal 1 hanging pose ~0.12 m horizontally."""
    pm = WorkspacePointModel(pendulum=PendulumGeometry())
    tip = pm.point_set(GOAL1_Q, HANGING).get("pendulum_tip")
    p, _ = _flange(GOAL1_Q)
    legacy = p + np.array([0.0, 0.0, 0.0445]) + np.array([0.0, 0.0, -0.12])
    assert np.linalg.norm(tip - legacy) > 0.1


def test_tip_moves_by_the_chord_and_stays_inside_the_sweep_ball():
    pm = WorkspacePointModel(pendulum=PendulumGeometry())
    sweep = pm.point_set(GOAL1_Q, None)
    c, r = sweep.get("pendulum_sweep"), sweep.radii[-1]
    for th in np.linspace(-np.pi, np.pi, 37):
        tip = pm.point_set(GOAL1_Q, th).get("pendulum_tip")
        assert np.linalg.norm(tip - c) + 0.004 <= r + 1e-12   # the physical rod tip is inside the sweep ball
    a = pm.point_set(GOAL1_Q, 0.4).get("pendulum_tip")
    b = pm.point_set(GOAL1_Q, 0.5).get("pendulum_tip")
    assert np.linalg.norm(b - a) == pytest.approx(2 * 0.12 * math.sin(0.05), rel=1e-9)


def test_geometry_from_section_overrides_and_validates():
    g = PendulumGeometry.from_section({"rod_length_m": 0.30, "encoder_zero_uncertainty_rad": 0.0,
                                       "point_slack_m": 0.0, "hinge_axis_in_flange": [0, 0, 1],
                                       "rod_direction_at_zero_in_flange": [1, 0, 0]})
    assert g.rod_length_m == 0.30 and g.tip_radius_m == pytest.approx(0.004)
    assert PendulumGeometry.from_section(None) == PendulumGeometry()
    with pytest.raises(ValueError, match="perpendicular"):
        PendulumGeometry(rod_direction_at_zero_in_flange=(1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="rod_length_m"):
        PendulumGeometry(rod_length_m=0.0)
    with pytest.raises(ValueError, match="3 finite numbers"):
        PendulumGeometry(hub_root_in_flange_m=(0.0, float("nan"), 0.0))


def test_body_balls_follow_fk_frames():
    fk = UR5eForwardKinematics()
    frames = fk.frames(GOAL1_Q)
    ps = WorkspacePointModel(fk).point_set(GOAL1_Q)
    for bp in DEFAULT_UR5E_BODY_POINTS:
        p, R = frames[bp.frame]
        assert np.allclose(ps.get(bp.name), p + R @ np.asarray(bp.offset), atol=1e-12)


def test_point_set_check_equals_dict_check():
    pm = WorkspacePointModel(pendulum=PendulumGeometry())
    v = _vol(CUBE)
    ps = pm.point_set(GOAL1_Q, 1.0)
    pts, radii = ps.as_dicts()
    a, b = v.check(ps), v.check(pts, radii=radii)
    assert a.ok == b.ok and a.min_clearance_m == pytest.approx(b.min_clearance_m, abs=1e-15)
    assert a.worst_point == b.worst_point and isinstance(ps, WorkspacePointSet)


def test_clearance_counts_the_ball_radius():
    pm = WorkspacePointModel(pendulum=PendulumGeometry())
    ps = pm.point_set(GOAL1_Q, HANGING)
    tip = ps.get("pendulum_tip")
    floor = _vol([((0, 0, -1), -(float(tip[2]) - 0.05))] + CUBE[:5])   # floor 5 cm below the tip centre
    res = floor.check(ps)
    i = list(ps.names).index("pendulum_tip")
    assert res.min_clearance_m <= 0.05 - ps.radii[i] + 1e-12


# ------------------------------------------------------------------ joint paths (C2)
def test_interpolated_joint_path_steps_at_most_one_degree():
    a, b = GOAL1_Q, GOAL1_Q + np.array([0.5, -0.3, 0.2, 0.0, 1.0, -0.1])
    path = interpolate_joint_path(a, b)
    assert np.allclose(path[0], a) and np.allclose(path[-1], b)
    assert np.max(np.abs(np.diff(path, axis=0))) <= math.radians(1.0) + 1e-12
    assert len(interpolate_joint_path(a, a)) == 2
    with pytest.raises(ValueError):
        interpolate_joint_path(a, b[:5])
