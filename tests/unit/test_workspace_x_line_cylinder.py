"""``x_line_cylinder`` workspace volume: an X-line cylinder (radius + half length) centred on the tool
point measured at run start; only the tool point is checked (pure math, no simulator).

User ruling 2026-12-07: radius 0.10 m, |x - x0| <= 0.40 m, tool point only."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from controller_core.safety import ImpedanceSafetyConfig, ImpedanceSafetyMonitor  # noqa: E402
from controller_core.workspace_points import WorkspacePointModel  # noqa: E402
from controller_core.workspace_volume import (  # noqa: E402
    MAX_WORKSPACE_VOLUME_RADIUS_M,
    WorkspacePointSet,
    WorkspaceVolume,
    XLineCylinderVolume,
    anchor_volume_from_points,
    check_monitor_points,
    closed_volume_problems,
    workspace_volume_from_section,
)
from hardware.safety import (  # noqa: E402
    WorkspaceVolumeRequiredError,
    require_workspace_volume_for_live_torque,
)

SECTION = {
    "kind": "x_line_cylinder",
    "radius_m": 0.10,
    "x_half_length_m": 0.40,
    "anchor": "start_tool_point",
    "points": ["tool"],
}
P0 = np.array([0.35, -0.20, 0.30])  # a start tool point that is NOT the config's nominal pose


def _vol(anchor=P0) -> XLineCylinderVolume:
    v = workspace_volume_from_section(dict(SECTION))
    assert isinstance(v, XLineCylinderVolume)
    if anchor is not None:
        v.anchor_at(anchor)
    return v


def _at(v, dx=0.0, dy=0.0, dz=0.0, name="flange"):
    return v.check({name: P0 + np.array([dx, dy, dz])})


# ------------------------------------------------------------------------------ boundary, exact
@pytest.mark.parametrize("sign", [+1.0, -1.0])
def test_radial_boundary_exact_circle_in_y_z_and_diagonal(sign):
    v = _vol()
    assert _at(v, dy=sign * 0.0999).ok
    r = _at(v, dy=sign * 0.1001)
    assert not r.ok and r.worst_plane == "radial"
    assert _at(v, dz=sign * 0.0999).ok and not _at(v, dz=sign * 0.1001).ok
    # a circle, not a square: the corner of the 0.1 box (0.0707, 0.0707) is exactly on it, 0.0720 is out
    c = 0.1 / math.sqrt(2.0)
    assert _at(v, dy=sign * c * 0.999, dz=sign * c * 0.999).ok
    assert not _at(v, dy=sign * c * 1.001, dz=sign * c * 1.001).ok
    assert not _at(v, dy=sign * 0.08, dz=-sign * 0.08).ok  # |(0.08, 0.08)| = 0.113 > 0.1 although each < 0.1


@pytest.mark.parametrize("sign", [+1.0, -1.0])
def test_axial_boundary_plus_x_and_minus_x(sign):
    v = _vol()
    assert _at(v, dx=sign * 0.3999).ok
    r = _at(v, dx=sign * 0.4001)
    assert not r.ok and r.worst_plane == "axial"
    assert _at(v, dx=sign * 0.30).ok  # 30 cm along X is inside
    assert not _at(v, dx=sign * 0.41).ok  # 41 cm is out


def test_clearances_and_min_clearance():
    v = _vol()
    res = _at(v, dx=0.25, dy=0.06, dz=0.0)
    assert res.ok
    assert res.clearances["flange"]["radial"] == pytest.approx(0.04, abs=1e-12)
    assert res.clearances["flange"]["axial"] == pytest.approx(0.15, abs=1e-12)
    assert res.min_clearance_m == pytest.approx(0.04, abs=1e-12)
    assert res.worst_plane == "radial" and res.worst_point == "flange"


def test_trip_message_names_point_radial_dx_and_limits():
    v = _vol()
    msg = _at(v, dx=0.05, dy=0.11).reason
    assert "tool point flange" in msg and "x_line_cylinder" in msg
    assert "radial distance" in msg and "0.1100 m (limit 0.1000 m)" in msg
    assert "|dx| = 0.0500 m (limit 0.4000 m)" in msg
    msg = _at(v, dx=-0.41).reason
    assert "|dx| = 0.4100 m (limit 0.4000 m)" in msg


# ------------------------------------------------------------------------------ anchoring
def test_anchor_is_the_measured_start_not_the_nominal_pose():
    v = workspace_volume_from_section(dict(SECTION))
    assert not v.anchored
    start = np.array([0.10, 0.55, 0.12])
    assert anchor_volume_from_points(v, {"flange": start}) is True
    assert v.anchor_m == tuple(start)
    assert v.check({"flange": start}).ok
    assert v.check({"flange": start + [0.0, 0.0995, 0.0]}).ok
    assert not v.check({"flange": start + [0.0, 0.1005, 0.0]}).ok
    assert v.check({"flange": start + [-0.3999, 0.0, 0.0]}).ok
    # the first anchor wins: later calls (a different pose) never move the cylinder
    assert anchor_volume_from_points(v, {"flange": start + 1.0}) is False
    assert v.anchor_m == tuple(start)


def test_unanchored_check_fails_closed():
    v = workspace_volume_from_section(dict(SECTION))
    res = v.check({"flange": P0})
    assert not res.ok and "not anchored" in res.reason


def test_anchor_refuses_nonfinite_and_check_fails_closed_on_nonfinite_tool_point():
    v = workspace_volume_from_section(dict(SECTION))
    with pytest.raises(ValueError, match="3 finite"):
        v.anchor_at([0.0, math.nan, 0.0])
    assert anchor_volume_from_points(v, {"flange": [math.inf, 0, 0]}) is False and not v.anchored
    v.anchor_at(P0)
    res = v.check({"flange": [0.35, math.nan, 0.3]})
    assert not res.ok and "non-finite" in res.reason


def test_only_the_tool_point_is_checked_pendulum_and_body_points_are_ignored():
    v = _vol()
    pts = {
        "upper_arm_elbow": P0 + [5.0, 5.0, 5.0],  # far outside any volume
        "pendulum_tip": P0 + [0.0, 0.0, -9.0],
        "flange": P0 + [0.01, 0.01, 0.0],
    }
    radii = {"pendulum_tip": 0.5, "upper_arm_elbow": 0.5, "flange": 0.5}  # radii are not used either
    assert v.check(pts, radii=radii).ok
    names = ("upper_arm_elbow", "pendulum_tip", "flange")
    ps = WorkspacePointSet(
        names=names,
        positions=np.array([pts[n] for n in names]),
        radii=np.array([0.5, 0.5, 0.5]),
    )
    assert v.check(ps).ok


def test_missing_tool_point_fails_closed():
    v = _vol()
    res = v.check({"pendulum_tip": P0})
    assert not res.ok and "needs the tool point" in res.reason


def test_tool_point_name_resolution_tool_flange_tcp():
    v = _vol()
    for name in ("tool", "flange", "tcp"):
        assert v.check({name: P0}).ok
    # the explicit name wins over the aliases
    res = v.check({"tool": P0 + [0.5, 0, 0], "flange": P0})
    assert not res.ok and "tool point tool" in res.reason


def test_workspace_point_model_flange_is_the_tool_point_and_ball_radius_is_ignored():
    model = WorkspacePointModel()
    q = np.array([-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206])
    ps = model.point_set(q)
    v = workspace_volume_from_section(dict(SECTION))
    assert anchor_volume_from_points(v, ps)
    assert v.anchor_m == pytest.approx(tuple(ps.get("flange")))
    assert v.check(ps).ok
    assert v.check(ps).clearances["flange"]["radial"] == pytest.approx(0.10, abs=1e-12)  # radius 0.038 not subtracted


def test_far_anchor_is_rejected_by_closedness_and_check():
    v = workspace_volume_from_section(dict(SECTION))
    v.anchor_at([MAX_WORKSPACE_VOLUME_RADIUS_M, 0.0, 0.0])
    assert closed_volume_problems(v)
    res = v.check({"flange": [MAX_WORKSPACE_VOLUME_RADIUS_M, 0.0, 0.0]})
    assert not res.ok and "does not bound" in res.reason


# ------------------------------------------------------------------------------ parsing / closure
def test_yaml_roundtrip_reparses_every_field():
    v = workspace_volume_from_section(yaml.safe_load(yaml.safe_dump({"workspace_volume": SECTION}))["workspace_volume"])
    assert (v.kind, v.radius_m, v.x_half_length_m, v.anchor_mode, v.points, v.frame, v.margin_m) == (
        "x_line_cylinder", 0.10, 0.40, "start_tool_point", ("tool",), "base", 0.0,
    )
    assert v.to_dict() == SECTION | {"frame": "base"}
    assert workspace_volume_from_section(v.to_dict()).to_dict() == v.to_dict()
    assert not workspace_volume_from_section(v.to_dict()).anchored  # re-parsing never carries an anchor
    assert workspace_volume_from_section(v) is v


@pytest.mark.parametrize("bad", [0.0, -0.1, math.nan, math.inf, -math.inf, "abc"])
@pytest.mark.parametrize("key", ["radius_m", "x_half_length_m"])
def test_parse_rejects_nonpositive_nonfinite_values(key, bad):
    with pytest.raises(ValueError, match=key):
        workspace_volume_from_section(dict(SECTION, **{key: bad}))


@pytest.mark.parametrize("key", ["radius_m", "x_half_length_m"])
def test_parse_rejects_missing_fields(key):
    sec = dict(SECTION)
    del sec[key]
    with pytest.raises(ValueError, match=f"requires {key}"):
        workspace_volume_from_section(sec)
    with pytest.raises(ValueError, match=f"requires {key}"):
        workspace_volume_from_section(dict(sec, **{key: None}))


def test_parse_rejects_unknown_keys_anchor_points_frame_and_kind():
    with pytest.raises(ValueError, match="unknown workspace_volume keys"):
        workspace_volume_from_section(dict(SECTION, margin_m=0.02))
    with pytest.raises(ValueError, match="unknown workspace_volume keys"):
        workspace_volume_from_section(dict(SECTION, planes=[]))
    with pytest.raises(ValueError, match="anchor"):
        workspace_volume_from_section(dict(SECTION, anchor="origin"))
    with pytest.raises(ValueError, match="points"):
        workspace_volume_from_section(dict(SECTION, points=["tool", "pendulum_tip"]))
    with pytest.raises(ValueError, match="points"):
        workspace_volume_from_section(dict(SECTION, points=["flange"]))
    with pytest.raises(ValueError, match="frame"):
        workspace_volume_from_section(dict(SECTION, frame="world"))
    with pytest.raises(ValueError, match="unknown workspace_volume kind"):
        workspace_volume_from_section({"kind": "sphere", "radius_m": 0.1})


def test_plane_sections_are_unchanged_and_accept_an_explicit_planes_kind():
    planes = [{"name": "x_max", "normal": [1, 0, 0], "offset_m": 0.4}]
    a = workspace_volume_from_section({"planes": planes})
    b = workspace_volume_from_section({"kind": "planes", "planes": planes})
    assert isinstance(a, WorkspaceVolume) and a == b
    assert workspace_volume_from_section({"kind": "planes"}) is None
    assert workspace_volume_from_section(None) is None


def test_closed_volume_problems_accepts_the_cylinder_and_bounds_its_resolved_extent():
    assert closed_volume_problems(workspace_volume_from_section(dict(SECTION))) == []
    assert closed_volume_problems(_vol()) == []
    assert closed_volume_problems(XLineCylinderVolume(0.1, 5.0))  # half length beyond 2 m of the base
    far = XLineCylinderVolume(0.1, 0.4, anchor=[1.8, 0.5, 0.0])
    assert closed_volume_problems(far)


# ------------------------------------------------------------------------------ live-torque refusal
def test_refusal_accepts_the_cylinder_and_still_refuses_missing_or_invalid():
    cyl = workspace_volume_from_section(dict(SECTION))
    require_workspace_volume_for_live_torque("workspace", cyl, entry_point="t")
    require_workspace_volume_for_live_torque("workspace", _vol(), entry_point="t")
    with pytest.raises(WorkspaceVolumeRequiredError, match="no workspace volume is configured"):
        require_workspace_volume_for_live_torque("workspace", None, entry_point="t")
    with pytest.raises(WorkspaceVolumeRequiredError, match="cannot be the only spatial bound"):
        require_workspace_volume_for_live_torque("workspace", XLineCylinderVolume(0.1, 5.0), entry_point="t")
    for bad in ({"radius_m": 0.0}, {"radius_m": math.nan}, {"x_half_length_m": -1.0}, {"x_half_length_m": math.inf}):
        with pytest.raises(ValueError):  # refused at parse time, before any hardware
            require_workspace_volume_for_live_torque(
                "workspace", workspace_volume_from_section(dict(SECTION, **bad)), entry_point="t"
            )
    sec = dict(SECTION)
    del sec["radius_m"]
    with pytest.raises(ValueError):
        require_workspace_volume_for_live_torque("workspace", workspace_volume_from_section(sec), entry_point="t")


def test_refusal_start_pose_check_does_not_anchor_an_unanchored_cylinder_on_a_nominal_pose():
    cyl = workspace_volume_from_section(dict(SECTION))
    nominal = WorkspacePointSet(names=("flange",), positions=np.array([[0.0, 0.0, 0.0]]), radii=np.array([0.038]))
    require_workspace_volume_for_live_torque("workspace", cyl, entry_point="t", start_points=nominal)
    assert not cyl.anchored  # the configured/nominal pose is trivially inside and must not anchor it
    # an already-anchored cylinder keeps the existing start semantics: the start ball must be inside
    anchored = _vol()
    far = WorkspacePointSet(names=("flange",), positions=np.array([P0 + [0.5, 0, 0]]), radii=np.array([0.0]))
    with pytest.raises(WorkspaceVolumeRequiredError, match="not inside"):
        require_workspace_volume_for_live_torque("workspace", anchored, entry_point="t", start_points=far)


# ------------------------------------------------------------------------------ monitors
def test_check_monitor_points_fails_closed_when_unanchored_unless_a_sim_opts_in():
    v = workspace_volume_from_section(dict(SECTION))
    r = check_monitor_points(v, default_points={"tcp": P0})  # real loops: no auto-anchor
    assert not r.ok and "not anchored" in r.reason and not v.anchored
    ps = WorkspacePointSet(names=("flange",), positions=np.array([P0]), radii=np.zeros(1))
    assert not check_monitor_points(v, default_points={"tcp": P0}, workspace_points=ps).ok and not v.anchored
    mon = ImpedanceSafetyMonitor(ImpedanceSafetyConfig(
        guard_profile="workspace", workspace_volume=dict(SECTION),
        emergency_stop_on_joint_limit=False, max_joint_velocity_radps=100.0))
    st = mon.check(_state(P0), orientation_error_norm=0.0)
    assert not st.ok and "x_line_cylinder" in st.reason and not mon.cfg.workspace_volume.anchored


def test_monitor_reset_clears_the_anchor_so_a_reused_config_never_carries_an_old_run():
    mon = ImpedanceSafetyMonitor(ImpedanceSafetyConfig(
        guard_profile="workspace", workspace_volume=dict(SECTION),
        emergency_stop_on_joint_limit=False, max_joint_velocity_radps=100.0))
    vol = mon.cfg.workspace_volume
    vol.anchor_at(P0)
    mon.reset(keep_workspace_anchor=True)  # real loops: the start check anchored just before
    assert vol.anchor_m == tuple(P0)
    mon.reset()
    assert not vol.anchored
    # a new monitor built on the same config instance starts from whatever the instance holds: reset clears it
    vol.anchor_at(P0 + [0.2, 0.0, 0.0])
    ImpedanceSafetyMonitor(mon.cfg).reset()
    assert not vol.anchored


def test_anchor_volume_from_points_force_and_bool_str_extents_rejected():
    v = workspace_volume_from_section(dict(SECTION))
    ps = lambda p: WorkspacePointSet(names=("flange",), positions=np.array([p]), radii=np.zeros(1))
    assert anchor_volume_from_points(v, ps(P0))
    assert not anchor_volume_from_points(v, ps(P0 + [0.2, 0, 0]))  # first wins
    assert v.anchor_m == tuple(P0)
    assert anchor_volume_from_points(v, ps(P0 + [0.2, 0, 0]), force=True)
    assert v.anchor_m == tuple(P0 + [0.2, 0, 0])
    for bad in (True, False, "0.1", "0.10"):
        with pytest.raises(ValueError, match="finite number"):
            XLineCylinderVolume(bad, 0.4)
        with pytest.raises(ValueError, match="finite number"):
            XLineCylinderVolume(0.1, bad)
    for key in ("radius_m", "x_half_length_m"):
        for bad in (True, "0.1"):
            with pytest.raises(ValueError):
                workspace_volume_from_section({**SECTION, key: bad})


def test_check_monitor_points_auto_anchor_flag_anchors_on_default_and_fk_paths():
    v = workspace_volume_from_section(dict(SECTION))
    r = check_monitor_points(v, default_points={"tcp": P0}, auto_anchor=True)
    assert r.ok and v.anchor_m == tuple(P0)
    assert not check_monitor_points(v, default_points={"tcp": P0 + [0.0, 0.11, 0.0]}, auto_anchor=True).ok
    v2 = workspace_volume_from_section(dict(SECTION))
    ps = WorkspacePointSet(names=("upper_arm_elbow", "flange"), positions=np.array([[9.0, 9, 9], P0]), radii=np.zeros(2))
    assert check_monitor_points(v2, default_points={"tcp": [0, 0, 0]}, workspace_points=ps, auto_anchor=True).ok
    assert v2.anchor_m == tuple(P0)  # the FK tool point, not the default tcp, anchored it


def _state(ee):
    return {"q": np.zeros(6), "qd": np.zeros(6), "ee_pos": np.asarray(ee, dtype=float)}


def test_impedance_safety_monitor_trips_with_the_volume_reason_on_both_axes():
    cfg = ImpedanceSafetyConfig(
        guard_profile="workspace", workspace_volume=dict(SECTION),
        emergency_stop_on_joint_limit=False, max_joint_velocity_radps=100.0,
    )
    assert isinstance(cfg.workspace_volume, XLineCylinderVolume)
    for delta, expect in (([0.0, 0.11, 0.0], "radial distance"), ([0.0, 0.0, -0.11], "radial distance"),
                          ([0.41, 0.0, 0.0], "|dx| = 0.4100"), ([-0.41, 0.0, 0.0], "|dx| = 0.4100"),
                          ([0.30, 0.0, 0.0], None), ([-0.30, 0.0, 0.0], None)):
        mon = ImpedanceSafetyMonitor(ImpedanceSafetyConfig(
            guard_profile="workspace", workspace_volume=dict(SECTION),
            emergency_stop_on_joint_limit=False, max_joint_velocity_radps=100.0))
        mon.workspace_auto_anchor = True  # sim-style explicit opt-in
        assert mon.check(_state(P0), orientation_error_norm=0.0).ok  # first live cycle anchors at P0
        st = mon.check(_state(P0 + np.asarray(delta)), orientation_error_norm=0.0)
        if expect is None:
            assert st.ok, st.reason
        else:
            assert not st.ok and "x_line_cylinder" in st.reason and expect in st.reason
            assert st.workspace_worst_point == "tcp"
