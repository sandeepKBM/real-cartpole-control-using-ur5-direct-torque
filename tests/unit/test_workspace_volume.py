"""Workspace volume + guard profiles in controller_core (numpy only).

Covers controller_core/workspace_volume.py, the guard_profile split in
controller_core.safety.ImpedanceSafetyMonitor, the YAML helpers, and the
config/safety_profiles/legacy_tube.yaml record.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from controller_core.safety import (  # noqa: E402
    DEFAULT_GUARD_PROFILE,
    GUARD_PROFILE_LEGACY_TUBE,
    GUARD_PROFILE_WORKSPACE,
    ImpedanceSafetyConfig,
    ImpedanceSafetyMonitor,
    apply_safety_profile,
    guard_fields_from_section,
    guard_profile_summary,
    validated_guard_profile,
)
from controller_core.workspace_volume import (  # noqa: E402
    HalfSpace,
    WorkspaceVolume,
    workspace_volume_from_section,
)

LEGACY_PROFILE_PATH = REPO_ROOT / "config" / "safety_profiles" / "legacy_tube.yaml"

BOX = {
    "margin_m": 0.0,
    "planes": [
        {"name": "x_max", "normal": [1, 0, 0], "offset_m": 0.5},
        {"name": "floor", "normal": [0, 0, -1], "offset_m": -0.1},  # keep z >= 0.1
    ],
}


def _state(ee_pos=(0.0, 0.0, 0.5), qd=None) -> dict:
    return {
        "q": np.zeros(6),
        "qd": np.zeros(6) if qd is None else np.asarray(qd, dtype=np.float64),
        "ee_pos": np.asarray(ee_pos, dtype=np.float64),
    }


def _monitor(profile: str, **cfg) -> ImpedanceSafetyMonitor:
    mon = ImpedanceSafetyMonitor(ImpedanceSafetyConfig(guard_profile=profile, **cfg))
    mon.reset()
    mon.set_initial_position(np.array([0.0, 0.0, 0.5]), move_axis=0)
    return mon


# ----------------------------------------------------------------------------- volume geometry
def test_volume_inside_reports_true_clearance():
    vol = workspace_volume_from_section(BOX)
    res = vol.check({"tcp": [0.2, 0.0, 0.3]})
    assert res.ok and res.reason == ""
    assert res.clearances["tcp"]["x_max"] == pytest.approx(0.3)
    assert res.clearances["tcp"]["floor"] == pytest.approx(0.2)
    assert res.min_clearance_m == pytest.approx(0.2)
    assert (res.worst_point, res.worst_plane) == ("tcp", "floor")


def test_volume_outside_names_point_plane_and_depth():
    vol = workspace_volume_from_section(BOX)
    res = vol.check({"tcp": [0.55, 0.0, 0.3]})
    assert not res.ok
    assert res.reason == "workspace: tcp crossed x_max by 0.0500 m"
    assert res.min_clearance_m == pytest.approx(-0.05)


def test_volume_margin_shrinks_every_plane():
    vol = workspace_volume_from_section(dict(BOX, margin_m=0.06))
    # 0.05 m inside x_max: inside the raw plane, outside the margin.
    assert workspace_volume_from_section(BOX).check({"tcp": [0.45, 0, 0.3]}).ok
    res = vol.check({"tcp": [0.45, 0, 0.3]})
    assert not res.ok and "tcp crossed x_max by 0.0100 m" in res.reason


def test_volume_multiple_points_each_checked():
    vol = workspace_volume_from_section(BOX)
    res = vol.check({"tcp": [0.2, 0, 0.3], "pendulum_tip": [0.2, 0, 0.05]})
    assert not res.ok
    assert res.reason == "workspace: pendulum_tip crossed floor by 0.0500 m"
    assert res.clearances["tcp"]["floor"] == pytest.approx(0.2)
    both = vol.check({"tcp": [0.6, 0, 0.3], "pendulum_tip": [0.2, 0, 0.05]})
    assert both.reason == (
        "workspace: tcp crossed x_max by 0.1000 m; workspace: pendulum_tip crossed floor by 0.0500 m"
    )


def test_volume_radius_is_a_ball_around_the_point():
    vol = workspace_volume_from_section(BOX)
    assert vol.check({"tip": [0.2, 0, 0.15]}).ok
    res = vol.check({"tip": [0.2, 0, 0.15]}, radii={"tip": 0.08})
    assert not res.ok and "tip crossed floor by 0.0300 m" in res.reason


def test_volume_nonfinite_point_fails_closed():
    vol = workspace_volume_from_section(BOX)
    res = vol.check({"tcp": [np.nan, 0, 0.3]})
    assert not res.ok and res.reason == "workspace: tcp position is non-finite"


def test_non_unit_normal_is_normalized_with_its_offset():
    # 2x . p <= 1  is the same half-space as  x <= 0.5; clearance is a true distance.
    plane = HalfSpace.from_raw("x_max", [2, 0, 0], 1.0)
    assert plane.normal == (1.0, 0.0, 0.0) and plane.offset_m == pytest.approx(0.5)


@pytest.mark.parametrize(
    "section",
    [None, {}, {"planes": []}, {"margin_m": 0.02, "planes": None}],
)
def test_empty_or_missing_section_means_no_volume(section):
    assert workspace_volume_from_section(section) is None


@pytest.mark.parametrize(
    "section, match",
    [
        ({"planes": [{"name": "a", "normal": [0, 0, 0], "offset_m": 0}]}, "non-zero"),
        ({"planes": [{"name": "a", "normal": [1, 0], "offset_m": 0}]}, "3 finite"),
        ({"planes": [{"name": "a", "normal": [1, 0, 0]}]}, "missing"),
        ({"planes": [{"name": "a", "normal": [1, 0, 0], "offset_m": 0, "offset": 1}]}, "unknown"),
        ({"plane": []}, "unknown workspace_volume keys"),
        ({"frame": "tool", "planes": [{"name": "a", "normal": [1, 0, 0], "offset_m": 0}]}, "frame"),
        ({"margin_m": -0.1, "planes": [{"name": "a", "normal": [1, 0, 0], "offset_m": 0}]}, "margin_m"),
        (
            {"planes": [{"name": "a", "normal": [1, 0, 0], "offset_m": 0}, {"name": "a", "normal": [0, 1, 0], "offset_m": 0}]},
            "unique",
        ),
    ],
)
def test_bad_sections_are_rejected_loudly(section, match):
    with pytest.raises(ValueError, match=match):
        workspace_volume_from_section(section)


def test_to_dict_roundtrips():
    vol = workspace_volume_from_section(dict(BOX, margin_m=0.01))
    again = workspace_volume_from_section(vol.to_dict())
    assert again == vol


# ----------------------------------------------------------------------------- guard profile parsing
def test_default_profile_is_workspace():
    assert DEFAULT_GUARD_PROFILE == GUARD_PROFILE_WORKSPACE
    assert ImpedanceSafetyConfig().guard_profile == "workspace"
    assert ImpedanceSafetyConfig().workspace_volume is None
    assert validated_guard_profile(None) == "workspace"
    assert validated_guard_profile(" Legacy_Tube ") == "legacy_tube"
    with pytest.raises(ValueError, match="guard_profile"):
        ImpedanceSafetyConfig(guard_profile="tube")


def test_guard_fields_from_section_reaches_config():
    fields = guard_fields_from_section({"guard_profile": "legacy_tube", "workspace_volume": BOX})
    cfg = ImpedanceSafetyConfig(**fields)
    assert cfg.guard_profile == "legacy_tube"
    assert isinstance(cfg.workspace_volume, WorkspaceVolume)
    assert [p.name for p in cfg.workspace_volume.planes] == ["x_max", "floor"]
    # A raw mapping handed straight to the dataclass is parsed too.
    assert isinstance(ImpedanceSafetyConfig(workspace_volume=BOX).workspace_volume, WorkspaceVolume)


# ----------------------------------------------------------------------------- monitor: workspace profile
def test_workspace_profile_5cm_y_drift_and_04rad_orientation_do_not_trip_but_are_reported():
    mon = _monitor("workspace")
    status = mon.check(_state(ee_pos=(0.0, 0.05, 0.5)), axis_error=0.0, orientation_error_norm=0.4)
    assert status.ok is True and status.reason == ""
    assert status.guard_profile == "workspace"
    assert "|Y-Y0| > 0.03 m" in status.advisory_reason
    assert "||orientation error|| > 0.25 rad" in status.advisory_reason
    assert status.workspace_min_clearance_m is None  # no volume configured


def test_workspace_profile_growth_is_advisory():
    mon = _monitor("workspace", max_axis_error_growth_steps=3)
    statuses = [
        mon.check(_state(), axis_error=e, orientation_error_norm=0.0, axis_target_moving=False)
        for e in (0.001, 0.002, 0.003, 0.004)
    ]
    assert all(s.ok for s in statuses)
    assert statuses[-1].advisory_reason == "|axis_error| grew for 3 consecutive steps"


def test_workspace_profile_keeps_rate_and_integrity_guards():
    mon = _monitor("workspace")
    fast = mon.check(_state(qd=[0, 0, 0, 0, 0, 2.0]), axis_error=0.0, orientation_error_norm=0.0)
    assert not fast.ok and fast.reason == "|qd| > 1.5 rad/s"
    nan = mon.check(
        {"q": np.full(6, np.nan), "qd": np.zeros(6), "ee_pos": np.array([0, 0, 0.5])},
        axis_error=0.0,
        orientation_error_norm=0.0,
    )
    assert not nan.ok and "NaN/Inf in joint state" in nan.reason
    limit = mon.check(
        {"q": np.full(6, 7.0), "qd": np.zeros(6), "ee_pos": np.array([0, 0, 0.5])},
        axis_error=0.0,
        orientation_error_norm=0.0,
    )
    assert not limit.ok and "joint limit violated" in limit.reason


def test_monitor_trips_on_workspace_volume_with_reason_in_both_profiles():
    for profile in ("workspace", "legacy_tube"):
        mon = _monitor(profile, workspace_volume=BOX)
        inside = mon.check(_state(ee_pos=(0.0, 0.0, 0.5)), axis_error=0.0, orientation_error_norm=0.0)
        assert inside.ok and inside.workspace_min_clearance_m == pytest.approx(0.4)
        out = mon.check(_state(ee_pos=(0.52, 0.0, 0.5)), axis_error=0.0, orientation_error_norm=0.0)
        assert not out.ok
        assert out.reason.endswith("workspace: tcp crossed x_max by 0.0200 m"), (profile, out.reason)


def test_monitor_checks_extra_points_with_radii():
    mon = _monitor("workspace", workspace_volume=BOX)
    status = mon.check(
        _state(),
        axis_error=0.0,
        orientation_error_norm=0.0,
        extra_points={"pendulum_tip": [0.0, 0.0, 0.12]},
        point_radii={"pendulum_tip": 0.05},
    )
    assert not status.ok and status.reason == "workspace: pendulum_tip crossed floor by 0.0300 m"


# ----------------------------------------------------------------------------- monitor: legacy profile
def _drive(profile: str, seq, **cfg):
    mon = _monitor(profile, **cfg)
    return [
        mon.check(_state(ee_pos=ee), axis_error=err, orientation_error_norm=orient, axis_target_moving=False)
        for ee, err, orient in seq
    ]


SEQUENCE = [((0.0, 0.01 * i, 0.5), 0.001 * i, 0.06 * i) for i in range(8)]


def test_legacy_tube_trips_at_the_same_step_with_the_same_reason():
    legacy = _drive("legacy_tube", SEQUENCE)
    first = next(i for i, s in enumerate(legacy) if not s.ok)
    # Y drift 0.04 > 0.03 at step 4; orientation 0.24 is still under 0.25 there.
    assert first == 4
    assert legacy[first].reason == "|Y-Y0| > 0.03 m"
    assert legacy[5].reason == "|Y-Y0| > 0.03 m; ||orientation error|| > 0.25 rad"
    assert all(s.advisory_reason == "" for s in legacy)
    # Same inputs under workspace: identical text, moved to advisory_reason, nothing trips.
    ws = _drive("workspace", SEQUENCE)
    assert all(s.ok for s in ws)
    assert [s.advisory_reason for s in ws] == [s.reason for s in legacy]


def test_legacy_tube_reason_order_unchanged_with_rate_guard():
    mon = _monitor("legacy_tube")
    s = mon.check(_state(ee_pos=(0.0, 0.05, 0.5), qd=[2.0, 0, 0, 0, 0, 0]), axis_error=0.0, orientation_error_norm=0.3)
    assert s.reason == "|qd| > 1.5 rad/s; |Y-Y0| > 0.03 m; ||orientation error|| > 0.25 rad"


# ----------------------------------------------------------------------------- profile file + overlay
def test_legacy_profile_overlay_sets_only_guard_profile():
    profile = yaml.safe_load(LEGACY_PROFILE_PATH.read_text(encoding="utf-8"))
    ctrl = {"gains": {"kp_x": 1.0}, "safety": {"max_abs_y_drift_m": 0.05, "max_orientation_error_rad": 0.35}}
    merged = apply_safety_profile(ctrl, profile)
    assert merged["safety"] == {
        "max_abs_y_drift_m": 0.05,
        "max_orientation_error_rad": 0.35,
        "guard_profile": "legacy_tube",
    }
    assert merged["gains"] == ctrl["gains"]
    assert "guard_profile" not in ctrl["safety"]  # input untouched


def test_legacy_profile_reference_values_match_code_defaults():
    ref = yaml.safe_load(LEGACY_PROFILE_PATH.read_text(encoding="utf-8"))["reference_tube_defaults"]
    cfg = ImpedanceSafetyConfig()
    for key, value in ref["impedance_safety_config"].items():
        assert getattr(cfg, key) == value, key


def test_guard_profile_summary_counts_advisories():
    vol = workspace_volume_from_section(BOX)
    cfg = ImpedanceSafetyConfig(workspace_volume=vol)
    rows = [
        {"time_s": 0.0, "workspace_min_clearance_m": 0.3},
        {"time_s": 0.1, "tube_advisory": "|Y-Y0| > 0.03 m", "workspace_min_clearance_m": 0.2},
        {"time_s": 0.2, "tube_advisory": "|Y-Y0| > 0.03 m", "workspace_min_clearance_m": 0.25},
    ]
    out = guard_profile_summary(cfg, rows)
    assert out["guard_profile"] == "workspace"
    assert out["tube_advisory_count"] == 2
    assert out["tube_advisory_first_reason"] == "|Y-Y0| > 0.03 m"
    assert out["tube_advisory_first_time_s"] == 0.1
    assert out["workspace_min_clearance_m"] == pytest.approx(0.2)
    assert out["workspace_volume"]["planes"][0]["name"] == "x_max"
    assert math.isclose(out["workspace_volume"]["margin_m"], 0.0)
