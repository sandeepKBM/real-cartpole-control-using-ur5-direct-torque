"""Guard profiles + workspace volume on the hardware lane (mocked; nothing connects).

* ``CartesianMoveMonitor`` under ``workspace`` vs ``legacy_tube``.
* The motion refusal (``direct_torque``, ``urscript``, and every ``x_transport`` mode)
  when ``guard_profile == workspace`` and no volume is configured -- checked BEFORE any
  RTDE object is constructed or connected.
* Config re-parse: the YAML keys reach the constructed config objects.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from controller_core.safety import ImpedanceSafetyConfig  # noqa: E402
from controller_core.workspace_volume import WorkspaceVolume  # noqa: E402
from hardware import pendulum_osc_transport as pot  # noqa: E402
from hardware.direct_torque_transport import run_x_transport_direct_torque  # noqa: E402
from hardware.position_transport import _load_cartesian_limits  # noqa: E402
from hardware.safety import (  # noqa: E402
    CartesianMoveLimits,
    CartesianMoveMonitor,
    WorkspaceVolumeRequiredError,
    require_workspace_volume_for_live_torque,
)
from hardware.transport_common import impedance_safety_config_from_section  # noqa: E402
from hardware.urscript_gen import DEFAULT_CONFIG as URSCRIPT_DEFAULT_CONFIG  # noqa: E402
from hardware.urscript_transport import run_urscript_x_transport  # noqa: E402
from hardware.x_transport import run_x_transport  # noqa: E402

from _guard_profile_configs import (  # noqa: E402
    WIDE_WORKSPACE_VOLUME,
    config_copy_with_safety,
    legacy_tube_copy,
    wide_volume_copy,
)

OSC_TUNED = REPO_ROOT / "config" / "ur5e_mujoco_torque_osc_tuned.yaml"
GOAL1_CONFIGS = sorted((REPO_ROOT / "config").glob("ur5e_real_pendulum_goal1_osc*.yaml"))
LEGACY_PROFILE_PATH = REPO_ROOT / "config" / "safety_profiles" / "legacy_tube.yaml"
VOLUME_KEY = "controller.safety.workspace_volume"


# ----------------------------------------------------------------------------- CartesianMoveMonitor
def _move_monitor(profile: str, **limits) -> CartesianMoveMonitor:
    lim = CartesianMoveLimits(
        guard_profile=profile, max_tcp_speed_mps=100.0, max_tcp_accel_mps2=1.0e6, **limits
    )
    mon = CartesianMoveMonitor(lim)
    mon.set_start([0.0, 0.0, 0.5, 0.0, 0.0, 0.0], move_axis_index=0)
    return mon


def _move_check(mon, pose, orient=0.0):
    return mon.check(
        q=np.zeros(6), qd=np.zeros(6), tcp_pose=pose, target_tcp_pose=[0, 0, 0.5, 0, 0, 0],
        orientation_error_rad=orient, axis_target_moving=True, dt_s=0.002,
    )


def test_move_monitor_workspace_5cm_drift_04rad_and_jump_are_advisories():
    mon = _move_monitor("workspace")
    d = _move_check(mon, [0.0, 0.05, 0.5, 0, 0, 0], orient=0.4)
    assert d.ok is True and d.reasons == []
    assert d.advisories == [
        "|Y-Y0| = 0.0500 m > 0.02 m",
        "||orientation error|| = 0.4000 rad > 0.25 rad",
        "waypoint jump 0.05000 m > 0.002 m",
    ]


def test_move_monitor_legacy_trips_with_the_same_reasons_in_the_same_order():
    seq = [[0.0, 0.004 * i, 0.5, 0, 0, 0] for i in range(1, 9)]
    legacy, ws = _move_monitor("legacy_tube"), _move_monitor("workspace")
    leg = [_move_check(legacy, p) for p in seq]
    wsd = [_move_check(ws, p) for p in seq]
    first = next(i for i, d in enumerate(leg) if not d.ok)
    assert first == 0  # 4 mm/cycle step > 2 mm waypoint jump on the first cycle
    assert leg[first].reason == "waypoint jump 0.00400 m > 0.002 m"
    assert leg[5].reason == "|Y-Y0| = 0.0240 m > 0.02 m; waypoint jump 0.00400 m > 0.002 m"
    assert all(d.ok for d in wsd)
    assert [d.advisories for d in wsd] == [d.reasons for d in leg]


def test_move_monitor_rate_guards_trip_under_workspace():
    mon = CartesianMoveMonitor(CartesianMoveLimits(guard_profile="workspace", max_tcp_speed_mps=0.05))
    mon.set_start([0.0, 0.0, 0.5, 0, 0, 0], move_axis_index=0)
    d = mon.check(q=np.zeros(6), qd=np.array([2.0, 0, 0, 0, 0, 0]), tcp_pose=[0.001, 0, 0.5, 0, 0, 0],
                  target_tcp_pose=[0, 0, 0.5, 0, 0, 0], orientation_error_rad=0.0,
                  axis_target_moving=True, dt_s=0.002)
    assert not d.ok
    assert d.reasons[0] == "|qd| > 1.5 rad/s"
    assert any(r.startswith("TCP speed") for r in d.reasons)


def test_move_monitor_trips_on_workspace_volume_and_reports_clearance():
    volume = {
        "planes": [
            {"name": "z_max", "normal": [0, 0, 1], "offset_m": 0.502},
            {"name": "floor", "normal": [0, 0, -1], "offset_m": -0.3},
        ]
    }
    mon = _move_monitor("workspace", workspace_volume=volume)
    d = _move_check(mon, [0.0, 0.0, 0.501, 0, 0, 0])
    assert d.ok and d.details["workspace_min_clearance_m"] == pytest.approx(0.001)
    d2 = _move_check(mon, [0.0, 0.0, 0.503, 0, 0, 0])
    assert not d2.ok and d2.reasons == ["workspace: tcp crossed z_max by 0.0010 m"]
    mon3 = _move_monitor("legacy_tube", workspace_volume=volume)
    d3 = mon3.check(q=np.zeros(6), qd=np.zeros(6), tcp_pose=[0.0, 0, 0.5, 0, 0, 0],
                    target_tcp_pose=[0, 0, 0.5, 0, 0, 0], orientation_error_rad=0.0,
                    axis_target_moving=True, dt_s=0.002, extra_points={"pendulum_tip": [0, 0, 0.25]})
    assert not d3.ok and d3.reasons == ["workspace: pendulum_tip crossed floor by 0.0500 m"]


def test_from_impedance_safety_config_carries_profile_and_volume():
    cfg = ImpedanceSafetyConfig(guard_profile="legacy_tube", workspace_volume=WIDE_WORKSPACE_VOLUME)
    lim = CartesianMoveLimits.from_impedance_safety_config(cfg)
    assert lim.guard_profile == "legacy_tube"
    assert lim.workspace_volume is cfg.workspace_volume
    assert CartesianMoveLimits.from_impedance_safety_config(ImpedanceSafetyConfig()).guard_profile == "workspace"
    with pytest.raises(ValueError, match="guard_profile"):
        CartesianMoveLimits(guard_profile="nope")


# ----------------------------------------------------------------------------- refusal helper
def test_refusal_helper_names_the_config_key():
    with pytest.raises(WorkspaceVolumeRequiredError, match=r"controller\.safety\.workspace_volume"):
        require_workspace_volume_for_live_torque("workspace", None, entry_point="x", config_path="c.yaml")
    require_workspace_volume_for_live_torque("legacy_tube", None, entry_point="x")
    require_workspace_volume_for_live_torque(
        "workspace", ImpedanceSafetyConfig(workspace_volume=WIDE_WORKSPACE_VOLUME).workspace_volume, entry_point="x"
    )
    assert issubclass(WorkspaceVolumeRequiredError, ValueError)


# ----------------------------------------------------------------------------- direct_torque refusal
class _ReachedConnect(Exception):
    pass


class _ConnectSentinelLink:
    """Mock link: records connect() and stops the run there. Never touches a network."""

    robot_ip = "0.0.0.0"

    def __init__(self, *a, **k):
        self.connect_calls: list = []

    def connect(self, *a, **k):
        self.connect_calls.append((a, k))
        raise _ReachedConnect


def _run_direct_torque(link, config_path):
    return run_x_transport_direct_torque(
        link, config_path=config_path, target_x_delta_m=0.01, move_duration_s=0.5, duration_s=1.0,
        motion_opt_in=True, enable_residual_observer=False,
    )


def test_direct_torque_refuses_shipped_config_before_connect():
    link = _ConnectSentinelLink()
    with pytest.raises(WorkspaceVolumeRequiredError, match=VOLUME_KEY):
        _run_direct_torque(link, OSC_TUNED)
    assert link.connect_calls == []


@pytest.mark.parametrize("make_cfg", [wide_volume_copy, legacy_tube_copy])
def test_direct_torque_passes_the_check_with_a_volume_or_legacy(make_cfg):
    link = _ConnectSentinelLink()
    with pytest.raises(_ReachedConnect):
        _run_direct_torque(link, make_cfg(OSC_TUNED))
    assert len(link.connect_calls) == 1


def test_x_transport_refuses_before_constructing_the_link(monkeypatch):
    built: list = []

    def factory(*a, **k):
        link = _ConnectSentinelLink()
        built.append(link)
        return link

    monkeypatch.setattr("hardware.x_transport.UR5eDirectTorqueLink", factory)
    kw = dict(control_mode="direct_torque", robot_ip="0.0.0.0", target_x_delta_m=0.01, move_duration_s=0.5,
              duration_s=1.0, output_dir=None, motion_opt_in=True, skip_joint_move=True)
    with pytest.raises(WorkspaceVolumeRequiredError, match=VOLUME_KEY):
        run_x_transport(config_path=OSC_TUNED, **kw)
    assert built == []
    with pytest.raises(_ReachedConnect):
        run_x_transport(config_path=wide_volume_copy(OSC_TUNED), **kw)
    assert len(built) == 1 and len(built[0].connect_calls) == 1


@pytest.mark.parametrize("mode", ["position", "velocity"])
def test_x_transport_cartesian_modes_refuse_without_volume_and_pass_with_one(monkeypatch, mode):
    # position (servoL) / velocity (speedL) move the arm too: the volume is the spatial bound.
    monkeypatch.setattr("hardware.x_transport._joint_move_ur5e_link", lambda *a, **k: None)
    called = {}

    def fake_position(link, **kw):
        called.update(kw)
        from hardware.position_transport import PositionTransportResult

        return PositionTransportResult(ok=True, reason="", summary={}, trace_path=None)

    def fake_velocity(link, **kw):
        called.update(kw)
        from hardware.velocity_transport import VelocityTransportResult

        return VelocityTransportResult(ok=True, reason="", summary={}, trace_path=None)

    monkeypatch.setattr("hardware.x_transport.run_x_transport_position", fake_position)
    monkeypatch.setattr("hardware.x_transport.run_x_transport_velocity", fake_velocity)
    kw = dict(control_mode=mode, robot_ip="0.0.0.0", target_x_delta_m=0.01,
              move_duration_s=0.5, duration_s=1.0, output_dir=None, motion_opt_in=True)
    with pytest.raises(WorkspaceVolumeRequiredError, match="controller.safety.workspace_volume"):
        run_x_transport(config_path=OSC_TUNED, **kw)
    assert not called
    cfg = wide_volume_copy(OSC_TUNED)
    run_x_transport(config_path=cfg, **kw)
    assert called["config_path"] == cfg


def test_urscript_refuses_before_any_rtde_object(monkeypatch):
    constructed: list = []

    class _Ctor:
        def __init__(self, *a, **k):
            constructed.append(type(self).__name__)
            raise _ReachedConnect

    class FakeControl(_Ctor):
        pass

    class FakeReceive(_Ctor):
        pass

    monkeypatch.setattr("hardware.urscript_transport._load_rtde_classes", lambda: (FakeControl, FakeReceive))
    kw = dict(robot_ip="0.0.0.0", target_x_delta_m=0.01, move_duration_s=0.5, duration_s=1.0, motion_opt_in=True)
    with pytest.raises(WorkspaceVolumeRequiredError, match=VOLUME_KEY):
        run_urscript_x_transport(config_path=URSCRIPT_DEFAULT_CONFIG, **kw)
    assert constructed == []
    with pytest.raises(_ReachedConnect):
        run_urscript_x_transport(config_path=wide_volume_copy(URSCRIPT_DEFAULT_CONFIG), **kw)
    assert constructed == ["FakeControl"]


# ----------------------------------------------------------------------------- config re-parse
def test_hardware_loader_reads_guard_keys():
    raw = yaml.safe_load(OSC_TUNED.read_text())["controller"]["safety"]
    shipped = impedance_safety_config_from_section(raw)
    assert shipped.guard_profile == "workspace" and shipped.workspace_volume is None
    cfg = impedance_safety_config_from_section(
        {**raw, "guard_profile": "legacy_tube", "workspace_volume": WIDE_WORKSPACE_VOLUME}
    )
    assert cfg.guard_profile == "legacy_tube"
    assert isinstance(cfg.workspace_volume, WorkspaceVolume)
    assert cfg.workspace_volume.planes[-1].name == "floor"
    # numbers unchanged by the new keys
    assert cfg.max_abs_y_drift_m == shipped.max_abs_y_drift_m
    assert cfg.max_orientation_error_rad == shipped.max_orientation_error_rad


def test_position_loader_reads_guard_keys():
    cfg_path = config_copy_with_safety(
        OSC_TUNED, "pos_legacy_vol", guard_profile="legacy_tube", workspace_volume=WIDE_WORKSPACE_VOLUME
    )
    lim = _load_cartesian_limits(cfg_path, "0.0.0.0")
    assert lim.guard_profile == "legacy_tube"
    assert [p.name for p in lim.workspace_volume.planes] == [p["name"] for p in WIDE_WORKSPACE_VOLUME["planes"]]
    assert _load_cartesian_limits(OSC_TUNED, "0.0.0.0").guard_profile == "workspace"


#: Real Goal 1 configs carrying the 2026-12-07 X-line cylinder (tests/hardware/test_x_line_cylinder_transport.py
#: checks its fields); every other Goal 1 config still has an empty volume.
CYLINDER_GOAL1_CONFIGS = {
    "ur5e_real_pendulum_goal1_osc_tuned_v3n.yaml",
    "ur5e_real_pendulum_goal1_osc_tuned_v3n_linefrm.yaml",
    "ur5e_real_pendulum_goal1_osc_tuned_v3n_linefrm_wristtask.yaml",
    "ur5e_real_pendulum_goal1_osc_tuned_v3n_lambdablock.yaml",
    "ur5e_real_pendulum_goal1_osc_tuned_v3n_lambdablock_proj.yaml",
    "ur5e_real_pendulum_goal1_osc_tuned_v3n_lambdablock_rescaled.yaml",
    "ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate.yaml",
    "ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate_lambdablock.yaml",
    "ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate_lambdablock_proj.yaml",
    "ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate_lambdablock_rescaled.yaml",
}


@pytest.mark.parametrize("cfg_path", GOAL1_CONFIGS, ids=lambda p: p.name)
def test_goal1_configs_are_workspace_with_an_empty_volume(cfg_path):
    raw = yaml.safe_load(cfg_path.read_text())["controller"]["safety"]
    assert raw["guard_profile"] == "workspace"
    assert "workspace_volume" in raw
    has_cylinder = cfg_path.name in CYLINDER_GOAL1_CONFIGS
    if has_cylinder:
        assert raw["workspace_volume"]["kind"] == "x_line_cylinder"
    else:
        assert raw["workspace_volume"] is None
    config = pot.load_pendulum_osc_config(cfg_path)
    for stage in config.envelopes_raw:
        env = config.envelope_for(stage)
        assert env.safety_cfg.guard_profile == "workspace"
        assert env.move_limits.guard_profile == "workspace"
        if has_cylinder:
            assert env.safety_cfg.workspace_volume.kind == "x_line_cylinder"
            assert env.move_limits.workspace_volume is env.safety_cfg.workspace_volume
        else:
            assert env.safety_cfg.workspace_volume is None
            assert env.move_limits.workspace_volume is None


def test_pendulum_envelope_gets_volume_from_controller_safety_and_rejects_guard_keys():
    cfg_path = config_copy_with_safety(GOAL1_CONFIGS[0], "pend_vol", workspace_volume=WIDE_WORKSPACE_VOLUME)
    config = pot.load_pendulum_osc_config(cfg_path)
    env = config.envelope_for("r3_flip_hold")
    assert isinstance(env.safety_cfg.workspace_volume, WorkspaceVolume)
    assert env.move_limits.workspace_volume is env.safety_cfg.workspace_volume
    # tube numbers in the envelope are untouched
    assert env.max_drive_travel_m == 0.25 and env.move_limits.max_waypoint_jump_m == 0.005
    with pytest.raises(ValueError, match="unknown envelope keys"):
        pot.build_stage_envelope({}, {"guard_profile": "legacy_tube"})


def test_legacy_profile_reference_values_match_hardware_defaults():
    ref = yaml.safe_load(LEGACY_PROFILE_PATH.read_text())["reference_tube_defaults"]
    hw = impedance_safety_config_from_section({})
    for key, value in ref["hardware_loader"].items():
        assert getattr(hw, key) == value, key
    lim = CartesianMoveLimits()
    for key, value in ref["cartesian_move_limits"].items():
        assert getattr(lim, key) == value, key
