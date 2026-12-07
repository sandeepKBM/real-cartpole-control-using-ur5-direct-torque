"""``tcp_rate_source: model`` wiring in the real-hardware transports, with fake RTDE only.

* position / velocity / direct_torque (local dynamics) / pendulum: the move monitor is started with the
  Jacobian site's FK position and every ``check()`` receives that cycle's 6x6 Jacobian;
* direct_torque with ``dynamics_source=rtde`` and urscript refuse ``model`` before connecting;
* the new config re-parses into the intended CartesianMoveLimits / StageEnvelope values.

No socket is opened anywhere: links take fake receive/control factories.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from controller_core.kinematics_utils import quat_to_rotmat, rotmat_to_quat  # noqa: E402
from hardware import pendulum_osc_transport as pot  # noqa: E402
from hardware.direct_torque_link import UR5eDirectTorqueLink  # noqa: E402
from hardware.direct_torque_transport import run_x_transport_direct_torque  # noqa: E402
from hardware.link import UR5eLink, UR5eState  # noqa: E402
from hardware.local_dynamics import LocalMujocoDynamics  # noqa: E402
from hardware.position_transport import _load_cartesian_limits, run_x_transport_position  # noqa: E402
from hardware.safety import CartesianMoveMonitor, ModelRateUnavailableError, UR5eSafetyLimits  # noqa: E402
from hardware.transport_common import safety_section_from_config  # noqa: E402
from hardware.urscript_gen import DEFAULT_CONFIG as URSCRIPT_DEFAULT_CONFIG  # noqa: E402
from hardware.urscript_transport import run_urscript_x_transport  # noqa: E402
from hardware.velocity_transport import run_x_transport_velocity  # noqa: E402

from _guard_profile_configs import config_copy_with_safety  # noqa: E402

pytestmark = pytest.mark.hardware

MODELRATE_CONFIG = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate.yaml"
TUNED_V2_CONFIG = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2.yaml"
OSC_CONFIG = REPO_ROOT / "config" / "ur5e_mujoco_torque_osc_tuned.yaml"
VELOCITY_CONFIG = REPO_ROOT / "config" / "ur5e_velocity_control.yaml"
Q0 = np.array([0.0, -0.835, -1.2, -0.985, 0.4, 0.0])  # off the wrist singularity
#: Real PolyScope TCP in the MJCF attachment_site frame (measured from the real still capture).
TCP_OFFSET_IN_SITE = np.array([0.00171, -0.00162, 0.0303])


@pytest.fixture(scope="module")
def mj():
    return LocalMujocoDynamics()


def _rotvec(R):
    w, x, y, z = rotmat_to_quat(R)
    if w < 0:
        w, x, y, z = -w, -x, -y, -z
    s = np.linalg.norm([x, y, z])
    return np.zeros(3) if s < 1e-12 else np.array([x, y, z]) / s * 2.0 * np.arctan2(s, w)


def _tcp_pose(mj, q):
    p, quat, _ = mj.fk_and_jacobian(q)
    R = quat_to_rotmat(quat)
    return np.concatenate([p + R @ TCP_OFFSET_IN_SITE, _rotvec(R)])


def _model_copy(src: Path, tag: str, **extra) -> Path:
    return config_copy_with_safety(src, f"model_{tag}", tcp_rate_source="model", guard_profile="legacy_tube", **extra)


def _spy(monkeypatch, module_path: str) -> dict:
    captured: dict = {"init": [], "start": [], "jacobians": []}
    real = CartesianMoveMonitor

    class Spy(real):
        def __init__(self, limits, **kw):
            captured["init"].append((limits.tcp_rate_source, kw))
            super().__init__(limits, **kw)

        def set_start(self, tcp_pose, move_axis_index, **kw):
            captured["start"].append(kw)
            super().set_start(tcp_pose, move_axis_index, **kw)

        def check(self, *args, **kwargs):
            captured["jacobians"].append(kwargs.get("jacobian"))
            d = super().check(*args, **kwargs)
            captured.setdefault("reasons", []).extend(d.reasons)
            return d

    monkeypatch.setattr(f"{module_path}.CartesianMoveMonitor", Spy)
    return captured


def _assert_model_wiring(captured, mj, q):
    assert captured["init"] and captured["init"][0][0] == "model"
    assert captured["start"] and "model_reference_position" in captured["start"][0]
    np.testing.assert_allclose(captured["start"][0]["model_reference_position"], mj.site_position(q), atol=1e-9)
    assert captured["jacobians"], "check() never ran"
    for J in captured["jacobians"]:
        assert J is not None and np.asarray(J).shape == (6, 6)
        np.testing.assert_allclose(J, mj.jacobian(q), atol=1e-6)
    assert not any("tcp_rate_source=model" in r for r in captured.get("reasons", []))


# --------------------------------------------------------------------------- position (servoL)
class _Receive:
    def __init__(self, q, pose, period_s):
        self.q, self.pose, self.period_s, self._ts = list(q), list(pose), period_s, 0.0

    def getActualQ(self):
        return list(self.q)

    def getActualQd(self):
        return [0.0] * 6

    def getActualTCPPose(self):
        return list(self.pose)

    def getTimestamp(self):
        self._ts += self.period_s
        return self._ts

    def getSafetyStatusBits(self):
        return 1

    def disconnect(self):
        pass


class _Control:
    def __init__(self):
        self.calls = 0

    def servoL(self, pose, speed, acceleration, time, lookahead_time, gain):
        self.calls += 1

    def speedL(self, xd, acceleration, time):
        self.calls += 1

    def speedStop(self, acceleration=10.0):
        pass

    def servoStop(self):
        pass

    def stopScript(self):
        pass

    def disconnect(self):
        pass


def _link(mj, period_s):
    receive = _Receive(Q0, _tcp_pose(mj, Q0), period_s)
    control = _Control()
    return UR5eLink("127.0.0.1", 1.0 / period_s, receive_factory=lambda ip, f: receive,
                    control_factory=lambda ip, f: control), control


def test_position_transport_passes_jacobian_under_model(tmp_path, monkeypatch, mj):
    captured = _spy(monkeypatch, "hardware.position_transport")
    link, control = _link(mj, 0.02)
    run_x_transport_position(
        link, config_path=_model_copy(OSC_CONFIG, "position"), target_x_delta_m=0.0, move_duration_s=0.1,
        duration_s=0.2, output_dir=tmp_path, motion_opt_in=True, rate_hz=50.0, shadow_osc=False,
    )
    assert control.calls >= 2
    _assert_model_wiring(captured, mj, Q0)


def test_position_transport_finite_difference_passes_no_jacobian(tmp_path, monkeypatch, mj):
    captured = _spy(monkeypatch, "hardware.position_transport")
    link, _ = _link(mj, 0.02)
    run_x_transport_position(
        link, config_path=config_copy_with_safety(OSC_CONFIG, "fd_legacy", guard_profile="legacy_tube"),
        target_x_delta_m=0.0, move_duration_s=0.1, duration_s=0.2, output_dir=tmp_path, motion_opt_in=True,
        rate_hz=50.0, shadow_osc=False,
    )
    assert captured["init"][0][0] == "finite_difference"
    assert captured["start"] == [{}]  # set_start called exactly as before
    assert all(J is None for J in captured["jacobians"])


# --------------------------------------------------------------------------- velocity (speedL)
def test_velocity_transport_passes_jacobian_under_model(tmp_path, monkeypatch, mj):
    captured = _spy(monkeypatch, "hardware.velocity_transport")
    link, control = _link(mj, 0.02)
    link.verify_speedl_signature = lambda: None
    run_x_transport_velocity(
        link, config_path=_model_copy(VELOCITY_CONFIG, "velocity"), target_x_delta_m=0.0, move_duration_s=0.1,
        duration_s=0.2, output_dir=tmp_path, motion_opt_in=True, rate_hz=50.0,
    )
    assert control.calls >= 2
    _assert_model_wiring(captured, mj, Q0)


# --------------------------------------------------------------------------- direct_torque
class _DTLink:
    def __init__(self, pose):
        self.limits = UR5eSafetyLimits()
        self.pose = np.asarray(pose, dtype=np.float64)
        self._ts = 0.0
        self.connected = False

    def connect(self):
        self.connected = True

    def read_state(self):
        self._ts += 0.002
        return UR5eState(q=Q0.copy(), qd=np.zeros(6), tcp_pose=self.pose.copy(), host_stamp_ns=time.monotonic_ns(),
                         robot_timestamp_s=self._ts, safety_status=None)

    def get_jacobian(self):
        return np.eye(6)

    def get_mass_matrix(self):
        return np.eye(6)

    def direct_torque(self, tau_nm, *, friction_comp=True):
        pass

    compose_robot_state = staticmethod(UR5eDirectTorqueLink.compose_robot_state)

    def build_robot_state(self, link_state, *, time_s, target_x, target_x_vel, dt_s=None, transport_axis_index=0):
        return self.compose_robot_state(link_state, jacobian=np.eye(6), mass_matrix=np.eye(6), time_s=time_s,
                                        target_x=target_x, target_x_vel=target_x_vel, dt_s=dt_s,
                                        transport_axis_index=transport_axis_index)

    def safe_stop(self, reason):
        pass


def _run_dt(link, cfg, tmp_path, dynamics_source):
    return run_x_transport_direct_torque(
        link, config_path=cfg, target_x_delta_m=0.0, move_duration_s=0.02, duration_s=0.03, output_dir=tmp_path,
        motion_opt_in=True, record_latency=False, dynamics_source=dynamics_source, enable_residual_observer=False,
    )


@pytest.mark.parametrize("source", ["local", "local_pinocchio"])
def test_direct_torque_local_dynamics_passes_jacobian_under_model(tmp_path, monkeypatch, mj, source):
    if source == "local_pinocchio":
        pytest.importorskip("pinocchio")
    captured = _spy(monkeypatch, "hardware.direct_torque_transport")
    _run_dt(_DTLink(_tcp_pose(mj, Q0)), _model_copy(OSC_CONFIG, "dt"), tmp_path, source)
    _assert_model_wiring(captured, mj, Q0)


def test_direct_torque_rtde_dynamics_refuses_model_before_connecting(tmp_path, mj):
    link = _DTLink(_tcp_pose(mj, Q0))
    with pytest.raises(ModelRateUnavailableError, match="direct_torque transport refused before connecting"):
        _run_dt(link, _model_copy(OSC_CONFIG, "dt_rtde"), tmp_path, "rtde")
    assert link.connected is False


# --------------------------------------------------------------------------- urscript
def test_urscript_refuses_model_before_loading_rtde(tmp_path, monkeypatch):
    def _boom():
        raise AssertionError("RTDE classes must not be loaded")

    monkeypatch.setattr("hardware.urscript_transport._load_rtde_classes", _boom)
    with pytest.raises(ModelRateUnavailableError, match="urscript transport refused before connecting"):
        run_urscript_x_transport(
            robot_ip="127.0.0.1", config_path=_model_copy(URSCRIPT_DEFAULT_CONFIG, "urscript"),
            target_x_delta_m=0.01, move_duration_s=0.05, duration_s=0.1, output_dir=tmp_path, motion_opt_in=True,
            skip_joint_move=True,
        )


# --------------------------------------------------------------------------- pendulum (goal 1)
def test_pendulum_transport_passes_jacobian_under_model(tmp_path, monkeypatch, mj):
    import test_pendulum_osc_transport as tpo

    cfg = yaml.safe_load(tpo.CONFIG.read_text())
    cfg["controller"]["safety"]["tcp_rate_source"] = "model"
    cfg_path = tmp_path / "pend_model.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    fk = lambda q: mj.site_position(q)  # noqa: E731
    captured = _spy(monkeypatch, "hardware.pendulum_osc_transport")
    res = tpo.run("r1_shadow", tpo.make_link(fk), tpo.FakeSensor(), cfg_path, tmp_path,
                  dyn=LocalMujocoDynamics(), fk=fk, opt_in=False)
    assert res.summary["termination_reason"] == "duration_complete"
    _assert_model_wiring(captured, mj, tpo.ARM_Q)


# --------------------------------------------------------------------------- config re-parse
EXPECTED_STAGES = {
    # stage: (qd_max, speed, accel, accel_gap, speed_lowpass_alpha)
    "r1_shadow": (3.0, 1.5, 17.1, 2, 1.0),
    "r2_damp": (1.0, 0.125, 2.1, 5, 1.0),
    "r3_catch": (2.0, 0.8, 16.5, 2, 1.0),
    "r3_flip_hold": (3.0, 1.5, 17.1, 2, 1.0),
}


@pytest.mark.parametrize("stage", sorted(EXPECTED_STAGES))
def test_modelrate_config_reaches_stage_envelopes(stage):
    env = pot.load_pendulum_osc_config(MODELRATE_CONFIG).envelope_for(stage)
    qd, speed, accel, gap, alpha = EXPECTED_STAGES[stage]
    lim = env.move_limits
    assert lim.tcp_rate_source == "model"
    assert env.safety_cfg.max_joint_velocity_radps == qd and lim.qd_max_radps == qd
    assert lim.max_tcp_speed_mps == speed and lim.max_tcp_accel_mps2 == accel
    assert lim.accel_gap_cycles == gap and lim.speed_lowpass_alpha == alpha
    assert lim.speed_limit_gap_cycles == 1 and lim.speed_limit_lowpass_alpha == 1.0
    assert lim.accel_max_consecutive_violations == 3 and lim.accel_hard_multiple == 5.0
    assert lim.speed_max_consecutive_violations == 3 and lim.speed_hard_multiple == 5.0
    # the monitor the transport builds accepts it
    CartesianMoveMonitor(lim)


def test_modelrate_config_changes_only_rate_fields_vs_tuned_v2():
    new = yaml.safe_load(MODELRATE_CONFIG.read_text())
    old = yaml.safe_load(TUNED_V2_CONFIG.read_text())
    assert new["controller"]["safety"].pop("tcp_rate_source") == "model"
    rate_keys = {"max_joint_velocity_radps", "max_tcp_speed_mps", "max_tcp_accel_mps2", "accel_gap_cycles",
                 "speed_lowpass_alpha",
                 # oscillation guard (review SR1 M1): new keys, added only in the modelrate config
                 "max_qd_hf_rms_radps", "qd_hf_avg_cycles", "qd_hf_window_cycles"}
    for stage in new["envelopes"]:
        for key in rate_keys:
            new["envelopes"][stage].pop(key, None)
            old["envelopes"][stage].pop(key, None)
    # the only other difference: modelrate carries the 2026-12-07 X-line cylinder (tuned_v2 is still empty)
    assert new["controller"]["safety"].pop("workspace_volume")["kind"] == "x_line_cylinder"
    assert old["controller"]["safety"].pop("workspace_volume") is None
    assert new == old  # gains, tube and pendulum guards unchanged


def test_other_loaders_read_tcp_rate_source(tmp_path):
    from hardware.safety import rate_fields_from_section

    assert rate_fields_from_section(safety_section_from_config(MODELRATE_CONFIG))["tcp_rate_source"] == "model"
    assert _load_cartesian_limits(MODELRATE_CONFIG, "0.0.0.0").tcp_rate_source == "model"
    assert _load_cartesian_limits(OSC_CONFIG, "0.0.0.0").tcp_rate_source == "finite_difference"
    assert pot.load_pendulum_osc_config(TUNED_V2_CONFIG).envelope_for("r2_damp").move_limits.tcp_rate_source == (
        "finite_difference"
    )


def test_envelope_can_override_the_rate_source_per_stage(tmp_path):
    cfg = yaml.safe_load(MODELRATE_CONFIG.read_text())
    cfg["envelopes"]["r2_damp"]["tcp_rate_source"] = "finite_difference"
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    pc = pot.load_pendulum_osc_config(p)
    assert pc.envelope_for("r2_damp").move_limits.tcp_rate_source == "finite_difference"
    assert pc.envelope_for("r3_catch").move_limits.tcp_rate_source == "model"
    cfg["envelopes"]["r2_damp"]["tcp_rate_source"] = "bogus"
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="tcp_rate_source"):
        pot.load_pendulum_osc_config(p).envelope_for("r2_damp")
