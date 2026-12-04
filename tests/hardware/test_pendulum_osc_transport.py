"""Mocked tests for hardware/pendulum_osc_transport.py + tools/ur5e_pendulum_osc.py.

NOTHING here touches hardware: the link is the real ``UR5eDirectTorqueLink`` driven by fake
RTDE receive/control objects, the encoder is a scripted fake, and ``direct_torque`` calls are
recorded.
"""
from __future__ import annotations

import importlib.util
import json
import os
import signal
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

from controller_core.cartpole.real_contracts import (  # noqa: E402
    MOTION_STAGES,
    RAD_PER_COUNT,
    STAGES,
    CascadeOutput,
    EncoderSample,
    PendulumCalibration,
)
from controller_core.cartpole.velocity_estimators import CausalLSSlope  # noqa: E402
from hardware import pendulum_osc_transport as pot  # noqa: E402
from hardware.direct_torque_link import UR5eDirectTorqueLink  # noqa: E402
from hardware.local_dynamics import LocalMujocoDynamics, LocalPinocchioFastDynamics  # noqa: E402
from hardware.pendulum_encoder import PendulumSensorLimits, PendulumSensorMonitor  # noqa: E402
from hardware.safety import NOISE_ROBUST_GUARD_OVERRIDES, UR5eSafetyLimits  # noqa: E402

from _guard_profile_configs import (  # noqa: E402
    WIDE_WORKSPACE_VOLUME,
    config_copy_with_safety,
    legacy_tube_copy,
)

REAL_CONFIG = REPO / "config" / "ur5e_real_pendulum_goal1_osc.yaml"


def _zero_offset_copy(src: Path, *, guard_profile: str = "legacy_tube") -> Path:
    """The shipped YAML sets hardware.tcp_offset_in_flange_m (real PolyScope TCP). The fake links
    here report tcp == flange, so the legacy scenarios run on a copy with that key removed
    (== the previous behavior); the offset tests use REAL_CONFIG / explicit overrides.

    The copy is pinned to ``guard_profile: legacy_tube`` by default: the shipped YAML uses the
    workspace profile with an empty workspace volume, which refuses every motion stage, and these
    scenarios assert the tube trips (drive_travel, drift) as they always have. The workspace-profile
    behaviour is covered by the ``test_workspace_*`` tests below."""
    import tempfile

    cfg = yaml.safe_load(src.read_text())
    cfg["hardware"].pop("tcp_offset_in_flange_m", None)
    cfg["controller"]["safety"]["guard_profile"] = guard_profile
    out = Path(tempfile.mkdtemp(prefix="pot_cfg_")) / src.name
    out.write_text(yaml.safe_dump(cfg))
    return out


CONFIG = _zero_offset_copy(REAL_CONFIG)
#: Shipped config (keeps the real TCP offset) pinned to legacy_tube, for CLI dry runs of motion stages.
REAL_CONFIG_LEGACY = legacy_tube_copy(REAL_CONFIG)
ARM_Q = np.array([-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206])
HAVE_CASCADE = importlib.util.find_spec("controller_core.cartpole.goal1_cascade") is not None

pytestmark = pytest.mark.hardware


# ------------------------------------------------------------------ shared heavy objects
@pytest.fixture(scope="module")
def dyn():
    return LocalPinocchioFastDynamics()


@pytest.fixture(scope="module")
def fk():
    d = LocalMujocoDynamics()
    return lambda q: np.asarray(d.fk_and_jacobian(q)[0], dtype=np.float64)


# ------------------------------------------------------------------ fakes
class FakeControl:
    def __init__(self, log):
        self.log = log

    def directTorque(self, tau, friction_comp):
        self.log["torque"].append((time.monotonic(), np.asarray(tau, dtype=float), bool(friction_comp)))
        return True

    def stopJ(self, a):
        self.log["safe_stop"] += 1

    def disconnect(self):
        pass


class FakeReceive:
    def __init__(self, q, tcp_xyz, tcp_fn=None, payload=0.5, qd_fn=None, q_fn=None):
        self.q = np.asarray(q, dtype=float)
        self.q_fn = q_fn
        self.tcp_xyz = np.asarray(tcp_xyz, dtype=float)
        self.tcp_fn = tcp_fn
        self.t0 = time.monotonic()
        self.payload = payload
        self.qd_fn = qd_fn
        self.n_qd = 0

    def getActualQ(self):
        if self.q_fn is not None:
            return (self.q + np.asarray(self.q_fn(time.monotonic() - self.t0), dtype=float)).tolist()
        return self.q.tolist()

    def getActualQd(self):
        self.n_qd += 1
        return [0.0] * 6 if self.qd_fn is None else [float(self.qd_fn(self.n_qd))] * 6

    def getActualTCPPose(self):
        xyz = self.tcp_xyz.copy()
        if self.tcp_fn is not None:
            xyz = xyz + self.tcp_fn(time.monotonic() - self.t0)
        return [*xyz.tolist(), 0.0, 0.0, 0.0]

    def getTimestamp(self):
        return time.monotonic()

    def getSafetyStatusBits(self):
        return 1  # normal

    def getPayload(self):
        return self.payload

    def disconnect(self):
        pass


class FakeReceiveNoPayload(FakeReceive):
    getPayload = None  # interface does not expose the payload


def make_link(fk, *, q=ARM_Q, tcp_offset=(0.0, 0.0, 0.0), tcp_fn=None, payload=0.5, qd_fn=None, q_fn=None):
    log = {"torque": [], "safe_stop": 0, "connect": [], "control_factory_calls": 0}
    tcp = fk(np.asarray(q)) + np.asarray(tcp_offset)

    def control_factory(ip, hz):
        log["control_factory_calls"] += 1
        return FakeControl(log)

    class Link(UR5eDirectTorqueLink):
        def connect(self, *, with_control=True):
            log["connect"].append(with_control)
            super().connect(with_control=with_control)

        def safe_stop(self, reason):
            log["safe_stop"] += 1
            super().safe_stop(reason)

    link = Link(
        "0.0.0.0",
        limits=UR5eSafetyLimits(max_deadline_ms=100.0, max_deadline_fraction_of_period=1000.0),
        control_factory=control_factory,
        receive_factory=lambda ip, hz: (FakeReceiveNoPayload if payload is None else FakeReceive)(
            q, tcp, tcp_fn, payload, qd_fn, q_fn),
    )
    link.log = log
    return link


class FakeSensor:
    """1 kHz scripted encoder. ``counts_fn(t)`` -> unwrapped counts; stalls after ``stall_after_s``."""

    def __init__(self, counts_fn=lambda t: 0, stall_after_s=None):
        self.counts_fn = counts_fn
        self.stall_after_s = stall_after_s
        self.t0 = None
        self.start_ns = None
        self.last_drained = 0
        self.started = self.closed = False

    def start(self):
        self.started = True
        self.t0 = time.monotonic()
        self.start_ns = time.monotonic_ns()

    def _elapsed(self):
        e = time.monotonic() - self.t0
        return min(e, self.stall_after_s) if self.stall_after_s is not None else e

    def _sample(self, seq):
        return EncoderSample(
            seq=seq, t_ard_us=seq * 1000, t_rx_ns=self.start_ns + seq * 1_000_000,
            pos14=int(self.counts_fn(seq * 1e-3)) % 16384, counts_unwrapped=int(self.counts_fn(seq * 1e-3)),
        )

    def latest(self):
        if not self.started:
            return None
        seq = int(self._elapsed() * 1000)
        return self._sample(seq) if seq > 0 else None

    def drain(self):
        if not self.started:
            return []
        seq = int(self._elapsed() * 1000)
        out = [self._sample(i) for i in range(self.last_drained + 1, seq + 1)]
        self.last_drained = max(self.last_drained, seq)
        return out

    def stats(self):
        return {"n_ok": 1, "n_bad_checksum": 0, "n_lost": 0, "n_malformed": 0,
                "reader_alive": True, "reader_error": None}

    def close(self):
        self.closed = True


class FakeCascade:
    def __init__(self, fn=None):
        self.fn = fn
        self.x0 = 0.0
        self.reset_called = False

    def reset(self, x0):
        self.x0 = x0
        self.reset_called = True

    def step(self, *, t, theta, thetadot, x_cart, v_cart):
        base = dict(phase="swingup", target_x=self.x0, target_x_vel=0.0, target_x_accel=0.0, s=0.0,
                    phi_up=3.0, phi_sw=0.0, energy_j=0.0, switched=False)
        if self.fn is not None:
            base.update(self.fn(t))
        return CascadeOutput(**base)


OMEGA = 10.8334
CAL = PendulumCalibration(
    zero_counts=0, sign=1, hanging_angle_sim=0.0, inverted_angle_sim=float(np.pi), asset="realrod",
    arm_q=list(ARM_Q), source="test", omega_measured_radps=OMEGA,
)
BUNDLE = {"constants": {"omega": OMEGA}, "flip_hold_validated_robust": True}


def make_config(tmp_path, stage_updates=None, **env_updates):
    """Copy of the real YAML with envelope tweaks (all other fields untouched)."""
    cfg = yaml.safe_load(CONFIG.read_text())
    for st in cfg["envelopes"]:
        cfg["envelopes"][st] = dict(cfg["envelopes"][st])
    for st, upd in (stage_updates or {}).items():
        cfg["envelopes"][st].update(upd)
    for st in cfg["envelopes"]:
        cfg["envelopes"][st].update(env_updates)
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def run(stage, link, sensor, cfg_path, tmp_path, *, cascade=None, duration=0.4, opt_in=True, dyn=None,
        fk=None, residual=False, monitor=None, cal=CAL, **kw):
    mon = monitor or PendulumSensorMonitor(PendulumSensorLimits(), armed=stage in MOTION_STAGES)
    kw.setdefault("params_bundle", BUNDLE)
    kw.setdefault("expected_payload_kg", 0.5)
    return pot.run_pendulum_osc(
        link, sensor, stage=stage, config_path=cfg_path, calibration=cal,
        cascade_factory=lambda mode: cascade or FakeCascade(), estimator=CausalLSSlope(n=8, order=1),
        duration_s=duration, output_dir=tmp_path / "out", motion_opt_in=opt_in, sensor_monitor=mon,
        dynamics=dyn, fk_fn=fk, enable_residual_observer=residual, encoder_window_s=0.2, **kw,
    )


# ------------------------------------------------------------------ stage semantics
def test_r0_receive_never_opens_control_or_sends_torque(tmp_path, fk):
    link, sensor = make_link(fk), FakeSensor()
    res = pot.run_pendulum_osc(
        link, sensor, stage="r0_receive", config_path=CONFIG, calibration=None, duration_s=0.3,
        output_dir=tmp_path / "out", motion_opt_in=False, fk_fn=fk, encoder_window_s=0.2,
    )
    assert link.log["connect"] == [False]
    assert link.log["control_factory_calls"] == 0
    assert link.log["torque"] == []
    assert res.ok and res.summary["termination_reason"] == "duration_complete"
    assert sensor.closed and link.log["safe_stop"] == 1


def test_r1_shadow_computes_but_never_sends(tmp_path, fk, dyn):
    link, sensor = make_link(fk), FakeSensor()
    res = run("r1_shadow", link, sensor, CONFIG, tmp_path, dyn=dyn, fk=fk, opt_in=False)
    assert link.log["connect"] == [False]
    assert link.log["control_factory_calls"] == 0
    assert link.log["torque"] == []
    assert res.ok
    rows = [json.loads(l) for l in res.trace_path.read_text().splitlines()]
    assert rows and rows[-1]["phase"] == "swingup" and rows[-1]["tau_applied"] is not None
    assert "would_have_tripped_log_only" in res.summary and res.summary["torque_sent"] is False


def test_r1_log_only_records_would_trip_without_stopping(tmp_path, fk, dyn):
    cfg = make_config(tmp_path, max_drive_travel_m=0.01)
    link = make_link(fk, tcp_fn=lambda t: np.array([0.5 * max(0.0, t - 0.3) ** 2, 0.0, 0.0]))
    res = run("r1_shadow", link, FakeSensor(), cfg, tmp_path, dyn=dyn, fk=fk, opt_in=False, duration=1.2)
    assert res.ok and res.summary["termination_reason"] == "duration_complete"
    assert "drive_travel" in res.summary["would_have_tripped_log_only"]


@pytest.mark.parametrize("stage", MOTION_STAGES)
def test_motion_stage_refuses_without_opt_in_before_connect(tmp_path, fk, dyn, stage):
    link, sensor = make_link(fk), FakeSensor()
    with pytest.raises(ValueError):
        run(stage, link, sensor, CONFIG, tmp_path, dyn=dyn, fk=fk, opt_in=False)
    assert link.log["connect"] == [] and not sensor.started


def test_motion_stage_requires_armed_monitor(tmp_path, fk, dyn):
    link = make_link(fk)
    with pytest.raises(ValueError, match="ARMED"):
        run("r2_damp", link, FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk,
            monitor=PendulumSensorMonitor(PendulumSensorLimits(), armed=False))
    assert link.log["connect"] == []


def test_r1_without_calibration_refused_before_connect(tmp_path, fk):
    link = make_link(fk)
    with pytest.raises(ValueError):
        pot.run_pendulum_osc(link, FakeSensor(), stage="r1_shadow", config_path=CONFIG, calibration=None,
                             duration_s=0.2, output_dir=tmp_path, fk_fn=fk)
    assert link.log["connect"] == []


# ------------------------------------------------------------------ pre-flight
def test_pose_mismatch_refuses_without_torque(tmp_path, fk, dyn):
    q = ARM_Q.copy()
    q[0] += 0.1
    link = make_link(fk, q=q)
    res = run("r3_flip_hold", link, FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk)
    assert not res.ok and res.reason.startswith("preflight_failed")
    assert "pose" in res.reason
    assert link.log["torque"] == [] and res.summary["steps"] == 0
    assert link.log["safe_stop"] >= 1


def test_tcp_offset_mismatch_refuses(tmp_path, fk, dyn):
    link = make_link(fk, tcp_offset=(0.0, 0.0, 0.05))  # PolyScope TCP not at the flange
    res = run("r2_damp", link, FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk)
    assert not res.ok and "tcp_offset_zero" in res.reason and "FLANGE" in res.reason
    assert link.log["torque"] == []


def test_preflight_logged_in_r0_even_when_failing_but_does_not_refuse(tmp_path, fk):
    link = make_link(fk, tcp_offset=(0.0, 0.0, 0.05))
    res = pot.run_pendulum_osc(link, FakeSensor(), stage="r0_receive", config_path=CONFIG, duration_s=0.2,
                               output_dir=tmp_path, fk_fn=fk, encoder_window_s=0.2)
    assert res.ok and not res.summary["preflight"]["ok"]


def test_preflight_pendulum_angle_and_catch_not_presented(tmp_path, fk, dyn):
    # r2/r3_flip_hold: pendulum 60 deg off hanging -> refuse
    off = int(np.radians(60) / RAD_PER_COUNT)
    link = make_link(fk)
    res = run("r2_damp", link, FakeSensor(lambda t: off), CONFIG, tmp_path, dyn=dyn, fk=fk)
    assert not res.ok and "pendulum_start_angle" in res.reason
    # r3_catch: pendulum already near upright -> refuse (must not be presented yet)
    up = int(np.pi / RAD_PER_COUNT)
    link2 = make_link(fk)
    res2 = run("r3_catch", link2, FakeSensor(lambda t: up), CONFIG, tmp_path / "b", dyn=dyn, fk=fk)
    assert not res2.ok and "pendulum_start_angle" in res2.reason and link2.log["torque"] == []


def test_preflight_encoder_dead_refuses(tmp_path, fk, dyn):
    link = make_link(fk)
    res = run("r2_damp", link, FakeSensor(stall_after_s=0.0), CONFIG, tmp_path, dyn=dyn, fk=fk)
    assert not res.ok and "encoder_clean" in res.reason and link.log["torque"] == []


# ------------------------------------------------------------------ guards (live-torque stages)
def test_encoder_stall_mid_run_trips_zero_torque_and_safe_stop(tmp_path, fk, dyn):
    link = make_link(fk)
    sensor = FakeSensor(stall_after_s=0.45)
    res = run("r3_flip_hold", link, sensor, CONFIG, tmp_path, dyn=dyn, fk=fk, duration=3.0)
    assert not res.ok
    assert res.summary["termination_reason"].startswith("pendulum_sensor:")
    torques = link.log["torque"]
    assert len(torques) >= 2
    assert np.all(torques[-1][1] == 0.0)  # final command is zero torque
    assert link.log["safe_stop"] >= 1 and sensor.closed
    assert res.summary["steps"] < 400  # stopped long before the 3 s duration


def test_damp_pumping_trips_on_rising_energy(tmp_path, fk, dyn):
    cascade = FakeCascade(lambda t: dict(phase="damp", energy_j=1e-3 + 0.05 * t, phi_up=3.0))
    link = make_link(fk)
    res = run("r2_damp", link, FakeSensor(), CONFIG, tmp_path, cascade=cascade, dyn=dyn, fk=fk, duration=2.0)
    assert not res.ok and res.summary["termination_reason"].startswith("damp_pumping")


def test_damp_energy_floor_prevents_noise_trip(tmp_path, fk, dyn):
    cascade = FakeCascade(lambda t: dict(phase="damp", energy_j=1e-9 * (1 + (int(t * 500) % 2)), phi_up=3.0))
    link = make_link(fk)
    res = run("r2_damp", link, FakeSensor(), CONFIG, tmp_path, cascade=cascade, dyn=dyn, fk=fk, duration=0.5)
    assert res.ok


def test_pendulum_fell_trips_in_lqr_phase(tmp_path, fk, dyn):
    cascade = FakeCascade(lambda t: dict(phase="lqr", phi_up=1.0, phi_sw=2.1))
    link = make_link(fk)
    res = run("r3_flip_hold", link, FakeSensor(), CONFIG, tmp_path, cascade=cascade, dyn=dyn, fk=fk, duration=1.0)
    assert not res.ok and res.summary["termination_reason"].startswith("pendulum_fell")


def test_pendulum_fell_not_armed_outside_lqr_phase(tmp_path, fk, dyn):
    cascade = FakeCascade(lambda t: dict(phase="swingup", phi_up=3.0))
    link = make_link(fk)
    res = run("r3_flip_hold", link, FakeSensor(), CONFIG, tmp_path, cascade=cascade, dyn=dyn, fk=fk, duration=0.4)
    assert res.ok


def test_drive_travel_trips(tmp_path, fk, dyn):
    cfg = make_config(tmp_path, max_drive_travel_m=0.05)
    link = make_link(fk, tcp_fn=lambda t: np.array([0.5 * max(0.0, t - 0.3) ** 2, 0.0, 0.0]))  # ramps after pre-flight
    res = run("r3_flip_hold", link, FakeSensor(), cfg, tmp_path, dyn=dyn, fk=fk, duration=2.0, residual=True)
    assert not res.ok and res.summary["termination_reason"].startswith("drive_travel")
    assert link.log["torque"] and np.all(link.log["torque"][-1][1] == 0.0)
    rows = [json.loads(l) for l in res.trace_path.read_text().splitlines()]
    assert any(r.get("qdd_pred") is not None for r in rows)  # residual observer fed the trace


def _fk_tip(cfg_path, theta):
    """FK pendulum tip (controller_core.workspace_points) at ARM_Q for the config's pendulum geometry."""
    from hardware.workspace_guard import load_config_dict, point_model_from_config

    return point_model_from_config(load_config_dict(cfg_path)).point_set(ARM_Q, theta)


def test_tip_floor_trips_on_the_fk_tip(tmp_path, fk, dyn):
    # CAL: counts 0 -> theta_sim 0. For the realrod asset at the w2=-90 pose that is the rod
    # pointing UP (tool Z ~ sky), so the FK tip sits ~0.45 m high; the retired formula
    # (TCP z + hinge_offset_z - L cos(phi_sw)) put it at ~0.21 m and could not trip here.
    theta = CAL.theta_sim(0)
    tip_z = float(_fk_tip(CONFIG, theta).get("pendulum_tip")[2])
    legacy_tip_z = float(fk(ARM_Q)[2]) + 0.044 - 0.12
    assert tip_z - legacy_tip_z > 0.2
    cfg = make_config(tmp_path, min_tip_z_m=round(tip_z + 0.01, 4))
    res = run("r3_flip_hold", make_link(fk), FakeSensor(), cfg, tmp_path, dyn=dyn, fk=fk, duration=1.0)
    assert not res.ok and res.summary["termination_reason"].startswith("tip_floor")
    assert f"tip_z={tip_z:.4f}" in res.summary["termination_reason"]
    cfg_ok = make_config(tmp_path, min_tip_z_m=round(tip_z - 0.01, 4))
    res_ok = run("r3_flip_hold", make_link(fk), FakeSensor(), cfg_ok, tmp_path, dyn=dyn, fk=fk, duration=0.4)
    assert not res_ok.summary["termination_reason"].startswith("tip_floor"), res_ok.summary["termination_reason"]


def test_r3_catch_times_out_cleanly(tmp_path, fk, dyn):
    cfg = make_config(tmp_path, stage_updates={"r3_catch": {"catch_timeout_s": 0.2}})
    cascade = FakeCascade(lambda t: dict(phase="wait_catch", phi_up=3.0))
    link = make_link(fk)
    res = run("r3_catch", link, FakeSensor(), cfg, tmp_path, cascade=cascade, dyn=dyn, fk=fk, duration=5.0)
    assert res.ok and res.reason == "catch_timeout"
    assert res.summary["catch_achieved"] is False and not res.summary["success"]
    assert res.summary["steps"] < 400
    assert np.all(link.log["torque"][-1][1] == 0.0) and link.log["safe_stop"] >= 1


# ------------------------------------------------------------------ artifacts
def test_artifacts_written_and_loop_runs_live(tmp_path, fk, dyn):
    link, sensor = make_link(fk), FakeSensor()
    res = run("r2_damp", link, sensor, CONFIG, tmp_path, dyn=dyn, fk=fk, duration=0.5)
    assert res.ok and res.summary["success"]
    assert link.log["connect"] == [True] and link.log["control_factory_calls"] == 1
    assert all(c[2] is True for c in link.log["torque"][:-1])  # friction_comp from config during the run
    assert link.log["torque"][-1][2] is False and np.all(link.log["torque"][-1][1] == 0.0)  # item 9
    out = tmp_path / "out"
    for name in ("trace.jsonl", "encoder.jsonl", "summary.json", "run_record.json", "run_log.jsonl"):
        assert (out / name).exists(), name
    enc = [json.loads(l) for l in (out / "encoder.jsonl").read_text().splitlines()]
    assert len(enc) > 400 and [e["seq"] for e in enc] == sorted(e["seq"] for e in enc)
    rec = json.loads((out / "run_record.json").read_text())
    assert rec["outcome"] == "success" and rec["steps"] == res.summary["steps"]
    summ = json.loads((out / "summary.json").read_text())
    assert summ["stage"] == "r2_damp" and summ["preflight"]["ok"] and summ["contract_version"] == 1
    row = json.loads((out / "trace.jsonl").read_text().splitlines()[-1])
    for key in ("theta", "thetadot", "phi_up", "phi_sw", "s", "energy_j", "target_x", "target_x_vel",
                "target_x_accel", "encoder_seq", "encoder_age_ms", "sensor_last_reason", "guard_reasons", "phase",
                "robot_timestamp_s"):
        assert key in row, key
    rows = [json.loads(l) for l in (out / "trace.jsonl").read_text().splitlines()]
    stamps = [r["robot_timestamp_s"] for r in rows]
    assert all(isinstance(t, float) for t in stamps) and stamps == sorted(stamps)  # robot clock logged per cycle


def test_default_dynamics_and_fk_paths_construct(tmp_path):
    """No injected dynamics/fk: exercises the production construction path (r1, nothing sent)."""
    fkd = LocalMujocoDynamics()
    link = make_link(lambda q: np.asarray(fkd.fk_and_jacobian(q)[0]))
    res = run("r1_shadow", link, FakeSensor(), CONFIG, tmp_path, opt_in=False, duration=0.2)
    assert res.ok and link.log["torque"] == []


# ------------------------------------------------------------------ YAML re-parse
def test_yaml_envelopes_reach_the_constructed_monitors(tmp_path, fk, dyn, monkeypatch):
    built = {"move": [], "safety": []}

    class RecMove(pot.CartesianMoveMonitor):
        def __init__(self, limits):
            built["move"].append(limits)
            super().__init__(limits)

    class RecSafety(pot.ImpedanceSafetyMonitor):
        def __init__(self, cfg):
            built["safety"].append(cfg)
            super().__init__(cfg)

    monkeypatch.setattr(pot, "CartesianMoveMonitor", RecMove)
    monkeypatch.setattr(pot, "ImpedanceSafetyMonitor", RecSafety)

    for stage in ("r2_damp", "r3_catch", "r3_flip_hold", "r1_shadow"):
        built["move"].clear(), built["safety"].clear()
        run(stage, make_link(fk), FakeSensor(), CONFIG, tmp_path / stage, dyn=dyn, fk=fk,
            opt_in=stage in MOTION_STAGES, duration=0.05)
        lim, sc = built["move"][0], built["safety"][0]
        if stage == "r2_damp":
            assert (sc.max_joint_velocity_radps, lim.qd_max_radps) == (1.0, 1.0)
            assert lim.max_tcp_speed_mps == 0.10 and lim.max_tcp_accel_mps2 == 1.0
            assert lim.max_waypoint_jump_m == 0.002
            for k, v in NOISE_ROBUST_GUARD_OVERRIDES.items():  # item 12: same preset as r3
                assert getattr(lim, k) == v, k
        else:
            assert sc.max_joint_velocity_radps == 3.0 and lim.qd_max_radps == 3.0
            assert (sc.max_abs_y_drift_m, sc.max_abs_z_drift_m, sc.max_abs_orthogonal_drift_m) == (0.03,) * 3
            assert sc.max_orientation_error_rad == 0.25 and lim.max_orientation_error_rad == 0.25
            assert lim.max_off_axis_drift_m == 0.03
            assert lim.max_tcp_speed_mps == 1.3 and lim.max_tcp_accel_mps2 == 15.0
            assert lim.max_waypoint_jump_m == 0.005
            for k, v in NOISE_ROBUST_GUARD_OVERRIDES.items():
                assert getattr(lim, k) == v, k


def test_yaml_parsed_fields():
    cfg = pot.load_pendulum_osc_config(CONFIG)
    assert cfg.impedance_cfg.friction_feedforward is False  # firmware friction_comp carries it
    assert cfg.friction_comp is True and cfg.dynamics_source_requested == "auto"
    assert cfg.dynamics_source in ("local", "local_pinocchio")
    assert cfg.payload_tolerance_kg == 0.05 and cfg.omega_tolerance_frac == 0.05
    assert cfg.frequency_hz == 500.0 and cfg.robot_ip == "172.16.71.77"
    assert np.allclose(cfg.arm_q, ARM_Q) and cfg.rod_length_m == 0.12
    assert abs(cfg.hinge_offset_z_m - 0.0440) < 1e-4
    env3, env2 = cfg.envelope_for("r3_flip_hold"), cfg.envelope_for("r2_damp")
    assert (env3.max_drive_travel_m, env3.min_tip_z_m, env3.fall_phi_rad, env3.catch_timeout_s) == (0.25, 0.05, 0.7, 30.0)
    assert env2.max_drive_travel_m == 0.03
    assert cfg.envelope_for("r3_catch").catch_timeout_s == 30.0
    for st in STAGES:
        cfg.envelope_for(st)  # every stage resolves
    with pytest.raises(ValueError, match="unknown envelope keys"):
        pot.build_stage_envelope({}, {"max_bogus": 1.0})


def test_hinge_offset_matches_asset_geometry(fk):
    import mujoco

    d = LocalMujocoDynamics()
    _, quat, _ = d.fk_and_jacobian(ARM_Q)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, quat)
    cfg = pot.load_pendulum_osc_config(CONFIG)
    assert abs(0.0445 * R.reshape(3, 3)[2, 2] - cfg.hinge_offset_z_m) < 1e-4


# ------------------------------------------------------------------ CLI
def _write_bundle(tmp_path, robust=True):
    params = {
        "hanging_angle_sim": 0.0, "inverted_angle_sim": float(np.pi),
        "constants": {"omega": 10.8334, "i_pivot": 3.5e-4, "mgr": 0.0278, "e_top": 0.0556},
        "swingup": {"k_e": 277.7, "a_max": 7.14, "k_pos": 15.8, "k_vel": 8.18,
                    "kick_amplitude_m": 0.1457, "kick_duration_s": 0.5952},
        "lqr": {"K": [1.0, 1.0, -20.0, -2.0], "a_max": 9.99, "v_max": 1.02},
        "switch": {"s_switch": 1.2, "phi_switch_max_rad": 0.45},
        "damp": {"k_damp": 20.0, "a_max": 1.0, "k_pos": 5.0, "k_vel": 3.0},
        "estimator": {"n": 8, "order": 1},
        "flip_hold_validated_robust": robust,
    }
    pj = tmp_path / "params.json"
    pj.write_text(json.dumps(params))
    cal = tmp_path / "cal.json"
    CAL.to_json(cal)
    return pj, cal


@pytest.fixture
def forbid_connect(monkeypatch):
    def boom(self, *a, **k):
        raise AssertionError("CLI connected to the robot")

    monkeypatch.setattr(UR5eDirectTorqueLink, "connect", boom)


def test_cli_dry_run_r0_connects_nothing(forbid_connect, capsys):
    import ur5e_pendulum_osc as cli

    assert cli.main(["--stage", "r0_receive", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "RECEIVE-ONLY" in out and "DRY RUN" in out


@pytest.mark.skipif(not HAVE_CASCADE, reason="WP-B goal1_cascade.py not present")
@pytest.mark.parametrize("stage", ["r1_shadow", "r2_damp", "r3_catch", "r3_flip_hold"])
def test_cli_dry_run_prints_guards_and_connects_nothing(forbid_connect, capsys, tmp_path, stage):
    import ur5e_pendulum_osc as cli

    pj, cal = _write_bundle(tmp_path)
    assert cli.main(["--stage", stage, "--calibration", str(cal), "--params-json", str(pj), "--dry-run",
                     "--expected-payload-kg", "0.5", "--config", str(REAL_CONFIG_LEGACY)]) == 0
    out = capsys.readouterr().out
    assert "drive travel" in out and "pendulum fell" in out and "tip below floor" in out and "DRY RUN" in out


def test_cli_motion_without_opt_in_refused_before_anything(forbid_connect, tmp_path, capsys):
    import ur5e_pendulum_osc as cli

    pj, cal = _write_bundle(tmp_path)
    rc = cli.main(["--stage", "r2_damp", "--calibration", str(cal), "--params-json", str(pj)])
    assert rc == 2 and "Refusing motion" in capsys.readouterr().err


def test_cli_requires_calibration_after_r0(forbid_connect):
    import ur5e_pendulum_osc as cli

    assert cli.main(["--stage", "r1_shadow", "--dry-run"]) == 2


# ------------------------------------------------------------------ real Goal1Cascade integration
@pytest.mark.skipif(not HAVE_CASCADE, reason="WP-B goal1_cascade.py not present")
def test_real_goal1_cascade_in_r1_and_r2(tmp_path, fk, dyn):
    pj, _ = _write_bundle(tmp_path)
    params = pot.load_params_bundle(pj)
    factory = pot.cascade_factory_from_params(params, CAL)
    for stage in ("r1_shadow", "r2_damp"):
        link = make_link(fk)
        res = pot.run_pendulum_osc(
            link, FakeSensor(), stage=stage, config_path=CONFIG, calibration=CAL, cascade_factory=factory,
            estimator=pot.estimator_from_params(params), duration_s=0.4, output_dir=tmp_path / stage,
            motion_opt_in=stage in MOTION_STAGES, dynamics=dyn, fk_fn=fk, encoder_window_s=0.2,
            params_bundle=dict(params, flip_hold_validated_robust=True), expected_payload_kg=0.5,
            sensor_monitor=PendulumSensorMonitor(PendulumSensorLimits(), armed=stage in MOTION_STAGES),
            enable_residual_observer=False,
        )
        assert res.ok, res.summary["termination_reason"]
        assert (stage == "r2_damp") == bool(link.log["torque"])
    bad = dict(params, hanging_angle_sim=0.5)
    with pytest.raises(ValueError):
        pot.cascade_factory_from_params(bad, CAL)


@pytest.mark.skipif(not HAVE_CASCADE, reason="WP-B goal1_cascade.py not present")
def test_real_params_bundle_builds_all_modes_despite_provenance_keys():
    bundle = REPO / "config" / "real_pendulum_goal1_params.json"
    if not bundle.exists():
        pytest.skip("WP-B params bundle absent")
    params = pot.load_params_bundle(bundle)
    cal = PendulumCalibration(
        zero_counts=0, sign=1, hanging_angle_sim=params["hanging_angle_sim"],
        inverted_angle_sim=params["inverted_angle_sim"], asset="a", arm_q=[0.0] * 6, source="test",
    )
    factory = pot.cascade_factory_from_params(params, cal)
    for mode in ("flip_hold", "catch_only", "damp"):
        assert factory(mode).mode == mode
    assert pot.estimator_from_params(params).n == params["estimator"]["n"]


# ================================================================== safety-review fixes
def _cfg_with(tmp_path, *, hardware=None, pendulum=None):
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["hardware"].update(hardware or {})
    cfg["pendulum"].update(pendulum or {})
    p = tmp_path / "cfg_mod.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


# ---- item 1: estimator None / clock stall in a motion stage -> estimator_not_ready
class StuckClockSensor(FakeSensor):
    """After ``stall_after_s`` every NEW seq repeats the same t_ard_us with changing counts."""

    def _sample(self, seq):
        s = super()._sample(seq)
        if self.stall_after_s is not None and seq * 1e-3 > 0.45:
            return EncoderSample(seq=seq, t_ard_us=450_000, t_rx_ns=s.t_rx_ns, pos14=seq % 16384,
                                 counts_unwrapped=seq)
        return s


class NeverTripMonitor:
    armed = True
    last_reason = None

    def record(self, sample, now_ns, stats):
        return None


def test_stuck_arduino_clock_trips_estimator_not_ready_not_stale_thetadot(tmp_path, fk, dyn):
    link = make_link(fk)
    sensor = StuckClockSensor(stall_after_s=1e9)
    res = run("r3_flip_hold", link, sensor, CONFIG, tmp_path, dyn=dyn, fk=fk, duration=3.0,
              monitor=NeverTripMonitor())
    assert not res.ok and res.summary["termination_reason"].startswith("estimator_not_ready")
    assert res.summary["encoder_clock_stalls"] > 0
    assert np.all(link.log["torque"][-1][1] == 0.0) and link.log["safe_stop"] >= 1


# ---- item 2: payload
def test_motion_requires_expected_payload(tmp_path, fk, dyn):
    link = make_link(fk)
    with pytest.raises(ValueError, match="expected rig payload"):
        run("r2_damp", link, FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk, expected_payload_kg=None)
    assert link.log["connect"] == []


def test_payload_mismatch_refuses_and_match_passes(tmp_path, fk, dyn):
    res = run("r2_damp", make_link(fk, payload=0.9), FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk)
    assert not res.ok and "payload" in res.reason and res.summary["steps"] == 0
    res = run("r2_damp", make_link(fk, payload=0.53), FakeSensor(), CONFIG, tmp_path / "b", dyn=dyn, fk=fk)
    assert res.ok  # within the 0.05 kg tolerance


def test_payload_unverifiable_refuses_unless_flag(tmp_path, fk, dyn, capsys):
    link = make_link(fk, payload=None)
    res = run("r2_damp", link, FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk)
    assert not res.ok and "payload" in res.reason and link.log["torque"] == []
    res = run("r2_damp", make_link(fk, payload=None), FakeSensor(), CONFIG, tmp_path / "b", dyn=dyn, fk=fk,
              payload_unverifiable_ok=True)
    assert res.ok and "payload-unverifiable-ok" in capsys.readouterr().out


def test_payload_only_logged_in_r1(tmp_path, fk, dyn):
    res = run("r1_shadow", make_link(fk, payload=0.9), FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk,
              opt_in=False, expected_payload_kg=None)
    assert res.ok


# ---- item 3: fresh state after the preflight window
def test_fresh_state_after_preflight_drives_x0_and_reset(tmp_path, fk, dyn):
    step = 0.004  # TCP moves +4 mm after the first 0.1 s (inside the 0.2 s preflight window)
    link = make_link(fk, tcp_fn=lambda t: np.array([step if t > 0.1 else 0.0, 0.0, 0.0]))
    cascade = FakeCascade()
    base_x = float(fk(ARM_Q)[0])
    res = run("r2_damp", link, FakeSensor(), CONFIG, tmp_path, cascade=cascade, dyn=dyn, fk=fk, duration=0.1)
    assert res.ok, res.reason
    assert cascade.x0 == pytest.approx(base_x + step, abs=1e-9)  # NOT the stale pre-window x
    assert res.summary["initial_ee_pos"][0] == pytest.approx(base_x + step, abs=1e-9)


def test_moving_arm_after_preflight_refuses(tmp_path, fk, dyn):
    link = make_link(fk, qd_fn=lambda n: 0.0 if n <= 1 else 0.1)  # state0 at rest, fresh read is moving
    res = run("r2_damp", link, FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk)
    assert not res.ok and "qd_fresh" in res.reason and link.log["torque"] == []


# ---- item 4: SIGTERM / SIGHUP
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
def test_signal_runs_cleanup_zero_torque_and_safe_stop(tmp_path, fk, dyn, sig):
    link, sensor = make_link(fk), FakeSensor()
    prev = signal.getsignal(sig)
    timer = threading.Timer(0.8, lambda: os.kill(os.getpid(), sig))
    timer.start()
    try:
        with pot.termination_signal_handlers():
            res = run("r2_damp", link, sensor, CONFIG, tmp_path, dyn=dyn, fk=fk, duration=10.0)
    finally:
        timer.cancel()
    assert signal.getsignal(sig) is prev  # restored
    assert not res.ok and "TerminationSignal" in res.summary["termination_reason"]
    assert link.log["torque"] and np.all(link.log["torque"][-1][1] == 0.0)
    assert link.log["safe_stop"] >= 1 and sensor.closed
    assert res.summary["steps"] < 500


# ---- item 5: model-vs-real omega gate
@pytest.mark.parametrize("stage", MOTION_STAGES)
def test_omega_gate_refuses_mismatch_and_missing_before_connect(tmp_path, fk, dyn, stage):
    link = make_link(fk)
    bad = replace(CAL, omega_measured_radps=OMEGA * 1.10)
    with pytest.raises(ValueError, match="model-vs-real"):
        run(stage, link, FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk, cal=bad)
    none = replace(CAL, omega_measured_radps=None)
    with pytest.raises(ValueError, match="omega_measured_radps"):
        run(stage, link, FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk, cal=none)
    assert link.log["connect"] == []


def test_omega_gate_passes_within_tolerance_and_logs_both(tmp_path, fk, dyn, capsys):
    ok = replace(CAL, omega_measured_radps=OMEGA * 1.04)
    res = run("r2_damp", make_link(fk), FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk, cal=ok)
    assert res.ok
    assert res.summary["omega_measured_radps"] == pytest.approx(OMEGA * 1.04)
    assert res.summary["omega_bundle_radps"] == OMEGA
    assert "omega gate" in capsys.readouterr().out


# ---- item 6: sensor-age statistics
def test_summary_records_encoder_age_and_rx_period(tmp_path, fk, dyn):
    res = run("r2_damp", make_link(fk), FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk, duration=0.3)
    age, rx = res.summary["encoder_age_ms"], res.summary["encoder_rx_period_ms"]
    for d in (age, rx):
        assert d["n"] > 0 and d["p50"] is not None and d["p99"] >= d["p50"] and d["max"] >= d["p99"]
    summ = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summ["encoder_age_ms"]["n"] == age["n"]


# ---- items 7 / 8: dynamics source
def test_auto_dynamics_falls_back_to_local_without_pinocchio(monkeypatch):
    monkeypatch.setitem(sys.modules, "pinocchio", None)  # `import pinocchio` -> ImportError
    assert pot.resolve_dynamics_source("auto") == "local"
    assert pot.load_pendulum_osc_config(CONFIG).dynamics_source == "local"
    monkeypatch.delitem(sys.modules, "pinocchio")
    assert pot.resolve_dynamics_source("auto") in ("local", "local_pinocchio")
    assert pot.resolve_dynamics_source("local_pinocchio") == "local_pinocchio"


def test_local_mujoco_dynamics_runs_loop_with_coriolis(tmp_path, fk):
    cfg = _cfg_with(tmp_path, hardware={"dynamics_source": "local", "coriolis_feedforward": True})
    pc = pot.load_pendulum_osc_config(cfg)
    assert pc.dynamics_source == "local" and pc.coriolis_feedforward
    prov = pot.build_dynamics("local")
    J, M, C = prov.jacobian_mass_and_coriolis(ARM_Q, np.zeros(6))
    assert J.shape == (6, 6) and M.shape == (6, 6) and C.shape == (6,)
    link = make_link(fk)
    res = run("r1_shadow", link, FakeSensor(), cfg, tmp_path, opt_in=False, duration=0.2)  # builds it itself
    assert res.ok and res.summary["dynamics_source"] == "local"


def test_rtde_dynamics_rejected_at_config_load_for_motion(tmp_path):
    cfg = _cfg_with(tmp_path, hardware={"dynamics_source": "rtde"})
    for stage in MOTION_STAGES:
        with pytest.raises(ValueError, match="rtde"):
            pot.load_pendulum_osc_config(cfg, stage=stage)
    with pytest.raises(ValueError, match="rtde"):
        pot.load_pendulum_osc_config(cfg)  # unknown stage is strict too


# ---- item 9 is asserted in test_artifacts_written_and_loop_runs_live (last command friction_comp=False)


# ---- item 10: KeyboardInterrupt still writes artifacts; duration cap
def test_keyboard_interrupt_writes_artifacts_zeroes_torque_then_reraises(tmp_path, fk, dyn):
    def boom(t):
        if t > 0.15:
            raise KeyboardInterrupt()
        return {}

    link, sensor = make_link(fk), FakeSensor()
    with pytest.raises(KeyboardInterrupt):
        run("r2_damp", link, sensor, CONFIG, tmp_path, cascade=FakeCascade(boom), dyn=dyn, fk=fk, duration=3.0)
    out = tmp_path / "out"
    for name in ("trace.jsonl", "encoder.jsonl", "summary.json"):
        assert (out / name).exists(), name
    summ = json.loads((out / "summary.json").read_text())
    assert summ["termination_reason"].startswith("interrupted: KeyboardInterrupt") and summ["ok"] is False
    assert np.all(link.log["torque"][-1][1] == 0.0) and link.log["safe_stop"] >= 1 and sensor.closed


def test_duration_cap_refused_before_connect(tmp_path, fk, dyn):
    link = make_link(fk)
    with pytest.raises(ValueError, match="cap"):
        run("r2_damp", link, FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk, duration=pot.MAX_DURATION_S + 1)
    assert link.log["connect"] == []


# ---- item 11: measured cycle dt reaches the move monitor
def test_move_monitor_receives_real_measured_dt(tmp_path, fk, dyn, monkeypatch):
    seen = []
    orig = pot.CartesianMoveMonitor.check

    def spy(self, **kw):
        seen.append(kw["dt_s"])
        return orig(self, **kw)

    monkeypatch.setattr(pot.CartesianMoveMonitor, "check", spy)
    state = {"slept": False}

    def slow_once(t):
        if t > 0.1 and not state["slept"]:
            state["slept"] = True
            time.sleep(0.03)  # one overrun cycle
        return {}

    res = run("r2_damp", make_link(fk), FakeSensor(), CONFIG, tmp_path, cascade=FakeCascade(slow_once),
              dyn=dyn, fk=fk, duration=0.4)
    assert res.ok, res.reason
    assert min(seen) >= 1.0 / 500.0 - 1e-12 and max(seen) > 0.02  # the 30 ms cycle was reported, not 2 ms


# ---- item 13: flip_hold robust gate
def test_flip_hold_refused_without_robust_flag_but_catch_and_damp_unaffected(tmp_path, fk, dyn):
    nr = {"constants": {"omega": OMEGA}}  # no flip_hold_validated_robust
    link = make_link(fk)
    with pytest.raises(ValueError, match='"flip_hold_validated_robust": true.*1% margin.*sensing latency'):
        run("r3_flip_hold", link, FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk, params_bundle=nr)
    assert link.log["connect"] == []
    for stage in ("r2_damp", "r3_catch"):
        res = run(stage, make_link(fk), FakeSensor(), CONFIG, tmp_path / stage, dyn=dyn, fk=fk, params_bundle=nr,
                  cascade=FakeCascade(lambda t: dict(phase="wait_catch", phi_up=3.0)) if stage == "r3_catch" else None)
        assert res.ok, (stage, res.reason)


# ---- items 7/13/14 + 10 at the CLI
def test_cli_dry_run_fails_where_a_real_run_would(forbid_connect, capsys, tmp_path, monkeypatch):
    import ur5e_pendulum_osc as cli

    pj, cal = _write_bundle(tmp_path)
    base = ["--stage", "r2_damp", "--calibration", str(cal), "--params-json", str(pj), "--dry-run"]
    # missing payload
    assert cli.main(base) == 2 and "payload" in capsys.readouterr().err
    # dynamics provider cannot be built (e.g. no pinocchio): clear message, no connection
    def no_pin(source):
        raise ImportError("No module named 'pinocchio'")

    monkeypatch.setattr(pot, "build_dynamics", no_pin)
    assert cli.main(base + ["--expected-payload-kg", "0.5"]) == 2
    err = capsys.readouterr().err
    assert "setup failed" in err and "pinocchio" in err


def test_cli_dry_run_flip_hold_requires_robust_bundle_and_prints_bundle(forbid_connect, capsys, tmp_path):
    import ur5e_pendulum_osc as cli

    pj, cal = _write_bundle(tmp_path, robust=False)
    args = ["--stage", "r3_flip_hold", "--calibration", str(cal), "--params-json", str(pj), "--dry-run",
            "--expected-payload-kg", "0.5", "--config", str(REAL_CONFIG_LEGACY)]
    assert cli.main(args) == 2
    cap = capsys.readouterr()
    assert "flip_hold_validated_robust" in cap.err and "flip_hold_validated_robust=False" in cap.out
    (tmp_path / "ok").mkdir()
    pj2, cal2 = _write_bundle(tmp_path / "ok", robust=True)
    args2 = ["--stage", "r3_flip_hold", "--calibration", str(cal2), "--params-json", str(pj2), "--dry-run",
             "--expected-payload-kg", "0.5", "--config", str(REAL_CONFIG_LEGACY)]
    assert cli.main(args2) == 0
    assert "flip_hold_validated_robust=True" in capsys.readouterr().out


def test_cli_duration_cap_and_default_bundle(forbid_connect, capsys):
    import ur5e_pendulum_osc as cli

    assert cli.main(["--stage", "r0_receive", "--dry-run", "--duration-s", "121"]) == 2
    assert "--duration-s" in capsys.readouterr().err
    cfg = pot.load_pendulum_osc_config(CONFIG)
    assert cfg.params_json == "config/real_pendulum_goal1_params.json"  # item 14: default bundle unchanged


# ------------------------------------------------------------------ PolyScope TCP -> flange correction
MEAS_Q = np.array([-0.7897, -1.573, 0.0005, 1.5686, -0.0018, -0.0019])
MEAS_TCP = np.array([-0.1872, -0.1863, 0.8813, 1.4824, -0.6152, -0.624])
MEAS_OFFSET = np.array([-0.0010, 0.0013, 0.0312])
MEAS_DH_FLANGE = np.array([-0.1644, -0.165, 0.88])


def test_tcp_to_flange_roundtrip_matches_fk_and_dh_within_tol(fk):
    flange = pot.tcp_pose_to_flange_pose(MEAS_TCP, MEAS_OFFSET)
    # sim site vs measured data: 1.11 mm (inputs are rounded to 0.1 mm); well inside the 5 mm pre-flight tol
    assert np.linalg.norm(flange[:3] - fk(MEAS_Q)) < 1.5e-3
    assert np.linalg.norm(flange[:3] - MEAS_DH_FLANGE) < 1e-3
    np.testing.assert_array_equal(flange[3:], MEAS_TCP[3:])  # rotation untouched
    # raw (uncorrected) TCP really is ~31 mm off
    assert np.linalg.norm(MEAS_TCP[:3] - fk(MEAS_Q)) > 0.025


def test_tcp_to_flange_inverse_with_nontrivial_rotation():
    pose = np.array([0.1, -0.2, 0.5, 0.3, -0.9, 0.4])
    off = np.array([0.01, -0.02, 0.03])
    fl = pot.tcp_pose_to_flange_pose(pose, off)
    np.testing.assert_allclose(fl[:3] + pot.rotvec_to_matrix(pose[3:]) @ off, pose[:3], atol=1e-12)


def _read_link_state(link):
    link.connect(with_control=False)
    return link.read_state()


def test_offset_configured_passes_preflight_and_all_consumers_see_flange(tmp_path, fk, dyn, monkeypatch):
    off = (-0.0010, 0.0013, 0.0312)  # fake link has R = I, so world offset == flange-frame offset
    link = make_link(fk, tcp_offset=off)
    starts = []
    orig = pot.CartesianMoveMonitor.set_start

    def spy(self, pose, *a, **k):
        starts.append(np.asarray(pose, dtype=float).copy())
        return orig(self, pose, *a, **k)

    monkeypatch.setattr(pot.CartesianMoveMonitor, "set_start", spy)
    res = run("r1_shadow", link, FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk, tcp_offset_in_flange_m=off)
    assert res.ok, res.reason
    assert res.summary["preflight"]["ok"]
    flange = fk(ARM_Q)
    np.testing.assert_allclose(res.summary["initial_ee_pos"], flange, atol=1e-9)           # safety/drift refs
    np.testing.assert_allclose(starts[0][:3], flange, atol=1e-9)                           # move monitor start
    assert res.summary["tcp_offset_in_flange_m"] == pytest.approx(list(off))
    row = [json.loads(l) for l in (tmp_path / "out" / "trace.jsonl").read_text().splitlines()][0]
    np.testing.assert_allclose(row["flange_pose"][:3], flange, atol=1e-9)
    np.testing.assert_allclose(row["tcp_pose_rtde"][:3], flange + np.asarray(off), atol=1e-9)
    assert row["x_cart"] == pytest.approx(flange[0], abs=1e-9)
    np.testing.assert_allclose(row["ee_pos"], flange, atol=1e-9)                           # compose_robot_state


def test_offset_via_yaml_default_without_override(tmp_path, fk, dyn):
    link = make_link(fk, tcp_offset=tuple(pot.load_pendulum_osc_config(REAL_CONFIG).tcp_offset_in_flange_m))
    res = run("r1_shadow", link, FakeSensor(), REAL_CONFIG, tmp_path, dyn=dyn, fk=fk)
    assert res.ok, res.reason


def test_no_offset_configured_refuses_and_prints_implied_offset(tmp_path, fk, dyn):
    link = make_link(fk, tcp_offset=(-0.0010, 0.0013, 0.0312))
    res = run("r2_damp", link, FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk)
    assert not res.ok and "tcp_offset_zero" in res.reason and "FLANGE" in res.reason
    chk = [c for c in res.summary["preflight"]["checks"] if c["name"] == "tcp_offset_zero"][0]
    assert chk["implied_tcp_offset_in_flange_m"][2] == pytest.approx(0.0312, abs=1e-6)
    assert "0.0312" in res.reason and link.log["torque"] == []


def test_zero_offset_is_byte_identical_to_legacy(tmp_path, fk, dyn):
    st = _read_link_state(make_link(fk))
    assert pot._flange_state(st, (0.0, 0.0, 0.0)) is st
    assert pot._flange_state(st, None) is st
    r1 = run("r1_shadow", make_link(fk), FakeSensor(), CONFIG, tmp_path / "a", dyn=dyn, fk=fk)
    r2 = run("r1_shadow", make_link(fk), FakeSensor(), CONFIG, tmp_path / "b", dyn=dyn, fk=fk,
             tcp_offset_in_flange_m=(0.0, 0.0, 0.0))
    assert r1.ok and r2.ok
    assert r1.summary["initial_ee_pos"] == r2.summary["initial_ee_pos"] == fk(ARM_Q).tolist()
    row1 = json.loads((tmp_path / "a" / "out" / "trace.jsonl").read_text().splitlines()[0])
    assert row1["tcp_pose"] == row1["tcp_pose_rtde"] == row1["flange_pose"]


def test_rotation_mismatch_over_2deg_refuses(tmp_path, fk, dyn):
    def fk_rot(angle_deg):
        f = lambda q: fk(q)  # noqa: E731
        c, sn = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
        f.rotation = lambda q: np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        return f

    ok = run("r1_shadow", make_link(fk), FakeSensor(), CONFIG, tmp_path / "ok", dyn=dyn, fk=fk_rot(1.0))
    assert ok.ok, ok.reason  # fake link reports identity rotation; 1 deg < 2 deg tol
    bad = run("r2_damp", make_link(fk), FakeSensor(), CONFIG, tmp_path / "bad", dyn=dyn, fk=fk_rot(5.0))
    assert not bad.ok and "tcp_rotation_matches_fk" in bad.reason


def test_yaml_offset_reparsed_through_loader():
    cfg = pot.load_pendulum_osc_config(REAL_CONFIG)
    assert cfg.tcp_offset_in_flange_m == pytest.approx((-0.0010, 0.0013, 0.0312))
    assert pot.load_pendulum_osc_config(CONFIG).tcp_offset_in_flange_m == (0.0, 0.0, 0.0)  # missing key -> zero


def test_cli_offset_override_reaches_plan(forbid_connect, capsys):
    import ur5e_pendulum_osc as cli

    rc = cli.main(["--stage", "r0_receive", "--duration-s", "1", "--dry-run", "--config", str(CONFIG),
                   "--tcp-offset-in-flange-m", "0.001", "0.002", "0.03"])
    assert rc == 0 and "[0.001, 0.002, 0.03]" in capsys.readouterr().out


# ------------------------------------------------------------------ guard profile: workspace
#: Shipped workspace profile + empty workspace_volume, zero TCP offset (fake links report tcp == flange).
WS_EMPTY_CONFIG = _zero_offset_copy(REAL_CONFIG, guard_profile="workspace")


def _ws_config(tmp_path, volume, **env_updates):
    """Workspace-profile copy with ``volume`` set and optional envelope tweaks."""
    cfg = yaml.safe_load(WS_EMPTY_CONFIG.read_text())
    cfg["controller"]["safety"]["workspace_volume"] = volume
    for st in cfg["envelopes"]:
        cfg["envelopes"][st] = dict(cfg["envelopes"][st] or {})
        cfg["envelopes"][st].update(env_updates)
    p = tmp_path / "ws_cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


@pytest.mark.parametrize("stage", MOTION_STAGES)
def test_workspace_empty_volume_refuses_motion_before_connect(tmp_path, fk, dyn, stage):
    from hardware.safety import WorkspaceVolumeRequiredError

    link, sensor = make_link(fk), FakeSensor()
    with pytest.raises(WorkspaceVolumeRequiredError, match=r"controller\.safety\.workspace_volume"):
        run(stage, link, sensor, WS_EMPTY_CONFIG, tmp_path, dyn=dyn, fk=fk)
    assert link.log["connect"] == [] and not sensor.started and link.log["torque"] == []


def test_workspace_empty_volume_still_runs_shadow(tmp_path, fk, dyn):
    res = run("r1_shadow", make_link(fk), FakeSensor(), WS_EMPTY_CONFIG, tmp_path, dyn=dyn, fk=fk, opt_in=False)
    assert res.ok and res.summary["guard_profile"] == "workspace" and res.summary["workspace_volume"] is None


def test_workspace_with_volume_runs_and_records_clearance(tmp_path, fk, dyn):
    cfg = _ws_config(tmp_path, WIDE_WORKSPACE_VOLUME)
    res = run("r2_damp", make_link(fk), FakeSensor(), cfg, tmp_path, dyn=dyn, fk=fk)
    assert res.ok, res.reason
    s = res.summary
    assert s["guard_profile"] == "workspace"
    assert [p["name"] for p in s["workspace_volume"]["planes"]] == [p["name"] for p in WIDE_WORKSPACE_VOLUME["planes"]]
    rows = [json.loads(l) for l in res.trace_path.read_text().splitlines()]
    clear = [r["workspace_min_clearance_m"] for r in rows if "workspace_min_clearance_m" in r]
    assert clear and s["workspace_min_clearance_m"] == pytest.approx(min(clear))
    record = json.loads((res.output_dir / "run_record.json").read_text())
    assert record["guard_profile"] == "workspace"


def test_workspace_drive_travel_is_advisory_not_a_trip(tmp_path, fk, dyn):
    # Same ramp that trips test_drive_travel_trips under legacy_tube.
    cfg = _ws_config(tmp_path, WIDE_WORKSPACE_VOLUME, max_drive_travel_m=0.05)
    link = make_link(fk, tcp_fn=lambda t: np.array([0.5 * max(0.0, t - 0.3) ** 2, 0.0, 0.0]))
    res = run("r3_flip_hold", link, FakeSensor(), cfg, tmp_path, dyn=dyn, fk=fk, duration=2.0)
    assert not str(res.summary["termination_reason"]).startswith("drive_travel"), res.summary["termination_reason"]
    rows = [json.loads(l) for l in res.trace_path.read_text().splitlines()]
    assert any("drive_travel: |x-x0|=" in (r.get("tube_advisory") or "") for r in rows)
    assert res.summary["tube_advisory_count"] > 0
    assert res.summary["max_drive_travel_m"] > 0.05


def _box(**offsets):
    planes = {"x_max": [1, 0, 0], "x_min": [-1, 0, 0], "y_max": [0, 1, 0], "y_min": [0, -1, 0],
              "z_max": [0, 0, 1], "floor": [0, 0, -1]}
    return {"planes": [{"name": k, "normal": n, "offset_m": float(offsets.get(k, 1.1))} for k, n in planes.items()]}


def test_workspace_volume_trips_on_fk_body_points_not_the_rtde_tcp(tmp_path, fk, dyn):
    sweep = _fk_tip(CONFIG, None)  # pendulum as its full sweep ball (what the preflight checks)
    x_reach = float(np.max(sweep.positions[:, 0] + sweep.radii))
    cfg = _ws_config(tmp_path, _box(x_max=x_reach + 0.02))
    # (a) The RTDE TCP runs off past x_max while q stays put: the volume no longer looks at the
    #     RTDE TCP (startup TCP-vs-FK check aside), so nothing trips on it.
    link = make_link(fk, tcp_fn=lambda t: np.array([0.5 * max(0.0, t - 0.3) ** 2, 0.0, 0.0]))
    res = run("r3_flip_hold", link, FakeSensor(), cfg, tmp_path, dyn=dyn, fk=fk, duration=1.0)
    assert not str(res.summary["termination_reason"]).startswith("workspace:"), res.summary["termination_reason"]
    # (b) The joints move (shoulder_pan swings the arm toward +x): a FK body point crosses x_max.
    link = make_link(fk, q_fn=lambda t: np.array([0.5 * max(0.0, t - 0.3) ** 2, 0, 0, 0, 0, 0]))
    res = run("r3_flip_hold", link, FakeSensor(), cfg, tmp_path, dyn=dyn, fk=fk, duration=2.0)
    assert not res.ok
    reason = res.summary["termination_reason"]
    assert reason.startswith("workspace: ") and " crossed x_max by " in reason, reason
    assert not reason.startswith("workspace: tcp ")
    assert link.log["torque"] and np.all(link.log["torque"][-1][1] == 0.0)


def test_workspace_volume_checks_the_fk_pendulum_tip_at_the_encoder_angle(tmp_path, fk, dyn):
    # At ARM_Q the arm itself is the extreme point in every direction (searched over 20k plane
    # normals), so the tip cannot be made the first point to cross a plane here; the per-point
    # crossing logic is covered in tests/unit/test_workspace_points.py. What this checks: the
    # loop's volume point set carries the FK tip at the ENCODER angle, cycle by cycle.
    cfg = _ws_config(tmp_path, WIDE_WORKSPACE_VOLUME)
    tips = {}
    for counts in (0, 500):  # 0 and ~11 deg (inside the 15 deg hanging gate)
        res = run("r3_flip_hold", make_link(fk), FakeSensor(counts_fn=lambda t, c=counts: c), cfg, tmp_path,
                  dyn=dyn, fk=fk, duration=0.6)
        rows = [json.loads(l) for l in res.trace_path.read_text().splitlines()]
        tip_rows = [r for r in rows if r.get("pendulum_tip_m") is not None]
        assert tip_rows and all(r.get("workspace_min_clearance_m") is not None for r in tip_rows)
        assert all(r.get("workspace_worst_point") for r in tip_rows)
        expected = _fk_tip(CONFIG, CAL.theta_sim(counts)).get("pendulum_tip")
        assert np.allclose(tip_rows[-1]["pendulum_tip_m"], expected, atol=1e-9)
        tips[counts] = np.asarray(tip_rows[-1]["pendulum_tip_m"])
    # 500 counts of rod rotation moves the tip by ~ L * 0.19 rad = 2.3 cm
    assert np.linalg.norm(tips[500] - tips[0]) == pytest.approx(0.12 * 2 * np.sin(np.pi * 500 / 16384), rel=1e-6)


def test_cli_dry_run_refuses_motion_with_the_shipped_empty_volume(forbid_connect, capsys, tmp_path):
    import ur5e_pendulum_osc as cli

    pj, cal = _write_bundle(tmp_path)
    rc = cli.main(["--stage", "r2_damp", "--calibration", str(cal), "--params-json", str(pj), "--dry-run",
                   "--expected-payload-kg", "0.5"])
    assert rc == 2
    assert "controller.safety.workspace_volume" in capsys.readouterr().err
    # receive-only and shadow stages are not refused
    assert cli.main(["--stage", "r1_shadow", "--calibration", str(cal), "--params-json", str(pj), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "guard profile: workspace" in out and "workspace volume: NOT CONFIGURED" in out


# ================================================================== encoder-latency predictor
PRED_BUNDLE = REPO / "config" / "real_pendulum_goal1_params_predictor.json"


def _pred_params(**predictor_updates):
    params = pot.load_params_bundle(PRED_BUNDLE)
    params["predictor"] = dict(params["predictor"], **predictor_updates)
    params["flip_hold_validated_robust"] = True
    return params


def _pred_cal(params):
    return PendulumCalibration(
        zero_counts=0, sign=1, hanging_angle_sim=params["hanging_angle_sim"],
        inverted_angle_sim=params["inverted_angle_sim"], asset="realrod", arm_q=list(ARM_Q), source="test",
        omega_measured_radps=float(params["constants"]["omega"]),
    )


def _run_real(stage, params, link, sensor, tmp_path, dyn, fk, duration=0.5, monitor=None):
    cal = _pred_cal(params)
    if monitor is None:
        monitor = PendulumSensorMonitor(PendulumSensorLimits(), armed=stage in MOTION_STAGES)
    return pot.run_pendulum_osc(
        link, sensor, stage=stage, config_path=CONFIG, calibration=cal,
        cascade_factory=pot.cascade_factory_from_params(params, cal),
        estimator=pot.estimator_from_params(params), duration_s=duration, output_dir=tmp_path / stage,
        motion_opt_in=stage in MOTION_STAGES, dynamics=dyn, fk_fn=fk, encoder_window_s=0.2,
        params_bundle=params, expected_payload_kg=0.5, sensor_monitor=monitor,
        enable_residual_observer=False,
    )


@pytest.mark.skipif(not PRED_BUNDLE.exists(), reason="predictor bundle absent")
def test_predictor_bundle_reaches_cascade_through_real_loader():
    params = pot.load_params_bundle(PRED_BUNDLE)
    assert params["predictor"]["enabled"] is True and params["predictor"]["latency_mode"] == "measured_age"
    factory = pot.cascade_factory_from_params(params, _pred_cal(params))
    for mode in ("flip_hold", "catch_only", "damp"):
        c = factory(mode)
        assert c.predictor_enabled and c.predictor_latency_mode == "measured_age"
        assert c.predictor_config.c_cart == params["predictor"]["c_cart"]


@pytest.mark.skipif(not PRED_BUNDLE.exists(), reason="predictor bundle absent")
def test_predicted_state_reaches_cascade_and_is_traced(tmp_path, fk, dyn):
    from controller_core.cartpole.flip_hold_supervisor import wrap_pi

    params = _pred_params()
    swing = lambda t: int(round(2000 * np.sin(2 * np.pi * 0.8 * t)))  # ~44 deg, up to ~4.4 rad/s
    res = _run_real("r1_shadow", params, make_link(fk), FakeSensor(counts_fn=swing), tmp_path, dyn, fk)
    assert res.ok, res.summary["termination_reason"]
    rows = [json.loads(l) for l in res.trace_path.read_text().splitlines()]
    law = [r for r in rows if r.get("theta_pred") is not None]
    assert len(law) > 50
    inv = params["inverted_angle_sim"]
    max_lat = params["predictor"]["max_latency_s"]
    moved = 0
    for r in law:
        assert r["predictor_latency_mode"] == "measured_age"
        # the latency is the clamped per-sample encoder age of THIS cycle
        assert r["predictor_latency_s"] == pytest.approx(
            min(max(r["encoder_age_ms"] * 1e-3, 0.0), max_lat), abs=1e-15)
        # the law ran on the PREDICTED state ...
        assert r["phi_up"] == pytest.approx(wrap_pi(r["theta_pred"] - inv), abs=1e-12)
        # ... while the measured views (guards) are on the raw encoder state
        assert r["phi_up_measured"] == pytest.approx(wrap_pi(r["theta"] - inv), abs=1e-12)
        moved += abs(r["theta_pred"] - r["theta"]) > 1e-6
    assert moved > len(law) // 2
    s = res.summary["predictor"]
    assert s["latency_mode"] == "measured_age" and s["latency_s"]["n"] == len(law)
    assert s["config"]["c_cart"] == params["predictor"]["c_cart"]


@pytest.mark.skipif(not PRED_BUNDLE.exists(), reason="predictor bundle absent")
def test_predictor_motion_stage_runs_and_disabled_bundle_trace_is_unchanged(tmp_path, fk, dyn):
    params = _pred_params()
    link = make_link(fk)
    # NeverTripMonitor: the scripted sensor's age trip (> 5 ms) is load-flaky on a shared host and is
    # covered elsewhere; this test is about the predictor wiring in a torque-sending stage.
    res = _run_real("r2_damp", params, link, FakeSensor(counts_fn=lambda t: 40), tmp_path, dyn, fk, duration=0.4,
                    monitor=NeverTripMonitor())
    assert res.ok, res.summary["termination_reason"]
    assert link.log["torque"]
    rows = [json.loads(l) for l in res.trace_path.read_text().splitlines()]
    damp_rows = [r for r in rows if r.get("phase") == "damp"]
    assert damp_rows and all("predictor_latency_s" in r for r in damp_rows)
    # predictor disabled -> no predictor fields anywhere, no summary key
    off = dict(params, predictor=dict(params["predictor"], enabled=False))
    res2 = _run_real("r1_shadow", off, make_link(fk), FakeSensor(), tmp_path / "off", dyn, fk, duration=0.3)
    assert res2.ok
    rows2 = [json.loads(l) for l in res2.trace_path.read_text().splitlines()]
    assert rows2 and not any(k in r for r in rows2 for k in ("theta_pred", "predictor_latency_s"))
    assert "predictor" not in res2.summary


@pytest.mark.skipif(not PRED_BUNDLE.exists(), reason="predictor bundle absent")
@pytest.mark.parametrize("bad", [{"c_cart": float("nan")}, {"i_pivot": None}, {"mgr": float("inf")},
                                 {"max_latency_s": None}, {"latency_mode": "guess"}])
def test_predictor_enabled_with_bad_constants_refuses_before_connect(tmp_path, fk, dyn, bad):
    params = _pred_params(**bad)
    cal = _pred_cal(params)
    with pytest.raises(ValueError):
        pot.cascade_factory_from_params(params, cal)
    # Even a cascade_factory that ignores the bundle cannot start with it.
    link = make_link(fk)
    with pytest.raises(ValueError):
        run("r1_shadow", link, FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk, opt_in=False,
            cal=cal, params_bundle=params)
    assert link.log["connect"] == [] and link.log["torque"] == []


@pytest.mark.skipif(not PRED_BUNDLE.exists(), reason="predictor bundle absent")
def test_predictor_enabled_but_cascade_without_it_refuses(tmp_path, fk, dyn):
    params = _pred_params()
    link = make_link(fk)
    with pytest.raises(ValueError, match="predictor"):
        run("r1_shadow", link, FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk, opt_in=False,
            cal=_pred_cal(params), params_bundle=params)  # FakeCascade has no predictor
    assert link.log["connect"] == []


@pytest.mark.skipif(not PRED_BUNDLE.exists(), reason="predictor bundle absent")
def test_cli_dry_run_refuses_bad_predictor_bundle(forbid_connect, capsys, tmp_path):
    import ur5e_pendulum_osc as cli

    params = _pred_params(c_cart=float("nan"))
    pj = tmp_path / "bad_pred.json"
    pj.write_text(json.dumps(params))
    cal = tmp_path / "cal.json"
    _pred_cal(params).to_json(cal)
    rc = cli.main(["--stage", "r1_shadow", "--calibration", str(cal), "--params-json", str(pj), "--dry-run"])
    assert rc == 2 and "c_cart" in capsys.readouterr().err
    good = tmp_path / "good_pred.json"
    good.write_text(json.dumps(_pred_params()))
    assert cli.main(["--stage", "r1_shadow", "--calibration", str(cal), "--params-json", str(good),
                     "--dry-run"]) == 0
