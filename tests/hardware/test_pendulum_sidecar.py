"""Pendulum-encoder sidecar: the pendulum is part of the robot state for every real program.

FAKES ONLY: every encoder is an injected fake serial factory, every robot is a fake RTDE object. Nothing here
opens a serial port, a socket, or an RTDE connection (``discover_port`` is patched to fail where discovery would
otherwise run). ``tests/conftest.py`` additionally forces ``UR5E_PENDULUM_ENCODER=off`` for every test.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from controller_core.cartpole.real_contracts import RAD_PER_COUNT  # noqa: E402
from hardware import pendulum_sidecar as ps  # noqa: E402
from hardware.amt22_stream import make_raw  # noqa: E402
from hardware.direct_torque_link import UR5eDirectTorqueLink  # noqa: E402
from hardware.direct_torque_transport import run_x_transport_direct_torque  # noqa: E402
from hardware.link import RTDELinkError, UR5eLink, UR5eState  # noqa: E402
from hardware.pendulum_sidecar import (  # noqa: E402
    PendulumEncoderUnavailableError,
    PendulumSidecar,
    add_pendulum_trace_fields,
    attach_pendulum_summary,
    set_sidecar,
)
from hardware.position_transport import run_x_transport_position  # noqa: E402
from hardware.velocity_transport import run_x_transport_velocity  # noqa: E402

from _guard_profile_configs import legacy_tube_copy  # noqa: E402
import test_position_transport as tpos  # noqa: E402
import test_velocity_transport as tvel  # noqa: E402

DT_CONFIG = legacy_tube_copy(REPO_ROOT / "config" / "ur5e_mujoco_torque_osc_tuned.yaml")
RATE_PER_S = 5000.0  # fake rod angular rate in encoder counts per second


# ---------------------------------------------------------------------------------------------- fake encoder
class FakeEncoderPort:
    """A fake AMT22/ESP32 serial port: ~1 kHz lines, angle ramps at RATE_PER_S counts/s. ``die_after`` raises
    OSError (unplugged) after that many lines; ``silent`` never produces anything."""

    def __init__(self, die_after=None, silent=False, start_counts=8000):
        self.die_after = die_after
        self.silent = silent
        self.start = start_counts
        self.n = 0
        self.t0 = time.monotonic()
        self.closed = False
        self.writes: list = []

    def readline(self):
        if self.silent:
            time.sleep(0.02)
            return b""
        if self.die_after is not None and self.n >= self.die_after:
            raise OSError("device unplugged")
        due = self.t0 + (self.n + 1) * 0.001
        wait = due - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        pos14 = (self.start + int(RATE_PER_S * (due - self.t0))) % 16384
        raw = make_raw(pos14)
        seq = self.n
        self.n += 1
        return f"{seq * 1000},{seq},{raw:X},1,{raw & 0x3FFF}\n".encode()

    def write(self, data):  # the reader must never call this
        self.writes.append(data)

    def close(self):
        self.closed = True


class PortFactory:
    def __init__(self, **kw):
        self.kw = kw
        self.calls = 0
        self.ports: list[FakeEncoderPort] = []

    def __call__(self, port, baud):
        self.calls += 1
        p = FakeEncoderPort(**self.kw)
        self.ports.append(p)
        return p


def _install(mode="auto", port="FAKE", timeout=1.0, **kw) -> tuple[PendulumSidecar, PortFactory]:
    fac = PortFactory(**kw)
    sc = PendulumSidecar(mode=mode, port=port, serial_factory=fac, first_sample_timeout_s=timeout)
    set_sidecar(sc)
    return sc, fac


@pytest.fixture
def no_discovery(monkeypatch):
    """Discovery must never run for real (it would enumerate - and then open - a real serial port)."""
    import hardware.pendulum_encoder as pe

    def boom(*a, **k):
        raise RuntimeError("no encoder port (test)")

    monkeypatch.setattr(pe, "discover_port", boom)
    return boom


# ---------------------------------------------------------------------------------------------- fake robot
class FakeReceive:
    def __init__(self, qd=0.0, raise_after=None, exc=RuntimeError):
        self.qd = qd
        self.n = 0
        self.raise_after = raise_after
        self.exc = exc
        self.ts = 0.0

    def getActualQ(self):
        self.n += 1
        if self.raise_after is not None and self.n > self.raise_after:
            raise self.exc("boom")
        return [0.0, -0.835, -1.2, -0.985, 0.0, 0.0]

    def getActualQd(self):
        return [self.qd] * 6

    def getActualTCPPose(self):
        return [0.35, -0.2, 0.3, 0.0, 3.14, 0.0]

    def getTimestamp(self):
        self.ts += 0.002
        return self.ts

    def getSafetyStatusBits(self):
        return 1

    def disconnect(self):
        pass


class FakeDTControl:
    def directTorque(self, tau, friction_comp):
        return True

    def getJacobian(self):
        return list(np.eye(6).reshape(-1))

    def getMassMatrix(self):
        return list(np.eye(6).reshape(-1))

    def stopJ(self, decel):
        return True

    def stopScript(self):
        pass

    def disconnect(self):
        pass


class Counting:
    def __init__(self, obj):
        self.obj = obj
        self.calls = 0

    def __call__(self, ip, freq):
        self.calls += 1
        return self.obj


def dt_link(qd=0.0):
    recv, ctl = Counting(FakeReceive(qd)), Counting(FakeDTControl())
    link = UR5eDirectTorqueLink("127.0.0.1", 500.0, receive_factory=recv, control_factory=ctl)
    return link, recv, ctl


def run_dt(link, out, duration=0.3):
    return run_x_transport_direct_torque(
        link, config_path=DT_CONFIG, target_x_delta_m=0.0, move_duration_s=0.1, duration_s=duration,
        output_dir=out, motion_opt_in=True, record_latency=False, dynamics_source="local",
    )


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


# ================================================================================ sidecar unit behavior
def test_auto_without_encoder_never_raises_and_says_why(no_discovery, capsys):
    sc = PendulumSidecar(mode="auto")  # no port, no factory -> discovery (patched to fail)
    sc.start()
    st = sc.status()
    assert st["available"] is False and "no encoder port" in st["reason"]
    assert sc.latest_reading() is None
    assert "pendulum encoder: not available (" in capsys.readouterr().out
    sc.stop()
    sc.stop()  # idempotent


def test_auto_silent_port_reports_no_valid_sample(capsys):
    sc, fac = _install(mode="auto", timeout=0.1, silent=True)
    sc.start()
    st = sc.status()
    assert st["available"] is False and "no valid sample" in st["reason"]
    assert fac.ports[0].closed  # a useless reader is not left running
    sc.stop()


def test_off_never_constructs_reader_or_touches_serial(monkeypatch):
    class Boom:
        def __init__(self, *a, **k):
            raise AssertionError("reader constructed in off mode")

    monkeypatch.setattr(ps, "_TappedReader", Boom)
    fac = PortFactory()
    sc = PendulumSidecar(mode="off", port="FAKE", serial_factory=fac)
    sc.start()
    assert fac.calls == 0
    st = sc.status()
    assert st["available"] is False and "off" in st["reason"]
    sc.stop()


def test_require_without_encoder_raises(no_discovery):
    sc = PendulumSidecar(mode="require")
    with pytest.raises(PendulumEncoderUnavailableError, match="refusing before any robot connection"):
        sc.start()


def test_invalid_mode_is_loud():
    with pytest.raises(ValueError):
        PendulumSidecar(mode="sometimes")


def test_env_selects_mode_and_port(monkeypatch):
    monkeypatch.setenv(ps.ENV_MODE, "require")
    monkeypatch.setenv(ps.ENV_PORT, "/dev/ttyFAKE")
    sc = PendulumSidecar()
    assert sc.mode == "require" and sc.port == "/dev/ttyFAKE"


def test_fake_encoder_readings_status_and_file(tmp_path):
    sc, fac = _install()
    sc.start()
    assert sc.status()["available"] is True
    time.sleep(0.3)
    r = sc.latest_reading()
    assert r is not None and r.age_ms >= 0.0
    sc.stop()
    st = sc.write(tmp_path)
    assert fac.calls == 1  # port opened exactly once
    assert st["n_samples"] > 100 and st["n_ok"] == st["n_samples"]
    assert st["n_bad_checksum"] == st["n_lost"] == st["n_malformed"] == st["n_resets"] == 0
    assert 700 < st["sample_rate_hz"] < 1300
    assert st["phi_rel_deg_min"] == 0.0 and st["phi_rel_deg_max"] > 0.0
    rows = read_jsonl(tmp_path / ps.JSONL_NAME)
    assert len(rows) == st["n_samples"] and st["file"] == ps.JSONL_NAME
    assert set(rows[0]) == {"t_host_ns", "t_us", "seq", "counts_unwrapped", "ok"}
    assert fac.ports[0].writes == [] and fac.ports[0].closed  # read-only; closed by stop


def test_log_is_bounded_and_counts_drops():
    fac = PortFactory()
    sc = PendulumSidecar(mode="auto", port="F", serial_factory=fac, log_cap=50)
    set_sidecar(sc)
    sc.start()
    time.sleep(0.3)
    sc.stop()
    st = sc.status()
    assert st["n_samples"] == 50 and st["n_log_dropped"] > 0


def test_refcounted_shared_instance_opens_port_once():
    sc, fac = _install()
    sc.start()
    sc.start()
    assert fac.calls == 1
    sc.stop()
    assert sc.active is True  # one holder left
    sc.stop()
    assert sc.active is False and fac.ports[0].closed


def test_per_cycle_cost_is_small():
    """latest_reading + the trace-field helper are a handful of attribute reads: no lock, no I/O."""
    sc, _ = _install()
    sc.start()
    time.sleep(0.1)
    n = 20000
    t0 = time.perf_counter()
    for _ in range(n):
        r = sc.latest_reading()
    per_reading_us = (time.perf_counter() - t0) / n * 1e6
    state = UR5eState(q=np.zeros(6), qd=np.zeros(6), tcp_pose=np.zeros(6), host_stamp_ns=0,
                      robot_timestamp_s=None, safety_status=None, pendulum=r)
    t0 = time.perf_counter()
    for _ in range(n):
        add_pendulum_trace_fields({}, state)
    per_row_us = (time.perf_counter() - t0) / n * 1e6
    sc.stop()
    assert per_reading_us < 25.0, per_reading_us
    assert per_row_us < 25.0, per_row_us  # a 500 Hz cycle is 2000 us


# ================================================================================ link layer
def test_require_refuses_before_any_rtde_object_connects(no_discovery):
    set_sidecar(PendulumSidecar(mode="require"))
    for link, recv, ctl in (dt_link(),):
        with pytest.raises(RTDELinkError, match="pendulum encoder"):
            link.connect()
        assert recv.calls == 0 and ctl.calls == 0
    recv, ctl = Counting(FakeReceive()), Counting(object())
    ulink = UR5eLink("127.0.0.1", 125.0, receive_factory=recv, control_factory=ctl)
    with pytest.raises(RTDELinkError, match="pendulum encoder"):
        ulink.connect(with_control=True)
    assert recv.calls == 0 and ctl.calls == 0


def test_link_attaches_pendulum_to_state_and_releases_on_disconnect():
    sc, fac = _install()
    link, _, _ = dt_link()
    link.connect()
    time.sleep(0.1)
    st = link.read_state()
    assert st.pendulum is not None and st.pendulum.counts_unwrapped > 0
    d = link.build_robot_state(st, time_s=0.0, target_x=0.35, target_x_vel=0.0)
    assert "pendulum_encoder" in d and d["pendulum_encoder"]["enc_seq"] == st.pendulum.seq
    link.safe_stop("test")
    assert sc.active is False and fac.ports[0].closed
    link.disconnect()  # double release is harmless


def test_state_without_encoder_is_unchanged():
    link, _, _ = dt_link()
    link.connect()
    st = link.read_state()
    assert st.pendulum is None
    d = link.build_robot_state(st, time_s=0.0, target_x=0.35, target_x_vel=0.0)
    assert "pendulum_encoder" not in d
    link.disconnect()


# ================================================================================ direct_torque loop
def test_direct_torque_auto_without_encoder_summary_says_not_available(tmp_path, capsys):
    set_sidecar(PendulumSidecar(mode="off"))
    link, _, _ = dt_link()
    res = run_dt(link, tmp_path)
    assert res.summary["termination_reason"] == "duration_complete"
    blk = res.summary["pendulum_encoder"]
    assert blk["available"] is False and blk["reason"]
    assert "pendulum encoder: not available (" in capsys.readouterr().out
    rows = read_jsonl(tmp_path / "trace.jsonl")
    assert rows and not any("enc_phi_rel_rad" in r for r in rows)
    assert not (tmp_path / ps.JSONL_NAME).exists()
    assert json.loads((tmp_path / "summary.json").read_text())["pendulum_encoder"]["available"] is False


def test_direct_torque_with_fake_encoder_logs_trace_and_jsonl(tmp_path, capsys):
    sc, fac = _install()
    link, _, _ = dt_link()
    res = run_dt(link, tmp_path, duration=0.4)
    assert res.summary["termination_reason"] == "duration_complete"
    blk = res.summary["pendulum_encoder"]
    assert blk["available"] is True and blk["n_samples"] > 150 and blk["n_ok"] == blk["n_samples"]
    assert fac.calls == 1 and fac.ports[0].closed and sc.active is False
    rows = read_jsonl(tmp_path / "trace.jsonl")
    enc = [r for r in rows if "enc_phi_rel_rad" in r]
    assert len(enc) > 0.8 * len(rows)
    for key in ("enc_counts_unwrapped", "enc_seq", "enc_age_ms", "enc_phi_rel_rad"):
        assert key in enc[-1]
    # encoder.jsonl holds EVERY sample; the trace's phi_rel is the same counts relative to the first sample
    log = read_jsonl(tmp_path / ps.JSONL_NAME)
    assert len(log) == blk["n_samples"]
    first = log[0]["counts_unwrapped"]
    by_seq = {r["seq"]: r["counts_unwrapped"] for r in log}
    for r in enc:
        assert r["enc_counts_unwrapped"] == by_seq[r["enc_seq"]]
        assert r["enc_phi_rel_rad"] == pytest.approx((r["enc_counts_unwrapped"] - first) * RAD_PER_COUNT)
    phis = [r["enc_phi_rel_rad"] for r in enc]
    assert all(b >= a - 1e-12 for a, b in zip(phis, phis[1:]))  # the fake ramps up
    t_last = enc[-1]["time_s"]
    assert phis[-1] == pytest.approx(RATE_PER_S * RAD_PER_COUNT * t_last, rel=0.5, abs=0.15)
    assert blk["max_age_ms"] >= 0.0
    out = capsys.readouterr().out
    assert "pendulum encoder: logging on FAKE" in out and "phi_rel range" in out


def test_direct_torque_reader_dying_midrun_completes_and_is_counted(tmp_path):
    sc, fac = _install(die_after=120)
    link, _, _ = dt_link()
    res = run_dt(link, tmp_path, duration=0.5)
    assert res.summary["termination_reason"] == "duration_complete"  # the arm run is unaffected
    blk = res.summary["pendulum_encoder"]
    assert blk["available"] is True and blk["n_samples"] == pytest.approx(120, abs=2)
    assert blk["reader_alive"] is False and "unplugged" in (blk["reader_error"] or "")
    rows = read_jsonl(tmp_path / "trace.jsonl")
    assert len(rows) > 100 and "enc_phi_rel_rad" in rows[-1]  # last known sample keeps being logged (age grows)
    assert rows[-1]["enc_age_ms"] > 50.0


def test_direct_torque_stops_reader_on_guard_trip(tmp_path):
    sc, fac = _install()
    link, _, _ = dt_link(qd=5.0)  # |qd| above every joint-velocity guard
    res = run_dt(link, tmp_path)
    assert res.summary["termination_reason"] != "duration_complete"
    assert sc.active is False and fac.ports[0].closed
    assert res.summary["pendulum_encoder"]["available"] is True


class _RaisingLink(UR5eDirectTorqueLink):
    """A link whose read_state raises a NON-RTDE exception mid-run (the loop only converts RTDEStateError)."""

    def __init__(self, exc, after, **kw):
        super().__init__("127.0.0.1", 500.0, **kw)
        self._exc, self._after, self._n = exc, after, 0

    def read_state(self):
        self._n += 1
        if self._n > self._after:
            raise self._exc("boom")
        return super().read_state()


@pytest.mark.parametrize("exc", [ValueError, KeyboardInterrupt])
def test_direct_torque_stops_reader_on_exception_and_keyboardinterrupt(tmp_path, exc):
    sc, fac = _install()
    link = _RaisingLink(exc, 40, receive_factory=lambda ip, f: FakeReceive(), control_factory=lambda ip, f: FakeDTControl())
    with pytest.raises(exc):
        run_dt(link, tmp_path)
    assert sc.active is False and fac.ports[0].closed


# ================================================================================ position / velocity loops
def test_position_loop_without_and_with_encoder(tmp_path):
    set_sidecar(PendulumSidecar(mode="off"))
    link, _ = tpos._link()
    res = run_x_transport_position(link, config_path=tpos.CONFIG, target_x_delta_m=0.01, move_duration_s=0.04,
                                   duration_s=0.08, output_dir=tmp_path / "a", motion_opt_in=True, rate_hz=50.0,
                                   shadow_osc=False)
    assert res.summary["pendulum_encoder"]["available"] is False
    assert not (tmp_path / "a" / ps.JSONL_NAME).exists()

    sc, fac = _install()
    link, _ = tpos._link()
    res = run_x_transport_position(link, config_path=tpos.CONFIG, target_x_delta_m=0.01, move_duration_s=0.2,
                                   duration_s=0.4, output_dir=tmp_path / "b", motion_opt_in=True, rate_hz=50.0,
                                   shadow_osc=False)
    blk = res.summary["pendulum_encoder"]
    assert blk["available"] is True and blk["n_samples"] > 100
    rows = read_jsonl(tmp_path / "b" / "trace.jsonl")
    assert all("enc_phi_rel_rad" in r for r in rows[2:])
    assert len(read_jsonl(tmp_path / "b" / ps.JSONL_NAME)) == blk["n_samples"]
    assert sc.active is False and fac.ports[0].closed


def test_velocity_loop_without_and_with_encoder(tmp_path):
    set_sidecar(PendulumSidecar(mode="off"))
    link, _ = tvel._link()
    res = run_x_transport_velocity(link, config_path=tvel.CONFIG, target_x_delta_m=0.01, move_duration_s=0.04,
                                   duration_s=0.08, output_dir=tmp_path / "a", motion_opt_in=True, rate_hz=50.0)
    assert res.summary["pendulum_encoder"]["available"] is False

    sc, fac = _install()
    link, _ = tvel._link()
    res = run_x_transport_velocity(link, config_path=tvel.CONFIG, target_x_delta_m=0.01, move_duration_s=0.2,
                                   duration_s=0.4, output_dir=tmp_path / "b", motion_opt_in=True, rate_hz=50.0)
    blk = res.summary["pendulum_encoder"]
    assert blk["available"] is True and blk["n_samples"] > 100
    rows = read_jsonl(tmp_path / "b" / "trace.jsonl")
    assert all("enc_phi_rel_rad" in r for r in rows[2:])
    assert (tmp_path / "b" / ps.JSONL_NAME).exists()
    assert sc.active is False and fac.ports[0].closed


# ================================================================================ shared summary helper
def test_attach_summary_never_raises_and_states_reason(tmp_path, monkeypatch, capsys):
    set_sidecar(PendulumSidecar(mode="off"))
    s: dict = {}
    attach_pendulum_summary(s, tmp_path)
    assert s["pendulum_encoder"]["available"] is False

    class Broken:
        def write(self, d):
            raise RuntimeError("x")

    monkeypatch.setattr(ps, "get_sidecar", lambda: Broken())
    s2: dict = {}
    attach_pendulum_summary(s2, tmp_path)
    assert s2["pendulum_encoder"]["available"] is False and "sidecar error" in s2["pendulum_encoder"]["reason"]


def test_never_started_sidecar_says_so(tmp_path):
    s: dict = {}
    attach_pendulum_summary(s, tmp_path)
    assert s["pendulum_encoder"]["available"] is False
    assert "not started" in s["pendulum_encoder"]["reason"] or "disabled" in s["pendulum_encoder"]["reason"]


# ================================================================================ pendulum_osc shares the reader
def test_osc_sensor_view_shares_the_one_reader():
    from hardware.pendulum_encoder import PendulumEncoderReader

    sc = ps.configure_sidecar(mode="require", port="FAKE", serial_factory=(fac := PortFactory()))
    link, _, _ = dt_link()
    link.connect()  # starts the reader (port opened once)
    sensor = sc.sensor()
    sensor.start()  # what run_pendulum_osc does: must NOT open a second port
    assert fac.calls == 1
    time.sleep(0.1)
    assert isinstance(sc.reader, PendulumEncoderReader)
    assert sensor.latest() is sc.reader.latest() and sensor.latest() is not None
    assert sensor.drain()  # the reader's own ring: osc keeps consuming it exactly as before
    assert sensor.stats()["n_ok"] == sc.reader.n_ok
    assert sc.drain()  # ... while the sidecar's full-rate log is independent of that drain
    sensor.close()
    assert sc.active is True  # the link still holds its reference
    link.safe_stop("x")
    assert sc.active is False and fac.ports[0].closed and fac.calls == 1


def test_osc_tool_uses_shared_sidecar():
    src = (REPO_ROOT / "tools" / "ur5e_pendulum_osc.py").read_text()
    assert "configure_sidecar(mode=\"require\"" in src and "PendulumEncoderReader(" not in src


def test_port_lock_is_exclusive_and_names_the_holder(tmp_path):
    from hardware import pendulum_sidecar as ps

    path = str(tmp_path / "enc.lock")
    held = ps._acquire_port_lock(path)
    try:
        with pytest.raises(RuntimeError, match=r"in use by another program \(pid \d+\)"):
            ps._acquire_port_lock(path)
    finally:
        ps._release_port_lock(held)
    again = ps._acquire_port_lock(path)  # released -> free again
    ps._release_port_lock(again)


def test_auto_reports_port_in_use_without_opening_serial(tmp_path, monkeypatch):
    from hardware import pendulum_sidecar as ps

    monkeypatch.setattr(ps, "ENCODER_LOCK_PATH", str(tmp_path / "enc.lock"))
    opened = []
    monkeypatch.setattr(ps._TappedReader, "start", lambda self: opened.append(1))
    held = ps._acquire_port_lock()
    try:
        sc = ps.PendulumSidecar(mode="auto")
        sc.start()
        st = sc.status()
        assert st["available"] is False and "in use by another program" in st["reason"]
        assert opened == []  # the port was never opened
        sc2 = ps.PendulumSidecar(mode="require")
        with pytest.raises(ps.PendulumEncoderUnavailableError, match="in use"):
            sc2.start()
        assert opened == []
    finally:
        ps._release_port_lock(held)
