"""workspace_teach_in live path with FAKE RTDE modules: it must run with only the receive interface.

A poisoned ``rtde_control`` module raises on any attribute access, so an import-and-construct of the
control interface anywhere in the tool's live path fails these tests. No robot, no network.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import workspace_teach_in as wti  # noqa: E402
from controller_core.workspace_volume import workspace_volume_from_section  # noqa: E402


class _PoisonedControlModule(types.ModuleType):
    touched: list = []

    def __getattr__(self, name):
        _PoisonedControlModule.touched.append(name)
        raise AssertionError(f"workspace_teach_in touched the control interface ({name})")


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def clock(self):
        return self.t

    def sleep(self, dt):
        self.t += dt


from controller_core.workspace_points import WorkspacePointModel  # noqa: E402

FK = WorkspacePointModel()
#: Goal 1 start pose (pendulum.arm_q of the default config).
Q0 = np.array([-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206])


def _q(dpan=0.0, dlift=0.0):
    q = Q0.copy()
    q[0] += dpan
    q[1] += dlift
    return q


#: Six teach poses (shoulder_pan / shoulder_lift moves of Q0) and the FK flange plane each gives:
#: pan puts the flange on +-x / +-y at radius 0.6086 m; lift -/+0.3 rad gives z 0.1025 / 0.4533 m.
TEACH = {
    "x_max": ("+x", _q(dpan=2.590814)),
    "x_min": ("-x", _q(dpan=-0.550779)),
    "y_max": ("+y", _q(dpan=-2.121575)),
    "y_min": ("-y", _q(dpan=1.020018)),
    "floor": ("-z", _q(dlift=-0.3)),
    "ceiling": ("+z", _q(dlift=0.3)),
}


def install_fakes(monkeypatch, q_fn, clock, *, fail_reads=False, tcp_offset=(0.0, 0.0, 0.0), tcp_error=(0.0, 0.0, 0.0)):
    """Fake receive interface. ``q_fn(t)`` gives the joints; the TCP is FK(q) + R @ ``tcp_offset``
    (+ ``tcp_error``, to model a robot that disagrees with FK)."""
    _PoisonedControlModule.touched = []
    monkeypatch.setitem(sys.modules, "rtde_control", _PoisonedControlModule("rtde_control"))
    made = []

    class FakeReceive:
        def __init__(self, ip, freq):
            made.append((ip, freq))
            self.disconnected = False

        def getActualQ(self):
            if fail_reads:
                raise RuntimeError("stream dead")
            return list(q_fn(clock.t))

        def getActualQd(self):
            return [0.0] * 6

        def getActualTCPPose(self):
            p, r = FK.flange(np.asarray(q_fn(clock.t), dtype=float))
            xyz = p + r @ np.asarray(tcp_offset, dtype=float) + np.asarray(tcp_error, dtype=float)
            return [*xyz.tolist(), 0.0, 0.0, 0.0]

        def getTimestamp(self):
            return clock.t

        def getSafetyStatusBits(self):
            return 1

        def disconnect(self):
            self.disconnected = True

    mod = types.ModuleType("rtde_receive")
    mod.RTDEReceiveInterface = FakeReceive
    monkeypatch.setitem(sys.modules, "rtde_receive", mod)
    return made


def scripted(lines):
    it = iter(lines)
    return lambda _p: next(it)


def _teach_box_session(monkeypatch, fc, argv_tail, **fake_kw):
    """Live session teaching TEACH's six planes; the fake arm moves to each pose before its command."""
    order = list(TEACH)
    cur = {"q": Q0}
    made = install_fakes(monkeypatch, lambda t: cur["q"], fc, **fake_kw)
    lines = [f"{name} {TEACH[name][0]}" for name in order] + ["done"]
    it = iter(range(len(lines)))

    def input_fn(_prompt):
        i = next(it)
        if i < len(order):
            cur["q"] = TEACH[order[i]][1]
        return lines[i]

    msgs: list = []
    rc = wti.main(argv_tail, input_fn=input_fn, print_fn=msgs.append, sleep=fc.sleep, clock=fc.clock)
    return rc, msgs, made


def test_live_session_runs_with_control_module_poisoned(monkeypatch, tmp_path):
    out = tmp_path / "vol.yaml"
    rc, msgs, made = _teach_box_session(
        monkeypatch, FakeClock(),
        ["--robot-ip", "10.0.0.9", "--out", str(out), "--tcp-offset-in-flange-m", "0", "0", "0", "--margin-m", "0.0",
         "--start-tcp", *(str(v) for v in FK.flange(Q0)[0])],
    )
    assert rc == 0, msgs
    assert made == [("10.0.0.9", 125.0)]
    assert _PoisonedControlModule.touched == []
    assert any("RECEIVE-ONLY" in m for m in msgs)
    assert any("FLANGE" in m for m in msgs)  # operator guidance: the flange is the probe
    vol = workspace_volume_from_section(yaml.safe_load(out.read_text())["controller"]["safety"]["workspace_volume"])
    by = {pl.name: pl for pl in vol.planes}
    assert by["x_max"].offset_m == pytest.approx(0.6086, abs=1e-4) and by["x_max"].normal == pytest.approx((1, 0, 0))
    assert by["floor"].offset_m == pytest.approx(-0.1025, abs=1e-4)
    assert by["ceiling"].offset_m == pytest.approx(0.4533, abs=1e-4)


def test_live_session_teaches_fk_flange_not_tcp_minus_offset(monkeypatch, tmp_path):
    # The robot's TCP is FK flange + R @ (config offset) + 3 mm: inside the 5 mm TCP-vs-FK tolerance.
    # Taught points are the FK flange exactly; the TCP and the configured offset play no part in them.
    cfg_offset = (-0.001, 0.0013, 0.0312)
    out = tmp_path / "vol.yaml"
    rc, msgs, made = _teach_box_session(
        monkeypatch, FakeClock(), ["--out", str(out), "--margin-m", "0.0", "--start-tcp", *(str(v) for v in FK.flange(Q0)[0])],
        tcp_offset=cfg_offset, tcp_error=(0.0, 0.003, 0.0),
    )
    assert rc == 0, msgs
    assert made[0][0] == wti.robot_ip_from_config(wti.DEFAULT_CONFIG)
    assert any("TCP vs FK at connect" in m and "3.00 mm" in m for m in msgs)
    vol = workspace_volume_from_section(yaml.safe_load(out.read_text())["controller"]["safety"]["workspace_volume"])
    by = {pl.name: pl for pl in vol.planes}
    for name, (_kw, q) in TEACH.items():
        assert by[name].offset_m == pytest.approx(float(np.dot(by[name].normal, FK.flange(q)[0])), abs=2e-6)
    assert _PoisonedControlModule.touched == []


def test_live_session_refuses_when_tcp_disagrees_with_fk(monkeypatch, tmp_path):
    out = tmp_path / "vol.yaml"
    rc, msgs, _ = _teach_box_session(
        monkeypatch, FakeClock(), ["--robot-ip", "10.0.0.9", "--out", str(out), "--tcp-offset-in-flange-m", "0", "0", "0"],
        tcp_error=(0.0, 0.0, 0.010),
    )
    assert rc == 2 and not out.exists()
    assert any("disagrees with FK" in m for m in msgs)


def test_live_session_read_failure_records_nothing(monkeypatch, tmp_path):
    fc = FakeClock()
    install_fakes(monkeypatch, lambda t: Q0, fc, fail_reads=True)
    out = tmp_path / "vol.yaml"
    msgs = []
    rc = wti.main(["--robot-ip", "10.0.0.9", "--out", str(out), "--tcp-offset-in-flange-m", "0", "0", "0"],
                  input_fn=scripted(["wall +y", "done"]), print_fn=msgs.append, sleep=fc.sleep, clock=fc.clock)
    assert rc == 2 and not out.exists()  # refused at connect: the TCP-vs-FK check needs a state read
    assert any("nothing recorded" in m for m in msgs)


def test_live_quit_writes_nothing_and_disconnects(monkeypatch, tmp_path):
    fc = FakeClock()
    install_fakes(monkeypatch, lambda t: Q0, fc)
    out = tmp_path / "vol.yaml"
    rc = wti.main(["--robot-ip", "10.0.0.9", "--out", str(out), "--tcp-offset-in-flange-m", "0", "0", "0"],
                  input_fn=scripted(["quit"]), print_fn=lambda *_: None, sleep=fc.sleep, clock=fc.clock)
    assert rc == 2 and not out.exists()


def test_replay_mode_never_imports_rtde(monkeypatch, tmp_path):
    for name in ("rtde_control", "rtde_receive"):
        monkeypatch.setitem(sys.modules, name, None)  # import raises ImportError
    f = tmp_path / "t.jsonl"
    rows = [("x_max", "+x", [0.6, 0, 0.3]), ("x_min", "-x", [-0.6, 0, 0.3]), ("y_max", "+y", [0, 0.6, 0.3]),
            ("y_min", "-y", [0, -0.6, 0.3]), ("floor", "-z", [0, 0, 0.0]), ("ceiling", "+z", [0, 0, 0.6])]
    f.write_text("".join(f'{{"name": "{n}", "normal": "{k}", "tcp_pose": {p}}}\n' for n, k, p in rows))
    rc = wti.main(["--from-jsonl", str(f), "--out", str(tmp_path / "v.yaml"), "--start-tcp", "0", "0", "0.2",
                   "--tcp-offset-in-flange-m", "0", "0", "0"], print_fn=lambda *_: None)
    assert rc == 0


def test_link_connect_is_called_without_control(monkeypatch):
    """Guard the guard: if the tool ever asked for control, the poisoned module would fire."""
    from hardware.link import UR5eLink

    fc = FakeClock()
    install_fakes(monkeypatch, lambda t: Q0, fc)
    link = UR5eLink("10.0.0.9", 125.0, receive_factory=wti._receive_only_factory)
    link.connect(with_control=False)
    assert not link.has_control
    assert len(link.read_state().tcp_pose) == 6
    link.disconnect()
    assert _PoisonedControlModule.touched == []
