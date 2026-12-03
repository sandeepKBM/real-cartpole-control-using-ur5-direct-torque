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


def install_fakes(monkeypatch, pose_fn, clock, *, fail_reads=False):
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
            return [0.0] * 6

        def getActualQd(self):
            return [0.0] * 6

        def getActualTCPPose(self):
            return list(pose_fn(clock.t))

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


def test_live_session_runs_with_control_module_poisoned(monkeypatch, tmp_path):
    fc = FakeClock()
    pose = {"wall": [0.1, 0.40, 0.3, 0, 0, 0]}
    made = install_fakes(monkeypatch, lambda t: pose["wall"], fc)
    out = tmp_path / "vol.yaml"
    msgs = []
    lines = ["wall +y", "floor -z", "done"]

    # move the fake arm to the floor pose after the first recording
    state = {"n": 0}
    base_input = scripted(lines)

    def input_fn(prompt):
        line = base_input(prompt)
        if state["n"] == 1:
            pose["wall"] = [0.1, 0.1, 0.05, 0, 0, 0]
        state["n"] += 1
        return line

    rc = wti.main(
        ["--robot-ip", "10.0.0.9", "--out", str(out), "--start-tcp", "0.0", "0.1", "0.3",
         "--tcp-offset-in-flange-m", "0", "0", "0"],
        input_fn=input_fn, print_fn=msgs.append, sleep=fc.sleep, clock=fc.clock,
    )
    assert rc == 0, msgs
    assert made == [("10.0.0.9", 125.0)]
    assert _PoisonedControlModule.touched == []
    assert any("RECEIVE-ONLY" in m for m in msgs)
    vol = workspace_volume_from_section(yaml.safe_load(out.read_text())["controller"]["safety"]["workspace_volume"])
    by = {p.name: p for p in vol.planes}
    assert by["wall"].offset_m == pytest.approx(0.40) and by["wall"].normal == pytest.approx((0, 1, 0))
    assert by["floor"].offset_m == pytest.approx(-0.05)


def test_live_session_uses_goal1_config_ip_and_offset_correction(monkeypatch, tmp_path):
    fc = FakeClock()
    # rotvec (pi,0,0): flange z = tcp z + 0.0312 for the config's offset (-0.001, 0.0013, 0.0312) -> z + 0.0312, x -0.001 (R=diag(1,-1,-1))
    made = install_fakes(monkeypatch, lambda t: [0.2, 0.0, 0.10, np.pi, 0.0, 0.0], fc)
    out = tmp_path / "vol.yaml"
    msgs = []
    rc = wti.main(["--out", str(out), "--start-tcp", "0.2", "0.0", "0.5"],
                  input_fn=scripted(["floor -z", "done"]), print_fn=msgs.append, sleep=fc.sleep, clock=fc.clock)
    assert rc == 0, msgs
    assert made[0][0] == wti.robot_ip_from_config(wti.DEFAULT_CONFIG)
    vol = workspace_volume_from_section(yaml.safe_load(out.read_text())["controller"]["safety"]["workspace_volume"])
    assert vol.planes[0].offset_m == pytest.approx(-(0.10 + 0.0312), abs=1e-6)
    assert _PoisonedControlModule.touched == []


def test_live_session_read_failure_records_nothing(monkeypatch, tmp_path):
    fc = FakeClock()
    install_fakes(monkeypatch, lambda t: [0, 0, 0, 0, 0, 0], fc, fail_reads=True)
    out = tmp_path / "vol.yaml"
    msgs = []
    rc = wti.main(["--robot-ip", "10.0.0.9", "--out", str(out), "--tcp-offset-in-flange-m", "0", "0", "0"],
                  input_fn=scripted(["wall +y", "done"]), print_fn=msgs.append, sleep=fc.sleep, clock=fc.clock)
    assert rc == 1 and not out.exists()
    assert any("nothing recorded" in m for m in msgs)


def test_live_quit_writes_nothing_and_disconnects(monkeypatch, tmp_path):
    fc = FakeClock()
    install_fakes(monkeypatch, lambda t: [0.0] * 6, fc)
    out = tmp_path / "vol.yaml"
    rc = wti.main(["--robot-ip", "10.0.0.9", "--out", str(out), "--tcp-offset-in-flange-m", "0", "0", "0"],
                  input_fn=scripted(["quit"]), print_fn=lambda *_: None, sleep=fc.sleep, clock=fc.clock)
    assert rc == 2 and not out.exists()


def test_replay_mode_never_imports_rtde(monkeypatch, tmp_path):
    for name in ("rtde_control", "rtde_receive"):
        monkeypatch.setitem(sys.modules, name, None)  # import raises ImportError
    f = tmp_path / "t.jsonl"
    f.write_text('{"name": "wall", "normal": "+y", "tcp_pose": [0.0, 0.4, 0.2]}\n')
    rc = wti.main(["--from-jsonl", str(f), "--out", str(tmp_path / "v.yaml"), "--start-tcp", "0", "0", "0.2",
                   "--tcp-offset-in-flange-m", "0", "0", "0"], print_fn=lambda *_: None)
    assert rc == 0


def test_link_connect_is_called_without_control(monkeypatch):
    """Guard the guard: if the tool ever asked for control, the poisoned module would fire."""
    from hardware.link import UR5eLink

    fc = FakeClock()
    install_fakes(monkeypatch, lambda t: [0.0] * 6, fc)
    link = UR5eLink("10.0.0.9", 125.0, receive_factory=wti._receive_only_factory)
    link.connect(with_control=False)
    assert not link.has_control
    assert len(link.read_state().tcp_pose) == 6
    link.disconnect()
    assert _PoisonedControlModule.touched == []
