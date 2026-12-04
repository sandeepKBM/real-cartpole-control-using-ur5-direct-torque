"""Explorer defaults + refusals (host-side only: nothing here connects to or moves a robot).

``tools/autonomous_transport_explorer.py`` shells out to the live direct-torque transport; its
pre-trial gates are the only thing between ``main()`` and that subprocess, so they are tested at
the entry point (``main()`` with a patched ``subprocess.run`` that fails the test if reached).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _guard_profile_configs import config_copy_with_safety, wide_volume_copy  # noqa: E402

from hardware.poses import GOAL1_W2NEG90_Q  # noqa: E402
from tools import autonomous_transport_explorer as explorer  # noqa: E402

GOAL1_V2 = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2.yaml"


@pytest.fixture(autouse=True)
def _never_spawn_subprocess(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("explorer tried to spawn the transport subprocess")

    monkeypatch.setattr(explorer.subprocess, "run", _boom)
    monkeypatch.setattr("builtins.input", lambda *a, **k: (_ for _ in ()).throw(AssertionError("prompted")))


def _argv(monkeypatch, tmp_path, *extra, config=None):
    argv = ["explorer", "--robot-ip", "NOT-A-ROBOT", "--log-path", str(tmp_path / "log.jsonl")]
    if config is not None:
        argv += ["--config", str(config)]
    monkeypatch.setattr(sys, "argv", argv + list(extra))


def test_defaults_are_goal1_pose_and_goal1_config():
    assert explorer.DEFAULT_START_POSE == "goal1_w2neg90"
    np.testing.assert_allclose(explorer.START_POSES["goal1_w2neg90"], GOAL1_W2NEG90_Q)
    assert explorer.DEFAULT_CONFIG == "config/ur5e_real_pendulum_goal1_osc_tuned_v2.yaml"
    # The previous pose is still selectable by flag.
    assert explorer.START_POSES["wrist2_offset_legacy"] == explorer.WRIST2_OFFSET_START_Q


def test_build_command_uses_goal1_start_q_by_default_and_legacy_on_request():
    proposal = {"profile": "min_jerk", "dx": 0.05, "move_duration": 3.0, "sign": 1, "target_accel": None}
    cmd = explorer.build_command(proposal, config="c.yaml", robot_ip="NOT-A-ROBOT")
    i = cmd.index("--start-q-rad")
    got = [float(v) for v in cmd[i + 1 : i + 7]]
    np.testing.assert_allclose(got, GOAL1_W2NEG90_Q, atol=1e-6)
    assert got[4] == pytest.approx(-1.570796, abs=1e-6)  # wrist_2 = -90 deg

    legacy = explorer.build_command(
        proposal, config="c.yaml", robot_ip="NOT-A-ROBOT", start_q=explorer.WRIST2_OFFSET_START_Q
    )
    j = legacy.index("--start-q-rad")
    np.testing.assert_allclose([float(v) for v in legacy[j + 1 : j + 7]], explorer.WRIST2_OFFSET_START_Q, atol=1e-6)
    # The per-trial child command still carries the transport's own motion opt-in.
    assert "--i-understand-this-moves-the-robot" in cmd


def test_refuses_config_without_workspace_volume_even_for_dry_run(monkeypatch, tmp_path, capsys):
    cfg = config_copy_with_safety(GOAL1_V2, "no_volume", workspace_volume=None, guard_profile="workspace")
    _argv(monkeypatch, tmp_path, "--dry-run", config=cfg)
    assert explorer.main() == 2
    assert "controller.safety.workspace_volume" in capsys.readouterr().err


def test_shipped_default_config_is_refused_until_a_volume_is_measured(monkeypatch, tmp_path, capsys):
    """Documents the current state: the shipped v2 config has an EMPTY volume, so the explorer's
    default invocation is (correctly) refused. Delete/adjust this test when a measured volume
    lands in that config."""
    import yaml

    shipped = yaml.safe_load(GOAL1_V2.read_text(encoding="utf-8"))
    if shipped["controller"]["safety"].get("workspace_volume"):
        pytest.skip("shipped config now carries a workspace_volume")
    _argv(monkeypatch, tmp_path, "--dry-run")
    assert explorer.main() == 2
    assert "controller.safety.workspace_volume" in capsys.readouterr().err


def test_requires_motion_opt_in_to_execute(monkeypatch, tmp_path, capsys):
    cfg = wide_volume_copy(GOAL1_V2)
    _argv(monkeypatch, tmp_path, config=cfg)  # no --dry-run, no opt-in
    assert explorer.main() == 1
    assert "--i-understand-this-moves-the-robot" in capsys.readouterr().err


def test_dry_run_with_volume_prints_goal1_command_and_never_spawns(monkeypatch, tmp_path, capsys):
    cfg = wide_volume_copy(GOAL1_V2)
    _argv(monkeypatch, tmp_path, "--dry-run", config=cfg)
    assert explorer.main() == 0
    out = capsys.readouterr().out
    assert "Workspace preflight OK" in out and "start_pose=goal1_w2neg90" in out
    assert "-1.570796" in out  # wrist_2 in the printed --start-q-rad


def test_legacy_pose_selectable_by_flag(monkeypatch, tmp_path, capsys):
    cfg = wide_volume_copy(GOAL1_V2)
    _argv(monkeypatch, tmp_path, "--dry-run", "--start-pose", "wrist2_offset_legacy", config=cfg)
    assert explorer.main() == 0
    out = capsys.readouterr().out
    assert "start_pose=wrist2_offset_legacy" in out and "0.200000" in out
