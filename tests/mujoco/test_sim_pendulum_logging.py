"""Sim summaries state whether the scene has a pendulum hinge (same contract as the real-hardware
``pendulum_encoder`` block): hinge logged per cycle when present, "no pendulum in scene" when not."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from tools.ur5e_mujoco_torque_experiments import find_pendulum_hinge  # noqa: E402


def test_find_pendulum_hinge_present_and_absent():
    from simulation.ur5e_pendulum_compose import REALROD_PENDULUM_XML, compose_ur5e_pendulum_model

    with_pend = compose_ur5e_pendulum_model(pendulum_xml=str(REALROD_PENDULUM_XML))
    qadr, dofadr, name = find_pendulum_hinge(with_pend)
    assert qadr is not None and dofadr is not None and name.endswith("pendulum_hinge")

    plain = mujoco.MjModel.from_xml_path(str(REPO_ROOT / "assets" / "ur5e_torque" / "scene.xml"))
    assert find_pendulum_hinge(plain) == (None, None, None)


def test_model_load_summary_says_no_pendulum_in_scene(tmp_path):
    out = tmp_path / "run"
    done = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "ur5e_mujoco_torque_experiments.py"),
         "--mode", "model-load", "--output-dir", str(out)],
        cwd=str(REPO_ROOT), text=True, capture_output=True, check=False,
    )
    assert done.returncode == 0, done.stderr
    summary = json.loads(max(out.rglob("summary.json"), key=lambda p: p.stat().st_mtime).read_text())
    assert summary["pendulum_in_scene"] is False
    assert summary["pendulum_encoder"]["available"] is False
    assert summary["pendulum_encoder"]["message"] == "no pendulum in scene"
