"""Tests for --actuation-delay-steps / --state-delay-steps (tools/ur5e_mujoco_torque_experiments.py).

Default 0 must be byte-identical to omitting the flags; delay N must shift the
applied CONTROLLER torque by exactly N control steps within the same run.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v1.yaml"
START_Q = ["-2.3688", "-2.1801", "-1.8838", "-0.7962", "-1.5707963", "0.0206"]


def _run(tmp_path: Path, label: str, extra: list[str]):
    out = tmp_path / label
    cmd = [
        sys.executable, str(REPO_ROOT / "tools" / "ur5e_mujoco_torque_experiments.py"),
        "--mode", "x-transport-minjerk", "--controller-kind", "impedance",
        "--config", str(CONFIG), "--duration", "0.6", "--move-duration", "0.4",
        "--target-x-delta", "0.05", "--start-q-rad", *START_Q,
        "--output-dir", str(out), "--seed", "0", "--no-plot", *extra,
    ]
    cp = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert cp.returncode in (0, 1), cp.stderr
    trace = next(out.rglob("trace.jsonl"))
    summ = json.loads(next(out.rglob("summary.json")).read_text())
    return [json.loads(l) for l in trace.read_text().splitlines()], summ


def test_delay_zero_is_byte_identical(tmp_path):
    a, _ = _run(tmp_path, "base", [])
    b, sb = _run(tmp_path, "zero", ["--actuation-delay-steps", "0", "--state-delay-steps", "0"])
    assert len(a) == len(b) > 100
    for x, y in zip(a, b):
        assert x["q"] == y["q"] and x["tau"] == y["tau"] and x["tau_controller"] == y["tau_controller"]
    assert sb["actuation_delay_steps"] == 0 and sb["state_delay_steps"] == 0


@pytest.mark.parametrize("n", [1, 3])
def test_delay_shifts_applied_torque_by_n_steps(tmp_path, n):
    rows, summ = _run(tmp_path, f"d{n}", ["--actuation-delay-steps", str(n)])
    assert summ["actuation_delay_steps"] == n and abs(summ["control_period_s"] - 0.002) < 1e-12
    for k in range(n):
        assert rows[k]["tau_controller"] == [0.0] * 6
    for k in range(n, len(rows)):
        assert rows[k]["tau_controller"] == rows[k - n]["tau_controller_commanded"]
    # the effect is real: the commanded torque is not zero after start
    assert any(any(abs(v) > 1e-6 for v in r["tau_controller_commanded"]) for r in rows)


def test_state_delay_changes_run_and_is_recorded(tmp_path):
    a, _ = _run(tmp_path, "s0", [])
    b, sb = _run(tmp_path, "s2", ["--state-delay-steps", "2"])
    assert sb["state_delay_steps"] == 2
    assert any(x["tau_controller"] != y["tau_controller"] for x, y in zip(a, b))
