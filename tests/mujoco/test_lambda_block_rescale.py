"""The committed ``*_lambdablock_rescaled.yaml`` gains are exactly what the rescale tool derives
(2026-12-07), the derivation keeps the closed loop it claims to keep, and the Goal 1 pose numbers hold.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytest.importorskip("mujoco")

from tools.diagnostics.lambda_block_report import ARM_Q_W2NEG90, pose_report, rescale  # noqa: E402

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
SOURCES = [
    "ur5e_real_pendulum_goal1_osc_tuned_v3n",
    "ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate",
    "ur5e_mujoco_torque_osc_tuned_friction_ff",
]


def _gains(name):
    return yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text())["controller"]["gains"]


@pytest.mark.parametrize("stem", SOURCES)
def test_committed_rescaled_gains_equal_the_derivation(stem):
    r = rescale(CONFIG_DIR / f"{stem}.yaml", ARM_Q_W2NEG90, 0.01, 1e-4, "both")
    got = _gains(f"{stem}_lambdablock_rescaled")
    for k, v in r["new_gains"].items():
        assert got[k] == pytest.approx(v, rel=1e-8, abs=1e-8), k


@pytest.mark.parametrize("stem", SOURCES)
def test_rescale_keeps_forcing_gain_and_total_damping(stem):
    r = rescale(CONFIG_DIR / f"{stem}.yaml", ARM_Q_W2NEG90, 0.01, 1e-4, "both")
    new, old = _gains(f"{stem}_lambdablock_rescaled"), _gains(stem)
    for ax in ("x", "y", "z"):
        assert r["G_new"][ax] * new[f"kp_{ax}"] == pytest.approx(r["G_old"][ax] * old[f"kp_{ax}"], rel=1e-8)
        assert r["D_new_diag"][ax] == pytest.approx(r["D_old_diag"][ax], rel=1e-8)


@pytest.mark.parametrize("stem", SOURCES)
def test_projector_scope_leaves_wrench_realized_gain_unchanged(stem):
    r = rescale(CONFIG_DIR / f"{stem}.yaml", ARM_Q_W2NEG90, 0.01, 1e-4, "projector")
    for ax in ("x", "y", "z", "rx", "ry", "rz"):
        assert r["G_new"][ax] == pytest.approx(r["G_old"][ax], rel=1e-12)
    assert r["new_gains"] == r["old_gains"]


def test_goal1_pose_numbers():
    rep = pose_report("goal1", ARM_Q_W2NEG90)
    assert rep["cond_J"] == pytest.approx(7.2, abs=0.05)
    assert rep["Lambda_diag_block"][0] == pytest.approx(rep["Lambda_diag_true"][0], rel=0.04)
    assert rep["Lambda_diag_scalar"][0] < 0.65 * rep["Lambda_diag_true"][0]
    assert rep["leak_trans_scalar"] > 0.4 and rep["leak_trans_block"] < 0.03
