"""Goal 1 flip -> catch -> hold with the per-block-Lambda sim config (2026-12-07).

Same swing-up parameters, LQR gains and pose as test_pendulum_flip_catch_hold.py;
only the controller config differs (``..._friction_ff_lambdablock.yaml``: per-block
Lambda eps and behaviour-preserving rescaled gains). The K=0 counterfactual is kept:
a hold that survives K=0 would be friction, not control.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

mujoco = pytest.importorskip("mujoco")

from controller_core.x_axis_cartesian_impedance import CartesianImpedanceConfig  # noqa: E402
from simulation.ur5e_pendulum_compose import (  # noqa: E402
    REALROD_PENDULUM_XML,
    compose_ur5e_pendulum_model,
    derive_pendulum_constants,
)
from tests.mujoco.test_pendulum_flip_catch_hold import LQR_A_MAX, LQR_K, SWINGUP  # noqa: E402
from tools.diagnostics.pendulum_flip_catch_hold import ARM_Q_W2NEG90, run_flip_catch_hold  # noqa: E402
from tools.diagnostics.pendulum_swingup_energy_shaping import load_config, resolve_equilibria  # noqa: E402

BLOCK_CONFIG = REPO_ROOT / "config" / "ur5e_mujoco_torque_osc_tuned_friction_ff_lambdablock.yaml"  # scope=both, source gains unchanged


@pytest.fixture(scope="module")
def rig():
    model = compose_ur5e_pendulum_model(pendulum_xml=str(REALROD_PENDULUM_XML))
    arm_q = np.asarray(ARM_Q_W2NEG90, dtype=np.float64)
    hanging, inverted = resolve_equilibria(model, arm_q)
    return {"model": model, "hanging_angle": hanging, "inverted_angle": inverted,
            "constants": derive_pendulum_constants(model, arm_q)}


def _run(rig, *, K):
    return run_flip_catch_hold(
        rig["model"], swingup=SWINGUP, K=np.asarray(K, dtype=np.float64), lqr_a_max=LQR_A_MAX,
        hanging_angle=rig["hanging_angle"], inverted_angle=rig["inverted_angle"],
        constants=rig["constants"], config_path=BLOCK_CONFIG, duration_s=14.0, hold_s=4.0,
        phi_switch_max_rad=0.25,
    )


def test_config_really_is_per_block():
    """Verify the effect, not the invocation: the parsed controller section says per_block."""
    cfg = CartesianImpedanceConfig.from_controller_yaml_section(load_config(BLOCK_CONFIG)["controller"])
    assert cfg.lambda_regularization_mode == "per_block" and cfg.lambda_block_scope == "both"
    assert cfg.lambda_regularization == pytest.approx(0.1)


@pytest.fixture(scope="module")
def held(rig):
    return _run(rig, K=LQR_K)


@pytest.mark.slow
def test_flips_and_holds_guards_on(held):
    assert held["switched"], "swing-up never reached the capture band"
    assert not held["guard_fired"], f"guard tripped: {held['guard_reason']}"
    assert held["flip_and_hold"], held
    assert held["final_abs_phi_rad"] < np.radians(2.0)
    assert held["tip_hit_floor"] is False and held["min_tip_z_m"] > 0.05


@pytest.mark.slow
def test_zero_gain_falls_over(rig):
    out = _run(rig, K=np.zeros(4))
    assert out["switched"], "counterfactual must reach the same switch point"
    assert not out["flip_and_hold"]
