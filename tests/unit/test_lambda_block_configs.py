"""Re-parse the nine ``*_lambdablock*.yaml`` configs (2026-12-07) and assert the fields.

Per source config three flavors exist:
  ``_lambdablock``          scope=both, gains copied unchanged
  ``_lambdablock_proj``     scope=projector, gains copied unchanged
  ``_lambdablock_rescaled`` scope=both, analytically rescaled gains (the ruling taken literally)
Each must equal its source in every controller/mujoco/hardware field except the per-block keys
and (for ``_rescaled``) the eight Lambda-dependent gains.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from controller_core.x_axis_cartesian_impedance import CartesianImpedanceConfig

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
SOURCES = [
    "ur5e_real_pendulum_goal1_osc_tuned_v3n",
    "ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate",
    "ur5e_mujoco_torque_osc_tuned_friction_ff",
]
FLAVORS = {"": "both", "_proj": "projector", "_rescaled": "both"}
CASES = [(s, suf) for s in SOURCES for suf in FLAVORS]
LAMBDA_GAINS = ("kp_x", "kd_x", "kp_y", "kd_y", "kp_z", "kd_z", "kp_rot", "kd_rot")
NEW_KEYS = ("lambda_regularization_mode", "lambda_block_scope", "lambda_block_eps_ratio", "lambda_block_eps_floor")


def _load(stem, suf):
    return yaml.safe_load((CONFIG_DIR / f"{stem}_lambdablock{suf}.yaml").read_text())


@pytest.mark.parametrize("stem,suf", CASES)
def test_new_config_differs_only_where_intended(stem, suf):
    a = yaml.safe_load((CONFIG_DIR / f"{stem}.yaml").read_text())
    b = _load(stem, suf)
    assert set(a) == set(b)
    for sect in a:
        if sect != "controller":
            assert a[sect] == b[sect], sect
    ca, cb = dict(a["controller"]), dict(b["controller"])
    ga, gb = ca.pop("gains"), cb.pop("gains")
    for k in NEW_KEYS:
        cb.pop(k)
    assert ca == cb
    assert set(ga) == set(gb)
    assert {k: v for k, v in ga.items() if k not in LAMBDA_GAINS} == {k: v for k, v in gb.items() if k not in LAMBDA_GAINS}
    if suf != "_rescaled":
        assert ga == gb          # gains are copied bit-for-bit


@pytest.mark.parametrize("stem,suf", CASES)
def test_new_config_parses_to_per_block_and_source_stays_scalar(stem, suf):
    new = CartesianImpedanceConfig.from_controller_yaml_section(_load(stem, suf)["controller"])
    old = CartesianImpedanceConfig.from_controller_yaml_section(
        yaml.safe_load((CONFIG_DIR / f"{stem}.yaml").read_text())["controller"])
    assert new.lambda_regularization_mode == "per_block"
    assert new.lambda_block_scope == FLAVORS[suf]
    assert new.lambda_block_eps_ratio == pytest.approx(0.01)
    assert new.lambda_block_eps_floor == pytest.approx(1e-4)
    assert new.lambda_regularization == pytest.approx(0.1)          # the per-block CEILING
    assert old.lambda_regularization_mode == "scalar" and old.lambda_block_scope == "both"
    if suf == "_rescaled":
        for k in ("kp_x", "kp_y", "kp_z", "kd_x", "kd_y", "kd_z"):
            assert 0.0 < getattr(new, k) < getattr(old, k)
        assert new.kp_rot >= 0.0 and new.kd_rot > 0.0
    for flag in ("task_space_inertia_shaping", "nullspace_posture", "lambda_diagonal_shaping", "friction_feedforward"):
        assert getattr(new, flag) == getattr(old, flag), flag
