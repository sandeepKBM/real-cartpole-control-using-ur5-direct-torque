"""URScript lane must REFUSE per-block Lambda (2026-12-07): the on-robot template only
implements the scalar-eps Lambda, so silently rendering it would run a different law."""

from __future__ import annotations

from pathlib import Path

import pytest

from hardware.urscript_gen import DEFAULT_CONFIG, load_params_from_yaml, render_urscript

REPO = Path(__file__).resolve().parents[2]
BLOCK_CFG = REPO / "config" / "ur5e_mujoco_torque_osc_tuned_friction_ff_lambdablock.yaml"


def _params(path):
    return load_params_from_yaml(path, target_x_delta_m=0.02, move_duration_s=1.0, duration_s=3.0)


def test_per_block_config_is_refused():
    params = _params(BLOCK_CFG)
    assert params.lambda_regularization_mode == "per_block"
    with pytest.raises(ValueError, match="per_block"):
        render_urscript(params)


def test_scalar_config_still_renders():
    params = _params(DEFAULT_CONFIG)
    assert params.lambda_regularization_mode == "scalar"
    assert "{{" not in render_urscript(params)
